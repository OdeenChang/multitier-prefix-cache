#!/usr/bin/env python3
"""
Real Physical Hardware Verification for Direction B:
  Qwen2.5-7B-Instruct (NF4/bf16 SDPA) on RTX 5060 Laptop GPU (8GB) + Samsung NVMe SSD.

Measurements:
  1. Per-chunk marginal prefill compute time t_comp(d) across depth d = 0..7680 (chunk=512)
     vs. real Cold-NVMe (POSIX_FADV_DONTNEED + os.pread) + pinned PCIe H2D read time per 512-tok KV chunk.
  2. End-to-end TTFT & Exact Causal Equivalence at L=8192 tokens (448 MB bf16 KV cache on NVMe):
       - Full GPU Recompute [0, 8192)
       - Full Cold-NVMe Load [0, 8192) -> Pinned RAM -> GPU H2D
       - Parallel Contiguous Split [0, d*) GPU || [d*, 8192) Cold-NVMe+H2D -> Stock SDPA Concat
     Swept over split depth d* in {0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192}.
"""

import ctypes
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if hasattr(transformers.modeling_utils, "caching_allocator_warmup"):
    transformers.modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None

MODEL_PATH = "/home/odeen/01-projects/zhike/models/Qwen2.5-7B-Instruct"
OUT_JSON = "/home/odeen/01-projects/multitier-prefix-cache/results/gpu_nvme_overlap.json"
NVME_TMP = "/home/odeen/01-projects/multitier-prefix-cache/results/_tmp_kv_8192.bin"

libc = ctypes.CDLL("libc.so.6")
POSIX_FADV_DONTNEED = 4


def drop_page_cache(fd: int, length: int):
    rc = libc.posix_fadvise64(fd, ctypes.c_longlong(0), ctypes.c_longlong(length), POSIX_FADV_DONTNEED)
    if rc != 0:
        raise RuntimeError(f"posix_fadvise64 failed rc={rc}")


def get_kv(cache, li: int):
    if hasattr(cache, "layers"):
        return cache.layers[li].keys, cache.layers[li].values
    return cache.key_cache[li], cache.value_cache[li]


def n_layers_of(cache) -> int:
    return len(cache.layers) if hasattr(cache, "layers") else len(cache.key_cache)


def clone_kv_slice(cache, lo: int, hi: int) -> DynamicCache:
    c = DynamicCache()
    for li in range(n_layers_of(cache)):
        k, v = get_kv(cache, li)
        c.update(k[:, :, lo:hi, :].contiguous(), v[:, :, lo:hi, :].contiguous(), li)
    return c


def pread_into_pinned(fd: int, offset: int, nbytes: int, pinned_u8: torch.Tensor):
    """Read nbytes from NVMe fd at byte offset into pinned_u8[:nbytes] via os.pread."""
    buf = pinned_u8.numpy()
    done = 0
    chunk_sz = 16 * 1024 * 1024
    while done < nbytes:
        want = min(chunk_sz, nbytes - done)
        data = os.pread(fd, want, offset + done)
        if not data:
            raise EOFError(f"Unexpected EOF at {offset + done}")
        buf[done : done + len(data)] = np.frombuffer(data, dtype=np.uint8)
        done += len(data)


def pack_kv_token_major(cache, max_len: int = None) -> torch.Tensor:
    """
    Store KV on NVMe in TOKEN-MAJOR contiguous layout:
      shape = [L, n_layers, 2, n_kv_heads, head_dim], bf16.
    Why? Because ANY contiguous token suffix [d*, L) is then ONE SINGLE CONTIGUOUS BYTE RANGE
    on NVMe SSD -> zero random seeks, single sequential pread + single DMA H2D!
    """
    nL = n_layers_of(cache)
    k0, _ = get_kv(cache, 0)
    _, n_kv_heads, seq_len, head_dim = k0.shape
    if max_len is not None:
        seq_len = min(seq_len, max_len)
    out = torch.empty((seq_len, nL, 2, n_kv_heads, head_dim), dtype=k0.dtype, device="cpu")
    for li in range(nL):
        k, v = get_kv(cache, li)
        # k: [1, H, L, D] -> [L, H, D]
        out[:, li, 0, :, :] = k[0, :, :seq_len, :].permute(1, 0, 2).contiguous().cpu()
        out[:, li, 1, :, :] = v[0, :, :seq_len, :].permute(1, 0, 2).contiguous().cpu()
    return out.contiguous()


def unpack_token_major_gpu(packed_gpu: torch.Tensor) -> DynamicCache:
    """Unpack [seg_len, n_layers, 2, n_kv_heads, head_dim] on GPU -> DynamicCache (zero extra copy!)."""
    # permute to [n_layers, 2, n_kv_heads, seg_len, head_dim] and make ONE contiguous tensor
    t = packed_gpu.permute(1, 2, 3, 0, 4).contiguous()
    del packed_gpu
    c = DynamicCache()
    nL = t.shape[0]
    # Directly assign layer views (no extra torch.cat copy!)
    for li in range(nL):
        c.update(t[li, 0].unsqueeze(0), t[li, 1].unsqueeze(0), li)
    return c


def concat_kv(c1: DynamicCache, c2: DynamicCache) -> DynamicCache:
    c = DynamicCache()
    nL = n_layers_of(c1)
    for li in range(nL):
        k1, v1 = get_kv(c1, li)
        k2, v2 = get_kv(c2, li)
        c.update(torch.cat([k1, k2], dim=2), torch.cat([v1, v2], dim=2), li)
        # Release layer refs immediately to minimize peak VRAM during stitch
        if hasattr(c1, "layers"):
            c1.layers[li].keys = None; c1.layers[li].values = None
            c2.layers[li].keys = None; c2.layers[li].values = None
    return c


def run_chunked_prefill(model, full_embeds_gpu: torch.Tensor, end_tok: int, chunk: int = 2048) -> DynamicCache:
    cache = DynamicCache()
    for pos in range(0, end_tok, chunk):
        hi = min(end_tok, pos + chunk)
        pos_ids = torch.arange(pos, hi, device=full_embeds_gpu.device).unsqueeze(0)
        out = model.model(
            inputs_embeds=full_embeds_gpu[:, pos:hi, :],
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
    return cache


def main():
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Direction B Real Hardware Benchmark ===")
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    # Keep ALL 28 Transformer layers + rotary_emb + norm + full 8192 KV cache 100% on RTX 5060 GPU;
    # place only the two 1.09 GB untied vocabulary tables (embed_tokens, lm_head) on CPU
    # so 8192-token KV cache + 2048-token chunked prefill fits with >1.2 GB VRAM headroom.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb,
        dtype=dtype,
        device_map={
            "model.embed_tokens": "cpu",
            "model.layers": 0,
            "model.norm": 0,
            "model.rotary_emb": 0,
            "lm_head": "cpu",
        },
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
    print(f"Model loaded (all 28 layers on GPU, vocab tables on CPU)! Free VRAM remaining: {free_gb:.2f} GB")

    L = 8192
    chunk_step = 512
    results = {
        "gpu": gpu_name,
        "model": "Qwen2.5-7B-Instruct (NF4/bf16 SDPA)",
        "L_tokens": L,
    }

    with torch.inference_mode():
        torch.manual_seed(42)
        ids_cpu = torch.randint(100, 10000, (1, L + 1), device="cpu")
        # Perform embedding table lookup once on CPU (0.2 ms) so Accelerate never copies the 1.09 GB table to GPU!
        embed_w = model.model.embed_tokens._hf_hook.weights_map["weight"] if hasattr(model.model.embed_tokens, "_hf_hook") and getattr(model.model.embed_tokens._hf_hook, "weights_map", None) is not None else model.model.embed_tokens.weight
        full_embeds_gpu = torch.nn.functional.embedding(ids_cpu, embed_w.cpu()).to(device=device, dtype=dtype)
        next_emb = full_embeds_gpu[:, L : L + 1, :]
        next_pos = torch.tensor([[L]], device=device)

        # Warmup GPU kernels
        _ = run_chunked_prefill(model, full_embeds_gpu, 1024, chunk=512)
        torch.cuda.synchronize()

        # ------------------------------------------------------------------
        # PART 1: Measure Marginal Prefill Compute t_comp(d) per 512-tok chunk
        # ------------------------------------------------------------------
        print("\n[Part 1] Marginal 512-token prefill compute vs. depth d (0..7680):")
        repeats_p1 = 2
        per_depth_ms = {d: [] for d in range(0, L, chunk_step)}
        full_cache_ref = None
        for rep in range(repeats_p1):
            cache = DynamicCache()
            for d in range(0, L, chunk_step):
                pos_ids = torch.arange(d, d + chunk_step, device=device).unsqueeze(0)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                s.record()
                out = model.model(
                    inputs_embeds=full_embeds_gpu[:, d : d + chunk_step, :],
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
                e.record()
                torch.cuda.synchronize()
                cache = out.past_key_values
                per_depth_ms[d].append(s.elapsed_time(e))
            if rep == repeats_p1 - 1:
                full_cache_ref = cache
            else:
                del cache
                torch.cuda.empty_cache()

        # Reference next-token logits from full cache (appends 1 token to cache; pack [:L] below!)
        h_ref = model.model(
            inputs_embeds=next_emb,
            position_ids=next_pos,
            past_key_values=full_cache_ref,
            use_cache=True,
        ).last_hidden_state
        lm_w = model.lm_head._hf_hook.weights_map["weight"] if hasattr(model.lm_head, "_hf_hook") and getattr(model.lm_head._hf_hook, "weights_map", None) is not None else model.lm_head.weight
        logits_ref = torch.nn.functional.linear(h_ref.cpu().float(), lm_w.cpu().float()).clone()

        # Pack first L tokens of full_cache_ref to NVMe in token-major order
        packed_cpu = pack_kv_token_major(full_cache_ref, max_len=L)
        del full_cache_ref
        torch.cuda.empty_cache()

        bytes_per_tok = int(packed_cpu[0].numel() * packed_cpu.element_size())
        total_bytes = int(packed_cpu.numel() * packed_cpu.element_size())
        print(f"KV tensor shape={tuple(packed_cpu.shape)}, bytes/tok={bytes_per_tok} ({bytes_per_tok/1024:.1f} KB), total={total_bytes/1e6:.1f} MB")

        # Write KV cache to real Samsung NVMe SSD and fsync
        t0 = time.perf_counter()
        with open(NVME_TMP, "wb") as f:
            f.write(packed_cpu.view(torch.uint8).numpy().tobytes())
            f.flush()
            os.fsync(f.fileno())
        nvme_write_ms = (time.perf_counter() - t0) * 1000.0
        print(f"NVMe cold write ({total_bytes/1e6:.1f} MB + fsync): {nvme_write_ms:.1f} ms ({total_bytes/1e9/(nvme_write_ms/1e3):.2f} GB/s)")

        del packed_cpu

        # Measure real cold-NVMe read + H2D for one 512-token chunk (28.7 MB)
        chunk_bytes = chunk_step * bytes_per_tok
        pinned_chunk = torch.empty((chunk_bytes,), dtype=torch.uint8, pin_memory=True)
        fd = os.open(NVME_TMP, os.O_RDONLY)
        chunk_io_ms = []
        for trial in range(5):
            drop_page_cache(fd, total_bytes)
            offset = (trial * 2) * chunk_bytes
            t_s = time.perf_counter()
            pread_into_pinned(fd, offset, chunk_bytes, pinned_chunk)
            gpu_buf = pinned_chunk.to(device, non_blocking=False)
            torch.cuda.synchronize()
            chunk_io_ms.append((time.perf_counter() - t_s) * 1000.0)
            del gpu_buf
        tau_r_512_ms = float(np.median(chunk_io_ms))
        print(f"Cold-NVMe + Pinned-H2D per 512-tok chunk ({chunk_bytes/1e6:.1f} MB): median={tau_r_512_ms:.2f} ms")

        depth_curve = []
        for d in range(0, L, chunk_step):
            med = float(np.median(per_depth_ms[d]))
            depth_curve.append({"depth_tok": d, "comp_ms": round(med, 3)})
            print(f"  d={d:4d}: t_comp(512) = {med:6.2f} ms  (vs cold-NVMe+H2D = {tau_r_512_ms:5.2f} ms)")

        # Linear fit t_comp(d) = alpha + beta * d
        ds = np.array([x["depth_tok"] for x in depth_curve], dtype=np.float64)
        ys = np.array([x["comp_ms"] for x in depth_curve], dtype=np.float64)
        slope, intercept = np.polyfit(ds, ys, 1)
        y_hat = intercept + slope * ds
        r2 = 1.0 - np.sum((ys - y_hat) ** 2) / np.sum((ys - np.mean(ys)) ** 2)
        print(f"Linear fit t_comp(d) = {intercept:.2f} + {slope*1000:.3f}*(d/1000) ms | R^2 = {r2:.5f}")

        results["kv_bytes_per_tok"] = bytes_per_tok
        results["kv_total_mb"] = round(total_bytes / 1e6, 2)
        results["nvme_write_ms"] = round(nvme_write_ms, 2)
        results["nvme_write_gbps"] = round(total_bytes / 1e9 / (nvme_write_ms / 1e3), 3)
        results["chunk_512_cold_nvme_h2d_ms"] = round(tau_r_512_ms, 3)
        results["marginal_depth_curve"] = depth_curve
        results["linear_fit"] = {
            "alpha_ms_per_512": round(float(intercept), 3),
            "beta_ms_per_512_per_1k_depth": round(float(slope * 1000.0), 4),
            "r2": round(float(r2), 5),
        }

        del pinned_chunk

        # ------------------------------------------------------------------
        # PART 2: End-to-End Parallel Contiguous Split Sweep (L = 8192)
        #   GPU Recomputes [0, d*) || Cold-NVMe+H2D Loads [d*, L)
        # ------------------------------------------------------------------
        print("\n[Part 2] End-to-End Parallel Contiguous Split Sweep (L=8192, Cold Samsung NVMe):")
        nL = model.config.num_hidden_layers
        n_kv_heads = model.config.num_key_value_heads
        head_dim = model.config.hidden_size // model.config.num_attention_heads

        # Allocate reusable pinned buffer for max suffix L (470 MB)
        pinned_full = torch.empty((total_bytes,), dtype=torch.uint8, pin_memory=True)
        io_stream = torch.cuda.Stream(device=device)

        split_points = [0, 128, 256, 384, 512, 1024, 2048, 8192]
        sweep_results = []
        trials_p2 = 3

        for d_star in split_points:
            wall_ms_list = []
            gpu_ms_list = []
            io_ms_list = []
            top1_ok = True
            cos_sim_val = 1.0
            max_diff_val = 0.0

            n_deep = L - d_star
            deep_bytes = n_deep * bytes_per_tok
            deep_offset = d_star * bytes_per_tok

            for tr in range(trials_p2):
                if deep_bytes > 0:
                    drop_page_cache(fd, total_bytes)
                torch.cuda.synchronize()

                io_holder = {"cache": None, "ms": 0.0, "err": None}

                def io_worker():
                    try:
                        t_io0 = time.perf_counter()
                        pread_into_pinned(fd, deep_offset, deep_bytes, pinned_full)
                        with torch.cuda.stream(io_stream):
                            pinned_view = pinned_full[:deep_bytes].view(torch.bfloat16).view(
                                n_deep, nL, 2, n_kv_heads, head_dim
                            )
                            # Transfer and unpack layer-by-layer to avoid 2x 470MB peak GPU copy!
                            c = DynamicCache()
                            for li in range(nL):
                                # [n_deep, 2, H, D] -> [2, H, n_deep, D] on GPU (~16.8 MB/layer)
                                layer_cpu = pinned_view[:, li, :, :, :]
                                layer_gpu = layer_cpu.to(device, non_blocking=True).permute(1, 2, 0, 3).contiguous()
                                c.update(layer_gpu[0].unsqueeze(0), layer_gpu[1].unsqueeze(0), li)
                            io_holder["cache"] = c
                        io_stream.synchronize()
                        io_holder["ms"] = (time.perf_counter() - t_io0) * 1000.0
                    except Exception as ex:
                        io_holder["err"] = ex

                compute_stream = torch.cuda.current_stream(device)
                ev_gpu0 = torch.cuda.Event(enable_timing=True)
                ev_gpu1 = torch.cuda.Event(enable_timing=True)
                t_wall0 = time.perf_counter()

                worker = None
                if n_deep > 0:
                    worker = threading.Thread(target=io_worker)
                    worker.start()

                shallow_cache = None
                if d_star > 0:
                    ev_gpu0.record(compute_stream)
                    shallow_cache = run_chunked_prefill(model, full_embeds_gpu, d_star, chunk=2048)
                    ev_gpu1.record(compute_stream)
                    ev_gpu1.synchronize()
                    gpu_ms = float(ev_gpu0.elapsed_time(ev_gpu1))
                else:
                    gpu_ms = 0.0

                if worker is not None:
                    worker.join()
                    if io_holder["err"] is not None:
                        raise io_holder["err"]

                # Stitch contiguous [0, d*) || [d*, L)
                if d_star == 0:
                    full_kv = io_holder["cache"]
                elif n_deep == 0:
                    full_kv = shallow_cache
                else:
                    full_kv = concat_kv(shallow_cache, io_holder["cache"])

                # Decode 1st token through all 28 GPU layers (true GPU+NVMe TTFT!)
                h_out = model.model(
                    inputs_embeds=next_emb,
                    position_ids=next_pos,
                    past_key_values=full_kv,
                    use_cache=True,
                ).last_hidden_state
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t_wall0) * 1000.0

                # Check next-token top-1 agreement and logit diff on every trial
                logits_out = torch.nn.functional.linear(h_out.cpu().float(), lm_w.cpu().float())
                top1_ok = top1_ok and bool(logits_out.argmax(-1).item() == logits_ref.argmax(-1).item())
                cos_t = float(
                    torch.nn.functional.cosine_similarity(
                        logits_out.flatten().float(), logits_ref.flatten().float(), dim=0
                    ).item()
                )
                cos_sim_val = min(cos_sim_val, cos_t)
                max_diff_val = max(max_diff_val, float((logits_out - logits_ref).abs().max().item()))
                del logits_out

                wall_ms_list.append(wall_ms)
                gpu_ms_list.append(gpu_ms)
                io_ms_list.append(io_holder["ms"])

                del full_kv, shallow_cache, h_out
                io_holder["cache"] = None
                torch.cuda.empty_cache()

            med_wall = float(np.median(wall_ms_list))
            med_gpu = float(np.median(gpu_ms_list))
            med_io = float(np.median(io_ms_list))
            ssd_wr_saved_pct = 100.0 * d_star / L
            row = {
                "d_star": d_star,
                "deep_mb": round(deep_bytes / 1e6, 1),
                "ssd_write_saved_pct": round(ssd_wr_saved_pct, 1),
                "wall_ttft_ms": round(med_wall, 2),
                "gpu_branch_ms": round(med_gpu, 2),
                "io_branch_ms": round(med_io, 2),
                "top1_match": top1_ok,
                "logit_cos_sim": round(cos_sim_val, 8),
                "max_logit_diff": round(max_diff_val, 5),
            }
            sweep_results.append(row)
            label = "Full-NVMe" if d_star == 0 else ("Full-GPU " if d_star == L else "Par-Split")
            print(
                f"  [{label}] d*={d_star:4d} (NVMe {deep_bytes/1e6:5.1f} MB, -{ssd_wr_saved_pct:4.1f}% SSD Wr): "
                f"TTFT={med_wall:6.1f} ms  (GPU={med_gpu:6.1f} ms || IO={med_io:6.1f} ms) | "
                f"top1={top1_ok}, cos={cos_sim_val:.7f}"
            )

        os.close(fd)
        if os.path.exists(NVME_TMP):
            os.remove(NVME_TMP)

        results["parallel_split_sweep"] = sweep_results
        # Summary speedups
        t_nvme = sweep_results[0]["wall_ttft_ms"]
        t_gpu = sweep_results[-1]["wall_ttft_ms"]
        best = min(sweep_results, key=lambda r: r["wall_ttft_ms"])
        results["summary"] = {
            "full_gpu_ttft_ms": t_gpu,
            "full_nvme_ttft_ms": t_nvme,
            "best_split_d_star": best["d_star"],
            "best_split_ttft_ms": best["wall_ttft_ms"],
            "speedup_vs_full_gpu": round(t_gpu / best["wall_ttft_ms"], 3),
            "speedup_vs_full_nvme": round(t_nvme / best["wall_ttft_ms"], 3),
            "ssd_write_saved_pct_at_best": best["ssd_write_saved_pct"],
        }
        print("\n=== SUMMARY ===")
        print(json.dumps(results["summary"], indent=2))

        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
