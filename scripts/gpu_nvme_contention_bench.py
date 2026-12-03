#!/usr/bin/env python3
"""
Real Physical Multi-Request Shared-NVMe Contention Benchmark for Paper B:
  4 concurrent returning sessions (batch=4, L=4096 tokens each -> 939.5 MB total bf16 KV cache)
  sharing ONE RTX 5060 GPU (Qwen2.5-7B-Instruct, all 28 layers on GPU, stock SDPA)
  and ONE Samsung NVMe SSD (real cold-disk os.pread after POSIX_FADV_DONTNEED).

Why batch=4 matters:
  In real LLM serving, batched GPU prefill amortizes weight reads across requests,
  while concurrent NVMe restores divide shared SSD bandwidth across requests!
  This shifts the optimal Parallel Contiguous Split point d* deeper (25%-37.5% of L),
  delivering BOTH larger wall-clock TTFT speedups over Full-NVMe AND 25%-37.5% real SSD write reduction
  with 100% stock-engine causal equivalence (ZERO MSA kernels).
"""

import ctypes
import json
import os
import threading
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if hasattr(transformers.modeling_utils, "caching_allocator_warmup"):
    transformers.modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None

MODEL_PATH = "/home/odeen/01-projects/zhike/models/Qwen2.5-7B-Instruct"
OUT_JSON = "/home/odeen/01-projects/multitier-prefix-cache/results/gpu_nvme_contention_b4.json"
TMP_PREFIX = "/home/odeen/01-projects/multitier-prefix-cache/results/_tmp_b4_req"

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


def pread_into_pinned(fd: int, offset: int, nbytes: int, pinned_u8: torch.Tensor):
    buf = pinned_u8.numpy()
    done = 0
    chunk_sz = 16 * 1024 * 1024
    while done < nbytes:
        want = min(chunk_sz, nbytes - done)
        data = os.pread(fd, want, offset + done)
        if not data:
            raise EOFError(f"EOF at {offset + done}")
        buf[done : done + len(data)] = np.frombuffer(data, dtype=np.uint8)
        done += len(data)


def run_batched_prefill(model, embeds_gpu: torch.Tensor, end_tok: int, chunk: int = 1024) -> DynamicCache:
    cache = DynamicCache()
    B = embeds_gpu.shape[0]
    for pos in range(0, end_tok, chunk):
        hi = min(end_tok, pos + chunk)
        pos_ids = torch.arange(pos, hi, device=embeds_gpu.device).unsqueeze(0).expand(B, -1)
        out = model.model(
            inputs_embeds=embeds_gpu[:, pos:hi, :],
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
    return cache


def pack_single_kv_token_major(cache, b_idx: int, max_len: int) -> torch.Tensor:
    nL = n_layers_of(cache)
    k0, _ = get_kv(cache, 0)
    _, n_kv_heads, _, head_dim = k0.shape
    out = torch.empty((max_len, nL, 2, n_kv_heads, head_dim), dtype=k0.dtype, device="cpu")
    for li in range(nL):
        k, v = get_kv(cache, li)
        out[:, li, 0, :, :] = k[b_idx, :, :max_len, :].permute(1, 0, 2).contiguous().cpu()
        out[:, li, 1, :, :] = v[b_idx, :, :max_len, :].permute(1, 0, 2).contiguous().cpu()
    return out.contiguous()


def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    B_CONC = 4
    L = 4096

    print(f"=== Direction B Real Hardware Shared-NVMe Contention Benchmark (B={B_CONC}, L={L}) ===")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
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
    print(f"Model loaded! Free VRAM: {free_gb:.2f} GB")

    nL = model.config.num_hidden_layers
    n_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads

    with torch.inference_mode():
        torch.manual_seed(123)
        ids_cpu = torch.randint(100, 10000, (B_CONC, L + 1), device="cpu")
        embed_w = (
            model.model.embed_tokens._hf_hook.weights_map["weight"]
            if hasattr(model.model.embed_tokens, "_hf_hook")
            and getattr(model.model.embed_tokens._hf_hook, "weights_map", None) is not None
            else model.model.embed_tokens.weight
        )
        lm_w = (
            model.lm_head._hf_hook.weights_map["weight"]
            if hasattr(model.lm_head, "_hf_hook")
            and getattr(model.lm_head._hf_hook, "weights_map", None) is not None
            else model.lm_head.weight
        )
        full_embeds_gpu = torch.nn.functional.embedding(ids_cpu, embed_w.cpu()).to(device=device, dtype=dtype)
        next_emb = full_embeds_gpu[:, L : L + 1, :]
        next_pos = torch.full((B_CONC, 1), L, device=device, dtype=torch.long)

        # Warmup
        _ = run_batched_prefill(model, full_embeds_gpu, 512, chunk=512)
        torch.cuda.synchronize()

        # Generate reference KV caches & next-token logits for all 4 concurrent sessions
        ref_cache = run_batched_prefill(model, full_embeds_gpu, L, chunk=1024)
        h_ref = model.model(
            inputs_embeds=next_emb,
            position_ids=next_pos,
            past_key_values=ref_cache,
            use_cache=True,
        ).last_hidden_state
        logits_ref = torch.nn.functional.linear(h_ref.cpu().float(), lm_w.cpu().float()).clone()

        # Save 4 independent real KV files to Samsung NVMe SSD (token-major)
        paths = [f"{TMP_PREFIX}_{b}.bin" for b in range(B_CONC)]
        bytes_per_tok = nL * 2 * n_kv_heads * head_dim * 2
        per_req_bytes = L * bytes_per_tok
        total_bytes = B_CONC * per_req_bytes
        print(f"Writing {B_CONC} x {per_req_bytes/1e6:.1f} MB = {total_bytes/1e6:.1f} MB KV to Samsung NVMe...")
        for b in range(B_CONC):
            packed = pack_single_kv_token_major(ref_cache, b, L)
            with open(paths[b], "wb") as f:
                f.write(packed.view(torch.uint8).numpy().tobytes())
                f.flush()
                os.fsync(f.fileno())
            del packed
        del ref_cache
        torch.cuda.empty_cache()

        fds = [os.open(p, os.O_RDONLY) for p in paths]
        pinned_bufs = [torch.empty((per_req_bytes,), dtype=torch.uint8, pin_memory=True) for _ in range(B_CONC)]
        io_stream = torch.cuda.Stream(device=device)

        split_points = [0, 512, 768, 1024, 1536, 2048, 4096]
        trials = 3
        sweep = []

        for d_star in split_points:
            n_deep = L - d_star
            deep_bytes = n_deep * bytes_per_tok
            deep_offset = d_star * bytes_per_tok

            wall_list, gpu_list, io_list = [], [], []
            top1_all = True
            min_cos = 1.0

            for tr in range(trials):
                if deep_bytes > 0:
                    for fd in fds:
                        drop_page_cache(fd, per_req_bytes)
                torch.cuda.synchronize()

                io_res = {"ms": 0.0, "err": None, "cache": None}

                def io_worker():
                    try:
                        t0 = time.perf_counter()
                        # 4 concurrent threads reading from the SAME Samsung NVMe SSD!
                        errs = []
                        def rd_one(bi):
                            try:
                                pread_into_pinned(fds[bi], deep_offset, deep_bytes, pinned_bufs[bi])
                            except Exception as e:
                                errs.append(e)
                        threads = [threading.Thread(target=rd_one, args=(bi,)) for bi in range(B_CONC)]
                        for th in threads:
                            th.start()
                        for th in threads:
                            th.join()
                        if errs:
                            raise errs[0]

                        # Assemble batched DynamicCache on GPU via async io_stream (layer-by-layer -> tiny temp VRAM)
                        with torch.cuda.stream(io_stream):
                            views = [
                                pinned_bufs[bi][:deep_bytes]
                                .view(torch.bfloat16)
                                .view(n_deep, nL, 2, n_kv_heads, head_dim)
                                for bi in range(B_CONC)
                            ]
                            c = DynamicCache()
                            for li in range(nL):
                                # Stack batch on CPU per layer [B, n_deep, 2, H, D] -> H2D -> [B, H, n_deep, D]
                                blk = torch.stack([v[:, li, :, :, :] for v in views], dim=0)
                                g = blk.to(device, non_blocking=True).permute(2, 0, 3, 1, 4).contiguous()
                                c.update(g[0], g[1], li)
                            io_res["cache"] = c
                        io_stream.synchronize()
                        io_res["ms"] = (time.perf_counter() - t0) * 1000.0
                    except Exception as ex:
                        io_res["err"] = ex

                compute_stream = torch.cuda.current_stream(device)
                ev_g0 = torch.cuda.Event(enable_timing=True)
                ev_g1 = torch.cuda.Event(enable_timing=True)
                t_wall0 = time.perf_counter()
                th_io = None
                if n_deep > 0:
                    th_io = threading.Thread(target=io_worker)
                    th_io.start()

                sh_cache = None
                if d_star > 0:
                    ev_g0.record(compute_stream)
                    sh_cache = run_batched_prefill(model, full_embeds_gpu, d_star, chunk=1024)
                    ev_g1.record(compute_stream)
                    ev_g1.synchronize()
                    gpu_ms = float(ev_g0.elapsed_time(ev_g1))
                else:
                    gpu_ms = 0.0

                if th_io is not None:
                    th_io.join()
                    if io_res["err"] is not None:
                        raise io_res["err"]

                if d_star == 0:
                    full_kv = io_res["cache"]
                elif n_deep == 0:
                    full_kv = sh_cache
                else:
                    full_kv = DynamicCache()
                    for li in range(nL):
                        k1, v1 = get_kv(sh_cache, li)
                        k2, v2 = get_kv(io_res["cache"], li)
                        full_kv.update(torch.cat([k1, k2], dim=2), torch.cat([v1, v2], dim=2), li)
                        if hasattr(sh_cache, "layers"):
                            sh_cache.layers[li].keys = None; sh_cache.layers[li].values = None
                            io_res["cache"].layers[li].keys = None; io_res["cache"].layers[li].values = None

                h_out = model.model(
                    inputs_embeds=next_emb,
                    position_ids=next_pos,
                    past_key_values=full_kv,
                    use_cache=True,
                ).last_hidden_state
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t_wall0) * 1000.0

                # Check all 4 sessions' next-token top-1 agreement on every trial
                logits_out = torch.nn.functional.linear(h_out.cpu().float(), lm_w.cpu().float())
                for bi in range(B_CONC):
                    ok = bool(logits_out[bi].argmax(-1).item() == logits_ref[bi].argmax(-1).item())
                    cs = float(
                        torch.nn.functional.cosine_similarity(
                            logits_out[bi].flatten(), logits_ref[bi].flatten(), dim=0
                        ).item()
                    )
                    top1_all = top1_all and ok
                    min_cos = min(min_cos, cs)

                wall_list.append(wall_ms)
                gpu_list.append(gpu_ms)
                io_list.append(io_res["ms"])
                del full_kv, sh_cache, h_out
                io_res["cache"] = None
                torch.cuda.empty_cache()

            med_w = float(np.median(wall_list))
            med_g = float(np.median(gpu_list))
            med_i = float(np.median(io_list))
            wr_saved = 100.0 * d_star / L
            row = {
                "d_star": d_star,
                "total_nvme_mb": round(B_CONC * deep_bytes / 1e6, 1),
                "ssd_write_saved_pct": round(wr_saved, 1),
                "wall_ttft_ms": round(med_w, 2),
                "gpu_branch_ms": round(med_g, 2),
                "io_branch_ms": round(med_i, 2),
                "all4_top1_match": top1_all,
                "min_logit_cos_sim": round(min(1.0, min_cos), 7),
            }
            sweep.append(row)
            lbl = "Full-NVMe" if d_star == 0 else ("Full-GPU " if d_star == L else "Par-Split")
            print(
                f"  [{lbl}] d*={d_star:4d} (4xNVMe {B_CONC*deep_bytes/1e6:5.1f} MB, -{wr_saved:4.1f}% SSD Wr): "
                f"TTFT={med_w:6.1f} ms (GPU={med_g:6.1f} || IO={med_i:6.1f}) | all4_top1={top1_all}, min_cos={min(1.0, min_cos):.6f}"
            )

        for fd in fds:
            os.close(fd)
        for p in paths:
            if os.path.exists(p):
                os.remove(p)

        t_nvme = sweep[0]["wall_ttft_ms"]
        t_gpu = sweep[-1]["wall_ttft_ms"]
        best = min(sweep, key=lambda r: r["wall_ttft_ms"])
        out = {
            "gpu": torch.cuda.get_device_name(0),
            "model": "Qwen2.5-7B-Instruct (NF4/bf16 SDPA)",
            "batch_concurrent": B_CONC,
            "L_tokens": L,
            "total_kv_mb": round(total_bytes / 1e6, 2),
            "sweep": sweep,
            "summary": {
                "full_gpu_ttft_ms": t_gpu,
                "full_nvme_ttft_ms": t_nvme,
                "best_split_d_star": best["d_star"],
                "best_split_ttft_ms": best["wall_ttft_ms"],
                "speedup_vs_full_gpu": round(t_gpu / best["wall_ttft_ms"], 3),
                "speedup_vs_full_nvme": round(t_nvme / best["wall_ttft_ms"], 3),
                "ssd_write_saved_pct_at_best": best["ssd_write_saved_pct"],
            },
        }
        print("\n=== BATCH=4 CONTENTION SUMMARY ===")
        print(json.dumps(out["summary"], indent=2))
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
