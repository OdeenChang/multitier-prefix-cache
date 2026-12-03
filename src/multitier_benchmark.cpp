#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <zstd.h>

// ============================================================================
// Paper B Master Multi-Tier Benchmark (4 Production Traces, 1.26B Blocks)
//
// Modes:
//   ./multitier_benchmark mooncake         -> Mooncake-Conv & Tool (2-tier + 3-tier + Pareto)
//   ./multitier_benchmark freeinference    -> freeinference 656M (2-tier + 3-tier)
//   ./multitier_benchmark chutes           -> chutes 604M (2-tier + 3-tier)
//
// Copy-Keep (Write-Once SSD) semantics by default:
//   KV blocks are immutable; reading a block from Tier-2 into HBM does NOT delete
//   its copy on Tier-2 (zero duplicate SSD re-writes while resident on Tier-2!).
//   Also verifies causal zero-MSA parallel overlap:
//     [0, h1) HBM hit  ->  max(comp[h1, s2), io[s2, e2)) + comp[e2, L)
// ============================================================================

#pragma pack(push, 1)
struct LcpHeader {
    uint64_t start_magic, version, stat_version, n_req, n_block, n_unique_block;
    int64_t n_session, n_user, max_blocks_per_req, first_t, last_t, blk_sz_tok, n_type;
    char type_names[32][32];
    int64_t stat_unused[861];
    uint64_t hdr_unused[21];
    uint64_t end_magic;
};
struct LcpReqRecord {
    int64_t start_t, complete_t, chat_id, parent_chat_id, session_next_req;
    uint32_t session_id, user_id, n_blocks;
    int32_t input_len, output_len, turn, type_id;
};
struct LcpBlockEntry {
    uint64_t block_id;
    int64_t next_access_delta;
};
#pragma pack(pop)

class ZstdStreamReader {
public:
    explicit ZstdStreamReader(const std::string& path) {
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
        dstream_ = ZSTD_createDStream();
        ZSTD_initDStream(dstream_);
        in_buf_.resize(1 << 18);
        out_buf_.resize(1 << 20);
        in_ = {in_buf_.data(), 0, 0};
    }
    ~ZstdStreamReader() {
        if (dstream_) ZSTD_freeDStream(dstream_);
        if (fp_) std::fclose(fp_);
    }
    bool read_exact(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
            if (out_pos_ < out_len_) {
                size_t take = std::min(out_len_ - out_pos_, rem);
                std::memcpy(p, out_buf_.data() + out_pos_, take);
                p += take; out_pos_ += take; rem -= take;
                continue;
            }
            if (!refill()) return false;
        }
        return true;
    }
private:
    bool refill() {
        out_pos_ = out_len_ = 0;
        while (out_len_ == 0) {
            if (in_.pos == in_.size) {
                size_t rd = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_);
                if (rd == 0) return false;
                in_ = {in_buf_.data(), rd, 0};
            }
            ZSTD_outBuffer out = {out_buf_.data(), out_buf_.size(), 0};
            size_t ret = ZSTD_decompressStream(dstream_, &out, &in_);
            if (ZSTD_isError(ret)) std::exit(1);
            out_len_ = out.pos;
        }
        return true;
    }
    FILE* fp_ = nullptr;
    ZSTD_DStream* dstream_ = nullptr;
    std::vector<uint8_t> in_buf_, out_buf_;
    ZSTD_inBuffer in_{};
    size_t out_pos_ = 0, out_len_ = 0;
};

class FlatMap {
public:
    explicit FlatMap(size_t cap_hint) {
        size_t sz = 1;
        while (sz < std::max<size_t>(16, cap_hint) * 4) sz <<= 1;
        mask_ = sz - 1;
        keys_.assign(sz, 0);
        vals_.assign(sz, -1);
    }
    static inline uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        return x;
    }
    inline int32_t find(uint64_t k) const {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == k) return vals_[idx];
            if (cur == 0) return -1;
            idx = (idx + 1) & mask_;
        }
    }
    inline void insert(uint64_t k, int32_t v) {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == 0 || cur == k) { keys_[idx] = k; vals_[idx] = v; return; }
            idx = (idx + 1) & mask_;
        }
    }
    inline void erase(uint64_t k) {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == 0) return;
            if (cur == k) {
                size_t hole = idx, cur_i = (hole + 1) & mask_;
                while (keys_[cur_i] != 0) {
                    size_t ideal = mix(keys_[cur_i]) & mask_;
                    if (((cur_i - ideal) & mask_) >= ((cur_i - hole) & mask_)) {
                        keys_[hole] = keys_[cur_i]; vals_[hole] = vals_[cur_i];
                        hole = cur_i;
                    }
                    cur_i = (cur_i + 1) & mask_;
                }
                keys_[hole] = 0; vals_[hole] = -1;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }
private:
    size_t mask_;
    std::vector<uint64_t> keys_;
    std::vector<int32_t> vals_;
};

// Bounded Ghost / Ski-Rental Accumulator Table (exact O(1), bounded memory)
struct GhostTable {
    int cap = 0;
    struct Entry { uint64_t bid; double accum; };
    std::vector<Entry> ring;
    int ptr = 0;
    FlatMap map;
    explicit GhostTable(int c) : cap(c), ring(std::max(1, c), {0, 0.0}), map(std::max(16, c)) {}
    inline bool contains(uint64_t bid) const { return cap > 0 && map.find(bid) != -1; }
    inline double add_accum(uint64_t bid, double delta) {
        if (cap <= 0) return delta;
        int32_t idx = map.find(bid);
        if (idx != -1) {
            ring[idx].accum += delta;
            return ring[idx].accum;
        }
        if (ring[ptr].bid != 0) map.erase(ring[ptr].bid);
        ring[ptr] = {bid, delta};
        map.insert(bid, ptr);
        int cur = ptr;
        ptr = (ptr + 1) % cap;
        return ring[cur].accum;
    }
    inline void reset(uint64_t bid) {
        if (cap <= 0) return;
        int32_t idx = map.find(bid);
        if (idx != -1) {
            map.erase(bid);
            ring[idx].bid = 0;
            ring[idx].accum = 0.0;
        }
    }
};

struct EvictedBlock {
    uint64_t bid = 0;
    uint64_t parent_bid = 0;
    int32_t depth = 0;
    uint16_t hit_cnt = 0;
    uint8_t started_unv = 1;
};

// ============================================================================
// Unified TierCache supporting BOTH:
//   - prefix_closed = false (Gap-Tolerant / Suffix Tier)
//   - prefix_closed = true  (Strict Radix Tree: evicts ONLY leaves with child_cnt == 0!)
//   - use_lru = true  -> exact O(1) LRU (leaf-LRU if prefix_closed!)
//   - use_lru = false -> sampled Landlord / Credit eviction (leaf-Landlord if prefix_closed!)
// ============================================================================
struct TierCache {
    int cap = 0;
    bool use_lru = true;
    bool prefix_closed = false;
    int occupied = 0;
    double L_clock = 0.0;

    struct Slot {
        uint64_t bid = 0;
        uint64_t parent_bid = 0;
        int32_t parent_slot = -1;
        int32_t child_cnt = 0;
        int32_t depth = 0;
        int32_t prev = -1, next = -1;     // LRU list (leaves only if prefix_closed)
        int32_t arr_pos = -1;             // active array (leaves only if prefix_closed)
        int32_t pin_req = -1;
        double key = 0.0;
        uint16_t hit_cnt = 0;
        uint8_t alive = 0, started_unv = 1, in_evict_set = 0;
    };

    std::vector<Slot> pool;
    std::vector<int32_t> free_slots, active;
    FlatMap map;
    int32_t head = -1, tail = -1;
    uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    std::vector<std::pair<double, int32_t>> cand_buf;
    std::vector<uint32_t> smark;
    uint32_t sepoch = 0;

    TierCache(int c, bool lru, bool pc)
        : cap(c), use_lru(lru), prefix_closed(pc),
          pool(std::max(1, c)), free_slots(std::max(0, c)),
          map(std::max(16, c)), smark(std::max(1, c), 0) {
        for (int i = 0; i < c; ++i) free_slots[i] = c - 1 - i;
        active.reserve(std::max(16, c));
        cand_buf.reserve(128);
    }

    inline uint32_t fast_idx(uint32_t bound) {
        uint64_t x = rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_state = x;
        uint32_t r = static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
        return static_cast<uint32_t>((static_cast<uint64_t>(r) * bound) >> 32);
    }
    inline void unlink_lru(int32_t s) {
        int32_t pr = pool[s].prev, nx = pool[s].next;
        if (pr != -1) pool[pr].next = nx; else head = nx;
        if (nx != -1) pool[nx].prev = pr; else tail = pr;
        pool[s].prev = pool[s].next = -1;
    }
    inline void push_front_lru(int32_t s) {
        pool[s].prev = -1; pool[s].next = head;
        if (head != -1) pool[head].prev = s; else tail = s;
        head = s;
    }
    inline void evset_add(int32_t s) {
        if (pool[s].in_evict_set) return;
        pool[s].in_evict_set = 1;
        if (use_lru) push_front_lru(s);
        else { pool[s].arr_pos = static_cast<int32_t>(active.size()); active.push_back(s); }
    }
    inline void evset_rem(int32_t s) {
        if (!pool[s].in_evict_set) return;
        pool[s].in_evict_set = 0;
        if (use_lru) unlink_lru(s);
        else {
            int32_t p = pool[s].arr_pos, last = active.back();
            active[p] = last; pool[last].arr_pos = p; active.pop_back();
            pool[s].arr_pos = -1;
        }
    }

    inline int32_t find(uint64_t bid) const { return (cap > 0) ? map.find(bid) : -1; }

    inline void remove_slot(int32_t s) {
        evset_rem(s);
        if (prefix_closed && pool[s].parent_slot != -1) {
            int32_t ps = pool[s].parent_slot;
            if (pool[ps].alive) {
                pool[ps].child_cnt--;
                if (pool[ps].child_cnt == 0) evset_add(ps);
            }
        }
        map.erase(pool[s].bid);
        pool[s].alive = 0;
        pool[s].parent_slot = -1;
        pool[s].child_cnt = 0;
        free_slots.push_back(s);
        occupied--;
    }

    inline int32_t insert_new(uint64_t bid, uint64_t parent_bid, int32_t depth,
                              double weight, uint16_t hcnt, uint8_t unv, int32_t pin_ri = -1) {
        if (cap <= 0 || free_slots.empty()) return -1;
        int32_t pslot = -1;
        if (prefix_closed && parent_bid != 0) {
            pslot = map.find(parent_bid);
            if (pslot == -1) return -1; // cannot insert orphan into prefix-closed tier!
        }
        int32_t s = free_slots.back(); free_slots.pop_back(); occupied++;
        pool[s].bid = bid;
        pool[s].parent_bid = parent_bid;
        pool[s].parent_slot = pslot;
        pool[s].child_cnt = 0;
        pool[s].depth = depth;
        pool[s].hit_cnt = hcnt;
        pool[s].pin_req = pin_ri;
        pool[s].alive = 1;
        pool[s].started_unv = unv;
        pool[s].in_evict_set = 0;
        pool[s].key = L_clock + weight;
        map.insert(bid, s);
        if (pslot != -1) {
            if (pool[pslot].child_cnt == 0) evset_rem(pslot);
            pool[pslot].child_cnt++;
        }
        evset_add(s);
        return s;
    }

    inline void touch_existing(int32_t s, double weight) {
        if (pool[s].hit_cnt < 65000) pool[s].hit_cnt++;
        pool[s].key = L_clock + weight;
        if (use_lru && pool[s].in_evict_set) { unlink_lru(s); push_front_lru(s); }
    }

    void evict_n(int needed, int32_t pin_ri, std::vector<EvictedBlock>& out) {
        out.clear();
        if (needed <= 0 || cap <= 0) return;
        if (use_lru) {
            while (needed > 0 && tail != -1) {
                int32_t cur = tail;
                bool evicted_any = false;
                while (needed > 0 && cur != -1) {
                    int32_t pr = pool[cur].prev;
                    if (pool[cur].pin_req != pin_ri && (!prefix_closed || pool[cur].child_cnt == 0)) {
                        out.push_back({pool[cur].bid, pool[cur].parent_bid, pool[cur].depth,
                                       pool[cur].hit_cnt, pool[cur].started_unv});
                        remove_slot(cur);
                        needed--;
                        evicted_any = true;
                        if (prefix_closed) break; // restart from tail in case parent became a leaf!
                    }
                    cur = pr;
                }
                if (!evicted_any) break;
            }
        } else {
            const int n_sample = 64;
            while (needed > 0 && !active.empty()) {
                uint32_t sz = static_cast<uint32_t>(active.size());
                int batch = prefix_closed ? 1 : std::min(needed, 32);
                int draws = std::min<int>(static_cast<int>(sz), n_sample);
                cand_buf.clear();
                if (++sepoch == 0) { std::fill(smark.begin(), smark.end(), 0); sepoch = 1; }
                for (int k = 0; k < draws; ++k) {
                    int32_t s = active[fast_idx(sz)];
                    if (pool[s].pin_req == pin_ri || smark[s] == sepoch) continue;
                    smark[s] = sepoch;
                    cand_buf.emplace_back(-pool[s].key, s);
                }
                if (cand_buf.empty()) {
                    for (int32_t s : active) if (pool[s].pin_req != pin_ri) {
                        cand_buf.emplace_back(-pool[s].key, s);
                        if (static_cast<int>(cand_buf.size()) >= batch) break;
                    }
                }
                if (cand_buf.empty()) break;
                int take = std::min<int>(batch, static_cast<int>(cand_buf.size()));
                if (take < static_cast<int>(cand_buf.size())) {
                    std::nth_element(cand_buf.begin(), cand_buf.begin() + take, cand_buf.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (int j = 0; j < take; ++j) {
                    int32_t v = cand_buf[j].second;
                    if (!pool[v].alive) continue;
                    if (pool[v].key > L_clock) L_clock = pool[v].key;
                    out.push_back({pool[v].bid, pool[v].parent_bid, pool[v].depth,
                                   pool[v].hit_cnt, pool[v].started_unv});
                    remove_slot(v);
                    needed--;
                }
            }
        }
    }
};

struct MemReq { std::vector<uint64_t> blocks; int32_t turn = 0; };

std::vector<MemReq> load_mooncake(const std::string& path) {
    std::ifstream fin(path);
    std::vector<MemReq> out;
    std::unordered_map<uint64_t, int> seen_root;
    std::string line;
    while (std::getline(fin, line)) {
        auto pos = line.find("\"hash_ids\"");
        if (pos == std::string::npos) continue;
        auto lb = line.find('[', pos), rb = line.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) continue;
        MemReq r;
        const char* p = line.c_str() + lb + 1;
        const char* end = line.c_str() + rb;
        while (p < end) {
            while (p < end && (*p < '0' || *p > '9')) p++;
            if (p >= end) break;
            uint64_t v = 0;
            while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
            r.blocks.push_back(v + 1);
        }
        if (!r.blocks.empty()) {
            r.turn = seen_root[r.blocks[0]]++;
            out.push_back(std::move(r));
        }
    }
    return out;
}

// ============================================================================
// 2-Tier Policy Suite (11 Policies: Stock Zero-MSA + Baselines + GT Ceilings)
// ============================================================================
enum class Pol2 {
    NO_T2,             // HBM-only Radix-LRU (k2 = 0)
    BLIND_PC_PC,       // Stock Mooncake/HiCache: Prefix-Closed HBM + Prefix-Closed T2, blind offload/read
    BLIND_GT_GT,       // Gap-tolerant LRU+LRU, blind offload/read
    SMARTREAD_LRU,     // Blind offload, skip shallow reads (c <= tau_r)
    FREQGATED_LRU,     // Reuse-only admission (hit_cnt >= 1), no depth gate
    SYM_LANDLORD,      // Paper A uncapped c(d) Landlord on BOTH tiers
    DEPTHGATE_LRU,     // Depth-only admission (c > tau_r + tau_w), GT LRU+LRU
    CONTIGSPLIT_LRU,   // ZERO-MSA Stock Engine: PC Radix-LRU HBM + Contiguous Deep-Suffix T2 (LRU)
    CONTIGSPLIT_SR_LL, // ZERO-MSA Stock Engine: PC HBM (Telescoping v1) + Contig Suffix T2 (v2) + Ski-Rental Gate
    CONTIGSPLIT_APL,   // ZERO-MSA Stock Engine: PC HBM (Telescoping APL) + Contig Suffix T2 (v2 APL) + Reuse Gate
    SPLITTIER_GT_APL   // Gap-tolerant ceiling (both tiers GT + Telescoping APL)
};

std::string p2name(Pol2 p) {
    switch (p) {
        case Pol2::NO_T2:             return "No-T2(Radix-LRU)";
        case Pol2::BLIND_PC_PC:       return "Blind-PC+PC";
        case Pol2::BLIND_GT_GT:       return "Blind-GT+GT";
        case Pol2::SMARTREAD_LRU:     return "SmartRead-LRU";
        case Pol2::FREQGATED_LRU:     return "FreqGate-LRU";
        case Pol2::SYM_LANDLORD:      return "Sym-Landlord";
        case Pol2::DEPTHGATE_LRU:     return "DepthGate-LRU";
        case Pol2::CONTIGSPLIT_LRU:   return "ContigSplit-LRU";
        case Pol2::CONTIGSPLIT_SR_LL: return "ContigSplit-SR-LL";
        case Pol2::CONTIGSPLIT_APL:   return "ContigSplit-APL";
        case Pol2::SPLITTIER_GT_APL:  return "SplitTier-GT-APL";
    }
    return "?";
}

struct Row2 {
    std::string trace, tier, mode, policy;
    double lsr_add, net_lsr, lsr_ovl, hbm_hit, t2_hit, t2_wr_m, t2_rd_m, turn_p99, ovl_p99;
    int64_t t2_wr, t2_rd;
};

template <typename NextFn>
Row2 run_2tier(const std::string& tname, const std::string& tier, bool copy_keep,
               int C1, int C2, double A, double B, double tau_r, double tau_w,
               double write_gate_mult, Pol2 pol, int max_len_hint, int n_req_hint, NextFn next_req) {
    const int eff_C2 = (pol == Pol2::NO_T2) ? 0 : C2;
    const bool pc1 = (pol == Pol2::NO_T2 || pol == Pol2::BLIND_PC_PC ||
                      pol == Pol2::CONTIGSPLIT_LRU || pol == Pol2::CONTIGSPLIT_SR_LL ||
                      pol == Pol2::CONTIGSPLIT_APL);
    const bool pc2 = (pol == Pol2::BLIND_PC_PC);
    const bool contig_t2 = (pol == Pol2::CONTIGSPLIT_LRU || pol == Pol2::CONTIGSPLIT_SR_LL ||
                            pol == Pol2::CONTIGSPLIT_APL);
    const bool lru1 = (pol == Pol2::NO_T2 || pol == Pol2::BLIND_PC_PC || pol == Pol2::BLIND_GT_GT ||
                       pol == Pol2::SMARTREAD_LRU || pol == Pol2::FREQGATED_LRU ||
                       pol == Pol2::DEPTHGATE_LRU || pol == Pol2::CONTIGSPLIT_LRU);
    const bool lru2 = lru1;

    TierCache t1(C1, lru1, pc1);
    TierCache t2(eff_C2, lru2, pc2);
    GhostTable ghost((pol == Pol2::CONTIGSPLIT_SR_LL || pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) ? C1 * 2 : 0);

    std::vector<uint64_t> blks;
    blks.reserve(max_len_hint + 16);
    std::vector<int32_t> s1(max_len_hint + 16);
    std::vector<uint8_t> hit2_flag(max_len_hint + 16);
    std::vector<uint16_t> pre_t2_hits(max_len_hint + 16, 0);
    std::vector<EvictedBlock> ev1, ev2;

    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 2048.0, r_min = 0.08, M_max = 2.0;
    const double tw_gate = tau_w * write_gate_mult;

    double tot_b = 0, h1_tot = 0, h2_tot = 0;
    double full_c = 0, add_lat = 0, ovl_lat = 0;
    int64_t wr2 = 0, rd2 = 0;
    std::vector<double> turn_add, turn_ovl;
    turn_add.reserve(n_req_hint / 2);
    turn_ovl.reserve(n_req_hint / 2);

    int32_t turn = 0, ri = 0;
    while (next_req(blks, turn)) {
        ri++;
        int L = static_cast<int>(blks.size());
        if (L == 0 || L > C1) continue;
        if (static_cast<int>(s1.size()) < L) {
            s1.resize(L);
            hit2_flag.resize(L);
            pre_t2_hits.resize(L, 0);
        }

        // 1. Lookup HBM (strict prefix-closed if pc1!)
        int h1 = 0, h1_prefix = 0;
        bool h1_broken = false;
        double rf = 0.0;
        for (int i = 0; i < L; ++i) {
            rf += A + B * i;
            int32_t p1 = t1.find(blks[i]);
            s1[i] = p1;
            if (p1 != -1) {
                t1.pool[p1].pin_req = ri;
                if (!pc1) h1++;
                else if (!h1_broken) { h1++; h1_prefix++; }
            } else {
                h1_broken = true;
            }
            hit2_flag[i] = 0;
            pre_t2_hits[i] = 0;
        }

        // 2. Lookup Tier-2 and compute EXACT additive & causal-overlap latencies!
        int h2 = 0;
        double req_add = 0.0, req_ovl = 0.0;
        if (pol == Pol2::NO_T2) {
            double r_comp = 0.0;
            for (int i = h1_prefix; i < L; ++i) r_comp += A + B * i;
            req_add = req_ovl = r_comp;
        } else if (pol == Pol2::BLIND_PC_PC) {
            double r_io = 0.0, r_comp = 0.0;
            bool t2_broken = false;
            for (int i = h1_prefix; i < L; ++i) {
                int32_t p2 = (!t2_broken) ? t2.find(blks[i]) : -1;
                if (p2 != -1) {
                    hit2_flag[i] = 1; pre_t2_hits[i] = t2.pool[p2].hit_cnt;
                    h2++; rd2++; r_io += tau_r;
                } else {
                    t2_broken = true;
                    r_comp += A + B * i;
                }
            }
            req_add = r_io + r_comp;
            req_ovl = r_io + r_comp;
        } else if (contig_t2) {
            int best_s = L, best_e = L;
            double best_gain = 0.0;
            int cur_s = -1;
            double cur_gain = 0.0;
            for (int i = h1_prefix; i < L; ++i) {
                double c = A + B * i;
                bool ok = (c > tau_r) && (t2.find(blks[i]) != -1);
                if (ok) {
                    if (cur_s == -1) { cur_s = i; cur_gain = 0.0; }
                    cur_gain += (c - tau_r);
                    if (cur_gain > best_gain) {
                        best_gain = cur_gain;
                        best_s = cur_s;
                        best_e = i + 1;
                    }
                } else {
                    cur_s = -1;
                    cur_gain = 0.0;
                }
            }
            double comp_pre = 0.0, io_seg = 0.0, comp_post = 0.0;
            if (best_gain > 0.0) {
                for (int i = h1_prefix; i < best_s; ++i) comp_pre += A + B * i;
                for (int i = best_s; i < best_e; ++i) {
                    int32_t p2 = t2.find(blks[i]);
                    hit2_flag[i] = 1;
                    pre_t2_hits[i] = (p2 != -1) ? t2.pool[p2].hit_cnt : 0;
                    h2++; rd2++; io_seg += tau_r;
                }
                for (int i = best_e; i < L; ++i) comp_post += A + B * i;
                req_add = comp_pre + io_seg + comp_post;
                req_ovl = std::max(comp_pre, io_seg) + comp_post;
            } else {
                for (int i = h1_prefix; i < L; ++i) comp_pre += A + B * i;
                req_add = req_ovl = comp_pre;
            }
        } else {
            double r_comp = 0.0, r_io = 0.0;
            for (int i = 0; i < L; ++i) {
                if (s1[i] != -1) continue;
                double c = A + B * i;
                int32_t p2 = t2.find(blks[i]);
                if (p2 != -1) {
                    if (pol == Pol2::BLIND_GT_GT || tau_r < c) {
                        hit2_flag[i] = 1; pre_t2_hits[i] = t2.pool[p2].hit_cnt;
                        h2++; rd2++; r_io += tau_r;
                    } else {
                        r_comp += c;
                    }
                } else {
                    r_comp += c;
                }
            }
            req_add = r_comp + r_io;
            req_ovl = std::max(r_comp, r_io);
        }

        tot_b += L; h1_tot += h1; h2_tot += h2;
        full_c += rf; add_lat += req_add; ovl_lat += req_ovl;
        if (turn > 0) { turn_add.push_back(req_add); turn_ovl.push_back(req_ovl); }

        // 3. HBM eviction & Tier-2 write admission
        int h1_in_cache = 0;
        for (int i = 0; i < L; ++i) if (s1[i] != -1) h1_in_cache++;
        int need1 = (t1.occupied + (L - h1_in_cache)) - C1;
        if (need1 > 0) {
            t1.evict_n(need1, ri, ev1);
            if (pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) {
                for (const auto& e : ev1) {
                    double reused = (e.hit_cnt >= 1) ? 1.0 : 0.0;
                    if (e.started_unv) p_new = (1.0 - eta) * p_new + eta * reused;
                    else p_ver = (1.0 - eta) * p_ver + eta * reused;
                    ghost.add_accum(e.bid, 1.0);
                }
            }
            if (eff_C2 > 0) {
                double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
                if (pc2) {
                    // Prefix-Closed Tier-2 (BLIND_PC_PC):
                    // Must insert ancestors before children! Sort ev1 by ascending depth.
                    std::sort(ev1.begin(), ev1.end(), [](const EvictedBlock& a, const EvictedBlock& b) {
                        return a.depth < b.depth;
                    });
                    // For any evicted block whose parent is still in HBM (not yet in T2), we must
                    // write-through/stage its prefix OR skip if parent absent. In real PC-T2 (HiCache/LMCache),
                    // full prefix [0..depth] is written to T2 on offload! Here we admit if parent==0 or parent in T2.
                    // Wait: when HBM evicts leaves bottom-up, parent is NOT yet in T2! So standard HiCache/Mooncake
                    // writes the evicted branch's missing ancestors (write-back prefix) OR writes on compute!
                    // Writing all missing ancestors from current HBM into T2 models real PC-T2 faithfully:
                    std::vector<EvictedBlock> to_write;
                    to_write.reserve(ev1.size());
                    for (const auto& e : ev1) {
                        if (t2.find(e.bid) != -1) continue;
                        // Trace missing ancestor chain in HBM if parent not in T2
                        std::vector<EvictedBlock> chain;
                        chain.push_back(e);
                        uint64_t pbid = e.parent_bid;
                        while (pbid != 0 && t2.find(pbid) == -1) {
                            int32_t ps = t1.find(pbid);
                            if (ps == -1) break;
                            chain.push_back({t1.pool[ps].bid, t1.pool[ps].parent_bid, t1.pool[ps].depth,
                                             t1.pool[ps].hit_cnt, t1.pool[ps].started_unv});
                            pbid = t1.pool[ps].parent_bid;
                        }
                        for (int k = static_cast<int>(chain.size()) - 1; k >= 0; --k) {
                            if (t2.find(chain[k].bid) == -1) {
                                int need2 = (t2.occupied + 1) - eff_C2;
                                if (need2 > 0) t2.evict_n(need2, -2, ev2);
                                int32_t ins = t2.insert_new(chain[k].bid, chain[k].parent_bid, chain[k].depth,
                                                            1.0, chain[k].hit_cnt, chain[k].started_unv);
                                if (ins != -1) wr2++;
                            }
                        }
                    }
                } else {
                    // Non-prefix-closed Tier-2 (Blind-GT, SmartRead, FreqGate, Sym-LL, DepthGate, ContigSplit, SplitTier)
                    std::vector<EvictedBlock> off;
                    off.reserve(ev1.size());
                    for (const auto& e : ev1) {
                        // Copy-Keep (write-once SSD): if ALREADY resident in Tier-2, ZERO SSD write!
                        if (t2.find(e.bid) != -1) {
                            int32_t p2 = t2.find(e.bid);
                            double c = A + B * e.depth;
                            double w2 = (pol == Pol2::SYM_LANDLORD) ? c : std::max(1.0, c - tau_r);
                            t2.touch_existing(p2, w2);
                            continue;
                        }
                        double c = A + B * e.depth;
                        bool admit = true;
                        if (pol == Pol2::FREQGATED_LRU) {
                            admit = (e.hit_cnt >= 1);
                        } else if (pol == Pol2::DEPTHGATE_LRU || pol == Pol2::CONTIGSPLIT_LRU) {
                            admit = (c > tau_r + tw_gate);
                        } else if (pol == Pol2::CONTIGSPLIT_SR_LL) {
                            // Theorem 5 Ski-Rental Admission Gate!
                            // If v2 = c - tau_r <= 0: NEVER admit.
                            // Else accumulate v2 in ghost table; admit once accum >= tw_gate!
                            double v2 = c - tau_r;
                            if (v2 <= 0.0) {
                                admit = false;
                            } else if (v2 >= tw_gate) {
                                admit = true; // 1st eviction immediately qualifies!
                            } else {
                                double acc = ghost.add_accum(e.bid, v2);
                                if (acc >= tw_gate) { admit = true; ghost.reset(e.bid); }
                                else admit = false;
                            }
                        } else if (pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) {
                            double pe = (e.hit_cnt >= 1 || e.started_unv == 0) ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                            admit = (c > tau_r) && (pe * (c - tau_r) > tw_gate);
                        }
                        if (admit) off.push_back(e);
                    }
                    if (!off.empty()) {
                        int need2 = (t2.occupied + static_cast<int>(off.size())) - eff_C2;
                        if (need2 > 0) t2.evict_n(need2, -2, ev2);
                        for (const auto& e : off) {
                            if (t2.occupied >= eff_C2) break;
                            double c = A + B * e.depth;
                            double w2 = c;
                            if (pol == Pol2::CONTIGSPLIT_SR_LL) {
                                w2 = std::max(1.0, c - tau_r);
                            } else if (pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) {
                                bool ver = (e.hit_cnt >= 1 || e.started_unv == 0);
                                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(e.hit_cnt)) : r_hat;
                                w2 = mult * std::max(1.0, c - tau_r);
                            }
                            if (t2.insert_new(e.bid, e.parent_bid, e.depth, w2, e.hit_cnt, e.started_unv) != -1) {
                                wr2++;
                            }
                        }
                    }
                }
            }
        }

        // 4. Exclusive leaf-to-root removal, then insert / touch current request blocks in HBM
        //    Cleanly separates:
        //      - served_t2 (service-time snapshot: hit2_flag[i] != 0) for hit metadata & APL reuse signal
        //      - has_t2_backing (post-update T2 presence) for HBM telescoping eviction-cost credit cap!
        if (!copy_keep && eff_C2 > 0) {
            // Leaf-to-root removal ensures all linear-chain blocks leave T2 before their parents!
            // (Under pc2=true on branching radix trees, shared ancestors with other active T2 sibling
            // subtrees remain in T2 while sibling children exist; all non-PC policies are strictly Exclusive.)
            for (int i = L - 1; i >= 0; --i) {
                int32_t p2 = t2.find(blks[i]);
                if (p2 != -1 && (!pc2 || t2.pool[p2].child_cnt == 0)) {
                    t2.remove_slot(p2);
                }
            }
        }
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        for (int i = 0; i < L; ++i) {
            uint64_t bid = blks[i];
            uint64_t pbid = (i == 0) ? 0 : blks[i - 1];
            double c = A + B * i;
            int32_t p1 = s1[i];
            bool served_t2 = (hit2_flag[i] != 0);
            int32_t p2_now = (eff_C2 > 0) ? t2.find(bid) : -1;
            bool has_t2_backing = (p2_now != -1);
            bool in_gh = (p1 == -1 && !served_t2 &&
                          (pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) &&
                          ghost.contains(bid));
            uint16_t prev_h = 0;
            if (served_t2) {
                prev_h = pre_t2_hits[i] + 1;
                if (copy_keep && p2_now != -1) {
                    double w2 = (pol == Pol2::SYM_LANDLORD) ? c : std::max(1.0, c - tau_r);
                    t2.touch_existing(p2_now, w2);
                }
                if (pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) {
                    p_new = (1.0 - eta) * p_new + eta * 1.0;
                }
            } else if (in_gh) {
                p_new = (1.0 - eta) * p_new + eta * 1.0;
            }

            // HBM weight (Theorem 2 Telescoping Decomposition: v1 = min(c, tau_r) whenever T2-backed!)
            double w1 = c;
            if (pol == Pol2::CONTIGSPLIT_SR_LL) {
                w1 = has_t2_backing ? std::min(c, tau_r) : std::min(c, tau_r + tau_w);
            } else if (pol == Pol2::CONTIGSPLIT_APL || pol == Pol2::SPLITTIER_GT_APL) {
                bool ver = (p1 != -1) || served_t2 || in_gh;
                uint16_t hc = (p1 != -1) ? (t1.pool[p1].hit_cnt + 1) : prev_h;
                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(hc)) : r_hat;
                double pe = ver ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                bool off_ok = (c > tau_r) && (pe * (c - tau_r) > tw_gate);
                double eff1 = has_t2_backing ? std::min(c, tau_r) : (off_ok ? std::min(c, tau_r + tau_w / pe) : c);
                w1 = mult * eff1;
            }

            if (p1 == -1) {
                t1.insert_new(bid, pbid, i, w1, prev_h, (served_t2 || in_gh) ? 0 : 1, ri);
            } else {
                t1.touch_existing(p1, w1);
            }
        }
    }

    auto p99 = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[static_cast<size_t>(0.99 * (v.size() - 1))];
    };
    return {tname, tier, copy_keep ? "CopyKeep" : "Exclusive", p2name(pol),
            (1.0 - add_lat / std::max(1.0, full_c)) * 100.0,
            (1.0 - (add_lat + wr2 * tau_w) / std::max(1.0, full_c)) * 100.0,
            (1.0 - ovl_lat / std::max(1.0, full_c)) * 100.0,
            h1_tot / std::max(1.0, tot_b) * 100.0,
            h2_tot / std::max(1.0, tot_b) * 100.0,
            static_cast<double>(wr2) / 1e6,
            static_cast<double>(rd2) / 1e6,
            p99(turn_add), p99(turn_ovl), wr2, rd2};
}

// ============================================================================
// 3-Tier Telescoping Benchmark (HBM + RDMA/DRAM + NVMe SSD, Copy-Keep!)
//   Tier 1 (HBM):  v1 = min(c, tau_r1)
//   Tier 2 (RDMA): v2 = (min(c, tau_r2) - tau_r1)_+
//   Tier 3 (NVMe): v3 = (c - tau_r2)_+
// ============================================================================
enum class Pol3 {
    BLIND_3TIER,
    SYM_LL_3TIER,
    TELESCOPE_3TIER_LL,
    TELESCOPE_3TIER_APL
};

std::string p3name(Pol3 p) {
    switch (p) {
        case Pol3::BLIND_3TIER:         return "Blind-3Tier-LRU";
        case Pol3::SYM_LL_3TIER:        return "Sym-Landlord-3Tier";
        case Pol3::TELESCOPE_3TIER_LL:  return "Telescope-3Tier-LL";
        case Pol3::TELESCOPE_3TIER_APL: return "Telescope-3Tier-APL";
    }
    return "?";
}

struct Row3 {
    std::string trace, policy;
    double lsr_add, net_lsr, h1_pct, h2_pct, h3_pct, t2_wr_m, t3_wr_m, turn_p99;
    int64_t t2_wr, t3_wr;
};

template <typename NextFn>
Row3 run_3tier(const std::string& tname, int C1, int C2, int C3,
               double A, double B, double tr1, double tw1, double tr2, double tw2,
               Pol3 pol, int max_len_hint, int n_req_hint, NextFn next_req) {
    bool is_lru = (pol == Pol3::BLIND_3TIER);
    TierCache t1(C1, is_lru, false), t2(C2, is_lru, false), t3(C3, is_lru, false);
    GhostTable gh2((pol == Pol3::TELESCOPE_3TIER_LL || pol == Pol3::TELESCOPE_3TIER_APL) ? C1 * 2 : 0);
    GhostTable gh3((pol == Pol3::TELESCOPE_3TIER_LL || pol == Pol3::TELESCOPE_3TIER_APL) ? C2 : 0);

    std::vector<uint64_t> blks; blks.reserve(max_len_hint + 16);
    std::vector<int32_t> s1(max_len_hint + 16);
    std::vector<uint8_t> src_tier(max_len_hint + 16, 3); // 0=HBM, 1=T2, 2=T3, 3=Recompute
    std::vector<uint16_t> pre_low_hits(max_len_hint + 16, 0);
    std::vector<EvictedBlock> ev1, ev2, ev3;

    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 2048.0, r_min = 0.08, M_max = 2.0;

    double tot_b = 0, h1_tot = 0, h2_tot = 0, h3_tot = 0, full_c = 0, add_lat = 0;
    int64_t wr2 = 0, wr3 = 0;
    std::vector<double> turn_add; turn_add.reserve(n_req_hint / 2);

    int32_t turn = 0, ri = 0;
    while (next_req(blks, turn)) {
        ri++;
        int L = static_cast<int>(blks.size());
        if (L == 0 || L > C1) continue;
        if (static_cast<int>(s1.size()) < L) {
            s1.resize(L);
            src_tier.resize(L, 3);
            pre_low_hits.resize(L, 0);
        }

        int h1 = 0, h2 = 0, h3 = 0;
        double rf = 0.0, lat = 0.0;
        for (int i = 0; i < L; ++i) {
            uint64_t bid = blks[i];
            double c = A + B * i;
            rf += c;
            int32_t p1 = t1.find(bid);
            s1[i] = p1;
            src_tier[i] = 3;
            pre_low_hits[i] = 0;
            if (p1 != -1) {
                src_tier[i] = 0;
                h1++; t1.pool[p1].pin_req = ri;
            } else {
                int32_t p2 = t2.find(bid);
                if (p2 != -1) {
                    if (pol == Pol3::BLIND_3TIER || tr1 < c) {
                        src_tier[i] = 1; pre_low_hits[i] = t2.pool[p2].hit_cnt;
                        h2++; lat += tr1;
                    } else {
                        lat += c; // Skipped T2 read -> recomputed!
                    }
                } else {
                    int32_t p3 = t3.find(bid);
                    if (p3 != -1) {
                        if (pol == Pol3::BLIND_3TIER || tr2 < c) {
                            src_tier[i] = 2; pre_low_hits[i] = t3.pool[p3].hit_cnt;
                            h3++; lat += tr2;
                        } else {
                            lat += c; // Skipped T3 read -> recomputed!
                        }
                    } else {
                        lat += c;
                    }
                }
            }
        }
        tot_b += L; h1_tot += h1; h2_tot += h2; h3_tot += h3;
        full_c += rf; add_lat += lat;
        if (turn > 0) turn_add.push_back(lat);

        // Evict from T1 -> spill to T2 (and overflow from T2 -> spill to T3!)
        int need1 = (t1.occupied + (L - h1)) - C1;
        if (need1 > 0) {
            t1.evict_n(need1, ri, ev1);
            if (pol == Pol3::TELESCOPE_3TIER_APL) {
                for (const auto& e : ev1) {
                    double reused = (e.hit_cnt >= 1) ? 1.0 : 0.0;
                    if (e.started_unv) p_new = (1.0 - eta) * p_new + eta * reused;
                    else p_ver = (1.0 - eta) * p_ver + eta * reused;
                    gh2.add_accum(e.bid, 1.0);
                }
            }
            double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
            std::vector<EvictedBlock> off2;
            for (const auto& e : ev1) {
                if (t2.find(e.bid) != -1) continue;
                double c = A + B * e.depth;
                bool admit2 = true;
                if (pol == Pol3::TELESCOPE_3TIER_LL) {
                    // Telescoping T2 value: min(c, tr2) - tr1 if backed in T3, else c - tr1
                    double v2 = std::max(0.0, c - tr1);
                    admit2 = (v2 > tw1);
                } else if (pol == Pol3::TELESCOPE_3TIER_APL) {
                    double pe = (e.hit_cnt >= 1 || e.started_unv == 0) ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                    admit2 = (c > tr1) && (pe * (c - tr1) > tw1);
                }
                if (admit2) off2.push_back(e);
            }
            if (!off2.empty()) {
                int need2 = (t2.occupied + static_cast<int>(off2.size())) - C2;
                ev2.clear();
                if (need2 > 0) t2.evict_n(need2, -2, ev2);
                for (const auto& e : off2) {
                    if (t2.occupied >= C2) break;
                    double c = A + B * e.depth;
                    double w2 = c;
                    if (pol == Pol3::TELESCOPE_3TIER_LL) {
                        w2 = std::max(1.0, std::min(c, tr2 + tw2) - tr1);
                    } else if (pol == Pol3::TELESCOPE_3TIER_APL) {
                        bool ver = (e.hit_cnt >= 1 || e.started_unv == 0);
                        double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(e.hit_cnt)) : r_hat;
                        w2 = mult * std::max(1.0, std::min(c, tr2 + tw2) - tr1);
                    }
                    if (t2.insert_new(e.bid, e.parent_bid, e.depth, w2, e.hit_cnt, e.started_unv) != -1) wr2++;
                }
                // Spill ev2 -> T3 (NVMe SSD!)
                if (!ev2.empty()) {
                    std::vector<EvictedBlock> off3;
                    for (const auto& e : ev2) {
                        if (t3.find(e.bid) != -1) continue;
                        double c = A + B * e.depth;
                        bool admit3 = true;
                        if (pol == Pol3::TELESCOPE_3TIER_LL) {
                            double v3 = c - tr2;
                            admit3 = (v3 > tw2);
                        } else if (pol == Pol3::TELESCOPE_3TIER_APL) {
                            double pe = (e.hit_cnt >= 1 || e.started_unv == 0) ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                            admit3 = (c > tr2) && (pe * (c - tr2) > tw2);
                        }
                        if (admit3) off3.push_back(e);
                    }
                    if (!off3.empty()) {
                        int need3 = (t3.occupied + static_cast<int>(off3.size())) - C3;
                        if (need3 > 0) t3.evict_n(need3, -3, ev3);
                        for (const auto& e : off3) {
                            if (t3.occupied >= C3) break;
                            double c = A + B * e.depth;
                            double w3 = (pol == Pol3::SYM_LL_3TIER) ? c : std::max(1.0, c - tr2);
                            if (pol == Pol3::TELESCOPE_3TIER_APL) {
                                bool ver = (e.hit_cnt >= 1 || e.started_unv == 0);
                                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(e.hit_cnt)) : r_hat;
                                w3 = mult * std::max(1.0, c - tr2);
                            }
                            if (t3.insert_new(e.bid, e.parent_bid, e.depth, w3, e.hit_cnt, e.started_unv) != -1) wr3++;
                        }
                    }
                }
            }
        }

        // Insert / touch HBM using TRUE service-source snapshot (src_tier[i], pre_low_hits[i])
        // cleanly separated from post-eviction lower-tier backing (has_t2_back, has_t3_back)!
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        for (int i = 0; i < L; ++i) {
            uint64_t bid = blks[i];
            double c = A + B * i;
            int32_t p1 = s1[i];
            bool served_t2 = (src_tier[i] == 1);
            bool served_t3 = (src_tier[i] == 2);
            bool served_low = (served_t2 || served_t3);
            int32_t p2_now = t2.find(bid);
            int32_t p3_now = t3.find(bid);
            bool has_t2_back = (p2_now != -1);
            bool has_t3_back = (p3_now != -1);
            bool in_gh = (p1 == -1 && !served_low && pol == Pol3::TELESCOPE_3TIER_APL && gh2.contains(bid));
            uint16_t prev_h = 0;
            if (served_t2) {
                prev_h = pre_low_hits[i] + 1;
                if (p2_now != -1) {
                    t2.touch_existing(p2_now, (pol == Pol3::SYM_LL_3TIER) ? c : std::max(1.0, std::min(c, tr2) - tr1));
                }
            } else if (served_t3) {
                prev_h = pre_low_hits[i] + 1;
                if (p3_now != -1) {
                    t3.touch_existing(p3_now, (pol == Pol3::SYM_LL_3TIER) ? c : std::max(1.0, c - tr2));
                }
            }
            if ((served_low || in_gh) && pol == Pol3::TELESCOPE_3TIER_APL) {
                p_new = (1.0 - eta) * p_new + eta * 1.0;
            }
            double w1 = c;
            if (pol == Pol3::TELESCOPE_3TIER_LL) {
                w1 = has_t2_back ? std::min(c, tr1)
                                 : (has_t3_back ? std::min(c, std::min(tr2, tr1 + tw1)) : std::min(c, tr1 + tw1));
            } else if (pol == Pol3::TELESCOPE_3TIER_APL) {
                bool ver = (p1 != -1) || served_low || in_gh;
                uint16_t hc = (p1 != -1) ? (t1.pool[p1].hit_cnt + 1) : prev_h;
                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(hc)) : r_hat;
                double pe = ver ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                double eff1 = has_t2_back
                    ? std::min(c, tr1)
                    : ((c > tr1 && pe * (c - tr1) > tw1) ? std::min(c, tr1 + tw1 / pe)
                                                         : (has_t3_back ? std::min(c, tr2) : c));
                w1 = mult * eff1;
            }
            if (p1 == -1) t1.insert_new(bid, 0, i, w1, prev_h, (served_low || in_gh) ? 0 : 1, ri);
            else t1.touch_existing(p1, w1);
        }
    }
    auto p99 = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[static_cast<size_t>(0.99 * (v.size() - 1))];
    };
    return {tname, p3name(pol),
            (1.0 - add_lat / std::max(1.0, full_c)) * 100.0,
            (1.0 - (add_lat + wr2 * tw1 + wr3 * tw2) / std::max(1.0, full_c)) * 100.0,
            h1_tot / std::max(1.0, tot_b) * 100.0,
            h2_tot / std::max(1.0, tot_b) * 100.0,
            h3_tot / std::max(1.0, tot_b) * 100.0,
            static_cast<double>(wr2) / 1e6,
            static_cast<double>(wr3) / 1e6,
            p99(turn_add), wr2, wr3};
}

void write_csv2(const std::string& path, const std::vector<Row2>& rows) {
    std::ofstream f(path);
    f << "trace,tier,mode,policy,lsr_add,net_lsr,lsr_ovl,hbm_hit,t2_hit,t2_wr_m,t2_rd_m,turn_p99,ovl_p99,t2_wr,t2_rd\n";
    for (const auto& r : rows) {
        f << r.trace << ",\"" << r.tier << "\"," << r.mode << "," << r.policy << ","
          << std::fixed << std::setprecision(2)
          << r.lsr_add << "," << r.net_lsr << "," << r.lsr_ovl << ","
          << r.hbm_hit << "," << r.t2_hit << "," << r.t2_wr_m << "," << r.t2_rd_m << ","
          << std::setprecision(0) << r.turn_p99 << "," << r.ovl_p99 << ","
          << r.t2_wr << "," << r.t2_rd << "\n";
    }
}

void write_csv3(const std::string& path, const std::vector<Row3>& rows) {
    std::ofstream f(path);
    f << "trace,policy,lsr_add,net_lsr,h1_pct,h2_pct,h3_pct,t2_wr_m,t3_wr_m,turn_p99,t2_wr,t3_wr\n";
    for (const auto& r : rows) {
        f << r.trace << "," << r.policy << "," << std::fixed << std::setprecision(2)
          << r.lsr_add << "," << r.net_lsr << "," << r.h1_pct << "," << r.h2_pct << "," << r.h3_pct << ","
          << r.t2_wr_m << "," << r.t3_wr_m << "," << std::setprecision(0) << r.turn_p99 << ","
          << r.t2_wr << "," << r.t3_wr << "\n";
    }
}

void print_rows2(const std::vector<Row2>& rows) {
    std::string cur_key;
    for (const auto& r : rows) {
        std::string key = r.trace + " | " + r.tier + " | " + r.mode;
        if (key != cur_key) {
            cur_key = key;
            std::cout << "\n=== " << key << " ===\n";
            std::cout << std::left << std::setw(20) << "Policy"
                      << std::right << std::setw(8) << "LSR%" << std::setw(9) << "NetLSR%"
                      << std::setw(8) << "OvlLSR%" << std::setw(9) << "T2Wr(M)"
                      << std::setw(11) << "TurnP99" << std::setw(11) << "OvlP99" << "\n";
        }
        std::cout << std::left << std::setw(20) << r.policy
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << r.lsr_add << std::setw(9) << r.net_lsr
                  << std::setw(8) << r.lsr_ovl << std::setw(9) << r.t2_wr_m
                  << std::setprecision(0) << std::setw(11) << r.turn_p99 << std::setw(11) << r.ovl_p99 << "\n";
    }
}

void print_rows3(const std::vector<Row3>& rows) {
    std::string cur;
    for (const auto& r : rows) {
        if (r.trace != cur) {
            cur = r.trace;
            std::cout << "\n=== 3-Tier (HBM+RDMA+NVMe): " << cur << " ===\n";
            std::cout << std::left << std::setw(22) << "Policy"
                      << std::right << std::setw(8) << "LSR%" << std::setw(9) << "NetLSR%"
                      << std::setw(7) << "H1%" << std::setw(7) << "H2%" << std::setw(7) << "H3%"
                      << std::setw(9) << "T2Wr(M)" << std::setw(9) << "T3Wr(M)" << std::setw(11) << "TurnP99\n";
        }
        std::cout << std::left << std::setw(22) << r.policy
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << r.lsr_add << std::setw(9) << r.net_lsr
                  << std::setw(7) << r.h1_pct << std::setw(7) << r.h2_pct << std::setw(7) << r.h3_pct
                  << std::setw(9) << r.t2_wr_m << std::setw(9) << r.t3_wr_m
                  << std::setprecision(0) << std::setw(11) << r.turn_p99 << "\n";
    }
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "mooncake";
    std::vector<Pol2> pols2 = {
        Pol2::NO_T2, Pol2::BLIND_PC_PC, Pol2::BLIND_GT_GT, Pol2::SMARTREAD_LRU,
        Pol2::FREQGATED_LRU, Pol2::SYM_LANDLORD, Pol2::DEPTHGATE_LRU,
        Pol2::CONTIGSPLIT_LRU, Pol2::CONTIGSPLIT_SR_LL, Pol2::CONTIGSPLIT_APL, Pol2::SPLITTIER_GT_APL
    };
    std::vector<Pol3> pols3 = {
        Pol3::BLIND_3TIER, Pol3::SYM_LL_3TIER, Pol3::TELESCOPE_3TIER_LL, Pol3::TELESCOPE_3TIER_APL
    };

    const char* env_data = std::getenv("TRACE_DATA_DIR");
    const std::string data_dir = env_data ? std::string(env_data) + "/" : "/home/odeen/01-projects/prefix-cache-theory/data/";
    const std::string res_dir  = "results/";

    if (mode == "mooncake") {
        auto mc_conv = load_mooncake(data_dir + "conversation_trace.jsonl");
        auto mc_tool = load_mooncake(data_dir + "toolagent_trace.jsonl");

        struct Job2 { int tid; std::string tier; bool ck; double tr, tw; Pol2 pol; };
        std::vector<Job2> jobs2;
        for (int tid = 0; tid < 2; ++tid) {
            for (bool ck : {true, false}) {
                // CopyKeep on both RDMA & NVMe; Exclusive on NVMe for direct apples-to-apples check
                if (ck) {
                    for (auto p : pols2) jobs2.push_back({tid, "RDMA(tr=40,tw=10)", true, 40.0, 10.0, p});
                    for (auto p : pols2) jobs2.push_back({tid, "NVMe(tr=80,tw=20)", true, 80.0, 20.0, p});
                } else {
                    for (auto p : pols2) jobs2.push_back({tid, "NVMe(tr=80,tw=20)", false, 80.0, 20.0, p});
                }
            }
        }
        std::vector<Row2> out2(jobs2.size());
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < jobs2.size(); ++i) {
            const auto& j = jobs2[i];
            const auto& ds = (j.tid == 0) ? mc_conv : mc_tool;
            size_t idx = 0;
            out2[i] = run_2tier(j.tid == 0 ? "Mooncake-Conv" : "Mooncake-Tool",
                                j.tier, j.ck, 2048, 16384, 10.0, 1.0, j.tr, j.tw, 1.0, j.pol,
                                512, static_cast<int>(ds.size()),
                                [&](std::vector<uint64_t>& b, int32_t& t) {
                                    if (idx >= ds.size()) return false;
                                    b = ds[idx].blocks; t = ds[idx].turn; idx++; return true;
                                });
        }
        write_csv2(res_dir + "bench2_mooncake.csv", out2);
        print_rows2(out2);

        // 3-Tier on Mooncake-Conv & Mooncake-Tool (HBM=2048, RDMA=8192 tr=40/tw=10, NVMe=32768 tr=80/tw=20)
        std::vector<Row3> out3(8);
        #pragma omp parallel for schedule(dynamic)
        for (int idx3 = 0; idx3 < 8; ++idx3) {
            int tid = idx3 / 4;
            Pol3 p = pols3[idx3 % 4];
            const auto& ds = (tid == 0) ? mc_conv : mc_tool;
            size_t idx = 0;
            out3[idx3] = run_3tier(tid == 0 ? "Mooncake-Conv" : "Mooncake-Tool",
                                   2048, 8192, 32768, 10.0, 1.0, 40.0, 10.0, 80.0, 20.0, p,
                                   512, static_cast<int>(ds.size()),
                                   [&](std::vector<uint64_t>& b, int32_t& t) {
                                       if (idx >= ds.size()) return false;
                                       b = ds[idx].blocks; t = ds[idx].turn; idx++; return true;
                                   });
        }
        write_csv3(res_dir + "bench3_mooncake.csv", out3);
        print_rows3(out3);

        // Endurance-Latency Pareto Sweep on Mooncake-Tool NVMe
        std::vector<double> mults = {0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0};
        std::vector<Row2> pareto;
        for (double m : mults) {
            size_t idx = 0;
            auto r_ll = run_2tier("Mooncake-Tool", "Pareto-m=" + std::to_string(m), true,
                                  2048, 16384, 10.0, 1.0, 80.0, 20.0, m, Pol2::CONTIGSPLIT_SR_LL,
                                  512, static_cast<int>(mc_tool.size()),
                                  [&](std::vector<uint64_t>& b, int32_t& t) {
                                      if (idx >= mc_tool.size()) return false;
                                      b = mc_tool[idx].blocks; t = mc_tool[idx].turn; idx++; return true;
                                  });
            pareto.push_back(r_ll);
            idx = 0;
            auto r_apl = run_2tier("Mooncake-Tool", "Pareto-m=" + std::to_string(m), true,
                                   2048, 16384, 10.0, 1.0, 80.0, 20.0, m, Pol2::CONTIGSPLIT_APL,
                                   512, static_cast<int>(mc_tool.size()),
                                   [&](std::vector<uint64_t>& b, int32_t& t) {
                                       if (idx >= mc_tool.size()) return false;
                                       b = mc_tool[idx].blocks; t = mc_tool[idx].turn; idx++; return true;
                                   });
            pareto.push_back(r_apl);
        }
        write_csv2(res_dir + "pareto_mooncake_tool.csv", pareto);
        return 0;
    }

    // Streaming .lcp.zst traces: freeinference (656M) or chutes (604M)
    // Calibrated to exact RTX 5060 / Qwen2.5-7B 16-token block parameters (alpha=865, beta=2, C1=16384, C2=65536, C3=262144)
    std::string path = data_dir + mode + ".lcp.zst";
    double A = 865.0, B = 2.0;
    int C1 = 16384, C2 = 65536, C3 = 262144;
    double tr_rdma = (mode == "freeinference") ? 4000.0 : 2000.0;
    double tw_rdma = (mode == "freeinference") ? 1000.0 : 500.0;
    double tr_nvme = 8000.0, tw_nvme = 2000.0;

    struct Job2L { std::string tier; double tr, tw; Pol2 pol; };
    std::vector<Job2L> jobs2;
    for (auto p : pols2) jobs2.push_back({"RDMA(tr=" + std::to_string((int)tr_rdma) + ",tw=" + std::to_string((int)tw_rdma) + ")", tr_rdma, tw_rdma, p});
    for (auto p : pols2) jobs2.push_back({"NVMe(tr=" + std::to_string((int)tr_nvme) + ",tw=" + std::to_string((int)tw_nvme) + ")", tr_nvme, tw_nvme, p});

    double t0 = omp_get_wtime();
    std::vector<Row2> out2(jobs2.size());
    #pragma omp parallel for schedule(dynamic) num_threads(10)
    for (size_t i = 0; i < jobs2.size(); ++i) {
        const auto& j = jobs2[i];
        ZstdStreamReader rdr(path);
        LcpHeader hdr{};
        if (!rdr.read_exact(&hdr, sizeof(hdr))) std::exit(1);
        uint64_t ridx = 0;
        std::vector<LcpBlockEntry> ents;
        out2[i] = run_2tier(mode, j.tier, true, C1, C2, A, B, j.tr, j.tw, 1.0, j.pol,
                            static_cast<int>(hdr.max_blocks_per_req), static_cast<int>(hdr.n_req),
                            [&](std::vector<uint64_t>& b, int32_t& t) {
                                if (ridx >= hdr.n_req) return false;
                                LcpReqRecord rec{};
                                if (!rdr.read_exact(&rec, sizeof(rec))) return false;
                                ents.resize(rec.n_blocks);
                                if (rec.n_blocks > 0 && !rdr.read_exact(ents.data(), rec.n_blocks * sizeof(LcpBlockEntry))) return false;
                                b.resize(rec.n_blocks);
                                for (uint32_t k = 0; k < rec.n_blocks; ++k) b[k] = ents[k].block_id + 1;
                                t = rec.turn;
                                ridx++;
                                return true;
                            });
    }
    write_csv2(res_dir + "bench2_" + mode + ".csv", out2);
    std::cout << "Mode [" << mode << "] 2-Tier finished " << jobs2.size() << " runs in "
              << std::fixed << std::setprecision(1) << (omp_get_wtime() - t0) << "s\n";
    print_rows2(out2);

    // 3-Tier on freeinference / chutes (HBM=131k, RDMA=524k, NVMe=1048k)
    double t1_start = omp_get_wtime();
    std::vector<Row3> out3(pols3.size());
    #pragma omp parallel for schedule(dynamic) num_threads(4)
    for (size_t i = 0; i < pols3.size(); ++i) {
        ZstdStreamReader rdr(path);
        LcpHeader hdr{};
        if (!rdr.read_exact(&hdr, sizeof(hdr))) std::exit(1);
        uint64_t ridx = 0;
        std::vector<LcpBlockEntry> ents;
        out3[i] = run_3tier(mode, C1, C2, C3, A, B, tr_rdma, tw_rdma, tr_nvme, tw_nvme, pols3[i],
                            static_cast<int>(hdr.max_blocks_per_req), static_cast<int>(hdr.n_req),
                            [&](std::vector<uint64_t>& b, int32_t& t) {
                                if (ridx >= hdr.n_req) return false;
                                LcpReqRecord rec{};
                                if (!rdr.read_exact(&rec, sizeof(rec))) return false;
                                ents.resize(rec.n_blocks);
                                if (rec.n_blocks > 0 && !rdr.read_exact(ents.data(), rec.n_blocks * sizeof(LcpBlockEntry))) return false;
                                b.resize(rec.n_blocks);
                                for (uint32_t k = 0; k < rec.n_blocks; ++k) b[k] = ents[k].block_id + 1;
                                t = rec.turn;
                                ridx++;
                                return true;
                            });
    }
    write_csv3(res_dir + "bench3_" + mode + ".csv", out3);
    std::cout << "Mode [" << mode << "] 3-Tier finished in "
              << std::fixed << std::setprecision(1) << (omp_get_wtime() - t1_start) << "s\n";
    print_rows3(out3);
    return 0;
}
