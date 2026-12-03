#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Paper B Closed-Loop True-CRN Two-Resource (GPU + Shared NVMe) Queueing Study
//
// Design guarantees (100% True-CRN, zero RNG coupling across policies):
//   1. Separate RNG streams pre-generate the entire workload trace (piecewise-rate
//      session arrivals across burst boundaries, session classes, turn counts J,
//      prefix lengths, and J-1 per-turn think times Z_{s,j}) per (workload, rate, seed).
//   2. The EXACT SAME const PreGenTrace is replayed through all 6 policies.
//   3. Models TWO physical resources: 1 GPU prefill engine + 1 shared NVMe SSD channel
//      (reads + background writes contend for NVMe bandwidth; ContigSplit runs shallow
//      GPU recompute [h1, s2) in PARALLEL with deep contiguous NVMe read [s2, e2)!).
// ============================================================================

struct PreGenSession {
    int id = 0;
    double arrival_t = 0.0;
    int J = 1;                  // number of turns
    int L0 = 64;                // initial shared/base context blocks
    int delta = 8;              // new blocks per turn
    uint64_t root_salt = 1;     // unique prefix chain salt
    std::vector<double> think;  // size J-1 (only between adjacent turns; session exits after turn J!)
};

struct PreGenTrace {
    std::vector<PreGenSession> sessions;
    double horizon_s = 120.0;
};

// Exact piecewise-rate Poisson arrival generator across burst [burst_s, burst_e]
PreGenTrace generate_trace(bool hetero, double base_rate, uint64_t seed) {
    PreGenTrace tr;
    tr.horizon_s = 120.0;
    const double burst_s = 30.0, burst_e = 60.0, burst_mult = 2.5;

    std::mt19937_64 rng_arr(seed * 1000003ULL + 17ULL);
    std::mt19937_64 rng_sess(seed * 1000003ULL + 53ULL);
    std::mt19937_64 rng_think(seed * 1000003ULL + 97ULL);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    auto rate_at = [&](double t) {
        return (t >= burst_s && t < burst_e) ? (base_rate * burst_mult) : base_rate;
    };
    auto next_boundary = [&](double t) {
        if (t < burst_s) return burst_s;
        if (t < burst_e) return burst_e;
        return tr.horizon_s;
    };

    double t = 0.0;
    int sid = 0;
    while (t < tr.horizon_s) {
        // Exact piecewise exponential advancement (memoryless restart at rate boundaries!)
        double rem_u = -std::log(std::max(1e-12, 1.0 - U(rng_arr)));
        while (t < tr.horizon_s) {
            double lam = rate_at(t);
            double bnd = next_boundary(t);
            double max_area = lam * (bnd - t);
            if (rem_u <= max_area) {
                t += rem_u / lam;
                break;
            } else {
                rem_u -= max_area;
                t = bnd;
            }
        }
        if (t >= tr.horizon_s) break;

        PreGenSession s;
        s.id = sid++;
        s.arrival_t = t;
        s.root_salt = static_cast<uint64_t>(s.id + 1) * 100000ULL;

        if (!hetero) {
            // Homogeneous long-context multi-turn agent sessions (L = 112..144 blocks -> deep!)
            s.J = 4 + static_cast<int>(rng_sess() % 3); // 4..6 turns
            s.L0 = 104 + static_cast<int>(rng_sess() % 25); // 104..128 blocks
            s.delta = 6;
        } else {
            // Heterogeneous mix: 65% short shallow chats (L0=16..32, J=3..4) + 35% deep agents (L0=112..144, J=5..7)
            if (U(rng_sess) < 0.65) {
                s.J = 3 + static_cast<int>(rng_sess() % 2);
                s.L0 = 16 + static_cast<int>(rng_sess() % 17);
                s.delta = 4;
            } else {
                s.J = 5 + static_cast<int>(rng_sess() % 3);
                s.L0 = 112 + static_cast<int>(rng_sess() % 33);
                s.delta = 6;
            }
        }
        s.think.resize(std::max(0, s.J - 1));
        std::exponential_distribution<double> exp_z(1.0 / 3.0); // mean think time Z = 3.0s
        for (int j = 0; j < s.J - 1; ++j) {
            s.think[j] = std::clamp(exp_z(rng_think), 0.2, 15.0);
        }
        tr.sessions.push_back(std::move(s));
    }
    return tr;
}

// Compact exact Prefix-Closed / Gap-Tolerant cache for closed-loop sim (cap <= 4096)
struct SimCache {
    int cap;
    bool use_lru, pc;
    double L_clock = 0.0;
    int64_t tick = 0;

    struct Node {
        uint64_t bid, pbid;
        int depth, child_cnt;
        double key;
        int64_t last_t;
        int pin_req;
        uint16_t hits;
        uint8_t unv;
    };
    std::unordered_map<uint64_t, Node> m;

    SimCache(int c, bool lru, bool prefix_closed) : cap(c), use_lru(lru), pc(prefix_closed) {
        m.reserve(c * 2 + 16);
    }
    bool contains(uint64_t b) const { return cap > 0 && m.count(b) > 0; }
    void pin(uint64_t b, int ri) { auto it = m.find(b); if (it != m.end()) it->second.pin_req = ri; }
    void touch(uint64_t b, double w) {
        auto it = m.find(b);
        if (it == m.end()) return;
        it->second.hits++;
        it->second.last_t = ++tick;
        it->second.key = L_clock + w;
    }
    bool insert(uint64_t b, uint64_t pb, int d, double w, uint16_t h, uint8_t u, int ri) {
        if (cap <= 0 || static_cast<int>(m.size()) >= cap) return false;
        if (m.count(b)) { touch(b, w); return true; }
        if (pc && pb != 0 && !m.count(pb)) return false;
        if (pc && pb != 0) m[pb].child_cnt++;
        m[b] = {b, pb, d, 0, L_clock + w, ++tick, ri, h, u};
        return true;
    }
    struct Ev { uint64_t bid, pbid; int depth; uint16_t hits; uint8_t unv; };
    void evict_n(int needed, int ri, std::vector<Ev>& out) {
        out.clear();
        while (needed > 0 && !m.empty()) {
            auto best = m.end();
            for (auto it = m.begin(); it != m.end(); ++it) {
                if (it->second.pin_req == ri) continue;
                if (pc && it->second.child_cnt > 0) continue;
                if (best == m.end()) { best = it; continue; }
                if (use_lru) {
                    if (it->second.last_t < best->second.last_t) best = it;
                } else {
                    if (it->second.key < best->second.key - 1e-12 ||
                        (std::abs(it->second.key - best->second.key) <= 1e-12 &&
                         it->second.last_t < best->second.last_t)) best = it;
                }
            }
            if (best == m.end()) break;
            if (!use_lru && best->second.key > L_clock) L_clock = best->second.key;
            Ev e{best->second.bid, best->second.pbid, best->second.depth, best->second.hits, best->second.unv};
            if (pc && e.pbid != 0) {
                auto pit = m.find(e.pbid);
                if (pit != m.end()) pit->second.child_cnt--;
            }
            m.erase(best);
            out.push_back(e);
            needed--;
        }
    }
};

enum class CPol { NO_T2, BLIND_PC_PC, FREQ_LRU, SYM_LL, CONTIG_LRU, CONTIG_APL };
std::string cpname(CPol p) {
    switch (p) {
        case CPol::NO_T2:       return "No-T2(Radix-LRU)";
        case CPol::BLIND_PC_PC: return "Blind-PC+PC";
        case CPol::FREQ_LRU:    return "FreqGate-LRU";
        case CPol::SYM_LL:      return "Sym-Landlord";
        case CPol::CONTIG_LRU:  return "ContigSplit-LRU";
        case CPol::CONTIG_APL:  return "ContigSplit-APL";
    }
    return "?";
}

struct SimOut {
    double p99_ttft = 0.0, mean_ttft = 0.0, throughput_tps = 0.0, ssd_wr_k = 0.0;
    bool collapsed = false;
};

SimOut run_closed_loop(const PreGenTrace& tr, CPol pol) {
    // Hardware calibration (64-token blocks, H100/70B + shared NVMe SSD):
    //   alpha = 10, beta = 1, unit = 3e-5 s (d=0: 0.3 ms/blk, d=128: 4.14 ms/blk; full 128-blk = 282 ms)
    //   tau_r = 60 (1.8 ms/blk NVMe read), tau_w = 20 (0.6 ms/blk NVMe write on shared SSD channel)
    //   HBM C1 = 768 blocks (~49K tokens active KV), Tier-2 NVMe C2 = 6144 blocks (8x HBM, Copy-Keep!)
    const int C1 = 768, C2 = (pol == CPol::NO_T2) ? 0 : 6144;
    const double A = 10.0, B = 1.0, tau_r = 60.0, tau_w = 20.0;
    const double U = 3.0e-5; // seconds per cost unit
    const double COLLAPSE_TTFT = 5.0; // seconds

    bool pc1 = (pol == CPol::NO_T2 || pol == CPol::BLIND_PC_PC || pol == CPol::CONTIG_LRU || pol == CPol::CONTIG_APL);
    bool pc2 = (pol == CPol::BLIND_PC_PC);
    bool contig_t2 = (pol == CPol::CONTIG_LRU || pol == CPol::CONTIG_APL);
    bool lru1 = (pol == CPol::NO_T2 || pol == CPol::BLIND_PC_PC || pol == CPol::FREQ_LRU || pol == CPol::CONTIG_LRU);
    bool lru2 = lru1;

    SimCache t1(C1, lru1, pc1), t2(C2, lru2, pc2);
    std::unordered_map<uint64_t, int> ghost;
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 256.0, r_min = 0.08, M_max = 2.0;

    struct Event {
        double t;
        int sid, turn;
        bool operator>(const Event& o) const { return t > o.t; }
    };
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> pq;
    for (const auto& s : tr.sessions) pq.push({s.arrival_t, s.id, 0});

    double gpu_free = 0.0, nvme_free = 0.0;
    int64_t total_wr = 0, completed_turns = 0;
    std::vector<double> ttfts;
    ttfts.reserve(tr.sessions.size() * 6);
    std::vector<SimCache::Ev> ev1, ev2;

    int ri = 0;
    while (!pq.empty()) {
        Event ev = pq.top(); pq.pop();
        if (ev.t > tr.horizon_s) break;
        const auto& s = tr.sessions[ev.sid];
        ri++;

        int L = s.L0 + ev.turn * s.delta;
        if (L > C1) L = C1;
        std::vector<uint64_t> blks(L);
        for (int i = 0; i < L; ++i) blks[i] = s.root_salt + static_cast<uint64_t>(i) + 1ULL;

        // 1. HBM lookup
        int h1_prefix = 0, h1_in = 0;
        bool broken = false;
        std::vector<uint8_t> in1(L, 0);
        for (int i = 0; i < L; ++i) {
            if (t1.contains(blks[i])) {
                in1[i] = 1; h1_in++; t1.pin(blks[i], ri);
                if (!pc1 || !broken) h1_prefix++;
            } else {
                broken = true;
            }
        }

        // 2. Service time on GPU + Shared NVMe Channel
        double comp_pre = 0.0, io_seg = 0.0, comp_post = 0.0;
        if (pol == CPol::NO_T2) {
            for (int i = h1_prefix; i < L; ++i) comp_pre += A + B * i;
        } else if (pol == CPol::BLIND_PC_PC) {
            bool t2b = false;
            for (int i = h1_prefix; i < L; ++i) {
                if (!t2b && t2.contains(blks[i])) io_seg += tau_r;
                else { t2b = true; comp_post += A + B * i; }
            }
        } else if (contig_t2) {
            int best_s = L, best_e = L, cur_s = -1;
            double best_g = 0.0, cur_g = 0.0;
            for (int i = h1_prefix; i < L; ++i) {
                double c = A + B * i;
                if (c > tau_r && t2.contains(blks[i])) {
                    if (cur_s == -1) { cur_s = i; cur_g = 0.0; }
                    cur_g += (c - tau_r);
                    if (cur_g > best_g) { best_g = cur_g; best_s = cur_s; best_e = i + 1; }
                } else { cur_s = -1; cur_g = 0.0; }
            }
            if (best_g > 0.0) {
                for (int i = h1_prefix; i < best_s; ++i) comp_pre += A + B * i;
                for (int i = best_s; i < best_e; ++i) io_seg += tau_r;
                for (int i = best_e; i < L; ++i) comp_post += A + B * i;
            } else {
                for (int i = h1_prefix; i < L; ++i) comp_pre += A + B * i;
            }
        } else {
            // Gap-tolerant (FreqGate / Sym-LL)
            for (int i = 0; i < L; ++i) {
                if (in1[i]) continue;
                double c = A + B * i;
                if (t2.contains(blks[i]) && tau_r < c) io_seg += tau_r;
                else comp_pre += c;
            }
        }

        double t_done = ev.t;
        if (pol == CPol::BLIND_PC_PC) {
            // Sequential: NVMe read FIRST, then GPU compute!
            double t_io_end = ev.t;
            if (io_seg > 0.0) {
                t_io_end = std::max(ev.t, nvme_free) + io_seg * U;
                nvme_free = t_io_end;
            }
            t_done = std::max(t_io_end, gpu_free) + (comp_pre + comp_post) * U + 0.002;
            gpu_free = t_done;
        } else {
            // Parallel GPU pre-compute || NVMe deep read, then GPU post-compute!
            double t_gpu_pre = ev.t;
            if (comp_pre > 0.0) {
                t_gpu_pre = std::max(ev.t, gpu_free) + comp_pre * U;
                gpu_free = t_gpu_pre;
            }
            double t_io_end = ev.t;
            if (io_seg > 0.0) {
                t_io_end = std::max(ev.t, nvme_free) + io_seg * U;
                nvme_free = t_io_end;
            }
            double t_sync = std::max(t_gpu_pre, t_io_end);
            t_done = std::max(t_sync, gpu_free) + comp_post * U + 0.002;
            gpu_free = t_done;
        }

        // 3. HBM eviction & Tier-2 write admission (Copy-Keep SSD!)
        int need1 = (static_cast<int>(t1.m.size()) + (L - h1_in)) - C1;
        int64_t req_wr = 0;
        if (need1 > 0) {
            t1.evict_n(need1, ri, ev1);
            if (pol == CPol::CONTIG_APL) {
                for (const auto& e : ev1) {
                    double reused = (e.hits >= 1) ? 1.0 : 0.0;
                    if (e.unv) p_new = (1.0 - eta) * p_new + eta * reused;
                    else p_ver = (1.0 - eta) * p_ver + eta * reused;
                    ghost[e.bid] = 1;
                }
            }
            if (C2 > 0) {
                double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
                if (pc2) {
                    std::sort(ev1.begin(), ev1.end(), [](const auto& a, const auto& b) { return a.depth < b.depth; });
                    for (const auto& e : ev1) {
                        if (t2.contains(e.bid)) continue;
                        std::vector<SimCache::Ev> chain;
                        chain.push_back(e);
                        uint64_t pb = e.pbid;
                        while (pb != 0 && !t2.contains(pb)) {
                            auto it = t1.m.find(pb);
                            if (it == t1.m.end()) break;
                            chain.push_back({it->second.bid, it->second.pbid, it->second.depth, it->second.hits, it->second.unv});
                            pb = it->second.pbid;
                        }
                        for (int k = static_cast<int>(chain.size()) - 1; k >= 0; --k) {
                            if (!t2.contains(chain[k].bid)) {
                                int need2 = (static_cast<int>(t2.m.size()) + 1) - C2;
                                if (need2 > 0) t2.evict_n(need2, -2, ev2);
                                if (t2.insert(chain[k].bid, chain[k].pbid, chain[k].depth, 1.0, chain[k].hits, chain[k].unv, -1)) {
                                    req_wr++;
                                }
                            }
                        }
                    }
                } else {
                    std::vector<SimCache::Ev> off;
                    for (const auto& e : ev1) {
                        if (t2.contains(e.bid)) {
                            double c = A + B * e.depth;
                            t2.touch(e.bid, (pol == CPol::SYM_LL) ? c : std::max(1.0, c - tau_r));
                            continue;
                        }
                        double c = A + B * e.depth;
                        bool admit = true;
                        if (pol == CPol::FREQ_LRU) admit = (e.hits >= 1);
                        else if (pol == CPol::CONTIG_LRU) admit = (c > tau_r + tau_w);
                        else if (pol == CPol::CONTIG_APL) {
                            double pe = (e.hits >= 1 || e.unv == 0) ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                            admit = (c > tau_r) && (pe * (c - tau_r) > tau_w);
                        }
                        if (admit) off.push_back(e);
                    }
                    if (!off.empty()) {
                        int need2 = (static_cast<int>(t2.m.size()) + static_cast<int>(off.size())) - C2;
                        if (need2 > 0) t2.evict_n(need2, -2, ev2);
                        for (const auto& e : off) {
                            double c = A + B * e.depth;
                            double w2 = (pol == CPol::SYM_LL) ? c : std::max(1.0, c - tau_r);
                            if (pol == CPol::CONTIG_APL) {
                                bool ver = (e.hits >= 1 || e.unv == 0);
                                double mult = ver ? std::min(M_max, 1.0 + 0.2 * std::log1p(e.hits)) : r_hat;
                                w2 = mult * std::max(1.0, c - tau_r);
                            }
                            if (t2.insert(e.bid, e.pbid, e.depth, w2, e.hits, e.unv, -1)) req_wr++;
                        }
                    }
                }
            }
        }
        // Background NVMe writes consume shared NVMe SSD channel bandwidth!
        if (req_wr > 0) {
            nvme_free = std::max(nvme_free, t_done) + req_wr * tau_w * U;
            total_wr += req_wr;
        }

        // 4. Insert / touch request blocks in HBM
        double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
        for (int i = 0; i < L; ++i) {
            uint64_t bid = blks[i], pbid = (i == 0) ? 0 : blks[i - 1];
            double c = A + B * i;
            bool was_t2 = (!in1[i] && C2 > 0 && t2.contains(bid));
            bool in_gh = (!in1[i] && !was_t2 && pol == CPol::CONTIG_APL && ghost.count(bid) > 0);
            if (was_t2) {
                t2.touch(bid, (pol == CPol::SYM_LL) ? c : std::max(1.0, c - tau_r));
                if (pol == CPol::CONTIG_APL) p_new = (1.0 - eta) * p_new + eta * 1.0;
            } else if (in_gh) {
                p_new = (1.0 - eta) * p_new + eta * 1.0;
            }
            double w1 = c;
            if (pol == CPol::CONTIG_APL) {
                bool ver = in1[i] || was_t2 || in_gh;
                double mult = ver ? std::min(M_max, 1.2) : r_hat;
                double pe = ver ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                double eff1 = was_t2 ? std::min(c, tau_r) : ((c > tau_r && pe * (c - tau_r) > tau_w) ? std::min(c, tau_r + tau_w / pe) : c);
                w1 = mult * eff1;
            }
            if (!in1[i]) t1.insert(bid, pbid, i, w1, was_t2 ? 1 : 0, (was_t2 || in_gh) ? 0 : 1, ri);
            else t1.touch(bid, w1);
        }

        double ttft = t_done - ev.t;
        ttfts.push_back(ttft);
        completed_turns++;

        // Schedule next turn (only J-1 think times; session exits after turn J-1!)
        if (ev.turn + 1 < s.J) {
            double nxt_t = t_done + s.think[ev.turn];
            if (nxt_t <= tr.horizon_s) pq.push({nxt_t, ev.sid, ev.turn + 1});
        }
    }

    SimOut out;
    if (!ttfts.empty()) {
        std::sort(ttfts.begin(), ttfts.end());
        out.p99_ttft = ttfts[static_cast<size_t>(0.99 * (ttfts.size() - 1))];
        double sum = 0.0; for (double v : ttfts) sum += v;
        out.mean_ttft = sum / ttfts.size();
    }
    out.throughput_tps = completed_turns / tr.horizon_s;
    out.ssd_wr_k = total_wr / 1000.0;
    out.collapsed = (out.p99_ttft >= COLLAPSE_TTFT);
    return out;
}

int main() {
    std::vector<CPol> pols = {
        CPol::NO_T2, CPol::BLIND_PC_PC, CPol::FREQ_LRU,
        CPol::SYM_LL, CPol::CONTIG_LRU, CPol::CONTIG_APL
    };
    const int N_SEEDS = 20;

    struct Cfg { std::string name; bool hetero; std::vector<double> rates; };
    std::vector<Cfg> cfgs = {
        {"Homog-LongAgent", false, {0.4, 0.6, 0.8, 1.0, 1.2}},
        {"Hetero-Burst",    true,  {0.8, 1.2, 1.6, 2.0, 2.4}},
    };

    std::ofstream fcsv("results/closed_loop_2tier_crn.csv");
    fcsv << "workload,rate,policy,collapse_cnt,n_seeds,med_p99_s,mean_ttft_s,throughput_tps,ssd_wr_k\n";

    std::cout << std::left << std::setw(17) << "Workload" << std::setw(6) << "Rate"
              << std::setw(18) << "Policy" << std::right << std::setw(9) << "Collapse"
              << std::setw(10) << "MedP99(s)" << std::setw(10) << "Mean(s)"
              << std::setw(10) << "Tput(t/s)" << std::setw(11) << "SSDWr(K)\n";
    std::cout << std::string(91, '-') << "\n";

    for (const auto& c : cfgs) {
        for (double rate : c.rates) {
            // Pre-generate 20 independent traces ONCE, pass const& to all 6 policies!
            std::vector<PreGenTrace> traces(N_SEEDS);
            for (int s = 0; s < N_SEEDS; ++s) {
                traces[s] = generate_trace(c.hetero, rate, 2000 + s);
            }
            for (CPol p : pols) {
                std::vector<SimOut> res(N_SEEDS);
                #pragma omp parallel for schedule(dynamic)
                for (int s = 0; s < N_SEEDS; ++s) {
                    res[s] = run_closed_loop(traces[s], p);
                }
                int col = 0;
                std::vector<double> p99s;
                double mean_sum = 0, tput_sum = 0, wr_sum = 0;
                for (const auto& r : res) {
                    if (r.collapsed) col++;
                    p99s.push_back(r.p99_ttft);
                    mean_sum += r.mean_ttft;
                    tput_sum += r.throughput_tps;
                    wr_sum += r.ssd_wr_k;
                }
                std::sort(p99s.begin(), p99s.end());
                double med_p99 = 0.5 * (p99s[N_SEEDS / 2 - 1] + p99s[N_SEEDS / 2]);
                fcsv << c.name << "," << std::fixed << std::setprecision(1) << rate << ","
                     << cpname(p) << "," << col << "," << N_SEEDS << ","
                     << std::setprecision(4) << med_p99 << "," << (mean_sum / N_SEEDS) << ","
                     << std::setprecision(2) << (tput_sum / N_SEEDS) << "," << (wr_sum / N_SEEDS) << "\n";

                std::cout << std::left << std::setw(17) << c.name << std::setw(6) << std::fixed << std::setprecision(1) << rate
                          << std::setw(18) << cpname(p) << std::right
                          << std::setw(6) << col << "/" << std::setw(2) << N_SEEDS
                          << std::setprecision(3) << std::setw(10) << med_p99
                          << std::setw(10) << (mean_sum / N_SEEDS)
                          << std::setprecision(2) << std::setw(10) << (tput_sum / N_SEEDS)
                          << std::setprecision(1) << std::setw(11) << (wr_sum / N_SEEDS) << "\n";
            }
            std::cout << std::string(91, '-') << "\n";
        }
    }
    return 0;
}
