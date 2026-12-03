#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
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
// Strict Event-Accurate & True-CRN Guarantees:
//   1. Separate RNG streams pre-generate piecewise-rate session arrivals across
//      burst boundaries, session classes, turn counts J, prefix lengths, and
//      J-1 per-turn think times Z_{s,j} per (workload, rate, seed).
//   2. The EXACT SAME const PreGenTrace is replayed through all 6 policies.
//   3. Event-accurate residency timing: HBM & Tier-2 lookups occur at actual
//      service start t_start >= t_arr (NOT arrival time while an earlier turn
//      is still running on GPU!), Tier-2 blocks become readable ONLY once their
//      async NVMe write completes (ready_t <= t_start), and HBM evictions/updates
//      commit at t_done.
//   4. Exact in-window completion accounting: throughput counts ONLY turns with
//      t_done <= horizon_s (120s); post-horizon completions are reported as
//      censored_pct (never counted in in-window throughput!).
// ============================================================================

struct PreGenSession {
    int id = 0;
    double arrival_t = 0.0;
    int J = 1;
    int L0 = 64;
    int delta = 8;
    uint64_t root_salt = 1;
    std::vector<double> think; // size J-1 (session exits immediately after turn J)
};

struct PreGenTrace {
    std::vector<PreGenSession> sessions;
    double horizon_s = 120.0;
};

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
            s.J = 4 + static_cast<int>(rng_sess() % 3);
            s.L0 = 104 + static_cast<int>(rng_sess() % 25);
            s.delta = 6;
        } else {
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
        std::exponential_distribution<double> exp_z(1.0 / 3.0);
        for (int j = 0; j < s.J - 1; ++j) {
            s.think[j] = std::clamp(exp_z(rng_think), 0.2, 15.0);
        }
        tr.sessions.push_back(std::move(s));
    }
    return tr;
}

struct SimCache {
    int cap;
    bool use_lru, pc;
    double L_clock = 0.0;
    int64_t tick = 0;

    struct Node {
        uint64_t bid, pbid;
        int depth, child_cnt;
        double key;
        double ready_t; // Time when block write completes and becomes readable!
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
    bool readable_at(uint64_t b, double t_now) const {
        if (cap <= 0) return false;
        auto it = m.find(b);
        return (it != m.end() && it->second.ready_t <= t_now + 1e-12);
    }
    void pin(uint64_t b, int ri) { auto it = m.find(b); if (it != m.end()) it->second.pin_req = ri; }
    void touch(uint64_t b, double w) {
        auto it = m.find(b);
        if (it == m.end()) return;
        it->second.hits++;
        it->second.last_t = ++tick;
        it->second.key = L_clock + w;
    }
    bool insert(uint64_t b, uint64_t pb, int d, double w, uint16_t h, uint8_t u, int ri, double ready_t = 0.0) {
        if (cap <= 0 || static_cast<int>(m.size()) >= cap) return false;
        if (m.count(b)) { touch(b, w); return true; }
        if (pc && pb != 0 && !m.count(pb)) return false;
        if (pc && pb != 0) m[pb].child_cnt++;
        m[b] = {b, pb, d, 0, L_clock + w, ready_t, ++tick, ri, h, u};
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

enum class CPol { NO_T2, BLIND_PC_PC, FREQ_LRU, SYM_LL, CONTIG_LRU_SERIAL, CONTIG_LRU, CONTIG_APL };
std::string cpname(CPol p) {
    switch (p) {
        case CPol::NO_T2:             return "No-T2(Radix-LRU)";
        case CPol::BLIND_PC_PC:       return "Blind-PC+PC";
        case CPol::FREQ_LRU:          return "FreqGate-LRU";
        case CPol::SYM_LL:            return "Sym-Landlord";
        case CPol::CONTIG_LRU_SERIAL: return "ContigSplit-Serial";
        case CPol::CONTIG_LRU:        return "ContigSplit-LRU";
        case CPol::CONTIG_APL:        return "ContigSplit-APL";
    }
    return "?";
}

struct SimOut {
    double p99_ttft = 0.0, mean_ttft = 0.0, tput_in_win = 0.0, censored_pct = 0.0, ssd_wr_k = 0.0;
    bool exceeded_sla = false;
};

SimOut run_closed_loop(const PreGenTrace& tr, CPol pol) {
    const int C1 = 768, C2 = (pol == CPol::NO_T2) ? 0 : 6144;
    const double A = 10.0, B = 1.0, tau_r = 60.0, tau_w = 20.0;
    const double U = 3.0e-5;
    const double SLA_THRESH = 5.0;

    bool pc1 = (pol == CPol::NO_T2 || pol == CPol::BLIND_PC_PC || pol == CPol::CONTIG_LRU_SERIAL || pol == CPol::CONTIG_LRU || pol == CPol::CONTIG_APL);
    bool pc2 = (pol == CPol::BLIND_PC_PC);
    bool contig_t2 = (pol == CPol::CONTIG_LRU_SERIAL || pol == CPol::CONTIG_LRU || pol == CPol::CONTIG_APL);
    bool lru1 = (pol == CPol::NO_T2 || pol == CPol::BLIND_PC_PC || pol == CPol::FREQ_LRU || pol == CPol::CONTIG_LRU_SERIAL || pol == CPol::CONTIG_LRU);
    bool lru2 = lru1;

    SimCache t1(C1, lru1, pc1), t2(C2, lru2, pc2);
    std::unordered_map<uint64_t, int> ghost;
    double p_new = 0.5, p_ver = 0.9;
    const double eta = 1.0 / 256.0, r_min = 0.08, M_max = 2.0;

    // Event-driven discrete-event simulation:
    //   Arrivals (t <= horizon_s) enter FIFO wait_q.
    //   The single GPU engine starts serving wait_q.front() ONLY when engine_busy == false!
    //   At service start t_start: lookup HBM + readable Tier-2 (ready_t <= t_start), pin HBM, compute t_done.
    //   At service completion t_done: commit HBM eviction/insertion & schedule async Tier-2 writes (ready at nvme_free),
    //   then schedule next turn (if t_done + think <= horizon_s) and immediately dispatch next waiting request!
    enum EvType { EV_ARRIVE = 0, EV_COMPLETE = 1 };
    struct Event {
        double t;
        EvType type;
        int sid, turn;
        bool operator>(const Event& o) const {
            if (std::abs(t - o.t) > 1e-12) return t > o.t;
            return type > o.type; // process completions before new arrivals at exact ties? Actually EV_ARRIVE < EV_COMPLETE or vice versa
        }
    };
    struct PendingReq { double t_arr; int sid, turn; };

    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> pq;
    for (const auto& s : tr.sessions) pq.push({s.arrival_t, EV_ARRIVE, s.id, 0});

    std::deque<PendingReq> wait_q;
    bool engine_busy = false;
    double nvme_free = 0.0;

    // Active in-flight turn state (committed at EV_COMPLETE!)
    struct ActiveTurn {
        double t_arr = 0.0, t_start = 0.0, t_done = 0.0;
        int sid = -1, turn = 0, ri = 0, L = 0;
        std::vector<uint64_t> blks;
        std::vector<uint8_t> in1, used_t2;
    } active;

    int64_t total_wr = 0, arrived_turns = 0, completed_in_win = 0;
    std::vector<double> ttfts;
    ttfts.reserve(tr.sessions.size() * 6);
    std::vector<SimCache::Ev> ev1, ev2;
    int ri_counter = 0;

    auto dispatch_next = [&](double t_now) {
        if (engine_busy || wait_q.empty()) return;
        PendingReq req = wait_q.front();
        wait_q.pop_front();
        engine_busy = true;

        const auto& s = tr.sessions[req.sid];
        ri_counter++;
        int L = std::min(C1, s.L0 + req.turn * s.delta);

        active.t_arr = req.t_arr;
        active.t_start = t_now;
        active.sid = req.sid;
        active.turn = req.turn;
        active.ri = ri_counter;
        active.L = L;
        active.blks.resize(L);
        for (int i = 0; i < L; ++i) active.blks[i] = s.root_salt + static_cast<uint64_t>(i) + 1ULL;
        active.in1.assign(L, 0);
        active.used_t2.assign(L, 0);

        // 1. Lookup HBM at ACTUAL service start t_start (prior turn already completed!)
        int h1_prefix = 0;
        bool broken = false;
        for (int i = 0; i < L; ++i) {
            if (t1.contains(active.blks[i])) {
                active.in1[i] = 1;
                t1.pin(active.blks[i], active.ri);
                if (!pc1 || !broken) h1_prefix++;
            } else {
                broken = true;
            }
        }

        // 2. Lookup Tier-2 (ONLY blocks with ready_t <= t_start are readable!)
        double comp_pre = 0.0, io_seg = 0.0, comp_post = 0.0;
        if (pol == CPol::NO_T2) {
            for (int i = h1_prefix; i < L; ++i) comp_pre += A + B * i;
        } else if (pol == CPol::BLIND_PC_PC) {
            bool t2b = false;
            for (int i = h1_prefix; i < L; ++i) {
                if (!t2b && t2.readable_at(active.blks[i], t_now)) {
                    active.used_t2[i] = 1; io_seg += tau_r;
                } else {
                    t2b = true; comp_post += A + B * i;
                }
            }
        } else if (contig_t2) {
            int best_s = L, best_e = L, cur_s = -1;
            double best_g = 0.0, cur_g = 0.0;
            for (int i = h1_prefix; i < L; ++i) {
                double c = A + B * i;
                if (c > tau_r && t2.readable_at(active.blks[i], t_now)) {
                    if (cur_s == -1) { cur_s = i; cur_g = 0.0; }
                    cur_g += (c - tau_r);
                    if (cur_g > best_g) { best_g = cur_g; best_s = cur_s; best_e = i + 1; }
                } else { cur_s = -1; cur_g = 0.0; }
            }
            if (best_g > 0.0) {
                for (int i = h1_prefix; i < best_s; ++i) comp_pre += A + B * i;
                for (int i = best_s; i < best_e; ++i) { active.used_t2[i] = 1; io_seg += tau_r; }
                for (int i = best_e; i < L; ++i) comp_post += A + B * i;
            } else {
                for (int i = h1_prefix; i < L; ++i) comp_pre += A + B * i;
            }
        } else {
            for (int i = 0; i < L; ++i) {
                if (active.in1[i]) continue;
                double c = A + B * i;
                if (t2.readable_at(active.blks[i], t_now) && tau_r < c) {
                    active.used_t2[i] = 1; io_seg += tau_r;
                } else {
                    comp_pre += c;
                }
            }
        }

        // 3. Compute exact completion time on GPU + Shared NVMe channel
        double t_done = t_now;
        if (pol == CPol::BLIND_PC_PC || pol == CPol::CONTIG_LRU_SERIAL) {
            double t_io_end = t_now;
            if (io_seg > 0.0) {
                t_io_end = std::max(t_now, nvme_free) + io_seg * U;
                nvme_free = t_io_end;
            }
            t_done = t_io_end + (comp_pre + comp_post) * U + 0.002;
        } else {
            double t_gpu_pre = t_now + comp_pre * U;
            double t_io_end = t_now;
            if (io_seg > 0.0) {
                t_io_end = std::max(t_now, nvme_free) + io_seg * U;
                nvme_free = t_io_end;
            }
            double t_sync = std::max(t_gpu_pre, t_io_end);
            t_done = t_sync + comp_post * U + 0.002;
        }
        active.t_done = t_done;
        pq.push({t_done, EV_COMPLETE, req.sid, req.turn});
    };

    while (!pq.empty()) {
        Event ev = pq.top();
        pq.pop();

        if (ev.type == EV_ARRIVE) {
            if (ev.t > tr.horizon_s) continue;
            arrived_turns++;
            wait_q.push_back({ev.t, ev.sid, ev.turn});
            dispatch_next(ev.t);
        } else {
            // EV_COMPLETE at active.t_done!
            double t_done = ev.t;
            int L = active.L;
            int h1_in = 0;
            for (int i = 0; i < L; ++i) if (active.in1[i]) h1_in++;

            // 1. Evict HBM & issue async Tier-2 writes (visible ONLY at t_wr_ready!)
            int need1 = (static_cast<int>(t1.m.size()) + (L - h1_in)) - C1;
            int64_t req_wr = 0;
            std::vector<uint64_t> written_bids;
            if (need1 > 0) {
                t1.evict_n(need1, active.ri, ev1);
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
                                    if (t2.insert(chain[k].bid, chain[k].pbid, chain[k].depth, 1.0, chain[k].hits, chain[k].unv, -1, t_done)) {
                                        written_bids.push_back(chain[k].bid);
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
                            else if (pol == CPol::CONTIG_LRU || pol == CPol::CONTIG_LRU_SERIAL) admit = (c > tau_r + tau_w);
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
                                if (t2.insert(e.bid, e.pbid, e.depth, w2, e.hits, e.unv, -1, t_done)) {
                                    written_bids.push_back(e.bid);
                                    req_wr++;
                                }
                            }
                        }
                    }
                }
            }
            if (req_wr > 0) {
                nvme_free = std::max(nvme_free, t_done) + req_wr * tau_w * U;
                for (uint64_t wb : written_bids) {
                    auto it = t2.m.find(wb);
                    if (it != t2.m.end()) it->second.ready_t = nvme_free;
                }
                if (t_done <= tr.horizon_s) total_wr += req_wr;
            }

            // 2. Insert / touch current turn's blocks in HBM (using TRUE used_t2 snapshot!)
            double r_hat = std::clamp(p_new / std::max(0.05, p_ver), r_min, 1.0);
            for (int i = 0; i < L; ++i) {
                uint64_t bid = active.blks[i], pbid = (i == 0) ? 0 : active.blks[i - 1];
                double c = A + B * i;
                bool was_t2 = (active.used_t2[i] != 0);
                bool in_gh = (!active.in1[i] && !was_t2 && pol == CPol::CONTIG_APL && ghost.count(bid) > 0);
                if (was_t2 && t2.contains(bid)) {
                    t2.touch(bid, (pol == CPol::SYM_LL) ? c : std::max(1.0, c - tau_r));
                    if (pol == CPol::CONTIG_APL) p_new = (1.0 - eta) * p_new + eta * 1.0;
                } else if (in_gh) {
                    p_new = (1.0 - eta) * p_new + eta * 1.0;
                }
                double w1 = c;
                if (pol == CPol::CONTIG_APL) {
                    bool ver = active.in1[i] || was_t2 || in_gh;
                    double mult = ver ? std::min(M_max, 1.2) : r_hat;
                    double pe = ver ? std::max(0.5, p_ver) : std::max(0.05, p_new);
                    double eff1 = was_t2 ? std::min(c, tau_r) : ((c > tau_r && pe * (c - tau_r) > tau_w) ? std::min(c, tau_r + tau_w / pe) : c);
                    w1 = mult * eff1;
                }
                if (!active.in1[i]) t1.insert(bid, pbid, i, w1, was_t2 ? 1 : 0, (was_t2 || in_gh) ? 0 : 1, -1);
                else { t1.touch(bid, w1); t1.pin(bid, -1); }
            }

            // 3. Record exact metrics (in-window completion check!)
            double ttft = t_done - active.t_arr;
            ttfts.push_back(ttft);
            if (t_done <= tr.horizon_s) {
                completed_in_win++;
                const auto& s = tr.sessions[active.sid];
                if (active.turn + 1 < s.J) {
                    double nxt_t = t_done + s.think[active.turn];
                    if (nxt_t <= tr.horizon_s) pq.push({nxt_t, EV_ARRIVE, active.sid, active.turn + 1});
                }
            }

            engine_busy = false;
            dispatch_next(t_done);
        }
    }

    SimOut out;
    if (!ttfts.empty()) {
        std::sort(ttfts.begin(), ttfts.end());
        out.p99_ttft = ttfts[static_cast<size_t>(0.99 * (ttfts.size() - 1))];
        double sum = 0.0; for (double v : ttfts) sum += v;
        out.mean_ttft = sum / ttfts.size();
    }
    out.tput_in_win = completed_in_win / tr.horizon_s;
    out.censored_pct = (arrived_turns > 0) ? (100.0 * (arrived_turns - completed_in_win) / arrived_turns) : 0.0;
    out.ssd_wr_k = total_wr / 1000.0;
    out.exceeded_sla = (out.p99_ttft >= SLA_THRESH);
    return out;
}

int main() {
    std::vector<CPol> pols = {
        CPol::NO_T2, CPol::BLIND_PC_PC, CPol::FREQ_LRU,
        CPol::SYM_LL, CPol::CONTIG_LRU_SERIAL, CPol::CONTIG_LRU, CPol::CONTIG_APL
    };
    const int N_SEEDS = 20;

    struct Cfg { std::string name; bool hetero; std::vector<double> rates; };
    std::vector<Cfg> cfgs = {
        {"Homog-LongAgent", false, {0.4, 0.6, 0.8, 1.0, 1.2}},
        {"Hetero-Burst",    true,  {0.8, 1.2, 1.6, 2.0, 2.4}},
    };

    std::ofstream fcsv("results/closed_loop_2tier_crn.csv");
    fcsv << "workload,rate,policy,collapse_cnt,n_seeds,med_p99_s,mean_ttft_s,throughput_tps,censored_pct,ssd_wr_k\n";

    std::cout << std::left << std::setw(17) << "Workload" << std::setw(6) << "Rate"
              << std::setw(18) << "Policy" << std::right << std::setw(9) << "SLA>5s"
              << std::setw(10) << "MedP99(s)" << std::setw(10) << "Tput(t/s)"
              << std::setw(9) << "Cens%" << std::setw(11) << "SSDWr(K)\n";
    std::cout << std::string(90, '-') << "\n";

    for (const auto& c : cfgs) {
        for (double rate : c.rates) {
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
                double mean_sum = 0, tput_sum = 0, cens_sum = 0, wr_sum = 0;
                for (const auto& r : res) {
                    if (r.exceeded_sla) col++;
                    p99s.push_back(r.p99_ttft);
                    mean_sum += r.mean_ttft;
                    tput_sum += r.tput_in_win;
                    cens_sum += r.censored_pct;
                    wr_sum += r.ssd_wr_k;
                }
                std::sort(p99s.begin(), p99s.end());
                double med_p99 = 0.5 * (p99s[N_SEEDS / 2 - 1] + p99s[N_SEEDS / 2]);
                fcsv << c.name << "," << std::fixed << std::setprecision(1) << rate << ","
                     << cpname(p) << "," << col << "," << N_SEEDS << ","
                     << std::setprecision(4) << med_p99 << "," << (mean_sum / N_SEEDS) << ","
                     << std::setprecision(2) << (tput_sum / N_SEEDS) << ","
                     << (cens_sum / N_SEEDS) << "," << (wr_sum / N_SEEDS) << "\n";

                std::cout << std::left << std::setw(17) << c.name << std::setw(6) << std::fixed << std::setprecision(1) << rate
                          << std::setw(18) << cpname(p) << std::right
                          << std::setw(6) << col << "/" << std::setw(2) << N_SEEDS
                          << std::setprecision(3) << std::setw(10) << med_p99
                          << std::setprecision(2) << std::setw(10) << (tput_sum / N_SEEDS)
                          << std::setprecision(1) << std::setw(9) << (cens_sum / N_SEEDS)
                          << std::setw(11) << (wr_sum / N_SEEDS) << "\n";
            }
            std::cout << std::string(90, '-') << "\n";
        }
    }
    return 0;
}
