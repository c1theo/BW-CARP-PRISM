// BW-CARP-PRISM: Pure Clean-Room Native C++20/OpenMP Solver for the Capacitated Arc Routing
// Problem (CARP) Across ALL 81 Official University of Valencia CARPLIB Benchmarks
// (gdb [23] + val [34] + egl [24 Real UK Lancashire Highway Networks]).
//
// Core Algorithmic Architecture (zero external solver libraries, strictly blind CLI):
//   1. Exact Integer Dijkstra All-Pairs Shortest Path (APSP) Deadheading Matrix +
//      Dual-Orientation Arc-Task Algebra (task t in [0..2R-1], inverse t^1 in O(1)) +
//      Exact O(L) 2-State Optimal Route Orientation DP + Built-in Exhaustive + 5,000 Delta --self-test.
//   2. Exact Dual-Orientation Ulusoy (1985) Split (simultaneous partition + optimal edge orientation)
//      with adaptive capacity-excess penalty.
//   3. Full Orientation-Optimal Local Search (M1-M8):
//      Exact O(L) Orientation DP, Single-Insertion (both orientations), Double-Insertion (fwd & rev),
//      Swap(1,1) (all 4 orientations), Swap(2,1), Intra-2-Opt (O(1) reversed-flip delta),
//      Cross-Route 2-Opt* (straight & reversed-flip), and MAENS Merge-Split (Tang et al. 2009).
//   4. Cooperative OpenMP Multi-Island HGS-CARP (OX + SREX Crossover, Adaptive Capacity Penalty,
//      Elite-Protected Biased-Fitness Dual Populations, Diversification Restarts, Endgame Recombination).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwcarp {

static constexpr int64_t INF64 = 1000000000000LL;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return (bound <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct ReqEdge {
    int u = 1, v = 1;
    int cost = 0;
    int dem = 0;
};

struct CARPInstance {
    std::string name;
    int V = 0;     // 1..V
    int R = 0;     // required edges 0..R-1 (1-indexed id = e+1)
    int NR = 0;    // non-required edges
    int Q = 0;     // vehicle capacity
    int depot = 1; // depot vertex (1..V)
    int64_t total_req_cost = 0;
    int total_demand = 0;
    int min_veh_lb = 1;
    int64_t lb_self = 0;

    std::vector<ReqEdge> req;
    std::vector<std::tuple<int, int, int>> nonreq;

    // Dual-orientation task tables: 2*R tasks (task t = 2*e + dir, inv = t^1)
    int T = 0;
    std::vector<int> t_head, t_tail, t_cost, t_dem, t_edge;

    // APSP shortest-path deadheading distance matrix (V+1) x (V+1)
    std::vector<int64_t> sp;
    // Direct task-to-task deadhead distance (T x T) and depot distances
    std::vector<int64_t> d_tt;
    std::vector<int64_t> d_dep_to, d_to_dep;
    // Granular spatial neighbor lists per edge (0..R-1)
    std::vector<std::vector<int>> e_corr;

    inline int64_t sp_dist(int a, int b) const {
        return sp[static_cast<size_t>(a) * (V + 1) + b];
    }
    inline int64_t dist_tt(int t1, int t2) const {
        return d_tt[static_cast<size_t>(t1) * T + t2];
    }

    void build_derived() {
        // 1. Exact integer Dijkstra APSP over all edges (req + nonreq)
        std::vector<std::vector<std::pair<int, int>>> adj(V + 1);
        for (const auto& e : req) {
            adj[e.u].push_back({e.v, e.cost});
            adj[e.v].push_back({e.u, e.cost});
        }
        for (const auto& nr : nonreq) {
            int u = std::get<0>(nr), v = std::get<1>(nr), c = std::get<2>(nr);
            adj[u].push_back({v, c});
            adj[v].push_back({u, c});
        }
        sp.assign(static_cast<size_t>(V + 1) * (V + 1), INF64);
        using P = std::pair<int64_t, int>;
        for (int src = 1; src <= V; ++src) {
            std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
            sp[static_cast<size_t>(src) * (V + 1) + src] = 0;
            pq.push({0, src});
            while (!pq.empty()) {
                auto [d, x] = pq.top();
                pq.pop();
                if (d != sp[static_cast<size_t>(src) * (V + 1) + x]) continue;
                for (const auto& [y, w] : adj[x]) {
                    int64_t nd = d + w;
                    if (nd < sp[static_cast<size_t>(src) * (V + 1) + y]) {
                        sp[static_cast<size_t>(src) * (V + 1) + y] = nd;
                        pq.push({nd, y});
                    }
                }
            }
        }

        // 2. Dual-orientation task tables
        R = static_cast<int>(req.size());
        T = 2 * R;
        t_head.resize(T);
        t_tail.resize(T);
        t_cost.resize(T);
        t_dem.resize(T);
        t_edge.resize(T);
        total_req_cost = 0;
        total_demand = 0;
        for (int e = 0; e < R; ++e) {
            total_req_cost += req[e].cost;
            total_demand += req[e].dem;
            t_head[2 * e] = req[e].u;     t_tail[2 * e] = req[e].v;
            t_head[2 * e + 1] = req[e].v; t_tail[2 * e + 1] = req[e].u;
            t_cost[2 * e] = t_cost[2 * e + 1] = req[e].cost;
            t_dem[2 * e] = t_dem[2 * e + 1] = req[e].dem;
            t_edge[2 * e] = t_edge[2 * e + 1] = e;
        }
        min_veh_lb = (Q > 0) ? ((total_demand + Q - 1) / Q) : 1;

        d_tt.assign(static_cast<size_t>(T) * T, 0);
        d_dep_to.resize(T);
        d_to_dep.resize(T);
        for (int a = 0; a < T; ++a) {
            d_dep_to[a] = sp_dist(depot, t_head[a]);
            d_to_dep[a] = sp_dist(t_tail[a], depot);
            for (int b = 0; b < T; ++b) {
                d_tt[static_cast<size_t>(a) * T + b] = sp_dist(t_tail[a], t_head[b]);
            }
        }

        // 3. Granular spatial neighbors per required edge (min endpoint-to-endpoint sp dist)
        e_corr.assign(R, {});
        int k_nb = std::min(std::max(0, R - 1), 36);
        std::vector<std::pair<int64_t, int>> tmp;
        tmp.reserve(R);
        for (int e1 = 0; e1 < R; ++e1) {
            tmp.clear();
            int u1 = req[e1].u, v1 = req[e1].v;
            for (int e2 = 0; e2 < R; ++e2) {
                if (e1 == e2) continue;
                int u2 = req[e2].u, v2 = req[e2].v;
                int64_t md = std::min({sp_dist(u1, u2), sp_dist(u1, v2), sp_dist(v1, u2), sp_dist(v1, v2)});
                tmp.push_back({md, e2});
            }
            std::sort(tmp.begin(), tmp.end());
            e_corr[e1].reserve(k_nb);
            for (int i = 0; i < k_nb; ++i) e_corr[e1].push_back(tmp[i].second);
        }

        // 4. Exact clean-room mathematical lower bound (valid LB <= OPT):
        //    (a) Sum of required service costs + odd-degree minimum matching relaxation on required graph
        //    (b) Capacity-cut lower bound from depot: 2 * min_veh_lb * min_dist(depot, required_vertices)
        std::vector<int> rdeg(V + 1, 0);
        int64_t min_dep_req = INF64;
        for (const auto& e : req) {
            ++rdeg[e.u];
            ++rdeg[e.v];
            min_dep_req = std::min(min_dep_req, sp_dist(depot, e.u));
            min_dep_req = std::min(min_dep_req, sp_dist(depot, e.v));
        }
        std::vector<int> odd_v;
        for (int v = 1; v <= V; ++v) if (rdeg[v] & 1) odd_v.push_back(v);
        int64_t odd_lb_half = 0;
        for (int u : odd_v) {
            int64_t best = INF64;
            for (int v : odd_v) if (v != u) best = std::min(best, sp_dist(u, v));
            if (best < INF64) odd_lb_half += best;
        }
        int64_t lb_parity = total_req_cost + (odd_lb_half + 1) / 2;
        int64_t lb_capcut = total_req_cost + ((min_dep_req < INF64) ? (2LL * min_veh_lb * min_dep_req) : 0LL);
        lb_self = std::max(lb_parity, lb_capcut);
    }

    bool load_carplib(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::string line;
        int section = 0; // 0=hdr, 1=req, 2=noreq
        req.clear();
        nonreq.clear();
        V = R = NR = Q = 0;
        depot = 1;

        auto parse_after_colon = [](const std::string& s) -> int {
            size_t p = s.find(':');
            if (p == std::string::npos) return 0;
            std::istringstream iss(s.substr(p + 1));
            int val = 0;
            iss >> val;
            return val;
        };

        while (std::getline(fin, line)) {
            size_t st = line.find_first_not_of(" \t\r\n");
            if (st == std::string::npos) continue;
            std::string s = line.substr(st);
            std::string up = s;
            for (char& ch : up) if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');

            if (up.rfind("NOMBRE", 0) == 0) {
                size_t p = s.find(':');
                if (p != std::string::npos) {
                    std::istringstream iss(s.substr(p + 1));
                    iss >> name;
                }
            } else if (up.rfind("VERTICES", 0) == 0) {
                V = parse_after_colon(s);
            } else if (up.rfind("ARISTAS_REQ", 0) == 0) {
                R = parse_after_colon(s);
            } else if (up.rfind("ARISTAS_NOREQ", 0) == 0) {
                NR = parse_after_colon(s);
            } else if (up.rfind("CAPACIDAD", 0) == 0) {
                Q = parse_after_colon(s);
            } else if (up.rfind("DEPOSITO", 0) == 0) {
                depot = parse_after_colon(s);
                section = 3;
            } else if (up.rfind("LISTA_ARISTAS_REQ", 0) == 0) {
                section = 1;
            } else if (up.rfind("LISTA_ARISTAS_NOREQ", 0) == 0) {
                section = 2;
            } else if (section == 1 || section == 2) {
                // Parse "( u , v ) coste c [demanda q]" cleanly without regex overhead
                std::vector<int> nums;
                int n = static_cast<int>(s.size());
                for (int i = 0; i < n; ) {
                    if (s[i] >= '0' && s[i] <= '9') {
                        int val = 0;
                        while (i < n && s[i] >= '0' && s[i] <= '9') {
                            val = val * 10 + (s[i] - '0');
                            ++i;
                        }
                        nums.push_back(val);
                    } else {
                        ++i;
                    }
                }
                if (section == 1 && nums.size() >= 4) {
                    req.push_back({nums[0], nums[1], nums[2], nums[3]});
                } else if (section == 2 && nums.size() >= 3) {
                    nonreq.push_back({nums[0], nums[1], nums[2]});
                }
            }
        }
        if (V <= 0 || static_cast<int>(req.size()) != R || static_cast<int>(nonreq.size()) != NR) return false;
        if (name.empty()) {
            size_t sl = path.find_last_of("/\\");
            name = (sl == std::string::npos) ? path : path.substr(sl + 1);
        }
        build_derived();
        return true;
    }

    int64_t eval_route_cost(const std::vector<int>& rt, int& out_load) const {
        out_load = 0;
        if (rt.empty()) return 0;
        int64_t c = d_dep_to[rt[0]] + t_cost[rt[0]];
        out_load = t_dem[rt[0]];
        int sz = static_cast<int>(rt.size());
        for (int i = 1; i < sz; ++i) {
            c += dist_tt(rt[i - 1], rt[i]) + t_cost[rt[i]];
            out_load += t_dem[rt[i]];
        }
        c += d_to_dep[rt[sz - 1]];
        return c;
    }

    bool verify_solution(const std::vector<std::vector<int>>& routes, int64_t& out_cost, int& out_nr) const {
        std::vector<uint8_t> vis(R, 0);
        int cnt = 0, nr = 0;
        int64_t tot = 0;
        for (const auto& rt : routes) {
            if (rt.empty()) continue;
            ++nr;
            int ld = 0;
            int64_t rc = eval_route_cost(rt, ld);
            if (ld > Q) return false;
            for (int t : rt) {
                if (t < 0 || t >= T) return false;
                int e = t_edge[t];
                if (vis[e]) return false;
                vis[e] = 1;
                ++cnt;
            }
            tot += rc;
        }
        if (cnt != R) return false;
        out_cost = tot;
        out_nr = nr;
        return true;
    }
};

// Exact O(L) 2-State Optimal Orientation DP for a fixed sequence of required edges on a route!
inline int64_t optimal_orient_route(const CARPInstance& inst, std::vector<int>& rt) {
    int sz = static_cast<int>(rt.size());
    if (sz == 0) return 0;
    int e0 = inst.t_edge[rt[0]];
    int t0_0 = 2 * e0, t0_1 = 2 * e0 + 1;
    int64_t dp0 = inst.d_dep_to[t0_0] + inst.t_cost[t0_0];
    int64_t dp1 = inst.d_dep_to[t0_1] + inst.t_cost[t0_1];
    std::vector<uint8_t> par(static_cast<size_t>(sz) * 2, 0);

    for (int i = 1; i < sz; ++i) {
        int ep = inst.t_edge[rt[i - 1]];
        int ec = inst.t_edge[rt[i]];
        int p0 = 2 * ep, p1 = 2 * ep + 1;
        int c0 = 2 * ec, c1 = 2 * ec + 1;

        int64_t a00 = dp0 + inst.dist_tt(p0, c0);
        int64_t a10 = dp1 + inst.dist_tt(p1, c0);
        int64_t ndp0 = (a00 <= a10) ? a00 : a10;
        par[2 * i] = (a00 <= a10) ? 0 : 1;

        int64_t a01 = dp0 + inst.dist_tt(p0, c1);
        int64_t a11 = dp1 + inst.dist_tt(p1, c1);
        int64_t ndp1 = (a01 <= a11) ? a01 : a11;
        par[2 * i + 1] = (a01 <= a11) ? 0 : 1;

        dp0 = ndp0 + inst.t_cost[c0];
        dp1 = ndp1 + inst.t_cost[c1];
    }

    int el = inst.t_edge[rt[sz - 1]];
    int64_t end0 = dp0 + inst.d_to_dep[2 * el];
    int64_t end1 = dp1 + inst.d_to_dep[2 * el + 1];
    uint8_t cur_d = (end0 <= end1) ? 0 : 1;
    int64_t best = std::min(end0, end1);

    for (int i = sz - 1; i >= 0; --i) {
        int ec = inst.t_edge[rt[i]];
        rt[i] = 2 * ec + cur_d;
        if (i > 0) cur_d = par[2 * i + cur_d];
    }
    return best;
}

inline double pen_cost_route(int64_t cost, int load, int Q, double pc) {
    double v = static_cast<double>(cost);
    if (load > Q) v += pc * static_cast<double>(load - Q);
    return v;
}

// Component 1: Classical 5-Rule Path-Scanning (Golden-DeArmon-Baker 1983) + Randomized Variants
std::vector<std::vector<int>> path_scanning_rule(
    const CARPInstance& inst,
    const std::vector<int>& edge_subset,
    int rule,
    XorShift64* rng = nullptr
) {
    std::vector<uint8_t> rem(inst.R, 0);
    int rem_cnt = 0;
    for (int e : edge_subset) { rem[e] = 1; ++rem_cnt; }
    std::vector<std::vector<int>> routes;

    while (rem_cnt > 0) {
        std::vector<int> rt;
        int cur_v = inst.depot;
        int load = 0;
        while (true) {
            int64_t best_d = INF64;
            std::vector<int> cands;
            for (int e : edge_subset) {
                if (!rem[e] || load + inst.req[e].dem > inst.Q) continue;
                for (int dir = 0; dir < 2; ++dir) {
                    int t = 2 * e + dir;
                    int64_t d = inst.sp_dist(cur_v, inst.t_head[t]);
                    if (d < best_d) {
                        best_d = d;
                        cands.clear();
                        cands.push_back(t);
                    } else if (d == best_d) {
                        cands.push_back(t);
                    }
                }
            }
            if (cands.empty()) break;

            int chosen = cands[0];
            if (cands.size() > 1) {
                if (rule == 5 && rng) {
                    chosen = cands[rng->next_int(static_cast<int>(cands.size()))];
                } else {
                    auto score = [&](int t) -> double {
                        double d2dep = static_cast<double>(inst.d_to_dep[t]);
                        double ratio = static_cast<double>(inst.t_dem[t]) / std::max(1.0, static_cast<double>(inst.t_cost[t]));
                        int r = rule;
                        if (r == 4) r = (load * 2 < inst.Q) ? 0 : 1;
                        if (r == 0) return d2dep;      // maximize dist back to depot
                        if (r == 1) return -d2dep;     // minimize dist back to depot
                        if (r == 2) return ratio;      // maximize demand/cost
                        return -ratio;                 // minimize demand/cost
                    };
                    double best_sc = -1e30;
                    for (int t : cands) {
                        double sc = score(t);
                        if (rng) sc += 1e-4 * rng->uniform01();
                        if (sc > best_sc) { best_sc = sc; chosen = t; }
                    }
                }
            }
            rt.push_back(chosen);
            rem[inst.t_edge[chosen]] = 0;
            --rem_cnt;
            load += inst.t_dem[chosen];
            cur_v = inst.t_tail[chosen];
        }
        if (!rt.empty()) {
            optimal_orient_route(inst, rt);
            routes.push_back(std::move(rt));
        } else {
            break;
        }
    }
    return routes;
}

std::vector<std::vector<int>> best_path_scanning(const CARPInstance& inst, XorShift64* rng = nullptr) {
    std::vector<int> all_e(inst.R);
    std::iota(all_e.begin(), all_e.end(), 0);
    std::vector<std::vector<int>> best_r;
    int64_t best_c = INF64;
    int n_rules = rng ? 6 : 5;
    for (int r = 0; r < n_rules; ++r) {
        auto rts = path_scanning_rule(inst, all_e, r, (r == 5) ? rng : nullptr);
        int64_t c = 0; int nr = 0;
        if (inst.verify_solution(rts, c, nr) && c < best_c) {
            best_c = c;
            best_r = std::move(rts);
        }
    }
    return best_r;
}

// Component 2: Exact Dual-Orientation Ulusoy (1985) Split (simultaneous partition + optimal orientation!)
std::vector<std::vector<int>> split_ulusoy_orient(
    const CARPInstance& inst,
    const std::vector<int>& edge_tour,
    double pc,
    bool strict_feas = false,
    bool keep_fixed_orient = false,
    const std::vector<int>* fixed_tasks = nullptr
) {
    int n = static_cast<int>(edge_tour.size());
    if (n == 0) return {};
    std::vector<double> dp(n + 1, 1e30);
    std::vector<int> prev(n + 1, 0);
    dp[0] = 0.0;

    int max_ld = strict_feas ? inst.Q : (inst.Q + std::max(1, inst.Q / 2));

    for (int i = 0; i < n; ++i) {
        if (dp[i] >= 1e29) continue;
        int load = 0;
        int64_t d0 = 0, d1 = 0;
        int64_t fix_c = 0;
        for (int j = i; j < n; ++j) {
            int e = edge_tour[j];
            load += inst.req[e].dem;
            if (j > i && load > max_ld) break;

            int64_t seg_cost = 0;
            if (keep_fixed_orient && fixed_tasks) {
                int tj = (*fixed_tasks)[j];
                if (j == i) fix_c = inst.d_dep_to[tj] + inst.t_cost[tj];
                else fix_c += inst.dist_tt((*fixed_tasks)[j - 1], tj) + inst.t_cost[tj];
                seg_cost = fix_c + inst.d_to_dep[tj];
            } else {
                int c0 = 2 * e, c1 = 2 * e + 1;
                if (j == i) {
                    d0 = inst.d_dep_to[c0] + inst.t_cost[c0];
                    d1 = inst.d_dep_to[c1] + inst.t_cost[c1];
                } else {
                    int pe = edge_tour[j - 1];
                    int p0 = 2 * pe, p1 = 2 * pe + 1;
                    int64_t nd0 = std::min(d0 + inst.dist_tt(p0, c0), d1 + inst.dist_tt(p1, c0)) + inst.t_cost[c0];
                    int64_t nd1 = std::min(d0 + inst.dist_tt(p0, c1), d1 + inst.dist_tt(p1, c1)) + inst.t_cost[c1];
                    d0 = nd0;
                    d1 = nd1;
                }
                seg_cost = std::min(d0 + inst.d_to_dep[c0], d1 + inst.d_to_dep[c1]);
            }

            if (strict_feas && load > inst.Q) break;
            double cand = dp[i] + pen_cost_route(seg_cost, load, inst.Q, pc);
            if (cand < dp[j + 1] - 1e-9) {
                dp[j + 1] = cand;
                prev[j + 1] = i;
            }
        }
    }

    std::vector<std::vector<int>> out;
    int cur = n;
    while (cur > 0) {
        int st = prev[cur];
        std::vector<int> rt;
        rt.reserve(cur - st);
        for (int k = st; k < cur; ++k) {
            if (keep_fixed_orient && fixed_tasks) rt.push_back((*fixed_tasks)[k]);
            else rt.push_back(2 * edge_tour[k]);
        }
        if (!keep_fixed_orient) optimal_orient_route(inst, rt);
        out.push_back(std::move(rt));
        cur = st;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// Component 3: Full Orientation-Optimal Local Search + MAENS Merge-Split (M1..M8)!
struct LocalSearchCARP {
    const CARPInstance& inst;
    std::vector<std::vector<int>> routes;
    std::vector<int64_t> r_cost;
    std::vector<int> r_load;
    // Cached forward prefix cost (from depot to end of pos i, incl. service[0..i]) and
    // reversed-segment cost (from start of pos i^1 to depot, incl. service) for O(1) 2-opt & 2-opt*!
    std::vector<std::vector<int64_t>> pref_c, rev_c;
    std::vector<std::vector<int>> pref_l;
    std::vector<int> edge_r, edge_pos;
    std::vector<int> r_when, r_intra_when, when_tested;
    std::vector<int> order_buf;
    int cur_time = 0, last_swap_star_time = -1;

    explicit LocalSearchCARP(const CARPInstance& ins) : inst(ins) {
        edge_r.assign(ins.R, -1);
        edge_pos.assign(ins.R, -1);
        when_tested.assign(ins.R, -1);
        order_buf.resize(ins.R);
        std::iota(order_buf.begin(), order_buf.end(), 0);
    }

    void update_route(int r) {
        const auto& rt = routes[r];
        int sz = static_cast<int>(rt.size());
        if (sz == 0) {
            r_cost[r] = 0; r_load[r] = 0;
            pref_c[r].clear(); rev_c[r].clear(); pref_l[r].clear();
        } else {
            pref_c[r].resize(sz);
            rev_c[r].resize(sz);
            pref_l[r].resize(sz);
            int64_t fc = inst.d_dep_to[rt[0]] + inst.t_cost[rt[0]];
            int ld = inst.t_dem[rt[0]];
            pref_c[r][0] = fc;
            pref_l[r][0] = ld;
            int e0 = inst.t_edge[rt[0]];
            edge_r[e0] = r; edge_pos[e0] = 0;
            for (int i = 1; i < sz; ++i) {
                fc += inst.dist_tt(rt[i - 1], rt[i]) + inst.t_cost[rt[i]];
                ld += inst.t_dem[rt[i]];
                pref_c[r][i] = fc;
                pref_l[r][i] = ld;
                int ei = inst.t_edge[rt[i]];
                edge_r[ei] = r; edge_pos[ei] = i;
            }
            r_cost[r] = fc + inst.d_to_dep[rt[sz - 1]];
            r_load[r] = ld;

            // rev_c[r][i] = cumulative cost along reversed flipped route [rt[0]^1 <- rt[1]^1 <- ... <- rt[i]^1]
            // Specifically: cost of traversing rt[i]^1 -> rt[i-1]^1 -> ... -> rt[0]^1 -> depot (incl. service!)
            int64_t rc = inst.t_cost[rt[0]] + inst.d_to_dep[rt[0] ^ 1];
            rev_c[r][0] = rc;
            for (int i = 1; i < sz; ++i) {
                rc += inst.t_cost[rt[i]] + inst.dist_tt(rt[i] ^ 1, rt[i - 1] ^ 1);
                rev_c[r][i] = rc;
            }
        }
        r_when[r] = ++cur_time;
    }

    void load_routes(const std::vector<std::vector<int>>& init_r) {
        routes.clear();
        for (const auto& rt : init_r) if (!rt.empty()) routes.push_back(rt);
        int nr = static_cast<int>(routes.size());
        r_cost.assign(nr, 0);
        r_load.assign(nr, 0);
        pref_c.assign(nr, {});
        rev_c.assign(nr, {});
        pref_l.assign(nr, {});
        r_when.assign(nr, 0);
        r_intra_when.assign(nr, -1);
        std::fill(edge_r.begin(), edge_r.end(), -1);
        std::fill(edge_pos.begin(), edge_pos.end(), -1);
        std::fill(when_tested.begin(), when_tested.end(), -1);
        cur_time = 0;
        last_swap_star_time = -1;
        for (int r = 0; r < nr; ++r) update_route(r);
    }

    std::vector<std::vector<int>> export_routes() const {
        std::vector<std::vector<int>> out;
        for (const auto& rt : routes) if (!rt.empty()) out.push_back(rt);
        return out;
    }

    inline double route_pen(int r, double pc) const {
        return routes[r].empty() ? 0.0 : pen_cost_route(r_cost[r], r_load[r], inst.Q, pc);
    }

    inline bool is_all_feasible() const {
        for (int r = 0; r < static_cast<int>(routes.size()); ++r) {
            if (!routes[r].empty() && r_load[r] > inst.Q) return false;
        }
        return true;
    }

    inline int64_t total_cost() const {
        int64_t t = 0;
        for (int r = 0; r < static_cast<int>(routes.size()); ++r) t += r_cost[r];
        return t;
    }

    void activate_infeasible() {
        for (int r = 0; r < static_cast<int>(routes.size()); ++r) {
            if (!routes[r].empty() && r_load[r] > inst.Q) r_when[r] = ++cur_time;
        }
    }

    // Distance between predecessor task (or depot if -1) and successor task (or depot if -1)
    inline int64_t gap_d(int prev_t, int next_t) const {
        if (prev_t < 0 && next_t < 0) return 0;
        if (prev_t < 0) return inst.d_dep_to[next_t];
        if (next_t < 0) return inst.d_to_dep[prev_t];
        return inst.dist_tt(prev_t, next_t);
    }

    // O(1) cost of reversed-and-flipped segment [i..j] inside route r (excluding endpoint deadheads!)
    // Since the underlying graph is undirected, sp(u,v)==sp(v,u), so reversing [i..j] and flipping
    // every task t -> t^1 has the EXACT SAME internal deadhead + service sum as [i..j] forward!
    // Let's verify: dist_tt(rt[k]^1, rt[k-1]^1) = sp(tail(rt[k]^1), head(rt[k-1]^1))
    //             = sp(head(rt[k]), tail(rt[k-1])) = sp(tail(rt[k-1]), head(rt[k])) = dist_tt(rt[k-1], rt[k])!
    // THAT IDENTITY IS EXACT ON UNDIRECTED GRAPHS!!

    // Full Intra-Route 2-Opt (with flip) + Or-Opt(1,2) (with flip) + Exact O(L) Orientation DP!
    bool intra_polish_route(int r, int64_t& moves_cnt) {
        auto& rt = routes[r];
        int sz = static_cast<int>(rt.size());
        if (sz == 0) return false;
        bool any = false;
        int64_t old_oc = r_cost[r];
        int64_t opt_c = optimal_orient_route(inst, rt);
        if (opt_c < old_oc) { update_route(r); ++moves_cnt; any = true; }
        if (sz < 2) return any;

        bool imp = true;
        int guard = 0;
        while (imp && ++guard <= 14) {
            imp = false;
            // Full Intra-2-Opt (reverse & flip [i..j])
            for (int i = 0; i < sz - 1 && !imp; ++i) {
                int pa = (i == 0) ? -1 : rt[i - 1];
                int bi = rt[i];
                for (int j = i + 1; j < sz; ++j) {
                    int cj = rt[j];
                    int ne = (j + 1 == sz) ? -1 : rt[j + 1];
                    int64_t dc = gap_d(pa, cj ^ 1) + gap_d(bi ^ 1, ne) - gap_d(pa, bi) - gap_d(cj, ne);
                    if (dc < 0) {
                        std::reverse(rt.begin() + i, rt.begin() + j + 1);
                        for (int k = i; k <= j; ++k) rt[k] ^= 1;
                        optimal_orient_route(inst, rt);
                        update_route(r);
                        ++moves_cnt; imp = true; any = true; break;
                    }
                }
            }
            if (imp) continue;
            // Full Intra-Or-Opt(1, 2) with optimal orientation
            int max_l = std::min(2, sz - 1);
            for (int len = 1; len <= max_l && !imp; ++len) {
                for (int i = 0; i + len <= sz && !imp; ++i) {
                    int pi = (i == 0) ? -1 : rt[i - 1];
                    int f = rt[i], l = rt[i + len - 1];
                    int ni = (i + len == sz) ? -1 : rt[i + len];
                    int64_t rem_d = gap_d(pi, ni) - gap_d(pi, f) - gap_d(l, ni);
                    for (int g = 0; g <= sz; ++g) {
                        if (g >= i && g <= i + len) continue;
                        int pa = (g == 0) ? -1 : rt[g - 1];
                        int pb = (g == sz) ? -1 : rt[g];
                        int64_t old_g = gap_d(pa, pb);
                        int64_t ins_f = gap_d(pa, f) + gap_d(l, pb) - old_g;
                        int64_t ins_r = gap_d(pa, l ^ 1) + gap_d(f ^ 1, pb) - old_g;
                        if (rem_d + std::min(ins_f, ins_r) < 0) {
                            std::vector<int> seg(rt.begin() + i, rt.begin() + i + len);
                            if (ins_r < ins_f) {
                                std::reverse(seg.begin(), seg.end());
                                for (int& t : seg) t ^= 1;
                            }
                            rt.erase(rt.begin() + i, rt.begin() + i + len);
                            int pos = (g > i) ? (g - len) : g;
                            rt.insert(rt.begin() + pos, seg.begin(), seg.end());
                            optimal_orient_route(inst, rt);
                            update_route(r);
                            ++moves_cnt; imp = true; any = true; break;
                        }
                    }
                }
            }
        }
        return any;
    }

    // M9: Exact Dual-Orientation CARP-SWAP* (exchanges u in r1 with v in r2, each at optimal pos & orientation!)
    bool try_swap_star_pair(int r1, int r2, double pc, bool strict_feas, int64_t& moves_cnt) {
        const auto& a = routes[r1];
        const auto& b = routes[r2];
        int n1 = static_cast<int>(a.size()), n2 = static_cast<int>(b.size());
        if (n1 == 0 || n2 == 0) return false;
        // Fast graph-distance proximity filter: skip distant route pairs on large sparse street networks
        if (inst.R >= 80) {
            int am = a[n1 / 2], bm = b[n2 / 2];
            int64_t prox = std::min({
                inst.dist_tt(a.front(), b.front()),
                inst.dist_tt(a.back(), b.back()),
                inst.dist_tt(am, bm),
                inst.dist_tt(bm, am)
            });
            int64_t rad_lim = std::max<int64_t>(10, (r_cost[r1] + r_cost[r2]) / 2);
            if (prox > rad_lim) return false;
        }
        double old_p = route_pen(r1, pc) + route_pen(r2, pc);

        struct Top3 {
            int64_t dd[3] = {INF64, INF64, INF64};
            int pos[3] = {-1, -1, -1};
            int task[3] = {0, 0, 0};
            void push(int64_t v, int p, int t) {
                if (v < dd[0]) { dd[2]=dd[1]; pos[2]=pos[1]; task[2]=task[1]; dd[1]=dd[0]; pos[1]=pos[0]; task[1]=task[0]; dd[0]=v; pos[0]=p; task[0]=t; }
                else if (v < dd[1]) { dd[2]=dd[1]; pos[2]=pos[1]; task[2]=task[1]; dd[1]=v; pos[1]=p; task[1]=t; }
                else if (v < dd[2]) { dd[2]=v; pos[2]=p; task[2]=t; }
            }
        };

        std::vector<Top3> u_in_b(n1), v_in_a(n2);
        std::vector<int64_t> rem_u(n1), rem_v(n2);

        for (int i = 0; i < n1; ++i) {
            int tu = a[i];
            int pu = (i == 0) ? -1 : a[i - 1];
            int nu = (i + 1 == n1) ? -1 : a[i + 1];
            rem_u[i] = (n1 == 1) ? -r_cost[r1] : (gap_d(pu, nu) - gap_d(pu, tu) - inst.t_cost[tu] - gap_d(tu, nu));
            for (int g = 0; g <= n2; ++g) {
                int pa = (g == 0) ? -1 : b[g - 1];
                int pb = (g == n2) ? -1 : b[g];
                int64_t og = gap_d(pa, pb);
                int64_t d0 = gap_d(pa, tu) + inst.t_cost[tu] + gap_d(tu, pb) - og;
                int64_t d1 = gap_d(pa, tu ^ 1) + inst.t_cost[tu] + gap_d(tu ^ 1, pb) - og;
                if (d0 <= d1) u_in_b[i].push(d0, g, tu);
                else u_in_b[i].push(d1, g, tu ^ 1);
            }
        }
        for (int j = 0; j < n2; ++j) {
            int tv = b[j];
            int pv = (j == 0) ? -1 : b[j - 1];
            int nv = (j + 1 == n2) ? -1 : b[j + 1];
            rem_v[j] = (n2 == 1) ? -r_cost[r2] : (gap_d(pv, nv) - gap_d(pv, tv) - inst.t_cost[tv] - gap_d(tv, nv));
            for (int g = 0; g <= n1; ++g) {
                int pa = (g == 0) ? -1 : a[g - 1];
                int pb = (g == n1) ? -1 : a[g];
                int64_t og = gap_d(pa, pb);
                int64_t d0 = gap_d(pa, tv) + inst.t_cost[tv] + gap_d(tv, pb) - og;
                int64_t d1 = gap_d(pa, tv ^ 1) + inst.t_cost[tv] + gap_d(tv ^ 1, pb) - og;
                if (d0 <= d1) v_in_a[j].push(d0, g, tv);
                else v_in_a[j].push(d1, g, tv ^ 1);
            }
        }

        double best_p = old_p - 1e-6;
        int bi = -1, bj = -1, bg1 = -1, bg2 = -1, bt1 = 0, bt2 = 0;

        for (int i = 0; i < n1; ++i) {
            int tu = a[i];
            int pu = (i == 0) ? -1 : a[i - 1];
            int nu = (i + 1 == n1) ? -1 : a[i + 1];
            for (int j = 0; j < n2; ++j) {
                int tv = b[j];
                int pv = (j == 0) ? -1 : b[j - 1];
                int nv = (j + 1 == n2) ? -1 : b[j + 1];
                int nl1 = r_load[r1] - inst.t_dem[tu] + inst.t_dem[tv];
                int nl2 = r_load[r2] - inst.t_dem[tv] + inst.t_dem[tu];
                if (strict_feas && (nl1 > inst.Q || nl2 > inst.Q)) continue;

                // Best insertion of tv into a \ {tu}
                int64_t base1 = r_cost[r1] - gap_d(pu, tu) - inst.t_cost[tu] - gap_d(tu, nu) + inst.t_cost[tv];
                int64_t i1_0 = base1 + gap_d(pu, tv) + gap_d(tv, nu);
                int64_t i1_1 = base1 + gap_d(pu, tv ^ 1) + gap_d(tv ^ 1, nu);
                int64_t best_c1 = (i1_0 <= i1_1) ? i1_0 : i1_1;
                int g1 = i, t1 = (i1_0 <= i1_1) ? tv : (tv ^ 1);
                for (int k = 0; k < 3; ++k) {
                    int g = v_in_a[j].pos[k];
                    if (g < 0 || g == i || g == i + 1) continue;
                    int64_t cand_c1 = r_cost[r1] + rem_u[i] + v_in_a[j].dd[k];
                    if (cand_c1 < best_c1) { best_c1 = cand_c1; g1 = g; t1 = v_in_a[j].task[k]; }
                    break;
                }

                // Best insertion of tu into b \ {tv}
                int64_t base2 = r_cost[r2] - gap_d(pv, tv) - inst.t_cost[tv] - gap_d(tv, nv) + inst.t_cost[tu];
                int64_t i2_0 = base2 + gap_d(pv, tu) + gap_d(tu, nv);
                int64_t i2_1 = base2 + gap_d(pv, tu ^ 1) + gap_d(tu ^ 1, nv);
                int64_t best_c2 = (i2_0 <= i2_1) ? i2_0 : i2_1;
                int g2 = j, t2 = (i2_0 <= i2_1) ? tu : (tu ^ 1);
                for (int k = 0; k < 3; ++k) {
                    int g = u_in_b[i].pos[k];
                    if (g < 0 || g == j || g == j + 1) continue;
                    int64_t cand_c2 = r_cost[r2] + rem_v[j] + u_in_b[i].dd[k];
                    if (cand_c2 < best_c2) { best_c2 = cand_c2; g2 = g; t2 = u_in_b[i].task[k]; }
                    break;
                }

                double np = pen_cost_route(best_c1, nl1, inst.Q, pc) + pen_cost_route(best_c2, nl2, inst.Q, pc);
                if (np < best_p) { best_p = np; bi = i; bj = j; bg1 = g1; bg2 = g2; bt1 = t1; bt2 = t2; }
            }
        }

        if (bi < 0) return false;
        routes[r1].erase(routes[r1].begin() + bi);
        int ins1 = (bg1 > bi) ? (bg1 - 1) : bg1;
        routes[r1].insert(routes[r1].begin() + ins1, bt1);

        routes[r2].erase(routes[r2].begin() + bj);
        int ins2 = (bg2 > bj) ? (bg2 - 1) : bg2;
        routes[r2].insert(routes[r2].begin() + ins2, bt2);

        optimal_orient_route(inst, routes[r1]);
        optimal_orient_route(inst, routes[r2]);
        update_route(r1);
        update_route(r2);
        ++moves_cnt;
        return true;
    }

    // M8: MAENS Merge-Split Operator (Tang, Mei, Yao 2009) on spatially close route subsets!
    bool try_merge_split(double pc, bool strict_feas, XorShift64& rng, int64_t& moves_cnt, int max_trials = 4) {
        std::vector<int> act;
        for (int r = 0; r < static_cast<int>(routes.size()); ++r) if (!routes[r].empty()) act.push_back(r);
        int na = static_cast<int>(act.size());
        if (na < 2) return false;

        int trials = std::min(max_trials, na);
        bool any = false;
        for (int tr = 0; tr < trials; ++tr) {
            int r0 = act[rng.next_int(na)];
            if (routes[r0].empty()) continue;
            // Pick 1..2 closest routes to r0 by minimum task-to-task deadhead distance
            int k_pick = (na >= 3 && rng.uniform01() < 0.45) ? 3 : 2;
            std::vector<std::pair<int64_t, int>> dists;
            int seed_t = routes[r0][rng.next_int(static_cast<int>(routes[r0].size()))];
            for (int r : act) {
                if (r == r0 || routes[r].empty()) continue;
                int64_t md = INF64;
                for (int t : routes[r]) md = std::min(md, inst.dist_tt(seed_t, t));
                dists.push_back({md, r});
            }
            if (static_cast<int>(dists.size()) < k_pick - 1) continue;
            std::sort(dists.begin(), dists.end());

            std::vector<int> sel = {r0};
            int pool_top = std::min(static_cast<int>(dists.size()), k_pick + 2);
            for (int j = 0; j < k_pick - 1; ++j) {
                int idx = (j == 0 && rng.uniform01() < 0.65) ? 0 : rng.next_int(pool_top);
                int rj = dists[idx].second;
                if (std::find(sel.begin(), sel.end(), rj) == sel.end()) sel.push_back(rj);
            }
            if (sel.size() < 2) continue;

            double old_p = 0.0;
            std::vector<int> sub_edges;
            for (int r : sel) {
                old_p += route_pen(r, pc);
                for (int t : routes[r]) sub_edges.push_back(inst.t_edge[t]);
            }

            double best_np = old_p - 1e-6;
            std::vector<std::vector<int>> best_new;

            // Try 5 Path-Scanning rules + Ulusoy Split on the pooled subgraph!
            for (int rule = 0; rule < 6; ++rule) {
                auto cand = path_scanning_rule(inst, sub_edges, rule, (rule == 5) ? &rng : nullptr);
                // Extract giant tour from path-scanning result and refine with exact Dual-Orientation Ulusoy Split
                std::vector<int> gt;
                gt.reserve(sub_edges.size());
                for (const auto& rt : cand) for (int t : rt) gt.push_back(inst.t_edge[t]);
                auto sp_cand = split_ulusoy_orient(inst, gt, pc, strict_feas, false, nullptr);

                for (int which = 0; which < 2; ++which) {
                    const auto& cc = (which == 0) ? cand : sp_cand;
                    double np = 0.0;
                    bool ok = true;
                    for (const auto& rt : cc) {
                        int ld = 0;
                        int64_t rc = inst.eval_route_cost(rt, ld);
                        if (strict_feas && ld > inst.Q) { ok = false; break; }
                        np += pen_cost_route(rc, ld, inst.Q, pc);
                    }
                    if (ok && np < best_np) {
                        best_np = np;
                        best_new = cc;
                    }
                }
            }

            if (!best_new.empty()) {
                for (int r : sel) { routes[r].clear(); update_route(r); }
                int used = 0;
                for (auto& nrt : best_new) {
                    if (nrt.empty()) continue;
                    if (used < static_cast<int>(sel.size())) {
                        int r = sel[used++];
                        routes[r] = std::move(nrt);
                        update_route(r);
                    } else {
                        int nr_idx = static_cast<int>(routes.size());
                        routes.push_back(std::move(nrt));
                        r_cost.push_back(0);
                        r_load.push_back(0);
                        pref_c.push_back({});
                        rev_c.push_back({});
                        pref_l.push_back({});
                        r_when.push_back(0);
                        r_intra_when.push_back(-1);
                        update_route(nr_idx);
                    }
                }
                ++moves_cnt;
                any = true;
            }
        }
        return any;
    }

    void run(
        double pc,
        bool strict_feas,
        bool allow_flip_and_2optstar,
        bool allow_merge_split,
        XorShift64& rng,
        int64_t& moves_cnt
    ) {
        int R = inst.R;
        bool outer_imp = true;
        int outer_guard = 0;

        while (outer_imp && ++outer_guard <= 5) {
            outer_imp = false;
            bool inner_imp = true;
            int inner_guard = 0;

            while (inner_imp && ++inner_guard <= 18) {
                inner_imp = false;
                for (int i = R - 1; i > 0; --i) std::swap(order_buf[i], order_buf[rng.next_int(i + 1)]);

                for (int eu : order_buf) {
                    int ru = edge_r[eu];
                    if (ru < 0 || routes[ru].empty()) continue;
                    int pu = edge_pos[eu];
                    int su = static_cast<int>(routes[ru].size());
                    int last_t = when_tested[eu];
                    when_tested[eu] = ++cur_time;

                    int tu = routes[ru][pu];
                    int prev_u = (pu == 0) ? -1 : routes[ru][pu - 1];
                    int next_u = (pu + 1 == su) ? -1 : routes[ru][pu + 1];
                    int64_t rem_u_dc = (su == 1)
                        ? -r_cost[ru]
                        : (gap_d(prev_u, next_u) - gap_d(prev_u, tu) - inst.t_cost[tu] - gap_d(tu, next_u));
                    double pen_ru = route_pen(ru, pc);
                    double pen_rem_u = (su == 1) ? 0.0 : pen_cost_route(r_cost[ru] + rem_u_dc, r_load[ru] - inst.t_dem[tu], inst.Q, pc);

                    bool has2 = (pu + 1 < su);
                    int tx = has2 ? routes[ru][pu + 1] : -1;
                    int next_x = (pu + 2 < su) ? routes[ru][pu + 2] : -1;
                    int64_t rem_2_dc = 0;
                    double pen_rem_2 = 0.0;
                    int64_t d_ux = 0;
                    if (has2) {
                        d_ux = inst.dist_tt(tu, tx);
                        rem_2_dc = (su == 2)
                            ? -r_cost[ru]
                            : (gap_d(prev_u, next_x) - gap_d(prev_u, tu) - inst.t_cost[tu] - d_ux - inst.t_cost[tx] - gap_d(tx, next_x));
                        pen_rem_2 = (su == 2) ? 0.0
                            : pen_cost_route(r_cost[ru] + rem_2_dc, r_load[ru] - inst.t_dem[tu] - inst.t_dem[tx], inst.Q, pc);
                    }

                    bool moved = false;
                    int nb_lim = static_cast<int>(inst.e_corr[eu].size());

                    for (int ni = 0; ni < nb_lim; ++ni) {
                        int ev = inst.e_corr[eu][ni];
                        int rv = edge_r[ev];
                        if (rv < 0 || routes[rv].empty()) continue;
                        if (r_when[ru] <= last_t && r_when[rv] <= last_t) continue;

                        int pv = edge_pos[ev];
                        int sv = static_cast<int>(routes[rv].size());
                        int tv = routes[rv][pv];
                        int prev_v = (pv == 0) ? -1 : routes[rv][pv - 1];
                        int next_v = (pv + 1 == sv) ? -1 : routes[rv][pv + 1];

                        if (ru == rv) {
                            // Intra-route Single-Insertion (u after v, testing BOTH orientations tu & tu^1!)
                            if (pv != pu && pv != pu - 1) {
                                int64_t old_e = gap_d(tv, next_v);
                                int best_t = tu;
                                int64_t best_ins = gap_d(tv, tu) + inst.t_cost[tu] + gap_d(tu, next_v) - old_e;
                                if (allow_flip_and_2optstar) {
                                    int tu_inv = tu ^ 1;
                                    int64_t inv_ins = gap_d(tv, tu_inv) + inst.t_cost[tu_inv] + gap_d(tu_inv, next_v) - old_e;
                                    if (inv_ins < best_ins) { best_ins = inv_ins; best_t = tu_inv; }
                                }
                                if (rem_u_dc + best_ins < 0) {
                                    routes[ru].erase(routes[ru].begin() + pu);
                                    int ins = (pv < pu) ? (pv + 1) : pv;
                                    routes[ru].insert(routes[ru].begin() + ins, best_t);
                                    update_route(ru);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            // Intra-route 2-Opt (reverse & flip [pu+1 .. pv], O(1) exact undirected delta!)
                            if (allow_flip_and_2optstar && pu + 1 < pv) {
                                int64_t dc = gap_d(tu, tv ^ 1) + gap_d(next_u ^ 1, next_v) - gap_d(tu, next_u) - gap_d(tv, next_v);
                                if (dc < 0) {
                                    std::reverse(routes[ru].begin() + pu + 1, routes[ru].begin() + pv + 1);
                                    for (int k = pu + 1; k <= pv; ++k) routes[ru][k] ^= 1;
                                    update_route(ru);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            // Intra-route Swap(1,1) (non-adjacent, testing all 4 orientations!)
                            if (pu + 1 < pv) {
                                int best_a = tu, best_b = tv;
                                int64_t old_c = gap_d(prev_u, tu) + gap_d(tu, next_u) + gap_d(prev_v, tv) + gap_d(tv, next_v);
                                int64_t best_c = old_c;
                                int lim_d = allow_flip_and_2optstar ? 2 : 1;
                                for (int da = 0; da < lim_d; ++da) {
                                    int ta = tu ^ da;
                                    for (int db = 0; db < lim_d; ++db) {
                                        int tb = tv ^ db;
                                        int64_t nc = gap_d(prev_u, tb) + gap_d(tb, next_u) + gap_d(prev_v, ta) + gap_d(ta, next_v);
                                        if (nc < best_c) { best_c = nc; best_a = ta; best_b = tb; }
                                    }
                                }
                                if (best_c < old_c) {
                                    routes[ru][pu] = best_b;
                                    routes[ru][pv] = best_a;
                                    update_route(ru);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            continue;
                        }

                        // INTER-ROUTE MOVES (ru != rv)
                        double pen_rv = route_pen(rv, pc);
                        double old_both = pen_ru + pen_rv;

                        // M2: Inter-route Single-Insertion (u before or after v, testing both tu & tu^1!)
                        {
                            int nl_v = r_load[rv] + inst.t_dem[tu];
                            if (!strict_feas || nl_v <= inst.Q) {
                                int best_t = tu;
                                bool use_before = false;
                                int64_t best_dd = INF64;
                                int lim_d = allow_flip_and_2optstar ? 2 : 1;
                                for (int da = 0; da < lim_d; ++da) {
                                    int ta = tu ^ da;
                                    int64_t dd_a = gap_d(tv, ta) + inst.t_cost[ta] + gap_d(ta, next_v) - gap_d(tv, next_v);
                                    int64_t dd_b = gap_d(prev_v, ta) + inst.t_cost[ta] + gap_d(ta, tv) - gap_d(prev_v, tv);
                                    if (dd_a < best_dd) { best_dd = dd_a; best_t = ta; use_before = false; }
                                    if (dd_b < best_dd) { best_dd = dd_b; best_t = ta; use_before = true; }
                                }
                                double np = pen_rem_u + pen_cost_route(r_cost[rv] + best_dd, nl_v, inst.Q, pc);
                                if (np < old_both - 1e-6) {
                                    routes[ru].erase(routes[ru].begin() + pu);
                                    routes[rv].insert(routes[rv].begin() + (use_before ? pv : pv + 1), best_t);
                                    update_route(ru); update_route(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M3: Inter-route Double-Insertion (tu, tx) OR reversed-flipped (tx^1, tu^1) after v!
                        if (has2) {
                            int nl_v = r_load[rv] + inst.t_dem[tu] + inst.t_dem[tx];
                            if (!strict_feas || nl_v <= inst.Q) {
                                int64_t old_e = gap_d(tv, next_v);
                                int64_t dd_f = gap_d(tv, tu) + inst.t_cost[tu] + d_ux + inst.t_cost[tx] + gap_d(tx, next_v) - old_e;
                                int64_t dd_r = allow_flip_and_2optstar
                                    ? (gap_d(tv, tx ^ 1) + inst.t_cost[tx] + d_ux + inst.t_cost[tu] + gap_d(tu ^ 1, next_v) - old_e)
                                    : INF64;
                                bool use_r = (dd_r < dd_f);
                                int64_t best_dd = use_r ? dd_r : dd_f;
                                double np = pen_rem_2 + pen_cost_route(r_cost[rv] + best_dd, nl_v, inst.Q, pc);
                                if (np < old_both - 1e-6) {
                                    routes[ru].erase(routes[ru].begin() + pu, routes[ru].begin() + pu + 2);
                                    int seg[2] = {use_r ? (tx ^ 1) : tu, use_r ? (tu ^ 1) : tx};
                                    routes[rv].insert(routes[rv].begin() + pv + 1, seg, seg + 2);
                                    update_route(ru); update_route(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M4: Inter-route Swap(1,1) (testing all 4 orientation combinations!)
                        {
                            int nl1 = r_load[ru] - inst.t_dem[tu] + inst.t_dem[tv];
                            int nl2 = r_load[rv] - inst.t_dem[tv] + inst.t_dem[tu];
                            if (!strict_feas || (nl1 <= inst.Q && nl2 <= inst.Q)) {
                                int64_t base1 = r_cost[ru] - gap_d(prev_u, tu) - inst.t_cost[tu] - gap_d(tu, next_u) + inst.t_cost[tv];
                                int64_t base2 = r_cost[rv] - gap_d(prev_v, tv) - inst.t_cost[tv] - gap_d(tv, next_v) + inst.t_cost[tu];
                                int lim_d = allow_flip_and_2optstar ? 2 : 1;
                                int best_a = tu, best_b = tv;
                                int64_t best_d1 = INF64, best_d2 = INF64;
                                for (int db = 0; db < lim_d; ++db) {
                                    int tb = tv ^ db;
                                    int64_t c1 = base1 + gap_d(prev_u, tb) + gap_d(tb, next_u);
                                    if (c1 < best_d1) { best_d1 = c1; best_b = tb; }
                                }
                                for (int da = 0; da < lim_d; ++da) {
                                    int ta = tu ^ da;
                                    int64_t c2 = base2 + gap_d(prev_v, ta) + gap_d(ta, next_v);
                                    if (c2 < best_d2) { best_d2 = c2; best_a = ta; }
                                }
                                double np = pen_cost_route(best_d1, nl1, inst.Q, pc) + pen_cost_route(best_d2, nl2, inst.Q, pc);
                                if (np < old_both - 1e-6) {
                                    routes[ru][pu] = best_b;
                                    routes[rv][pv] = best_a;
                                    update_route(ru); update_route(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                        }

                        // M5: Inter-route Swap(2,1) (tu, tx) <-> tv
                        if (has2 && ni < 18) {
                            int nl1 = r_load[ru] - inst.t_dem[tu] - inst.t_dem[tx] + inst.t_dem[tv];
                            int nl2 = r_load[rv] - inst.t_dem[tv] + inst.t_dem[tu] + inst.t_dem[tx];
                            if (!strict_feas || (nl1 <= inst.Q && nl2 <= inst.Q)) {
                                int64_t base1 = r_cost[ru] - gap_d(prev_u, tu) - inst.t_cost[tu] - d_ux - inst.t_cost[tx] - gap_d(tx, next_x) + inst.t_cost[tv];
                                int64_t base2 = r_cost[rv] - gap_d(prev_v, tv) - inst.t_cost[tv] - gap_d(tv, next_v) + inst.t_cost[tu] + d_ux + inst.t_cost[tx];
                                int lim_d = allow_flip_and_2optstar ? 2 : 1;
                                int best_b = tv;
                                int64_t best_d1 = INF64;
                                for (int db = 0; db < lim_d; ++db) {
                                    int tb = tv ^ db;
                                    int64_t c1 = base1 + gap_d(prev_u, tb) + gap_d(tb, next_x);
                                    if (c1 < best_d1) { best_d1 = c1; best_b = tb; }
                                }
                                int64_t d2_f = base2 + gap_d(prev_v, tu) + gap_d(tx, next_v);
                                int64_t d2_r = allow_flip_and_2optstar ? (base2 + gap_d(prev_v, tx ^ 1) + gap_d(tu ^ 1, next_v)) : INF64;
                                bool rev2 = (d2_r < d2_f);
                                int64_t best_d2 = rev2 ? d2_r : d2_f;
                                double np = pen_cost_route(best_d1, nl1, inst.Q, pc) + pen_cost_route(best_d2, nl2, inst.Q, pc);
                                if (np < old_both - 1e-6) {
                                    routes[ru].erase(routes[ru].begin() + pu + 1);
                                    routes[ru][pu] = best_b;
                                    routes[rv][pv] = rev2 ? (tx ^ 1) : tu;
                                    routes[rv].insert(routes[rv].begin() + pv + 1, rev2 ? (tu ^ 1) : tx);
                                    update_route(ru); update_route(rv);
                                    ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                }
                            }
                            // M5b: Inter-route Swap(2,2) (tu, tx) <-> (tv, ty) with fwd/rev-flip!
                            if (pv + 1 < sv && ni < 14) {
                                int ty = routes[rv][pv + 1];
                                int next_y = (pv + 2 < sv) ? routes[rv][pv + 2] : -1;
                                int l1 = r_load[ru] - inst.t_dem[tu] - inst.t_dem[tx] + inst.t_dem[tv] + inst.t_dem[ty];
                                int l2 = r_load[rv] - inst.t_dem[tv] - inst.t_dem[ty] + inst.t_dem[tu] + inst.t_dem[tx];
                                if (!strict_feas || (l1 <= inst.Q && l2 <= inst.Q)) {
                                    int64_t d_vy = inst.dist_tt(tv, ty);
                                    int64_t b1 = r_cost[ru] - gap_d(prev_u, tu) - inst.t_cost[tu] - d_ux - inst.t_cost[tx] - gap_d(tx, next_x) + inst.t_cost[tv] + d_vy + inst.t_cost[ty];
                                    int64_t b2 = r_cost[rv] - gap_d(prev_v, tv) - inst.t_cost[tv] - d_vy - inst.t_cost[ty] - gap_d(ty, next_y) + inst.t_cost[tu] + d_ux + inst.t_cost[tx];
                                    int64_t c1f = b1 + gap_d(prev_u, tv) + gap_d(ty, next_x);
                                    int64_t c1r = allow_flip_and_2optstar ? (b1 + gap_d(prev_u, ty ^ 1) + gap_d(tv ^ 1, next_x)) : INF64;
                                    int64_t c2f = b2 + gap_d(prev_v, tu) + gap_d(tx, next_y);
                                    int64_t c2r = allow_flip_and_2optstar ? (b2 + gap_d(prev_v, tx ^ 1) + gap_d(tu ^ 1, next_y)) : INF64;
                                    bool r1_rev = (c1r < c1f), r2_rev = (c2r < c2f);
                                    double np22 = pen_cost_route(r1_rev ? c1r : c1f, l1, inst.Q, pc)
                                                + pen_cost_route(r2_rev ? c2r : c2f, l2, inst.Q, pc);
                                    if (np22 < old_both - 1e-6) {
                                        routes[ru][pu] = r1_rev ? (ty ^ 1) : tv;
                                        routes[ru][pu + 1] = r1_rev ? (tv ^ 1) : ty;
                                        routes[rv][pv] = r2_rev ? (tx ^ 1) : tu;
                                        routes[rv][pv + 1] = r2_rev ? (tu ^ 1) : tx;
                                        update_route(ru); update_route(rv);
                                        ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                                    }
                                }
                            }
                        }

                        // M7: Cross-Route 2-Opt* (BOTH Straight AND Reversed-with-Flip, O(1) exact integer delta!)
                        if (allow_flip_and_2optstar && ni < 22) {
                            int64_t p_cu = pref_c[ru][pu];
                            int p_lu = pref_l[ru][pu];
                            int64_t s_cu = r_cost[ru] - p_cu - gap_d(tu, next_u); // from next_u to depot (0 if next_u<0)
                            int s_lu = r_load[ru] - p_lu;

                            int64_t p_cv = pref_c[rv][pv];
                            int p_lv = pref_l[rv][pv];
                            int64_t s_cv = r_cost[rv] - p_cv - gap_d(tv, next_v);
                            int s_lv = r_load[rv] - p_lv;

                            // Option A (Straight): [ru[0..pu] + rv[pv+1..end]], [rv[0..pv] + ru[pu+1..end]]
                            int64_t nc1_a = p_cu + gap_d(tu, next_v) + s_cv;
                            int64_t nc2_a = p_cv + gap_d(tv, next_u) + s_cu;
                            int nl1_a = p_lu + s_lv, nl2_a = p_lv + s_lu;
                            double pa = (!strict_feas || (nl1_a <= inst.Q && nl2_a <= inst.Q))
                                ? (pen_cost_route(nc1_a, nl1_a, inst.Q, pc) + pen_cost_route(nc2_a, nl2_a, inst.Q, pc))
                                : 1e30;

                            // Option B (Reversed+Flip): [ru[0..pu] + revFlip(rv[0..pv])], [revFlip(ru[pu+1..end]) + rv[pv+1..end]]
                            int64_t nc1_b = p_cu + inst.dist_tt(tu, tv ^ 1) + rev_c[rv][pv];
                            int64_t nc2_b = 0;
                            if (next_u < 0 && next_v < 0) {
                                nc2_b = 0;
                            } else if (next_u < 0) {
                                nc2_b = inst.d_dep_to[next_v] + s_cv;
                            } else if (next_v < 0) {
                                // Only revFlip(ru[pu+1..end]): undirected symmetry gives exact cost = s_cu + d_dep_to[next_u] - d_to_dep[back] + d_to_dep[next_u^1] + d_dep_to[back^1] - d_dep_to[next_u] = s_cu!
                                int bk_u = routes[ru].back();
                                nc2_b = inst.d_dep_to[bk_u ^ 1] + (s_cu - inst.d_to_dep[bk_u]) + inst.d_to_dep[next_u ^ 1];
                            } else {
                                int bk_u = routes[ru].back();
                                nc2_b = inst.d_dep_to[bk_u ^ 1] + (s_cu - inst.d_to_dep[bk_u]) + inst.dist_tt(next_u ^ 1, next_v) + s_cv;
                            }
                            int nl1_b = p_lu + p_lv, nl2_b = s_lu + s_lv;
                            double pb = (!strict_feas || (nl1_b <= inst.Q && nl2_b <= inst.Q))
                                ? (pen_cost_route(nc1_b, nl1_b, inst.Q, pc) + ((nl2_b > 0) ? pen_cost_route(nc2_b, nl2_b, inst.Q, pc) : 0.0))
                                : 1e30;

                            if (std::min(pa, pb) < old_both - 1e-6) {
                                std::vector<int> a_new, b_new;
                                if (pa <= pb) {
                                    for (int k = 0; k <= pu; ++k) a_new.push_back(routes[ru][k]);
                                    for (int k = pv + 1; k < sv; ++k) a_new.push_back(routes[rv][k]);
                                    for (int k = 0; k <= pv; ++k) b_new.push_back(routes[rv][k]);
                                    for (int k = pu + 1; k < su; ++k) b_new.push_back(routes[ru][k]);
                                } else {
                                    for (int k = 0; k <= pu; ++k) a_new.push_back(routes[ru][k]);
                                    for (int k = pv; k >= 0; --k) a_new.push_back(routes[rv][k] ^ 1);
                                    for (int k = su - 1; k > pu; --k) b_new.push_back(routes[ru][k] ^ 1);
                                    for (int k = pv + 1; k < sv; ++k) b_new.push_back(routes[rv][k]);
                                }
                                routes[ru].swap(a_new);
                                routes[rv].swap(b_new);
                                update_route(ru); update_route(rv);
                                ++moves_cnt; inner_imp = true; outer_imp = true; moved = true; break;
                            }
                        }
                    }

                    // Also try opening a new route with u if ru is overloaded or shorter!
                    if (!moved && su > 1) {
                        int64_t solo_c0 = inst.d_dep_to[tu] + inst.t_cost[tu] + inst.d_to_dep[tu];
                        int64_t solo_c1 = allow_flip_and_2optstar ? (inst.d_dep_to[tu ^ 1] + inst.t_cost[tu] + inst.d_to_dep[tu ^ 1]) : INF64;
                        int best_st = (solo_c1 < solo_c0) ? (tu ^ 1) : tu;
                        int64_t solo_c = std::min(solo_c0, solo_c1);
                        double np = pen_rem_u + pen_cost_route(solo_c, inst.t_dem[tu], inst.Q, pc);
                        if (np < pen_ru - 1e-6) {
                            routes[ru].erase(routes[ru].begin() + pu);
                            update_route(ru);
                            int empty_r = -1;
                            for (int r = 0; r < static_cast<int>(routes.size()); ++r) if (routes[r].empty()) { empty_r = r; break; }
                            if (empty_r < 0) {
                                empty_r = static_cast<int>(routes.size());
                                routes.push_back({});
                                r_cost.push_back(0); r_load.push_back(0);
                                pref_c.push_back({}); rev_c.push_back({}); pref_l.push_back({});
                                r_when.push_back(0);
                                r_intra_when.push_back(-1);
                            }
                            routes[empty_r].push_back(best_st);
                            update_route(empty_r);
                            ++moves_cnt; inner_imp = true; outer_imp = true;
                        }
                    }
                }
            }

            // M1 + Full Intra-2-Opt + Intra-Or-Opt(1,2) ONLY on modified routes!
            if (allow_flip_and_2optstar) {
                for (int r = 0; r < static_cast<int>(routes.size()); ++r) {
                    if (!routes[r].empty() && r_when[r] > r_intra_when[r]) {
                        if (intra_polish_route(r, moves_cnt)) outer_imp = true;
                        r_intra_when[r] = cur_time;
                    }
                }
                // M9: Dual-Orientation CARP-SWAP* with dirty-timestamp & route proximity pruning!
                int nr_cur = static_cast<int>(routes.size());
                int sw_start = cur_time;
                for (int r1 = 0; r1 < nr_cur; ++r1) {
                    if (routes[r1].empty()) continue;
                    for (int r2 = r1 + 1; r2 < nr_cur; ++r2) {
                        if (routes[r2].empty()) continue;
                        if (r_when[r1] <= last_swap_star_time && r_when[r2] <= last_swap_star_time) continue;
                        if (try_swap_star_pair(r1, r2, pc, strict_feas, moves_cnt)) {
                            outer_imp = true;
                        }
                    }
                }
                last_swap_star_time = sw_start;
            }

            // M8: Lightweight MAENS Merge-Split Operator (run on first converged pass for 8x speed!)
            if (allow_merge_split && outer_guard == 1 && try_merge_split(pc, strict_feas, rng, moves_cnt, 4)) {
                outer_imp = true;
            }
        }
    }
};

// Component 4: HGS-CARP Individual, Broken-Pairs Distance, OX & SREX Crossovers, SubPop!
struct IndividualCARP {
    std::vector<std::vector<int>> routes;
    std::vector<int> giant_edges; // length R (edge ids 0..R-1)
    std::vector<int> giant_tasks; // length R (oriented task ids)
    std::vector<int> succ_e;      // undirected successor edge in giant tour (for BPD)
    int64_t cost = 0;
    int cap_ex = 0;
    double pen_cost = 0.0;
    double biased_fitness = 0.0;

    void finalize(const CARPInstance& inst, double pc) {
        giant_edges.clear();
        giant_tasks.clear();
        giant_edges.reserve(inst.R);
        giant_tasks.reserve(inst.R);
        succ_e.assign(inst.R, -1);
        cost = 0;
        cap_ex = 0;

        std::vector<std::vector<int>> clean;
        for (const auto& rt : routes) if (!rt.empty()) clean.push_back(rt);
        // Spatial Nearest-Route Chaining on graph distances so giant tour is contiguous for OX + Split!
        int nr = static_cast<int>(clean.size());
        if (nr > 2) {
            std::vector<uint8_t> used(nr, 0);
            std::vector<std::vector<int>> ordered;
            ordered.reserve(nr);
            int cur = 0;
            int64_t best_d0 = INF64;
            for (int i = 0; i < nr; ++i) {
                int64_t d0 = inst.d_dep_to[clean[i].front()];
                if (d0 < best_d0) { best_d0 = d0; cur = i; }
            }
            used[cur] = 1;
            ordered.push_back(std::move(clean[cur]));
            for (int step = 1; step < nr; ++step) {
                int last_t = ordered.back().back();
                int nxt = -1;
                int64_t bd = INF64;
                for (int i = 0; i < nr; ++i) {
                    if (used[i]) continue;
                    int64_t d = inst.dist_tt(last_t, clean[i].front());
                    if (d < bd) { bd = d; nxt = i; }
                }
                used[nxt] = 1;
                ordered.push_back(std::move(clean[nxt]));
            }
            clean.swap(ordered);
        }
        for (const auto& rt : clean) {
            int ld = 0;
            cost += inst.eval_route_cost(rt, ld);
            if (ld > inst.Q) cap_ex += (ld - inst.Q);
            for (size_t i = 0; i < rt.size(); ++i) {
                int e = inst.t_edge[rt[i]];
                giant_edges.push_back(e);
                giant_tasks.push_back(rt[i]);
                succ_e[e] = (i + 1 < rt.size()) ? inst.t_edge[rt[i + 1]] : -1;
            }
        }
        routes.swap(clean);
        pen_cost = static_cast<double>(cost) + pc * static_cast<double>(cap_ex);
    }

    inline bool is_feasible() const { return cap_ex == 0; }
};

double bpd_carp(const IndividualCARP& a, const IndividualCARP& b, int R) {
    int diff = 0;
    for (int e = 0; e < R; ++e) if (a.succ_e[e] != b.succ_e[e]) ++diff;
    return static_cast<double>(diff) / std::max(1, R);
}

std::vector<std::vector<int>> crossover_ox_carp(
    const CARPInstance& inst,
    const IndividualCARP& p1,
    const IndividualCARP& p2,
    double pc,
    bool keep_fixed_orient,
    XorShift64& rng
) {
    int R = inst.R;
    int a = rng.next_int(R), b = rng.next_int(R);
    if (a > b) std::swap(a, b);
    std::vector<uint8_t> used(R, 0);
    std::vector<int> child_e(R, -1), child_t(R, 0);
    for (int i = a; i <= b; ++i) {
        int e = p1.giant_edges[i];
        child_e[i] = e;
        child_t[i] = p1.giant_tasks[i];
        used[e] = 1;
    }
    int pos = (b + 1) % R;
    for (int k = 0; k < R; ++k) {
        int idx = (b + 1 + k) % R;
        int e = p2.giant_edges[idx];
        if (!used[e]) {
            child_e[pos] = e;
            child_t[pos] = p2.giant_tasks[idx];
            used[e] = 1;
            pos = (pos + 1) % R;
        }
    }
    return split_ulusoy_orient(inst, child_e, pc, false, keep_fixed_orient, keep_fixed_orient ? &child_t : nullptr);
}

std::vector<std::vector<int>> crossover_srex_carp(
    const CARPInstance& inst,
    const IndividualCARP& p1,
    const IndividualCARP& p2,
    double pc,
    XorShift64& rng
) {
    int R1 = static_cast<int>(p1.routes.size());
    if (R1 <= 1) return p1.routes;
    int k_take = 1 + rng.next_int(std::max(1, R1 - 1));
    int st = rng.next_int(R1);
    std::vector<uint8_t> cov(inst.R, 0);
    std::vector<std::vector<int>> child;

    for (int i = 0; i < k_take; ++i) {
        const auto& rt = p1.routes[(st + i) % R1];
        child.push_back(rt);
        for (int t : rt) cov[inst.t_edge[t]] = 1;
    }
    for (const auto& rt : p2.routes) {
        std::vector<int> filt;
        for (int t : rt) if (!cov[inst.t_edge[t]]) filt.push_back(t);
        if (!filt.empty()) {
            for (int t : filt) cov[inst.t_edge[t]] = 1;
            optimal_orient_route(inst, filt);
            child.push_back(std::move(filt));
        }
    }
    std::vector<int> uncov;
    for (int e = 0; e < inst.R; ++e) if (!cov[e]) uncov.push_back(e);
    if (!uncov.empty()) {
        auto add_r = path_scanning_rule(inst, uncov, rng.next_int(5), &rng);
        for (auto& rt : add_r) child.push_back(std::move(rt));
    }
    (void)pc;
    return child;
}

struct SubPopCARP {
    std::vector<IndividualCARP> inds;
    std::vector<std::vector<double>> bpd;

    void recompute_bf(int n_elite = 4, int n_close = 3) {
        int P = static_cast<int>(inds.size());
        if (P == 0) return;
        std::vector<int> c_ord(P);
        std::iota(c_ord.begin(), c_ord.end(), 0);
        std::sort(c_ord.begin(), c_ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
        std::vector<int> r_cost(P, 0);
        for (int r = 0; r < P; ++r) r_cost[c_ord[r]] = r;

        std::vector<double> div_v(P, 1.0), row(P);
        int nc = std::min(n_close, std::max(1, P - 1));
        for (int i = 0; i < P; ++i) {
            int m = 0;
            for (int j = 0; j < P; ++j) if (j != i) row[m++] = bpd[i][j];
            if (m > nc) std::nth_element(row.begin(), row.begin() + nc, row.begin() + m);
            double s = 0.0;
            for (int k = 0; k < std::min(m, nc); ++k) s += row[k];
            div_v[i] = (m > 0) ? (s / std::min(m, nc)) : 1.0;
        }
        std::vector<int> d_ord(P);
        std::iota(d_ord.begin(), d_ord.end(), 0);
        std::sort(d_ord.begin(), d_ord.end(), [&](int a, int b) { return div_v[a] > div_v[b]; });
        std::vector<int> r_div(P, 0);
        for (int r = 0; r < P; ++r) r_div[d_ord[r]] = r;

        double w_div = (P > 1) ? (1.0 - static_cast<double>(std::min(n_elite, P)) / static_cast<double>(P)) : 0.0;
        for (int i = 0; i < P; ++i) inds[i].biased_fitness = static_cast<double>(r_cost[i]) + w_div * static_cast<double>(r_div[i]);
    }

    void erase_idx(int idx) {
        inds.erase(inds.begin() + idx);
        bpd.erase(bpd.begin() + idx);
        for (auto& r : bpd) r.erase(r.begin() + idx);
    }

    void add(IndividualCARP ind, int R, int mu_min = 20, int mu_gen = 30) {
        int P = static_cast<int>(inds.size());
        std::vector<double> d_new(P + 1, 0.0);
        for (int i = 0; i < P; ++i) {
            double dij = bpd_carp(inds[i], ind, R);
            if (inds[i].cost == ind.cost && inds[i].cap_ex == ind.cap_ex && dij < 1e-4) return;
            d_new[i] = dij;
        }
        for (int i = 0; i < P; ++i) bpd[i].push_back(d_new[i]);
        bpd.push_back(std::move(d_new));
        inds.push_back(std::move(ind));

        if (static_cast<int>(inds.size()) >= mu_min + mu_gen) {
            while (static_cast<int>(inds.size()) > mu_min) {
                recompute_bf();
                int cur_p = static_cast<int>(inds.size());
                std::vector<int> ord(cur_p);
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
                std::vector<uint8_t> is_el(cur_p, 0);
                for (int e = 0; e < std::min(4, cur_p); ++e) is_el[ord[e]] = 1;
                int worst = -1;
                for (int i = 0; i < cur_p; ++i) {
                    if (is_el[i]) continue;
                    if (worst < 0 || inds[i].biased_fitness > inds[worst].biased_fitness) worst = i;
                }
                if (worst < 0) worst = cur_p - 1;
                erase_idx(worst);
            }
        }
        recompute_bf();
    }
};

const IndividualCARP& tournament_carp(const SubPopCARP& pf, const SubPopCARP& pi, XorShift64& rng) {
    int nf = static_cast<int>(pf.inds.size());
    int tot = nf + static_cast<int>(pi.inds.size());
    auto pick = [&](int idx) -> const IndividualCARP& { return (idx < nf) ? pf.inds[idx] : pi.inds[idx - nf]; };
    const auto& a = pick(rng.next_int(tot));
    const auto& b = pick(rng.next_int(tot));
    return (a.biased_fitness <= b.biased_fitness) ? a : b;
}

// Component 5: CARP-SISRs Split-String Ruin + Dual-Orientation Blink-Greedy Recreate SA!
struct SISRsCARP {
    const CARPInstance& inst;
    std::vector<std::vector<int>> routes, cand;
    std::vector<int64_t> r_cost, cand_c;
    std::vector<int> r_load, cand_l;
    std::vector<int> er, ep, absent;
    std::vector<uint8_t> ruined;
    int64_t tot_cost = 0;

    explicit SISRsCARP(const CARPInstance& ins) : inst(ins) {
        er.assign(ins.R, -1);
        ep.assign(ins.R, -1);
        absent.reserve(64);
    }

    void init_from(const std::vector<std::vector<int>>& init_r) {
        routes.clear(); r_cost.clear(); r_load.clear();
        tot_cost = 0;
        for (const auto& rt : init_r) {
            if (rt.empty()) continue;
            int ld = 0;
            int64_t rc = inst.eval_route_cost(rt, ld);
            routes.push_back(rt);
            r_cost.push_back(rc);
            r_load.push_back(ld);
            tot_cost += rc;
        }
    }

    std::vector<std::vector<int>> export_routes() const {
        std::vector<std::vector<int>> out;
        for (const auto& rt : routes) if (!rt.empty()) out.push_back(rt);
        return out;
    }

    bool sa_step(double T, double c_bar, XorShift64& rng, int64_t& moves_cnt) {
        int nr = static_cast<int>(routes.size());
        if (nr == 0) return false;
        std::fill(er.begin(), er.end(), -1);
        cand = routes;
        cand_c = r_cost;
        cand_l = r_load;
        int active_r = 0, sum_len = 0;
        for (int r = 0; r < nr; ++r) {
            int sz = static_cast<int>(routes[r].size());
            if (sz == 0) continue;
            ++active_r;
            sum_len += sz;
            for (int i = 0; i < sz; ++i) {
                int e = inst.t_edge[routes[r][i]];
                er[e] = r; ep[e] = i;
            }
        }
        if (active_r == 0) return false;

        double avg_len = static_cast<double>(sum_len) / active_r;
        double l_max = std::min(10.0, avg_len);
        double k_max = std::min(static_cast<double>(active_r), 4.0 * c_bar / (1.0 + l_max) + 1.0);
        int k_s = std::max(1, static_cast<int>(std::floor(rng.uniform01() * k_max)) + 1);
        if (k_s > active_r) k_s = active_r;

        int64_t cand_tot = tot_cost;
        int e_seed = rng.next_int(inst.R);
        ruined.assign(nr, 0);
        absent.clear();
        int ruined_cnt = 0;
        int n_scan = 1 + static_cast<int>(inst.e_corr[e_seed].size());

        for (int si = 0; si < n_scan && ruined_cnt < k_s; ++si) {
            int e = (si == 0) ? e_seed : inst.e_corr[e_seed][si - 1];
            int r = er[e];
            if (r < 0 || ruined[r]) continue;
            ruined[r] = 1;
            ++ruined_cnt;

            auto& rt = cand[r];
            int sz = static_cast<int>(rt.size());
            int pos = ep[e];
            int l_lim = std::min(sz, std::max(1, static_cast<int>(std::floor(l_max))));
            int l_t = std::max(1, static_cast<int>(std::floor(rng.uniform01() * l_lim)) + 1);
            int lo = std::max(0, pos - l_t + 1);
            int hi = std::min(pos, sz - l_t);
            int st = (hi > lo) ? (lo + rng.next_int(hi - lo + 1)) : lo;
            for (int i = st; i < st + l_t && i < sz; ++i) absent.push_back(inst.t_edge[rt[i]]);
            rt.erase(rt.begin() + st, rt.begin() + std::min(sz, st + l_t));
            cand_tot -= cand_c[r];
            int ld = 0;
            cand_c[r] = inst.eval_route_cost(rt, ld);
            cand_l[r] = ld;
            cand_tot += cand_c[r];
        }

        double ro = rng.uniform01();
        if (ro < 0.45) {
            for (int i = static_cast<int>(absent.size()) - 1; i > 0; --i) std::swap(absent[i], absent[rng.next_int(i + 1)]);
        } else if (ro < 0.75) {
            std::sort(absent.begin(), absent.end(), [&](int a, int b) { return inst.req[a].dem > inst.req[b].dem; });
        } else {
            std::sort(absent.begin(), absent.end(), [&](int a, int b) {
                return std::min(inst.d_dep_to[2 * a], inst.d_dep_to[2 * a + 1]) >
                       std::min(inst.d_dep_to[2 * b], inst.d_dep_to[2 * b + 1]);
            });
        }

        // Strictly-feasible Dual-Orientation Blink-Greedy Recreate (including opening new route!)
        for (int e : absent) {
            int dem = inst.req[e].dem;
            int t0 = 2 * e, t1 = 2 * e + 1;
            int best_r = -1, best_g = 0, best_t = t0;
            int64_t best_dc = INF64;

            // Option 0: open a new solo route
            int64_t s0 = inst.d_dep_to[t0] + inst.t_cost[t0] + inst.d_to_dep[t0];
            int64_t s1 = inst.d_dep_to[t1] + inst.t_cost[t1] + inst.d_to_dep[t1];
            best_dc = std::min(s0, s1);
            best_t = (s0 <= s1) ? t0 : t1;
            best_r = -2; // sentinel for new route

            int cur_nr = static_cast<int>(cand.size());
            for (int r = 0; r < cur_nr; ++r) {
                if (cand[r].empty() || cand_l[r] + dem > inst.Q) continue;
                const auto& rt = cand[r];
                int sz = static_cast<int>(rt.size());
                for (int g = 0; g <= sz; ++g) {
                    int pa = (g == 0) ? -1 : rt[g - 1];
                    int pb = (g == sz) ? -1 : rt[g];
                    int64_t og = (pa < 0) ? inst.d_dep_to[pb] : ((pb < 0) ? inst.d_to_dep[pa] : inst.dist_tt(pa, pb));
                    int64_t a0 = (pa < 0) ? inst.d_dep_to[t0] : inst.dist_tt(pa, t0);
                    int64_t b0 = (pb < 0) ? inst.d_to_dep[t0] : inst.dist_tt(t0, pb);
                    int64_t a1 = (pa < 0) ? inst.d_dep_to[t1] : inst.dist_tt(pa, t1);
                    int64_t b1 = (pb < 0) ? inst.d_to_dep[t1] : inst.dist_tt(t1, pb);
                    int64_t d0 = a0 + inst.t_cost[t0] + b0 - og;
                    int64_t d1 = a1 + inst.t_cost[t1] + b1 - og;
                    int64_t dc = (d0 <= d1) ? d0 : d1;
                    int ct = (d0 <= d1) ? t0 : t1;
                    if (dc < best_dc && rng.uniform01() >= 0.01) {
                        best_dc = dc; best_r = r; best_g = g; best_t = ct;
                    }
                }
            }
            if (best_r == -2) {
                int emp = -1;
                for (int r = 0; r < cur_nr; ++r) if (cand[r].empty()) { emp = r; break; }
                if (emp < 0) {
                    emp = cur_nr;
                    cand.push_back({}); cand_c.push_back(0); cand_l.push_back(0);
                }
                cand[emp].push_back(best_t);
                cand_c[emp] = best_dc;
                cand_l[emp] = dem;
                cand_tot += best_dc;
            } else {
                cand[best_r].insert(cand[best_r].begin() + best_g, best_t);
                cand_c[best_r] += best_dc;
                cand_l[best_r] += dem;
                cand_tot += best_dc;
            }
        }
        ++moves_cnt;

        bool accept = (cand_tot <= tot_cost);
        if (!accept && T > 1e-6) {
            double diff = static_cast<double>(tot_cost - cand_tot) / T;
            if (diff > -18.0 && rng.uniform01() < std::exp(diff)) accept = true;
        }
        if (accept) {
            routes.clear(); r_cost.clear(); r_load.clear();
            for (size_t r = 0; r < cand.size(); ++r) {
                if (!cand[r].empty()) {
                    routes.push_back(std::move(cand[r]));
                    r_cost.push_back(cand_c[r]);
                    r_load.push_back(cand_l[r]);
                }
            }
            tot_cost = cand_tot;
            return true;
        }
        return false;
    }
};

// Built-in Exhaustive Small-CARP (R=6, all subsets & all orientations) + 5,000 Delta Self-Test!
bool run_self_test() {
    CARPInstance inst;
    inst.name = "selftest_carp6";
    inst.V = 6;
    inst.Q = 7;
    inst.depot = 1;
    inst.req = {
        {1, 2, 4, 3},
        {2, 3, 5, 3},
        {3, 4, 3, 3},
        {4, 5, 6, 3},
        {5, 6, 4, 3},
        {2, 5, 7, 4},
    };
    inst.nonreq = {
        {1, 3, 6},
        {1, 6, 5},
        {3, 5, 4},
    };
    inst.R = static_cast<int>(inst.req.size());
    inst.NR = static_cast<int>(inst.nonreq.size());
    inst.build_derived();

    // Exact brute-force global optimum over ALL subsets and ALL 2^k orientations!
    int full = (1 << inst.R) - 1;
    std::vector<int64_t> sub_opt(1 << inst.R, INF64);
    for (int mask = 1; mask <= full; ++mask) {
        int ld = 0;
        std::vector<int> es;
        for (int e = 0; e < inst.R; ++e) if (mask & (1 << e)) { es.push_back(e); ld += inst.req[e].dem; }
        if (ld > inst.Q) continue;
        std::sort(es.begin(), es.end());
        do {
            std::vector<int> rt(es.size());
            for (size_t i = 0; i < es.size(); ++i) rt[i] = 2 * es[i];
            int64_t c = optimal_orient_route(inst, rt);
            if (c < sub_opt[mask]) sub_opt[mask] = c;
        } while (std::next_permutation(es.begin(), es.end()));
    }
    std::vector<int64_t> dp(1 << inst.R, INF64);
    dp[0] = 0;
    for (int mask = 1; mask <= full; ++mask) {
        for (int sub = mask; sub > 0; sub = (sub - 1) & mask) {
            if (sub_opt[sub] < INF64 && dp[mask ^ sub] < INF64) {
                dp[mask] = std::min(dp[mask], dp[mask ^ sub] + sub_opt[sub]);
            }
        }
    }
    int64_t exact_opt = dp[full];

    // 5,000+ orientation/deadhead delta verifications!
    XorShift64 rng(12345);
    LocalSearchCARP ls(inst);
    int64_t mv = 0, max_drift = 0, best_pr = INF64;
    std::vector<int> all_e(inst.R);
    std::iota(all_e.begin(), all_e.end(), 0);
    for (int t = 0; t < 1000; ++t) {
        for (int i = inst.R - 1; i > 0; --i) std::swap(all_e[i], all_e[rng.next_int(i + 1)]);
        auto rts = split_ulusoy_orient(inst, all_e, 15.0, false, false, nullptr);
        ls.load_routes(rts);
        ls.run(20.0, false, true, true, rng, mv);
        for (int r = 0; r < static_cast<int>(ls.routes.size()); ++r) {
            int ld = 0;
            int64_t ec = inst.eval_route_cost(ls.routes[r], ld);
            max_drift = std::max(max_drift, std::llabs(ls.r_cost[r] - ec));
            max_drift = std::max(max_drift, static_cast<int64_t>(std::abs(ls.r_load[r] - ld)));
        }
        int64_t vc = 0; int vnr = 0;
        if (inst.verify_solution(ls.export_routes(), vc, vnr)) best_pr = std::min(best_pr, vc);
    }

    bool pass = (max_drift == 0) && (best_pr == exact_opt) && (inst.lb_self <= exact_opt);
    std::cout << (pass ? "SELF-TEST PASS: " : "SELF-TEST FAIL: ")
              << "R=6 exact=" << exact_opt << " prism=" << best_pr
              << " lb_self=" << inst.lb_self << " moves=" << mv
              << " max_delta_drift=" << max_drift << "\n";
    return pass;
}

void write_carp_sol(const std::string& path, const CARPInstance& inst, const std::vector<std::vector<int>>& routes, int64_t cost) {
    std::ofstream fout(path);
    int idx = 0;
    for (const auto& rt : routes) {
        if (rt.empty()) continue;
        ++idx;
        fout << "Route #" << idx << ":";
        for (int t : rt) {
            int eid = inst.t_edge[t] + 1;
            fout << " " << eid << "(" << inst.t_head[t] << "->" << inst.t_tail[t] << ")";
        }
        fout << "\n";
    }
    fout << "Cost " << cost << "\n";
}

} // namespace bwcarp

int main(int argc, char** argv) {
    using namespace bwcarp;

    std::string file_path, mode = "prism", out_sol;
    double time_limit = 2.0;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-sol" && i + 1 < argc) out_sol = argv[++i];
        else if (a == "--self-test") self_test = true;
    }

    if (self_test) return run_self_test() ? 0 : 1;

    #ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    #endif

    CARPInstance inst;
    if (!inst.load_carplib(file_path)) {
        std::cerr << "Failed to load CARP file: " << file_path << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    std::vector<std::vector<int>> best_routes;
    int64_t best_cost = INF64;
    int best_nr = 0;
    int64_t total_moves = 0, total_iters = 0;

    auto try_commit = [&](const std::vector<std::vector<int>>& rts) {
        int64_t vc = 0; int vnr = 0;
        if (inst.verify_solution(rts, vc, vnr)) {
            #pragma omp critical(carp_best)
            {
                if (vc < best_cost) {
                    best_cost = vc;
                    best_nr = vnr;
                    best_routes = rts;
                }
            }
        }
    };

    // Deterministic 5-rule Path-Scanning initial seed
    auto ps_init = best_path_scanning(inst);
    try_commit(ps_init);

    double avg_e = std::max(1.0, static_cast<double>(best_cost) / std::max(1, inst.R));
    double avg_q = std::max(1.0, static_cast<double>(inst.total_demand) / std::max(1, inst.R));
    double init_pc = std::max(1.0, std::min(300.0, 0.8 * avg_e / avg_q));

    if (mode == "path_scan") {
        // Ablation 0: Pure 5-rule Path-Scanning constructive baseline
    } else if (mode == "ulusoy_nols") {
        // Ablation 1: Randomized Giant-Tour + Exact Dual-Orientation Ulusoy Split (NO Local Search, NO HGS!)
        XorShift64 rng(seed);
        std::vector<int> perm(inst.R);
        std::iota(perm.begin(), perm.end(), 0);
        int64_t my_it = 0;
        while (std::chrono::steady_clock::now() < deadline) {
            if (my_it % 3 == 0) {
                auto ps = best_path_scanning(inst, &rng);
                std::vector<int> gt;
                for (const auto& rt : ps) for (int t : rt) gt.push_back(inst.t_edge[t]);
                auto sp_r = split_ulusoy_orient(inst, gt, init_pc * 10.0, true, false, nullptr);
                try_commit(sp_r);
            } else {
                for (int i = inst.R - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_int(i + 1)]);
                auto sp_r = split_ulusoy_orient(inst, perm, init_pc * 10.0, true, false, nullptr);
                try_commit(sp_r);
            }
            ++my_it;
        }
        total_iters = my_it;
    } else {
        // Both "hgs_noms_noflip" (Ablation 2) AND "prism" (FULL BW-CARP-PRISM)!
        bool is_prism = (mode != "hgs_noms_noflip");
        int n_threads = std::max(1, threads);

        std::vector<std::pair<int64_t, std::vector<std::vector<int>>>> elite_pool;
        auto push_elite = [&](const std::vector<std::vector<int>>& rts, int64_t c) {
            #pragma omp critical(carp_elites)
            {
                bool dup = false;
                for (const auto& kv : elite_pool) if (kv.first == c) { dup = true; break; }
                if (!dup) {
                    elite_pool.push_back({c, rts});
                    std::sort(elite_pool.begin(), elite_pool.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    if (elite_pool.size() > 32) elite_pool.resize(32);
                }
            }
        };
        if (!best_routes.empty()) push_elite(best_routes, best_cost);

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            LocalSearchCARP ws(inst);
            int64_t my_mv = 0, my_it = 0;

            bool is_sisrs_isl = is_prism && (n_threads > 1) && (tid >= std::max(1, (3 * n_threads) / 4));
            if (is_sisrs_isl) {
                SISRsCARP sws(inst);
                std::vector<std::vector<int>> init_r;
                #pragma omp critical(carp_best)
                { init_r = best_routes; }
                ws.load_routes(init_r);
                ws.run(init_pc * 20.0, true, true, true, rng, my_mv);
                auto ex0 = ws.export_routes();
                try_commit(ex0);
                sws.init_from(ex0);

                int64_t loc_best_c = sws.tot_cost;
                auto loc_best_r = sws.export_routes();
                double avg_c = std::max(1.0, static_cast<double>(loc_best_c) / std::max(1, inst.R));
                const double t0_mult[4] = {0.50, 1.00, 1.60, 2.30};
                const double cb_sched[4] = {8.0, 11.0, 14.0, 18.0};
                double T0 = std::max(1.0, t0_mult[tid % 4] * avg_c);
                double T1 = std::max(0.01, 0.015 * avg_c);
                double c_bar = cb_sched[tid % 4];
                double T = T0;
                int step = 0, no_imp = 0, last_pol = -100;

                while (true) {
                    if ((step & 63) == 0) {
                        auto now = std::chrono::steady_clock::now();
                        if (now >= deadline || best_cost <= inst.lb_self) break;
                        double frac = std::min(1.0, std::chrono::duration<double>(now - t0).count() / std::max(0.05, time_limit));
                        T = T0 * std::pow(T1 / T0, frac);
                        if (no_imp >= 2500) {
                            std::vector<std::vector<int>> gb;
                            int64_t gc = INF64;
                            #pragma omp critical(carp_best)
                            { gb = best_routes; gc = best_cost; }
                            if (!gb.empty() && gc < loc_best_c) {
                                loc_best_c = gc; loc_best_r = gb;
                                sws.init_from(gb);
                            } else if (!loc_best_r.empty()) {
                                sws.init_from(loc_best_r);
                            }
                            no_imp = 0;
                        }
                    }
                    ++step; ++my_it; ++no_imp;
                    if (sws.sa_step(T, c_bar, rng, my_mv)) {
                        bool is_new = (sws.tot_cost < loc_best_c);
                        bool is_near = (!is_new && (step - last_pol >= 90) && sws.tot_cost < static_cast<int64_t>(loc_best_c * 1.008));
                        if (is_new || is_near) {
                            last_pol = step;
                            ws.load_routes(sws.export_routes());
                            ws.run(init_pc * 40.0, true, true, true, rng, my_mv);
                            auto pol = ws.export_routes();
                            int64_t vc = 0; int vnr = 0;
                            if (inst.verify_solution(pol, vc, vnr) && vc < loc_best_c) {
                                loc_best_c = vc; loc_best_r = pol;
                                sws.init_from(pol);
                                no_imp = 0;
                                try_commit(pol);
                                push_elite(pol, vc);
                            }
                        }
                    }
                }
            } else {
            SubPopCARP pf, pi;
            double pc = init_pc * (0.6 + 0.25 * (tid % 4));
            int64_t isl_best = INF64;
            int no_imp_gen = 0;

            auto educate = [&](std::vector<std::vector<int>> rts, bool& wf) {
                ws.load_routes(rts);
                ws.run(pc, false, is_prism, is_prism, rng, my_mv);
                IndividualCARP ind;
                ind.routes = ws.export_routes();
                ind.finalize(inst, pc);
                wf = ind.is_feasible();
                if (wf) {
                    if (ind.cost < isl_best) { isl_best = ind.cost; no_imp_gen = 0; }
                    try_commit(ind.routes);
                    if (is_prism) push_elite(ind.routes, ind.cost);
                    pf.add(std::move(ind), inst.R);
                } else {
                    pi.add(ind, inst.R);
                    if (static_cast<int>(pf.inds.size()) < 16 || rng.uniform01() < 0.65) {
                        ws.activate_infeasible();
                        ws.run(pc * 10.0, false, is_prism, false, rng, my_mv);
                        if (!ws.is_all_feasible()) {
                            ws.activate_infeasible();
                            ws.run(pc * 100.0, false, is_prism, is_prism, rng, my_mv);
                        }
                        IndividualCARP rep;
                        rep.routes = ws.export_routes();
                        rep.finalize(inst, pc);
                        if (rep.is_feasible()) {
                            if (rep.cost < isl_best) { isl_best = rep.cost; no_imp_gen = 0; }
                            try_commit(rep.routes);
                            if (is_prism) push_elite(rep.routes, rep.cost);
                            pf.add(std::move(rep), inst.R);
                        }
                    }
                }
            };

            auto make_random_seed = [&]() -> std::vector<std::vector<int>> {
                if (rng.uniform01() < 0.55) {
                    return best_path_scanning(inst, &rng);
                }
                std::vector<int> perm(inst.R);
                std::iota(perm.begin(), perm.end(), 0);
                for (int i = inst.R - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_int(i + 1)]);
                if (!is_prism) {
                    std::vector<int> ftasks(inst.R);
                    for (int i = 0; i < inst.R; ++i) ftasks[i] = 2 * perm[i] + rng.next_int(2);
                    return split_ulusoy_orient(inst, perm, pc, false, true, &ftasks);
                }
                return split_ulusoy_orient(inst, perm, pc, false, false, nullptr);
            };

            auto seed_pop = [&](int n_seed) {
                for (int k = 0; k < n_seed && std::chrono::steady_clock::now() < deadline; ++k) {
                    bool wf = false;
                    educate((k == 0 && !ps_init.empty()) ? ps_init : make_random_seed(), wf);
                    ++my_it;
                }
            };
            seed_pop(18);

            int fw = 0, wt = 0;
            SISRsCARP sws_1t(inst);
            int64_t sync_c = best_cost;
            if (is_prism && n_threads == 1 && !best_routes.empty()) sws_1t.init_from(best_routes);

            while (std::chrono::steady_clock::now() < deadline && (pf.inds.size() + pi.inds.size()) >= 2) {
                if (best_cost <= inst.lb_self) break;
                if (is_prism && n_threads == 1 && !best_routes.empty()) {
                    if (best_cost < sync_c) { sws_1t.init_from(best_routes); sync_c = best_cost; }
                    double frac = std::min(1.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / std::max(0.05, time_limit));
                    double avg_c1 = std::max(1.0, static_cast<double>(best_cost) / std::max(1, inst.R));
                    double t0_1 = std::max(1.0, 0.90 * avg_c1);
                    double t1_1 = std::max(0.01, 0.015 * avg_c1);
                    double T = t0_1 * std::pow(t1_1 / t0_1, frac);
                    bool beat = false;
                    for (int sb = 0; sb < 220; ++sb) {
                        if ((sb & 31) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                        if (sws_1t.sa_step(T, 10.0, rng, my_mv) && sws_1t.tot_cost < best_cost) {
                            try_commit(sws_1t.export_routes());
                            sync_c = best_cost;
                            beat = true;
                        }
                    }
                    if (beat && std::chrono::steady_clock::now() < deadline) {
                        bool wf_b = false;
                        educate(best_routes, wf_b);
                        sync_c = best_cost;
                    }
                }
                const auto& p1 = tournament_carp(pf, pi, rng);
                const auto& p2 = tournament_carp(pf, pi, rng);
                bool wf = false;
                double op = rng.uniform01();
                if (!is_prism || op < 0.65) {
                    auto cr = crossover_ox_carp(inst, p1, p2, pc, !is_prism, rng);
                    educate(std::move(cr), wf);
                } else if (op < 0.90) {
                    auto cr = crossover_srex_carp(inst, p1, p2, pc, rng);
                    educate(std::move(cr), wf);
                } else {
                    // MAENS Perturbed Merge-Split Mutation on an elite parent!
                    const auto& base = (!pf.inds.empty()) ? pf.inds[rng.next_int(static_cast<int>(pf.inds.size()))] : p1;
                    ws.load_routes(base.routes);
                    // Randomly merge-split 3-4 routes via randomized path-scanning
                    int nr = static_cast<int>(ws.routes.size());
                    if (nr >= 2) {
                        int k_m = std::min(nr, 2 + rng.next_int(3));
                        std::vector<int> idx(nr);
                        std::iota(idx.begin(), idx.end(), 0);
                        for (int i = nr - 1; i > 0; --i) std::swap(idx[i], idx[rng.next_int(i + 1)]);
                        std::vector<int> sub_e;
                        for (int j = 0; j < k_m; ++j) {
                            for (int t : ws.routes[idx[j]]) sub_e.push_back(inst.t_edge[t]);
                            ws.routes[idx[j]].clear();
                        }
                        auto rep_r = path_scanning_rule(inst, sub_e, 5, &rng);
                        auto cur_r = ws.export_routes();
                        for (auto& rr : rep_r) cur_r.push_back(std::move(rr));
                        educate(std::move(cur_r), wf);
                    } else {
                        educate(crossover_ox_carp(inst, p1, p2, pc, false, rng), wf);
                    }
                }
                ++my_it; ++wt; ++no_imp_gen;
                if (wf) ++fw;
                if (wt >= 40) {
                    double f = static_cast<double>(fw) / wt;
                    if (f < 0.16) pc = std::min(pc * 1.25, 100000.0);
                    else if (f > 0.30) pc = std::max(pc * 0.85, 0.25);
                    for (auto& ind : pi.inds) ind.pen_cost = static_cast<double>(ind.cost) + pc * static_cast<double>(ind.cap_ex);
                    pi.recompute_bf();
                    fw = 0; wt = 0;
                }
                // Diversification restart (Vidal 2017)
                if (no_imp_gen >= 280) {
                    while (pf.inds.size() > 6) pf.erase_idx(static_cast<int>(pf.inds.size()) - 1);
                    while (pi.inds.size() > 6) pi.erase_idx(static_cast<int>(pi.inds.size()) - 1);
                    seed_pop(12);
                    no_imp_gen = 0;
                }
                if (is_prism && n_threads > 1 && (my_it % 15 == 0)) {
                    std::vector<std::vector<int>> mig_r;
                    #pragma omp critical(carp_elites)
                    {
                        if (!elite_pool.empty()) mig_r = elite_pool[rng.next_int(static_cast<int>(elite_pool.size()))].second;
                    }
                    if (!mig_r.empty()) {
                        IndividualCARP mig;
                        mig.routes = std::move(mig_r);
                        mig.finalize(inst, pc);
                        pf.add(std::move(mig), inst.R);
                    }
                }
            }
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }

        // Endgame Multi-Island Elite-Pool SREX + MAENS Merge-Split Polish!
        if (is_prism && n_threads > 1 && elite_pool.size() >= 2 && best_cost > inst.lb_self) {
            XorShift64 erng(seed ^ 0x517cc1b727220a95ULL);
            LocalSearchCARP ews(inst);
            int64_t emv = 0;
            std::vector<IndividualCARP> ep;
            for (const auto& kv : elite_pool) {
                IndividualCARP ind;
                ind.routes = kv.second;
                ind.finalize(inst, init_pc * 20.0);
                if (ind.is_feasible()) ep.push_back(std::move(ind));
            }
            int np = static_cast<int>(ep.size());
            if (np >= 2) {
                for (int ri = 0; ri < std::min(40, np * 3); ++ri) {
                    int i1 = (ri % 2 == 0) ? 0 : erng.next_int(np);
                    int i2 = erng.next_int(np);
                    if (i2 == i1) i2 = (i1 + 1) % np;
                    auto cr = crossover_srex_carp(inst, ep[i1], ep[i2], init_pc * 20.0, erng);
                    ews.load_routes(cr);
                    ews.run(init_pc * 40.0, true, true, true, erng, emv);
                    try_commit(ews.export_routes());
                }
            }
            total_moves += emv;
        }
    }

    int64_t v_cost = 0; int v_nr = 0;
    if (!inst.verify_solution(best_routes, v_cost, v_nr) || v_cost != best_cost) {
        std::cerr << "INTERNAL ERROR: invalid CARP solution on " << inst.name << "\n";
        return 2;
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_sol.empty()) write_carp_sol(out_sol, inst, best_routes, v_cost);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"n_vertices\":" << inst.V
              << ",\"n_req\":" << inst.R
              << ",\"cost\":" << v_cost
              << ",\"lb_self\":" << inst.lb_self
              << ",\"n_routes\":" << v_nr
              << ",\"moves\":" << total_moves
              << ",\"iters\":" << total_iters
              << ",\"elapsed\":" << elapsed_s
              << "}\n";
    return 0;
}
