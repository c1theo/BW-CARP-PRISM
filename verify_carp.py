#!/usr/bin/env python3
"""
Independent Zero-Trust Verifier for Official University of Valencia CARPLIB
Capacitated Arc Routing Problem (CARP) Benchmarks (gdb [23] + val [34] + egl [24] = 81).

Exact CARP Specification (Golden et al. 1983, Benavent et al. 1992, Belenguer & Benavent 2003):
  - Undirected connected graph G = (V, E) with |V| vertices (1..V), depot vertex d0 (DEPOSITO).
  - Required edges R (LISTA_ARISTAS_REQ): each edge e_id in 1..R connects {u, v} with
    positive integer demand q > 0 and integer cost c >= 0 (both serving and deadheading).
  - Non-required edges NR (LISTA_ARISTAS_NOREQ): each connects {u, v} with demand 0 and
    integer traversing (deadheading) cost c >= 0.
  - All-pairs shortest-path deadheading distance sp[a][b] computed over ALL edges (R union NR)
    using exact integer Dijkstra (0 floating-point drift!).
  - A route is a sequence of oriented required-edge tasks [(e_id, u_from, v_to), ...]:
      * Every required edge e_id in 1..R is serviced EXACTLY ONCE across all routes,
        in either orientation (u -> v) or (v -> u).
      * For each route, sum(q[e]) <= Q (CAPACIDAD).
      * Route cost = sp[d0][u_1] + sum_k (c[e_k] + sp[v_k][u_{k+1}]) + sp[v_last][d0].
  - Objective minimized: exact integer sum of route costs (service + deadheading).
"""

from __future__ import annotations

import heapq
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class ReqEdge:
    eid: int     # 1-indexed required edge id (1..n_req)
    u: int       # endpoint 1 (1..n_vertices)
    v: int       # endpoint 2 (1..n_vertices)
    cost: int    # serving & traversing cost
    demand: int  # positive integer demand


@dataclass
class CARPInstance:
    name: str
    n_vertices: int
    n_req: int
    n_nonreq: int
    min_vehicles_hdr: int
    capacity: int
    depot: int
    total_req_cost_hdr: int
    req_edges: List[ReqEdge]                  # len = n_req, 0-indexed (eid = i + 1)
    nonreq_edges: List[Tuple[int, int, int]]  # (u, v, cost)
    sp: List[List[int]]                       # (n_vertices+1) x (n_vertices+1) exact shortest path


def _compute_apsp(n_v: int, edges: List[Tuple[int, int, int]]) -> List[List[int]]:
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n_v + 1)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    INF = 10**15
    sp: List[List[int]] = [[INF] * (n_v + 1) for _ in range(n_v + 1)]
    for src in range(1, n_v + 1):
        dist = sp[src]
        dist[src] = 0
        pq = [(0, src)]
        while pq:
            d, x = heapq.heappop(pq)
            if d != dist[x]:
                continue
            for y, w in adj[x]:
                nd = d + w
                if nd < dist[y]:
                    dist[y] = nd
                    heapq.heappush(pq, (nd, y))
    return sp


def parse_carp_dat(path: Path) -> CARPInstance:
    lines = [ln.strip() for ln in path.read_text(encoding="latin1", errors="replace").splitlines() if ln.strip()]
    name = path.stem
    n_v = n_req = n_nr = veh = cap = tot_req = 0
    depot = 1
    req_edges: List[ReqEdge] = []
    nonreq_edges: List[Tuple[int, int, int]] = []
    section = "HDR"

    re_req = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s+coste\s+(\d+)\s+demanda\s+(\d+)", flags=re.I)
    re_nr = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s+coste\s+(\d+)", flags=re.I)

    for ln in lines:
        up = ln.upper()
        if up.startswith("NOMBRE"):
            name = ln.split(":", 1)[1].strip()
        elif up.startswith("VERTICES"):
            n_v = int(ln.split(":", 1)[1].strip())
        elif up.startswith("ARISTAS_REQ"):
            n_req = int(ln.split(":", 1)[1].strip())
        elif up.startswith("ARISTAS_NOREQ"):
            n_nr = int(ln.split(":", 1)[1].strip())
        elif up.startswith("VEHICULOS"):
            veh = int(ln.split(":", 1)[1].strip())
        elif up.startswith("CAPACIDAD"):
            cap = int(ln.split(":", 1)[1].strip())
        elif up.startswith("COSTE_TOTAL_REQ"):
            tot_req = int(ln.split(":", 1)[1].strip())
        elif up.startswith("DEPOSITO"):
            depot = int(ln.split(":", 1)[1].strip())
            section = "DONE"
        elif up.startswith("LISTA_ARISTAS_REQ"):
            section = "REQ"
        elif up.startswith("LISTA_ARISTAS_NOREQ"):
            section = "NOREQ"
        elif section == "REQ":
            m = re_req.search(ln)
            if m:
                u, v, c, q = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
                req_edges.append(ReqEdge(eid=len(req_edges) + 1, u=u, v=v, cost=c, demand=q))
        elif section == "NOREQ":
            m = re_nr.search(ln)
            if m:
                u, v, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
                nonreq_edges.append((u, v, c))

    if len(req_edges) != n_req:
        raise ValueError(f"{path}: expected {n_req} required edges, parsed {len(req_edges)}")
    if len(nonreq_edges) != n_nr:
        raise ValueError(f"{path}: expected {n_nr} non-required edges, parsed {len(nonreq_edges)}")
    actual_req_cost = sum(e.cost for e in req_edges)

    all_edges = [(e.u, e.v, e.cost) for e in req_edges] + list(nonreq_edges)
    sp = _compute_apsp(n_v, all_edges)
    return CARPInstance(
        name=name,
        n_vertices=n_v,
        n_req=n_req,
        n_nonreq=n_nr,
        min_vehicles_hdr=veh,
        capacity=cap,
        depot=depot,
        total_req_cost_hdr=actual_req_cost,
        req_edges=req_edges,
        nonreq_edges=nonreq_edges,
        sp=sp,
    )


def parse_carp_sol(path: Path) -> Tuple[List[List[Tuple[int, int, int]]], Optional[int]]:
    """
    Parse canonical .carp.sol certificate format:
      Route #k: e1(u1->v1) e2(u2->v2) ...
      Cost <int>
    """
    routes: List[List[Tuple[int, int, int]]] = []
    claimed_cost: Optional[int] = None
    re_tok = re.compile(r"(\d+)\((\d+)->(\d+)\)")
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.lower().startswith("route"):
            body = ln.split(":", 1)[1] if ":" in ln else ""
            tasks = [(int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in re_tok.finditer(body)]
            if tasks:
                routes.append(tasks)
        elif ln.lower().startswith("cost"):
            claimed_cost = int(round(float(ln.split()[1])))
    return routes, claimed_cost


def verify_carp_solution(
    inst: CARPInstance,
    routes: List[List[Tuple[int, int, int]]],
    claimed_cost: Optional[int] = None,
) -> Dict:
    errors: List[str] = []
    served = set()
    total_cost = 0
    total_service = 0
    total_deadhead = 0
    n_routes = 0
    max_load = 0
    INF = 10**14

    for ri, tasks in enumerate(routes):
        if not tasks:
            continue
        n_routes += 1
        load = 0
        cur_v = inst.depot
        r_cost = 0
        for eid, u_from, v_to in tasks:
            if eid < 1 or eid > inst.n_req:
                errors.append(f"Route {ri + 1}: invalid required edge id {eid}")
                continue
            if eid in served:
                errors.append(f"Duplicate service of required edge {eid}")
            served.add(eid)
            e = inst.req_edges[eid - 1]
            if not ((u_from == e.u and v_to == e.v) or (u_from == e.v and v_to == e.u)):
                errors.append(
                    f"Route {ri + 1}: edge {eid} endpoints ({u_from}->{v_to}) != ({e.u},{e.v})"
                )
                continue
            dh = inst.sp[cur_v][u_from]
            if dh >= INF:
                errors.append(f"Route {ri + 1}: disconnected deadhead {cur_v}->{u_from}")
                continue
            r_cost += dh + e.cost
            total_deadhead += dh
            total_service += e.cost
            load += e.demand
            cur_v = v_to
        dh_back = inst.sp[cur_v][inst.depot]
        if dh_back >= INF:
            errors.append(f"Route {ri + 1}: disconnected return {cur_v}->{inst.depot}")
        else:
            r_cost += dh_back
            total_deadhead += dh_back
        if load > inst.capacity:
            errors.append(f"Route {ri + 1}: capacity overload {load} > Q={inst.capacity}")
        max_load = max(max_load, load)
        total_cost += r_cost

    if len(served) != inst.n_req:
        missing = sorted(set(range(1, inst.n_req + 1)) - served)
        errors.append(f"Missing {len(missing)} required edges (first 5: {missing[:5]})")

    if claimed_cost is not None and claimed_cost != total_cost:
        errors.append(f"Claimed cost {claimed_cost} != verified exact cost {total_cost}")

    return {
        "valid": len(errors) == 0,
        "verified_cost": total_cost,
        "verified_service": total_service,
        "verified_deadhead": total_deadhead,
        "verified_routes": n_routes,
        "max_load": max_load,
        "errors": errors,
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: verify_carp.py <instance.dat> <solution.carp.sol>")
        sys.exit(2)
    inst = parse_carp_dat(Path(sys.argv[1]))
    routes, cc = parse_carp_sol(Path(sys.argv[2]))
    res = verify_carp_solution(inst, routes, claimed_cost=cc)
    if res["valid"]:
        print(
            f"VALID {inst.name}: cost={res['verified_cost']} "
            f"(srv={res['verified_service']}, dh={res['verified_deadhead']}) "
            f"routes={res['verified_routes']} max_load={res['max_load']}/{inst.capacity}"
        )
        sys.exit(0)
    print(f"INVALID {inst.name}: {res['errors'][:5]}")
    sys.exit(1)


if __name__ == "__main__":
    main()
