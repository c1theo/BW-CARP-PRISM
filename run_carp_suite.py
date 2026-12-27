#!/usr/bin/env python3
"""
Parallel benchmark runner + immediate independent zero-trust .carp.sol verification for
BW-CARP-PRISM across ALL 81 official CARPLIB benchmarks (gdb [23] + val [34] + egl [24]).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from verify_carp import parse_carp_dat, parse_carp_sol, verify_carp_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_carp_prism.exe" if platform.system().lower().startswith("win") else "bw_carp_prism")


def run_one(meta: Dict, mode: str, time_limit: float, threads: int, seed: int, sol_dir: Path) -> Dict:
    exe = _exe()
    inst_path = DATA_DIR / meta["file"]
    sol_path = sol_dir / mode / f"{meta['name']}.carp.sol"
    sol_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--file", str(inst_path),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-sol", str(sol_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Solver failed on {meta['name']}/{mode}: {proc.stderr}\n{proc.stdout}")

    json_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    out = json.loads(json_lines[-1])

    inst = parse_carp_dat(inst_path)
    routes, claimed_cost = parse_carp_sol(sol_path)
    ver = verify_carp_solution(inst, routes, claimed_cost=int(out["cost"]))
    if not ver["valid"] or claimed_cost is None or int(claimed_cost) != int(out["cost"]):
        raise AssertionError(f"VERIFICATION FAILED on {meta['name']}/{mode}: {ver['errors'][:5]}")

    bks = int(meta["bks"])
    lb = int(meta["lb"])
    cost = int(ver["verified_cost"])
    gap_pct = 100.0 * (cost - bks) / bks
    lb_gap_pct = 100.0 * (cost - lb) / lb

    return {
        "name": meta["name"],
        "suite": meta["suite"],
        "n_vertices": int(meta["n_vertices"]),
        "n_req": int(meta["n_req"]),
        "n_nonreq": int(meta["n_nonreq"]),
        "capacity": int(meta["capacity"]),
        "lb": lb,
        "bks": bks,
        "is_closed_opt": bool(meta["is_closed_opt"]),
        "mode": mode,
        "time_limit": time_limit,
        "threads": threads,
        "seed": seed,
        "cost": cost,
        "service_cost": int(ver["verified_service"]),
        "deadhead_cost": int(ver["verified_deadhead"]),
        "lb_self": int(out["lb_self"]),
        "n_routes": int(ver["verified_routes"]),
        "gap_pct": round(gap_pct, 5),
        "lb_gap_pct": round(lb_gap_pct, 5),
        "exact_bks": (cost <= bks),
        "proved_opt": (cost == lb),
        "moves": int(out["moves"]),
        "iters": int(out["iters"]),
        "elapsed": float(out["elapsed"]),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="", help="Optional comma-separated subset of instance names")
    ap.add_argument("--modes", default="path_scan,ulusoy_nols,hgs_noms_noflip,prism")
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--scale-val-time", type=float, default=0.0, help="If >0, override time for VAL suite")
    ap.add_argument("--scale-egl-time", type=float, default=0.0, help="If >0, override time for EGL suite")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sol-dir", default="sols_ablation")
    ap.add_argument("--out", default="results/ablation_81.json")
    args = ap.parse_args()

    reg = json.loads((DATA_DIR / "carp_81_registry.json").read_text(encoding="utf-8"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.instances.strip():
        want = [x.strip() for x in args.instances.split(",") if x.strip()]
        insts = [reg[w] for w in want]
    else:
        insts = list(reg.values())

    def t_for(meta: Dict) -> float:
        if args.scale_egl_time > 0.0 and meta["suite"] == "EGL":
            return args.scale_egl_time
        if args.scale_val_time > 0.0 and meta["suite"] == "VAL":
            return args.scale_val_time
        return args.time

    jobs = [(m, mode, t_for(m)) for m in insts for mode in modes]
    print(f"[carp] n_inst={len(insts)} modes={modes} time={args.time}s val={args.scale_val_time}s egl={args.scale_egl_time}s threads={args.threads} workers={args.workers} total_jobs={len(jobs)}", flush=True)

    sol_dir = RESULTS_DIR / args.sol_dir
    rows: List[Dict] = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, meta, mode, tl, args.threads, args.seed, sol_dir) for meta, mode, tl in jobs]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 27 == 0 or done == len(jobs):
                print(f"  [carp] {done}/{len(jobs)} verified ({time.time() - t0:.1f}s)", flush=True)

    order_map = {k: i for i, k in enumerate(reg.keys())}
    rows.sort(key=lambda r: (order_map[r["name"]], r["mode"]))
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[carp] Saved {len(rows)} rows to {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
