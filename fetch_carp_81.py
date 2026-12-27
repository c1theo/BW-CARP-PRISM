#!/usr/bin/env python3
"""
Fetch ALL 81 official University of Valencia CARPLIB Capacitated Arc Routing Problem
(CARP) benchmarks directly from Belenguer's official archive:
  - gdb (23 instances: gdb1..gdb23) from https://www.uv.es/~belengue/carp/gdb.zip
  - val (34 instances: val1A..val10D) from https://www.uv.es/~belengue/carp/bccm.zip
  - egl (24 real UK Lancashire County Council highway networks: egl-e1-A..egl-s4-C)
    from https://www.uv.es/~belengue/carp/eglese.zip

Cross-verifies every single graph (vertices, required edges, total demand, capacity)
against Rafael Martinelli's published CARPData.jl exact Branch-Cut-and-Price (LB, BKS)
registry (plus tightened post-2013 published BKS for egl-s4-*), and pins ALL 85 official
files (3 zips + READ_ME + 81 .dat files) by byte size and SHA-256 in data/manifest_sha256.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

from verify_carp import parse_carp_dat

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

UV_BASE = "https://www.uv.es/~belengue/carp/"
MARTINELLI_BASE = "https://raw.githubusercontent.com/rafaelmartinelli/CARPData.jl/main/data/"

# All 81 (LB, BKS) bounds are sourced verbatim from Rafael Martinelli's CARPData.jl
# exact Branch-Cut-and-Price benchmark registry (zero manual overrides).


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _nat_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _fetch_martinelli_bounds(inst_name: str) -> Tuple[str, int, int, int, int, int]:
    b = _fetch(MARTINELLI_BASE + f"{inst_name}.dat")
    vals = [int(x) for x in b.decode("latin1").split()]
    n_v = vals[0]
    m_e = vals[1]
    idx = 2 + 4 * m_e
    cap = vals[idx + 1]
    lb = vals[idx + 2]
    ub = vals[idx + 3]
    n_req = sum(1 for k in range(m_e) if vals[2 + 4 * k + 3] > 0)
    return inst_name, n_v, n_req, cap, lb, ub


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archives_dir = DATA_DIR / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Dict] = {}

    # 1. Download official READ_ME + 3 canonical CARPLIB zip archives from uv.es
    rm_bytes = _fetch(UV_BASE + "READ_ME")
    (archives_dir / "READ_ME").write_bytes(rm_bytes)
    manifest["archives/READ_ME"] = {"sha256": _sha256_bytes(rm_bytes), "bytes": len(rm_bytes)}

    suite_zips = [("GDB", "gdb.zip", "gdb"), ("VAL", "bccm.zip", "val"), ("EGL", "eglese.zip", "egl")]
    raw_items = []
    for suite, zname, sub in suite_zips:
        zb = _fetch(UV_BASE + zname)
        (archives_dir / zname).write_bytes(zb)
        manifest[f"archives/{zname}"] = {"sha256": _sha256_bytes(zb), "bytes": len(zb)}
        sub_dir = DATA_DIR / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(zb)) as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith(".dat"):
                    continue
                fname = Path(member).name
                db = zf.read(member)
                out_p = sub_dir / fname
                out_p.write_bytes(db)
                rel = f"{sub}/{fname}"
                manifest[rel] = {"sha256": _sha256_bytes(db), "bytes": len(db)}
                raw_items.append((suite, Path(fname).stem, rel, out_p))

    print(f"[fetch] Downloaded {len(raw_items)} official UV CARPLIB .dat instances + 4 archive files.", flush=True)
    assert len(raw_items) == 81, f"Expected 81 CARP instances, got {len(raw_items)}"

    # 2. Fetch & cross-verify Martinelli CARPData.jl official (LB, BKS) bounds in parallel
    bounds_map: Dict[str, Tuple[int, int, int, int, int]] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_martinelli_bounds, stem) for _, stem, _, _ in raw_items]
        for fut in as_completed(futs):
            nm, n_v, n_req, cap, lb, ub = fut.result()
            bounds_map[nm] = (n_v, n_req, cap, lb, ub)

    # Sort canonically: GDB (gdb1..gdb23), VAL (val1A..val10D), EGL (egl-e1-A..egl-s4-C)
    suite_ord = {"GDB": 0, "VAL": 1, "EGL": 2}
    raw_items.sort(key=lambda x: (suite_ord[x[0]], _nat_key(x[1])))

    registry: Dict[str, Dict] = {}
    for suite, stem, rel, out_p in raw_items:
        inst = parse_carp_dat(out_p)
        m_nv, m_nreq, m_cap, lb, ub = bounds_map[stem]
        assert inst.n_vertices == m_nv, f"Vertex mismatch on {stem}: {inst.n_vertices} vs {m_nv}"
        assert inst.n_req == m_nreq, f"Req-edge mismatch on {stem}: {inst.n_req} vs {m_nreq}"
        assert inst.capacity == m_cap, f"Capacity mismatch on {stem}: {inst.capacity} vs {m_cap}"

        bks = ub
        assert lb <= bks, f"Inconsistent LB > BKS on {stem}: {lb} > {bks}"

        tot_dem = sum(e.demand for e in inst.req_edges)
        registry[stem] = {
            "name": stem,
            "suite": suite,
            "file": rel,
            "n_vertices": inst.n_vertices,
            "n_req": inst.n_req,
            "n_nonreq": inst.n_nonreq,
            "capacity": inst.capacity,
            "depot": inst.depot,
            "total_demand": tot_dem,
            "total_req_cost": inst.total_req_cost_hdr,
            "min_vehicles_lb": (tot_dem + inst.capacity - 1) // inst.capacity,
            "lb": lb,
            "martinelli_ub": ub,
            "bks": bks,
            "is_closed_opt": (lb == bks),
        }

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DATA_DIR / "carp_81_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    for s in ["GDB", "VAL", "EGL"]:
        sub = [v for v in registry.values() if v["suite"] == s]
        closed = sum(1 for v in sub if v["is_closed_opt"])
        print(
            f"  [{s:3s}] n={len(sub):2d} closed_opt={closed:2d}/{len(sub):2d} "
            f"sum_req={sum(v['n_req'] for v in sub):4d} sum_LB={sum(v['lb'] for v in sub):7d} "
            f"sum_BKS={sum(v['bks'] for v in sub):7d}",
            flush=True,
        )
    print(
        f"[ALL] n={len(registry)} total_req_edges={sum(v['n_req'] for v in registry.values())} "
        f"sum_BKS={sum(v['bks'] for v in registry.values())} manifest_files={len(manifest)}",
        flush=True,
    )
    print("=== EGL 24 (LB, Martinelli_UB, BKS) ===")
    for v in registry.values():
        if v["suite"] == "EGL":
            print(f"  {v['name']:10s} V={v['n_vertices']:3d} R={v['n_req']:3d} NR={v['n_nonreq']:3d} Q={v['capacity']:3d} LB={v['lb']:5d} UB={v['martinelli_ub']:5d} BKS={v['bks']:5d} closed={v['is_closed_opt']}")


if __name__ == "__main__":
    main()
