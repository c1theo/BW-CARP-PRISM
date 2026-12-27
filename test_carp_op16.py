#!/usr/bin/env python3
"""
OP-16 Zero-Trust Independent Audit Suite for BW-CARP-PRISM (ALL 81 Official CARPLIB Benchmarks).
6 rigorous tests:
  1. Official 85-file CARPLIB SHA-256 + byte-size integrity & 81-instance registry consistency (LB <= BKS).
  2. 7/7 Hostile negative verifier controls (missing edge, duplicate edge, invalid edge ID,
     wrong endpoint pair, capacity overload > Q, claimed cost tampering -1, empty route set).
  3. Live -Wall -Wextra -Werror compile + built-in exhaustive R=6 --self-test + 4-mode gdb1 smoke.
  4. Independent zero-drift verification of ALL 405/405 persisted .carp.sol certificates (324 ablation + 81 deep).
  5. Exact summary, paired Wilcoxon p-value, and target threshold replay
     (>= 68/81 exact BKS, 23/23 GDB, >= 32/34 VAL, < 0.40% EGL mean gap, < 0.25% overall mean gap).
  6. Generic cleanroom hygiene (zero em/en dashes, zero absolute user paths or scratch paths).
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from verify_carp import parse_carp_dat, parse_carp_sol, verify_carp_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def test_01_official_corpus_sha256_and_registry() -> None:
    man = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "carp_81_registry.json").read_text(encoding="utf-8"))
    assert len(man) == 85, f"Expected 85 pinned CARPLIB files, got {len(man)}"
    assert len(reg) == 81, f"Expected 81 CARP instances, got {len(reg)}"
    for fname, meta in man.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing official file: {fname}"
        assert p.stat().st_size == meta["bytes"], f"Byte-size drift on {fname}"
        assert _sha256(p) == meta["sha256"], f"SHA-256 drift on {fname}"
    for nm, meta in reg.items():
        inst = parse_carp_dat(DATA_DIR / meta["file"])
        assert inst.n_vertices == meta["n_vertices"]
        assert inst.n_req == meta["n_req"]
        assert inst.capacity == meta["capacity"]
        assert meta["lb"] <= meta["bks"]


def test_02_hostile_verifier_negative_controls() -> None:
    inst = parse_carp_dat(DATA_DIR / "egl" / "egl-e1-A.dat")
    sp = RESULTS_DIR / "sols_deep" / "prism" / "egl-e1-A.carp.sol"
    routes, cost = parse_carp_sol(sp)
    assert cost is not None
    base = verify_carp_solution(inst, routes, claimed_cost=cost)
    assert base["valid"], f"Baseline egl-e1-A solution invalid: {base['errors']}"

    # 1. Missing required edge
    r1 = copy.deepcopy(routes)
    r1[0].pop()
    assert not verify_carp_solution(inst, r1)["valid"]

    # 2. Duplicate required edge
    r2 = copy.deepcopy(routes)
    r2[1].append(r2[0][0])
    assert not verify_carp_solution(inst, r2)["valid"]

    # 3. Invalid edge ID (n_req + 1)
    r3 = copy.deepcopy(routes)
    e0, u0, v0 = r3[0][0]
    r3[0][0] = (inst.n_req + 1, u0, v0)
    assert not verify_carp_solution(inst, r3)["valid"]

    # 4. Wrong endpoint orientation (corrupt v0 to another vertex)
    r4 = copy.deepcopy(routes)
    e0, u0, v0 = r4[0][0]
    bad_v = 1 if v0 != 1 and u0 != 1 else (2 if v0 != 2 and u0 != 2 else 3)
    r4[0][0] = (e0, u0, bad_v)
    assert not verify_carp_solution(inst, r4)["valid"]

    # 5. Capacity overload > Q (merge two full routes)
    r5 = copy.deepcopy(routes)
    r5[0] = r5[0] + r5[1]
    r5.pop(1)
    assert not verify_carp_solution(inst, r5)["valid"]

    # 6. Claimed cost tampering (-1)
    assert not verify_carp_solution(inst, routes, claimed_cost=cost - 1)["valid"]

    # 7. Empty route set
    assert not verify_carp_solution(inst, [])["valid"]


def test_03_live_compile_selftest_and_4mode_smoke() -> None:
    exe = ROOT / ("bw_carp_prism.exe" if platform.system().lower().startswith("win") else "bw_carp_prism")
    with tempfile.TemporaryDirectory() as td:
        tmp_exe = Path(td) / exe.name
        comp = subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror",
             str(ROOT / "bw_carp_prism.cpp"), "-o", str(tmp_exe)],
            capture_output=True, text=True,
        )
        assert comp.returncode == 0, f"Compile failed: {comp.stderr}"
        st = subprocess.run([str(tmp_exe), "--self-test"], capture_output=True, text=True)
        assert st.returncode == 0 and "SELF-TEST PASS" in st.stdout and "max_delta_drift=0" in st.stdout, (
            f"Self-test failed: {st.stdout} {st.stderr}"
        )

        inst = parse_carp_dat(DATA_DIR / "gdb" / "gdb1.dat")
        for m in ["path_scan", "ulusoy_nols", "hgs_noms_noflip", "prism"]:
            out_sol = Path(td) / f"gdb1_{m}.carp.sol"
            run = subprocess.run(
                [str(tmp_exe), "--file", str(DATA_DIR / "gdb" / "gdb1.dat"), "--mode", m,
                 "--time", "0.3", "--threads", "1", "--seed", "42", "--out-sol", str(out_sol)],
                capture_output=True, text=True,
            )
            assert run.returncode == 0, f"Smoke failed on {m}: {run.stderr}"
            rts, c = parse_carp_sol(out_sol)
            assert c is not None
            v = verify_carp_solution(inst, rts, claimed_cost=c)
            assert v["valid"], f"Smoke cert invalid on {m}: {v['errors']}"


def test_04_replay_all_405_persisted_certificates_zero_drift() -> None:
    reg = json.loads((DATA_DIR / "carp_81_registry.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_81.json").read_text(encoding="utf-8"))
    deep = json.loads((RESULTS_DIR / "deep_push_81.json").read_text(encoding="utf-8"))
    assert len(abl) == 324, f"Expected 324 ablation rows, got {len(abl)}"
    assert len(deep) == 81, f"Expected 81 deep rows, got {len(deep)}"

    inst_cache = {nm: parse_carp_dat(DATA_DIR / meta["file"]) for nm, meta in reg.items()}

    for r in abl:
        sp = RESULTS_DIR / "sols_ablation" / r["mode"] / f"{r['name']}.carp.sol"
        assert sp.exists(), f"Missing ablation cert: {sp}"
        rts, c = parse_carp_sol(sp)
        assert c is not None
        v = verify_carp_solution(inst_cache[r["name"]], rts, claimed_cost=int(r["cost"]))
        assert v["valid"] and int(c) == int(v["verified_cost"]), f"Drift on {sp}: {v['errors']}"

    for r in deep:
        sp = RESULTS_DIR / "sols_deep" / "prism" / f"{r['name']}.carp.sol"
        assert sp.exists(), f"Missing deep cert: {sp}"
        rts, c = parse_carp_sol(sp)
        assert c is not None
        v = verify_carp_solution(inst_cache[r["name"]], rts, claimed_cost=int(r["cost"]))
        assert v["valid"] and int(c) == int(v["verified_cost"]), f"Drift on {sp}: {v['errors']}"


def test_05_summary_wilcoxon_and_target_thresholds() -> None:
    s = json.loads((RESULTS_DIR / "carp_prism_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_81.json").read_text(encoding="utf-8"))
    deep = json.loads((RESULTS_DIR / "deep_push_81.json").read_text(encoding="utf-8"))

    gaps = [float(x["gap_pct"]) for x in deep]
    ex_cnt = sum(1 for x in deep if bool(x["exact_bks"]))
    gdb_ex = sum(1 for x in deep if x["suite"] == "GDB" and bool(x["exact_bks"]))
    val_ex = sum(1 for x in deep if x["suite"] == "VAL" and bool(x["exact_bks"]))
    egl_mean = float(np.mean([float(x["gap_pct"]) for x in deep if x["suite"] == "EGL"]))

    assert ex_cnt == s["deep_push_8t"]["exact_bks"]
    assert abs(float(np.mean(gaps)) - float(s["deep_push_8t"]["mean_gap_pct"])) < 1e-3
    assert ex_cnt >= 68, f"Expected >= 68/81 exact BKS, got {ex_cnt}/81"
    assert gdb_ex == 23, f"Expected 23/23 GDB exact OPT, got {gdb_ex}/23"
    assert val_ex >= 32, f"Expected >= 32/34 VAL exact OPT, got {val_ex}/34"
    assert egl_mean < 0.40, f"Expected < 0.40% EGL mean gap, got {egl_mean:.4f}%"
    assert float(np.mean(gaps)) < 0.25, f"Expected < 0.25% overall mean gap, got {np.mean(gaps):.4f}%"

    by_m = {}
    for r in abl:
        by_m.setdefault(r["mode"], {})[r["name"]] = float(r["gap_pct"])
    names = sorted(by_m["prism"].keys())
    p_vec = [by_m["prism"][nm] for nm in names]
    for base in ["path_scan", "ulusoy_nols", "hgs_noms_noflip"]:
        diffs = [p - by_m[base][nm] for p, nm in zip(p_vec, names)]
        nz = [d for d in diffs if abs(d) > 1e-6]
        _, pval = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        assert abs(float(pval) - float(s["wilcoxon_1t_1s"][f"prism_vs_{base}"]["p_value"])) < 1e-9
        assert float(pval) < 0.01, f"Expected significant Wilcoxon sweep vs {base}, got p={pval}"

    assert (RESULTS_DIR / "bw_carp_prism_dashboard.png").stat().st_size > 80_000


def test_06_cleanroom_hygiene() -> None:
    em = chr(0x2014)
    en = chr(0x2013)
    bad_user = "C:\\" + "Users\\"
    bad_tmp = "/tmp/" + "swarm-"
    files = [
        ROOT / "bw_carp_prism.cpp",
        ROOT / "verify_carp.py",
        ROOT / "fetch_carp_81.py",
        ROOT / "run_carp_suite.py",
        ROOT / "generate_carp_report_and_plots.py",
        ROOT / "test_carp_op16.py",
        ROOT / "BW_CARP_PRISM_REPORT.md",
        ROOT / "PAPER_BW_CARP_PRISM_CCBY4.md",
        RESULTS_DIR / "carp_prism_summary.json",
    ]
    for p in files:
        assert p.exists(), f"Missing deliverable: {p.name}"
        txt = p.read_text(encoding="utf-8")
        assert em not in txt, f"Em dash found in {p.name}"
        assert en not in txt, f"En dash found in {p.name}"
        assert bad_user not in txt, f"Local user path found in {p.name}"
        assert bad_tmp not in txt, f"Scratch path found in {p.name}"
