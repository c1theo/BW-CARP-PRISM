# BW-CARP-PRISM: Pure Clean-Room Native C++20/OpenMP Cooperative HGS-CARP, Dual-Orientation SWAP*, MAENS Merge-Split & CARP-SISRs Across ALL 81 Official CARPLIB Benchmarks

## 1. Executive Summary
- **Benchmark Corpus:** ALL **81 / 81** official University of Valencia CARPLIB Capacitated Arc Routing Problem (`CARP`) benchmarks (`GDB`: 23 Golden-DeArmon-Baker, `VAL`: 34 Benavent et al., `EGL`: 24 real UK Lancashire County Council highway-gritting & waste-collection road networks; **`5,466` required edges**), SHA-256 pinned across all `85` official files (`81` `.dat` + `3` `.zip` + `READ_ME`) in `data/manifest_sha256.json` and cross-verified edge-for-edge against Rafael Martinelli's verbatim `CARPData.jl` Branch-Cut-and-Price `(LB, BKS)` registry (`sum_LB = 250,506`, `sum_BKS = 250,999`).
- **Deep 8-Thread Push (`81 / 81` Verified `.carp.sol` Certificates):** **`70 / 81` (`86.42%`) EXACT PUBLISHED BKS** (including **`66 / 81`** matching proved exact mathematical `LB` optima!), **Overall Mean Gap `+0.0693%`** (Median **`+0.0000%`**, Weighted **`+0.2992%`**, Max **`+1.1256%`**).
  - **`GDB` (`gdb1..gdb23`):** **`23 / 23` (`100.00%`) EXACT OPT**, Mean Gap **`+0.0000%`**.
  - **`VAL` (`val1A..val10D`):** **`33 / 34` (`97.06%`) EXACT OPT**, Mean Gap **`+0.0056%`**.
  - **`EGL` (`egl-e1-A..egl-s4-C`, Real UK Lancashire Networks):** **`14 / 24` (`58.33%`) EXACT BKS**, Mean Gap **`+0.2260%`** (Median **`+0.0000%`**, Max **`+1.1256%`**).
- **Controlled Equal-Time 1T (`1.0s`) 4-Arm Ablation (`324 / 324` Verified `.carp.sol` Certificates):** `BW-CARP-PRISM` (`+0.9465%` mean gap, `49/81` exact BKS) unanimously sweeps ALL three ablated baselines across `N = 81` instances:
  - vs `path_scan` (`+16.2715%`): `79W-2T-0L`, mean delta `-15.3250 pp`, two-sided Wilcoxon `p = 1.149e-14`.
  - vs `ulusoy_nols` (`+8.9160%`): `67W-14T-0L`, mean delta `-7.9695 pp`, two-sided Wilcoxon `p = 1.120e-12`.
  - vs `hgs_noms_noflip` (`+4.3864%`): `64W-17T-0L`, mean delta `-3.4399 pp`, two-sided Wilcoxon `p = 3.525e-12`.
- **Zero-Trust Exact Integer Verification:** ALL **`405 / 405`** persisted `.carp.sol` certificates (`324` ablation + `81` deep) pass `verify_carp.py` with `0` errors and `0` integer cost drift (exact required-edge service partition `1..R`, valid endpoint orientation `(u->v)` or `(v->u)`, route load `<= Q`, exact integer Dijkstra APSP deadheading + service cost).

## 2. Suite Breakdown (Deep 8T)
| Suite | Instances | Exact BKS | Proved OPT (`==LB`) | Mean Gap vs BKS | Median Gap | Max Gap | Weighted Gap | Deadhead Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL 81 CARPLIB | 81 | 70/81 (86.4%) | 66/81 | +0.0693% | +0.0000% | +1.1256% | +0.2992% | 70.5% |
| GDB (`gdb1..gdb23`) | 23 | 23/23 (100.0%) | 23/23 | +0.0000% | +0.0000% | +0.0000% | +0.0000% | 15.0% |
| VAL (`val1A..val10D`) | 34 | 33/34 (97.1%) | 33/34 | +0.0056% | +0.0000% | +0.1901% | +0.0085% | 23.1% |
| EGL (`egl-e1-A..s4-C`) | 24 | 14/24 (58.3%) | 10/24 | +0.2260% | +0.0000% | +1.1256% | +0.3213% | 74.2% |

## 3. Complete 81-Instance Verified Table (Deep 8T)
| Inst | Suite | V | R | Q | LB | BKS | PRISM 8T | Routes | Srv | DH | Gap vs BKS | Exact? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gdb1 | GDB | 12 | 22 | 5 | 316 | 316 | 316 | 5 | 252 | 64 | +0.0000% | YES |
| gdb2 | GDB | 12 | 26 | 5 | 339 | 339 | 339 | 6 | 291 | 48 | +0.0000% | YES |
| gdb3 | GDB | 12 | 22 | 5 | 275 | 275 | 275 | 5 | 233 | 42 | +0.0000% | YES |
| gdb4 | GDB | 11 | 19 | 5 | 287 | 287 | 287 | 4 | 238 | 49 | +0.0000% | YES |
| gdb5 | GDB | 13 | 26 | 5 | 377 | 377 | 377 | 6 | 316 | 61 | +0.0000% | YES |
| gdb6 | GDB | 12 | 22 | 5 | 298 | 298 | 298 | 5 | 260 | 38 | +0.0000% | YES |
| gdb7 | GDB | 12 | 22 | 5 | 325 | 325 | 325 | 5 | 262 | 63 | +0.0000% | YES |
| gdb8 | GDB | 27 | 46 | 27 | 348 | 348 | 348 | 10 | 210 | 138 | +0.0000% | YES |
| gdb9 | GDB | 27 | 51 | 27 | 303 | 303 | 303 | 10 | 219 | 84 | +0.0000% | YES |
| gdb10 | GDB | 12 | 25 | 10 | 275 | 275 | 275 | 4 | 252 | 23 | +0.0000% | YES |
| gdb11 | GDB | 22 | 45 | 50 | 395 | 395 | 395 | 5 | 356 | 39 | +0.0000% | YES |
| gdb12 | GDB | 13 | 23 | 35 | 458 | 458 | 458 | 7 | 336 | 122 | +0.0000% | YES |
| gdb13 | GDB | 10 | 28 | 41 | 536 | 536 | 536 | 6 | 509 | 27 | +0.0000% | YES |
| gdb14 | GDB | 7 | 21 | 21 | 100 | 100 | 100 | 5 | 96 | 4 | +0.0000% | YES |
| gdb15 | GDB | 7 | 21 | 37 | 58 | 58 | 58 | 4 | 56 | 2 | +0.0000% | YES |
| gdb16 | GDB | 8 | 28 | 24 | 127 | 127 | 127 | 5 | 119 | 8 | +0.0000% | YES |
| gdb17 | GDB | 8 | 28 | 41 | 91 | 91 | 91 | 5 | 84 | 7 | +0.0000% | YES |
| gdb18 | GDB | 9 | 36 | 37 | 164 | 164 | 164 | 5 | 158 | 6 | +0.0000% | YES |
| gdb19 | GDB | 8 | 11 | 27 | 55 | 55 | 55 | 3 | 45 | 10 | +0.0000% | YES |
| gdb20 | GDB | 11 | 22 | 27 | 121 | 121 | 121 | 4 | 105 | 16 | +0.0000% | YES |
| gdb21 | GDB | 11 | 33 | 27 | 156 | 156 | 156 | 6 | 149 | 7 | +0.0000% | YES |
| gdb22 | GDB | 11 | 44 | 27 | 200 | 200 | 200 | 8 | 191 | 9 | +0.0000% | YES |
| gdb23 | GDB | 11 | 55 | 27 | 233 | 233 | 233 | 10 | 223 | 10 | +0.0000% | YES |
| val1A | VAL | 24 | 39 | 200 | 173 | 173 | 173 | 2 | 146 | 27 | +0.0000% | YES |
| val1B | VAL | 24 | 39 | 120 | 173 | 173 | 173 | 3 | 146 | 27 | +0.0000% | YES |
| val1C | VAL | 24 | 39 | 45 | 245 | 245 | 245 | 9 | 146 | 99 | +0.0000% | YES |
| val2A | VAL | 24 | 34 | 180 | 227 | 227 | 227 | 2 | 185 | 42 | +0.0000% | YES |
| val2B | VAL | 24 | 34 | 120 | 259 | 259 | 259 | 3 | 185 | 74 | +0.0000% | YES |
| val2C | VAL | 24 | 34 | 40 | 457 | 457 | 457 | 8 | 185 | 272 | +0.0000% | YES |
| val3A | VAL | 24 | 35 | 80 | 81 | 81 | 81 | 2 | 65 | 16 | +0.0000% | YES |
| val3B | VAL | 24 | 35 | 50 | 87 | 87 | 87 | 3 | 65 | 22 | +0.0000% | YES |
| val3C | VAL | 24 | 35 | 20 | 138 | 138 | 138 | 7 | 65 | 73 | +0.0000% | YES |
| val4A | VAL | 41 | 69 | 225 | 400 | 400 | 400 | 3 | 343 | 57 | +0.0000% | YES |
| val4B | VAL | 41 | 69 | 170 | 412 | 412 | 412 | 4 | 343 | 69 | +0.0000% | YES |
| val4C | VAL | 41 | 69 | 130 | 428 | 428 | 428 | 5 | 343 | 85 | +0.0000% | YES |
| val4D | VAL | 41 | 69 | 75 | 530 | 530 | 530 | 9 | 343 | 187 | +0.0000% | YES |
| val5A | VAL | 34 | 65 | 220 | 423 | 423 | 423 | 3 | 367 | 56 | +0.0000% | YES |
| val5B | VAL | 34 | 65 | 165 | 446 | 446 | 446 | 4 | 367 | 79 | +0.0000% | YES |
| val5C | VAL | 34 | 65 | 130 | 474 | 474 | 474 | 5 | 367 | 107 | +0.0000% | YES |
| val5D | VAL | 34 | 65 | 75 | 577 | 577 | 577 | 9 | 367 | 210 | +0.0000% | YES |
| val6A | VAL | 31 | 50 | 170 | 223 | 223 | 223 | 3 | 190 | 33 | +0.0000% | YES |
| val6B | VAL | 31 | 50 | 120 | 233 | 233 | 233 | 4 | 190 | 43 | +0.0000% | YES |
| val6C | VAL | 31 | 50 | 50 | 317 | 317 | 317 | 10 | 190 | 127 | +0.0000% | YES |
| val7A | VAL | 40 | 66 | 200 | 279 | 279 | 279 | 4 | 249 | 30 | +0.0000% | YES |
| val7B | VAL | 40 | 66 | 150 | 283 | 283 | 283 | 5 | 249 | 34 | +0.0000% | YES |
| val7C | VAL | 40 | 66 | 65 | 334 | 334 | 334 | 9 | 249 | 85 | +0.0000% | YES |
| val8A | VAL | 30 | 63 | 200 | 386 | 386 | 386 | 3 | 347 | 39 | +0.0000% | YES |
| val8B | VAL | 30 | 63 | 150 | 395 | 395 | 395 | 4 | 347 | 48 | +0.0000% | YES |
| val8C | VAL | 30 | 63 | 65 | 521 | 521 | 521 | 9 | 347 | 174 | +0.0000% | YES |
| val9A | VAL | 50 | 92 | 235 | 323 | 323 | 323 | 3 | 278 | 45 | +0.0000% | YES |
| val9B | VAL | 50 | 92 | 175 | 326 | 326 | 326 | 4 | 278 | 48 | +0.0000% | YES |
| val9C | VAL | 50 | 92 | 140 | 332 | 332 | 332 | 5 | 278 | 54 | +0.0000% | YES |
| val9D | VAL | 50 | 92 | 70 | 391 | 391 | 391 | 10 | 278 | 113 | +0.0000% | YES |
| val10A | VAL | 50 | 97 | 250 | 428 | 428 | 428 | 3 | 376 | 52 | +0.0000% | YES |
| val10B | VAL | 50 | 97 | 190 | 436 | 436 | 436 | 4 | 376 | 60 | +0.0000% | YES |
| val10C | VAL | 50 | 97 | 150 | 446 | 446 | 446 | 5 | 376 | 70 | +0.0000% | YES |
| val10D | VAL | 50 | 97 | 75 | 526 | 526 | 527 | 10 | 376 | 151 | +0.1901% | no |
| egl-e1-A | EGL | 77 | 51 | 305 | 3548 | 3548 | 3548 | 5 | 1468 | 2080 | +0.0000% | YES |
| egl-e1-B | EGL | 77 | 51 | 220 | 4498 | 4498 | 4498 | 7 | 1468 | 3030 | +0.0000% | YES |
| egl-e1-C | EGL | 77 | 51 | 160 | 5595 | 5595 | 5595 | 10 | 1468 | 4127 | +0.0000% | YES |
| egl-e2-A | EGL | 77 | 72 | 280 | 5018 | 5018 | 5018 | 7 | 1879 | 3139 | +0.0000% | YES |
| egl-e2-B | EGL | 77 | 72 | 200 | 6317 | 6317 | 6317 | 10 | 1879 | 4438 | +0.0000% | YES |
| egl-e2-C | EGL | 77 | 72 | 140 | 8335 | 8335 | 8335 | 14 | 1879 | 6456 | +0.0000% | YES |
| egl-e3-A | EGL | 77 | 87 | 280 | 5898 | 5898 | 5898 | 8 | 2188 | 3710 | +0.0000% | YES |
| egl-e3-B | EGL | 77 | 87 | 190 | 7744 | 7775 | 7775 | 12 | 2188 | 5587 | +0.0000% | YES |
| egl-e3-C | EGL | 77 | 87 | 135 | 10244 | 10292 | 10292 | 17 | 2188 | 8104 | +0.0000% | YES |
| egl-e4-A | EGL | 77 | 98 | 280 | 6408 | 6444 | 6444 | 9 | 2453 | 3991 | +0.0000% | YES |
| egl-e4-B | EGL | 77 | 98 | 180 | 8935 | 8961 | 8961 | 14 | 2453 | 6508 | +0.0000% | YES |
| egl-e4-C | EGL | 77 | 98 | 130 | 11512 | 11529 | 11556 | 19 | 2453 | 9103 | +0.2342% | no |
| egl-s1-A | EGL | 140 | 75 | 210 | 5018 | 5018 | 5018 | 7 | 1394 | 3624 | +0.0000% | YES |
| egl-s1-B | EGL | 140 | 75 | 150 | 6388 | 6388 | 6388 | 10 | 1394 | 4994 | +0.0000% | YES |
| egl-s1-C | EGL | 140 | 75 | 103 | 8518 | 8518 | 8518 | 14 | 1394 | 7124 | +0.0000% | YES |
| egl-s2-A | EGL | 140 | 147 | 235 | 9838 | 9875 | 9889 | 14 | 3174 | 6715 | +0.1418% | no |
| egl-s2-B | EGL | 140 | 147 | 160 | 13017 | 13057 | 13190 | 20 | 3174 | 10016 | +1.0186% | no |
| egl-s2-C | EGL | 140 | 147 | 120 | 16425 | 16425 | 16430 | 27 | 3174 | 13256 | +0.0304% | no |
| egl-s3-A | EGL | 140 | 159 | 240 | 10165 | 10201 | 10250 | 15 | 3379 | 6871 | +0.4803% | no |
| egl-s3-B | EGL | 140 | 159 | 160 | 13648 | 13682 | 13836 | 22 | 3379 | 10457 | +1.1256% | no |
| egl-s3-C | EGL | 140 | 159 | 120 | 17188 | 17188 | 17243 | 29 | 3379 | 13864 | +0.3200% | no |
| egl-s4-A | EGL | 140 | 190 | 230 | 12159 | 12216 | 12339 | 19 | 4186 | 8153 | +1.0069% | no |
| egl-s4-B | EGL | 140 | 190 | 160 | 16114 | 16214 | 16321 | 27 | 4186 | 12135 | +0.6599% | no |
| egl-s4-C | EGL | 140 | 190 | 120 | 20430 | 20461 | 20544 | 36 | 4186 | 16358 | +0.4057% | no |
