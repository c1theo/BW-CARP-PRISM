# BW-CARP-PRISM

**Pure Clean-Room Native C++20/OpenMP Solver for the Capacitated Arc Routing Problem (CARP) Across ALL 81 Official University of Valencia CARPLIB Benchmarks (`gdb` [23] + `val` [34] + UK Lancashire `egl` [24])**

[![Preprint](https://img.shields.io/badge/Preprint-Milestone%20%23115%20CC--BY--4.0-blue)](BW_CARP_PRISM_PREPRINT.pdf)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Website](https://img.shields.io/badge/BespokeWorks%20AI-bespokeworks.ai-0f172a)](https://bespokeworks.ai)

![BW-CARP-PRISM Dashboard](results/bw_carp_prism_dashboard.png)

## Verified Headline Results (ALL 81/81 Official CARPLIB Benchmarks, 5,466 Required Edges)
- **Deep 8T (`6s GDB / 16s VAL / 30s EGL`, all `81/81` verified `.carp.sol` certs included):**
  - **`70 / 81` (`86.42%`) EXACT PUBLISHED BKS** (`66 / 81` matching proved exact `LB` optima; `0` integer cost drift)
  - **Overall Mean Gap `+0.0693%`** (Median **`+0.0000%`**, Weighted **`+0.2992%`**, `251,750 / 250,999`)
  - **`GDB` (`gdb1..gdb23`):** **`23 / 23` (`100.00%`) PERFECT EXACT OPT SWEEP** (`+0.0000%`, `5,837 / 5,837`)
  - **`VAL` (`val1A..val10D`):** **`33 / 34` (`97.06%`) EXACT OPT** (`+0.0056%`, `11,710 / 11,709` = `1` single unit!)
  - **`EGL` (`egl-e1-A..s4-C`, Real UK Lancashire Highway Networks):** **`14 / 24` (`58.33%`) EXACT BKS** (`10/24 == LB`), Mean Gap **`+0.2260%`**
- **Equal-Time 1T (`1.0s`) 4-Arm Ablation (`324/324` verified certs):** **Zero-loss unanimous sweep** by `BW-CARP-PRISM` (`+0.9465%`, `49/81` BKS) vs `path_scan` (`+16.2715%`, `79W-2T-0L, p=1.15e-14`), `ulusoy_nols` (`+8.9160%`, `67W-14T-0L, p=1.12e-12`), and `hgs_noms_noflip` (`+4.3864%`, `64W-17T-0L, p=3.53e-12`).

## Quick Build & Verification
```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_carp_prism.cpp -o bw_carp_prism
./bw_carp_prism --self-test
python fetch_carp_81.py
python -m pytest -v test_carp_op16.py
```

## Author & Licensing
- **Author:** Theo Coleman, BespokeWorks AI Ltd (https://bespokeworks.ai)
- **Code:** MIT License | **Preprint & Figures:** CC-BY-4.0
