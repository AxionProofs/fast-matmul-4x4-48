<p align="center">
  <img src="assets/fast_matmul_4x4x4_48_hero.jpg" alt="4x4x4:48 World-Record Fast Matrix Multiplication" width="100%"/>
</p>

<h1 align="center">Practical World-Record <code>&lt;4×4×4 : 48&gt;</code> Fast Matrix Multiplication</h1>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25539296"><img src="https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25539296-blue.svg" alt="Zenodo Concept DOI"></a>
  <a href="https://github.com/AxionProofs/fast-matmul-4x4-48/actions/workflows/verify.yml"><img src="https://github.com/AxionProofs/fast-matmul-4x4-48/actions/workflows/verify.yml/badge.svg" alt="Verify CI"></a>
  <img src="https://img.shields.io/badge/Lean%204.37.1-42%20Theorems%20%7C%200%20sorry-purple.svg" alt="Lean 4.37.1">
  <img src="https://img.shields.io/badge/C11%20%2F%20C%2B%2B20-Single%20Header%20AVX2%2FFMA-00bcd4.svg" alt="Single-Header AVX2/FMA">
  <img src="https://img.shields.io/badge/License-MIT%20(Code)%20%2F%20CC--BY--4.0%20(Paper)-green.svg" alt="License">
</p>

**Author:** Kias Henry (Independent Mathematical & Systems Research)  
**Preprint (Zenodo v2.0):** https://zenodo.org/records/25543092 (v2.0 DOI `10.5281/zenodo.25543092`, Concept DOI `10.5281/zenodo.25539296`)

Drop-in single-header **C11/C++20 AVX2/FMA** fast GEMM library, exact rational/symbolic **JSON certificates**, **100% zero-float pure-Python verifier**, and **standalone zero-Mathlib Lean 4.37.1 formalization** breaking three live December 2026 benchmarks for $\langle 4\times 4\times 4 : 48\rangle$ matrix multiplication (exponent $\omega_{4,48} = \log_4 48 \approx 2.79248 < \log_2 7 \approx 2.80735$).

---

## Quick Start (Drop-In Single-Header C11 / C++20)

Copy [`c_avx2/fast_matmul_4x4_48.h`](c_avx2/fast_matmul_4x4_48.h) into your project (all functions are `static inline`; compiles cleanly under `-Wall -Wextra -Werror` in both C11 and C++20):

```c
#include "fast_matmul_4x4_48.h"

// 1. Practical drop-in all-rounder: WR #3A Half-Integer (265 ops, strictly {-1,-1/2,0,1/2,1})
//    Zero basis conversion, 53.5x lower float32 error than can_204 (20 trials), up to 2.70x AVX2 speedup.
fmm_wr3a_halfint_f32(A, B, C, n, 256);      // single-threaded float32
fmm_wr3a_halfint_f64(A, B, C, n, 512);      // single-threaded float64
fmm_wr3a_halfint_omp_f32(A, B, C, n, 256);  // OpenMP multi-threaded float32

// 2. Lowest square alt-basis constant & conversions (WR #1: 168 pure-integer +/- res + 38 conv, lambda = 6.25)
//    Strictly beats Dec 18, 2026 PLinOpt 203-16ALT (169+43) and arXiv:2609.12027 (173+109) at EVERY n = 4^k!
fmm_wr1_square16_f32(A, B, C, n, 256);      // full cold call (auto encodes & decodes)

// 3. Pre-encoded / amortized mode (e.g., repeated inference A * B_j):
//    Transform operands once via fmm_wr1_cob_L_f32 / fmm_wr1_cob_R_f32, run pure-integer
//    168-op recursion via fmm_wr1_res_f32 (or fmm_wr1_res_omp_f32), decode via fmm_wr1_cob_P_f32.
fmm_wr1_res_omp_f32(At, Bt, Ct, n, 256);
```

Compile and run the full accuracy + AVX2/FMA benchmark suite:
```bash
cd c_avx2
gcc -O3 -march=native -mavx2 -mfma -fopenmp -Wall -Wextra -Werror bench_fast_matmul.c -lm -o bench_fast_matmul
./bench_fast_matmul
```

---

## Headline Verified World Records (vs. Dec 2026 SOTA)

| Benchmark / Track | Prior Dec 2026 SOTA (Papers + Dec 18 PLinOpt) | This Work (v2, Verified Exact) | Gain |
| :--- | :--- | :--- | :--- |
| **`<4×4×4:48>` Square Alt-Basis (`d=16`, $\mathbb{Z}[1/2]$)** | `169` res + `43` conv, $\lambda = 6.28125$ ([PLinOpt `71b73568`](https://github.com/jgdumas/plinopt/tree/71b73568df83a52956e5050e9cc8a4f69c2da9d1/data)); `173+109` ([arXiv:2609.12027](https://arxiv.org/abs/2609.12027)) | **`168` pure-$\mathbb{Z}$ res (`44+44+80`, entries in `{-2,-1,0,1,2}`, 0 scales, 0 unegs) + `38` conv (`14+14+10`, $\det P_{\mathrm{16cob}} = -1$)**, **$\lambda = \frac{25}{4} = 6.25000$** | **`-1` res, `-5` conv vs. Dec 18 PLinOpt** (`-413.1M` ops at `n=4096`; **`-5` res, `-71` conv** vs. Sept paper); strictly dominates BOTH at EVERY $n=4^k$ ($k\ge 1$) |
| **`<4×4×4:48>` Rectangular at sharp $\lambda = \frac{17}{3}$** | `d=(24,24,32)`, `112+141` ([arXiv:2609.12027](https://arxiv.org/abs/2609.12027)); `203-24ALT` `122+144` (PLinOpt) | **`d=(18,18,32)`**, `112` strictly `{-1,0,1}` res (`40+40+32`, 0 scales, 0 unegs) + **`115` conv** (`26+26+63`) | **`-26` conv**, input conv exp `-0.2075`, `-832.7M` ops at `n=4096` |
| **`<4×4×4:48>` Half-Integer Stability ($\{-1,-\frac12,0,\frac12,1\}$)** | `284` ops, `2.3350 / 3.2556` ([arXiv:2603.18699](https://arxiv.org/abs/2603.18699)); `accurate_261` (`261` ops, `/4` coeffs, `2.2500 / 3.2500`, PLinOpt) | **Strictly `{-1,-1/2,0,1/2,1}`** (zero `/4`), **`265` ops** (`78+79+108`, 0 unegs), $\log_4\gamma_{\infty,2} = \mathbf{2.27155}$, $\log_4\gamma_{2,2} = \mathbf{3.21002}$, global min $\gamma_2 = 64(1+\sqrt{2})$ preserved | **`-19` ops vs. `acc2335`**; strictly half-integer & **`-0.0400` lower Frobenius $\log_4\gamma_{2,2}$ than PLinOpt `accurate_261`** |
| **`<4×4×4:48>` Rational Stability ($\mathbb{Q}$)** | `2.3350 / 3.2556` ([arXiv:2603.18699](https://arxiv.org/abs/2603.18699)); `2.2500 / 3.2500` (PLinOpt `accurate_261`) | Exact Walsh–Hadamard family $X(a) = H_{\mathrm{sym}}\mathrm{diag}(a,1,a,1)$: **`2.21007`** ($a=\frac{29}{35}$) / **`2.21176`** ($a=\frac{5}{6}$); Frobenius **`3.20717`** ($a=\frac{15}{16}$) | Strictly beats **even Dec 18 PLinOpt `accurate_261` on BOTH exponents** (`-0.0399` $\log_4\gamma_{\infty,2}$, `-0.0428` $\log_4\gamma_{2,2}$) |
| **`<4×4×4:48>` Li–Wang–Hu Curve $s(t)$ over $\mathbb{Z}$** | Open ([arXiv:2607.15069](https://arxiv.org/abs/2607.15069) §6.4) | **Impossible for all $t \in \mathbb{C}^\times$**: all `64` $K_{8,8}$ two-layer $\mathcal{I}(4,4,4\mid 48)$-invariants $\equiv \frac{1}{4} \notin \mathbb{Z}_{(2)}$ in $\mathbb{Q}[t,t^{-1}]$ | Settled negatively on $s(t)$ + exact $\mathbb{F}_2 \to \mathbb{Z}/4\mathbb{Z}$ Hensel obstructions on all 4 published `4×4:47` mod-2 schemes |
| **`<3×3×3:23>` Alt-Basis (`{-1,0,1}`)** | `51+5=56` ([arXiv:2609.32388](https://arxiv.org/abs/2609.32388), [arXiv:2611.12907](https://arxiv.org/abs/2611.12907) — 4 `i12` classes); `52` ([arXiv:2609.06588](https://arxiv.org/abs/2609.06588)) | **New unimodular Pareto point `52+3=55`** (1 shear/side), zero-Mathlib Lean 4 `i12w219c23ci` (`51+5=56`), and bundled **C11/OpenMP $\mathrm{GL}_9(\mathbb{Z})$ exhaustive verifier** | **`-1` single-level total** (`55` vs `56`); independently reproducible $\mathrm{GL}_9(\mathbb{Z})$ exhaustion |

---

## Real Silicon AVX2/FMA Benchmarks (Intel Core i5-10210U, GCC 16.1.0)

* **Exact integer recursion (`cutoff=1`, `n=4, 16, 64`):** bit-for-bit `0.000e+00` error for `WR1_square16 (168+38)`, `WR3A_halfint (265)`, `can_204`, `acc2335`, and Strassen–Winograd ($\le 2.42\times 10^{-13}$ for rational `WR3B_a56`).
* **Pure-recursion `float32` accuracy (`n=256`, depth 4, 20 trials):** `WR3A_halfint (265)` cuts max-entry error by **`53.5×`** vs. `can_204` (`8.95e-9` vs. `4.79e-7`, beating `acc2335`'s `9.17e-9`), and `WR3B_a56` cuts it by **`55.1×`** (`8.69e-9`).
* **Wall-clock speedups vs. cache-blocked AVX2/FMA schoolbook GEMM** (full JSON in [`c_avx2/benchmark_results.json`](c_avx2/benchmark_results.json)):
  * `1-Thr f64 n=2048`: **`WR3A_halfint (265)` = `1.206×`** (`19.33` eff-GF, `31%` faster & `3×` more accurate than `can_204`)
  * `1-Thr f32 n=2048`: **`WR3A_halfint (265)` = `1.986×`** (`62.09` eff-GF, `23%` faster & `2.8×` more accurate than `can_204`)
  * `1-Thr f32 n=4096`: **`WR1_inner168` (pre-encoded) = `1.599×`** (`44.70` eff-GF, fastest single-threaded kernel overall, `+11.7%` over `can_204`)
  * `8-Thr OMP f32 n=4096`: **`WR3A_halfint (265)` = `2.704×`** (`65.34` eff-GF, **`8.1×` lower error than `can_204`**), `WR1_inner168` (pre-enc) = `2.511×` (`60.67` eff-GF), `WR1_square16` (cold `168+38`) = `2.208×` (`53.36` eff-GF, `64.8%` fewer conversion ops than v1's `108`)

---

## Dual-Kernel Independent Verification

### 1. 100% Zero-Float Pure-Python Master Verifier (~2 seconds, zero third-party packages)
```bash
python3 verify_all.py
```
Verifies every Brent identity (`4,096/4,096` and `729/729`), SLP gate replay (`0` unary negations on every `4×4:48` SLP), basis factorization, determinant, recurrence, exact $\mathbb{Q}(\sqrt{2})$ stability certificate, and all `4,096` symbolic $\mathbb{Q}[t,t^{-1}]$ Brent equations + `64` $K_{8,8}$ invariants using pure `fractions.Fraction` (zero IEEE-754 floats).

### 2. Standalone Zero-Mathlib Lean 4.37.1 Formalization (~2.5 minutes, 0 external deps)
```bash
cd lean4
python3 gen_lean_proofs.py   # optional: deterministically regenerates modules from ../certs/
lake build
```
* **8 standalone modules** (`FmmCore`, `WR1_Square16`, `WR2_Rect18`, `WR3_Stability`, `Thm4_LWH2Adic`, `Thm5_3x3_23`, `Recurrences`, `FastMatmulWorldRecords`)
* **42 headline theorems** audited via `#print axioms` (strictly standard core axioms `[propext, Classical.choice, Quot.sound]` only), including inductive proof for all $k \ge 1$ that `WR #1` (`168+38`) strictly dominates **both** Dec 18, 2026 PLinOpt (`169+43`) and Sept 2026 `arXiv:2609.12027` (`173+109`)!
* **30,859 kernel-checked Brent tensor equations** (scalar + symbolic $\mathbb{Q}[t,t^{-1}]$) via a formally proved balanced base-$B$ 2D/3D Kronecker uniqueness theorem — **zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`, zero custom axioms**.

### 3. Exhaustive C11/OpenMP $\mathrm{GL}_9(\mathbb{Z})$ Optimality Verifier (~5–20 seconds)
```bash
python3 tools/gl9_verify/verify_gl9_optimality.py
```
Compiles and executes our exact coordinate-free Bareiss unimodular searchers over all $9$-row bases ($h \le 2$) and all exact $8+1$ bases ($h = 0$) on `i12w219c23ci`, independently verifying the global optimum of `51` inner additions ($12 + 13 + 26$).

---

## Repository Structure

```text
├── c_avx2/
│   ├── fast_matmul_4x4_48.h          # Drop-in single-header C11/C++20 AVX2/FMA GEMM library
│   ├── gen_fast_matmul_header.py     # Byte-for-byte reproducible header generator
│   ├── baselines_bundled.json        # Self-contained 2026 baseline definitions
│   ├── bench_fast_matmul.c           # Exact integer, float32 accuracy & AVX2/FMA benchmark suite
│   └── benchmark_results.json        # Raw local i5-10210U benchmark measurements
├── certs/                            # 8 exact machine-readable JSON certificates
├── lean4/                            # Standalone zero-Mathlib Lean 4.37.1 formalization (8 modules, 42 theorems)
├── tools/
│   └── gl9_verify/                   # Standalone C11/OpenMP exhaustive GL_9(Z) optimality verifier for 3x3:23
├── paper/
│   ├── fast_matmul_world_records.pdf # Full 12-page publication manuscript
│   └── fast_matmul_world_records.tex # LaTeX source
├── assets/
│   └── fast_matmul_4x4x4_48_hero.jpg # 16:9 hero graphic
├── .github/workflows/verify.yml      # GitHub Actions CI (verify_all.py + C11/C++20 -Werror + Lean audit)
├── verify_all.py                     # 100% zero-float pure-Python master verifier
└── LICENSE                           # MIT (code/certs/Lean) & CC-BY-4.0 (manuscript)
```

---

## Citation

```bibtex
@misc{henry2026fastmatmul48,
  author       = {Henry, Kias},
  title        = {Practical World-Record {$\langle 4\times 4\times 4 : 48\rangle$} Fast Matrix Multiplication: Lower Constants, Exact Walsh--Hadamard Stability Equilibration, 2-Adic Obstructions, Drop-In AVX2/FMA Kernels, and Lean 4 Certificates},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {2.0},
  doi          = {10.5281/zenodo.25543092},
  url          = {https://zenodo.org/records/25543092}
}
```
