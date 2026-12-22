<p align="center">
  <img src="assets/fast_matmul_4x4x4_48_hero.jpg" alt="4x4x4:48 World-Record Fast Matrix Multiplication" width="100%"/>
</p>

<h1 align="center">Practical World-Record <code>&lt;4×4×4 : 48&gt;</code> Fast Matrix Multiplication</h1>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25539297"><img src="https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25539297-blue.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/AxionProofs/fast-matmul-4x4-48/actions/workflows/verify.yml"><img src="https://github.com/AxionProofs/fast-matmul-4x4-48/actions/workflows/verify.yml/badge.svg" alt="Verify CI"></a>
  <img src="https://img.shields.io/badge/Lean%204.37.1-41%20Theorems%20%7C%200%20sorry-purple.svg" alt="Lean 4.37.1">
  <img src="https://img.shields.io/badge/C11%20%2F%20C%2B%2B20-Single%20Header%20AVX2%2FFMA-00bcd4.svg" alt="Single-Header AVX2/FMA">
  <img src="https://img.shields.io/badge/License-MIT%20(Code)%20%2F%20CC--BY--4.0%20(Paper)-green.svg" alt="License">
</p>

**Author:** Kias Henry (Independent Mathematical & Systems Research)  
**Preprint (Zenodo):** https://zenodo.org/records/25539297 (Version DOI `10.5281/zenodo.25539297`, Concept DOI `10.5281/zenodo.25539296`)

Drop-in single-header **C11/C++20 AVX2/FMA** fast GEMM library, exact rational/symbolic **JSON certificates**, **100% zero-float pure-Python verifier**, and **standalone zero-Mathlib Lean 4.37.1 formalization** breaking three live December 2026 benchmarks for $\langle 4\times 4\times 4 : 48\rangle$ matrix multiplication (exponent $\omega_{4,48} = \log_4 48 \approx 2.79248 < \log_2 7 \approx 2.80735$).

---

## Quick Start (Drop-In Single-Header C11 / C++20)

Copy [`c_avx2/fast_matmul_4x4_48.h`](c_avx2/fast_matmul_4x4_48.h) into your project (all functions are `static inline`; compiles cleanly under `-Wall -Wextra -Werror` in both C11 and C++20):

```c
#include "fast_matmul_4x4_48.h"

// 1. Practical drop-in all-rounder: WR #3A Half-Integer (267 ops, strictly {-1,-1/2,0,1/2,1})
//    Zero basis conversion, 55.6x lower float32 error than can_204, 1.47x–2.27x AVX2 speedup.
fmm_wr3a_halfint_f32(A, B, C, n, 256);      // single-threaded float32
fmm_wr3a_halfint_f64(A, B, C, n, 512);      // single-threaded float64
fmm_wr3a_halfint_omp_f32(A, B, C, n, 256);  // OpenMP multi-threaded float32

// 2. Lowest recursive constant (WR #1: 168 pure-integer +/- ops, lambda = 6.25)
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

| Benchmark / Track | Prior Dec 2026 SOTA | This Work (Verified Exact) | Gain |
| :--- | :--- | :--- | :--- |
| **`<4×4×4:48>` Square Alt-Basis (`d=16`, $\mathbb{Z}[1/2]$)** | `173` res + `109` conv, $\lambda = 6.40625$ ([arXiv:2609.12027](https://arxiv.org/abs/2609.12027)) | **`168` pure-$\mathbb{Z}$ res (`44+44+80`, 0 scales, 0 unegs) + `108` conv (`41+41+26`, $\det P_{\mathrm{16cob}} = -1$)**, **$\lambda = \frac{25}{4} = 6.25000$** | **`-5` res, `-1` conv**, `-1.91B` ops at `n=4096` (strictly beats prior WR for all $n=4^k$) |
| **`<4×4×4:48>` Rectangular at sharp $\lambda = \frac{17}{3}$** | `d=(24,24,32)`, `141` conv ([arXiv:2609.12027](https://arxiv.org/abs/2609.12027)) | **`d=(18,18,32)`**, `112` strictly `{-1,0,1}` res (`40+40+32`, 0 scales, 0 unegs) + **`115` conv** (`26+26+63`) | **`-26` conv**, input conv exp `-0.2075`, `-832.7M` ops at `n=4096` |
| **`<4×4×4:48>` Dyadic Stability ($\mathbb{Z}[1/2]$)** | $\log_4\gamma_{\infty,2} = 2.3350$, $\log_4\gamma_{2,2} = 3.2556$, `284` ops ([arXiv:2603.18699](https://arxiv.org/abs/2603.18699)) | **Strictly `{-1,-1/2,0,1/2,1}`**, **`267` ops** (`79+80+108`, 0 unegs), $\log_4\gamma_{\infty,2} = \mathbf{2.27155}$, $\log_4\gamma_{2,2} = \mathbf{3.21002}$, global min $\gamma_2 = 64(1+\sqrt{2})$ preserved | **`-17` ops AND `-0.0634` / `-0.0456` growth exponents** simultaneously |
| **`<4×4×4:48>` Rational Stability ($\mathbb{Q}$)** | $\log_4\gamma_{\infty,2} = 2.3350$, $\log_4\gamma_{2,2} = 3.2556$ | Exact Walsh–Hadamard family $X(a) = H_{\mathrm{sym}}\mathrm{diag}(a,1,a,1)$: **`2.21007`** ($a=\frac{29}{35}$) / **`2.21176`** ($a=\frac{5}{6}$); Frobenius **`3.20717`** ($a=\frac{15}{16}$) | **`-0.1249`** (`-15.9%` $\gamma_{\infty,2}$); **`-0.0484`** (`-6.5%` $\gamma_{2,2}$) |
| **`<4×4×4:48>` Li–Wang–Hu Curve $s(t)$ over $\mathbb{Z}$** | Open ([arXiv:2607.15069](https://arxiv.org/abs/2607.15069) §6.4) | **Impossible for all $t \in \mathbb{C}^\times$**: all `64` $K_{8,8}$ two-layer $\mathcal{I}(4,4,4\mid 48)$-invariants $\equiv \frac{1}{4} \notin \mathbb{Z}_{(2)}$ in $\mathbb{Q}[t,t^{-1}]$ | Settled negatively on $s(t)$ + exact $\mathbb{F}_2 \to \mathbb{Z}/4\mathbb{Z}$ Hensel obstructions on all 4 published `4×4:47` mod-2 schemes |
| **`<3×3×3:23>` Alt-Basis (`{-1,0,1}`)** | `51+5=56` (`i19` only, [arXiv:2609.32388](https://arxiv.org/abs/2609.32388)) | Global $\mathrm{GL}_9(\mathbb{Z})$ optimality of `51` on 3 classes, **2nd `51`-class** (`i12w219c23ci`, `51+5=56`), and **new Pareto point `52+3=55`** (1 shear/side) | **`-1` single-level total** (`55` vs `56`); 2nd `51`-class |

---

## Real Silicon AVX2/FMA Benchmarks (Intel Core i5-10210U, GCC 16.1.0)

* **Exact integer recursion (`cutoff=1`, `n=4, 16, 64`):** bit-for-bit `0.000e+00` error for `WR1_square16`, `WR3A_halfint`, `can_204`, `acc2335`, and Strassen–Winograd ($\le 2.38\times 10^{-13}$ for rational `WR3B_a56`).
* **Pure-recursion `float32` accuracy (`n=256`, depth 4):** `WR3A_halfint` cuts max-entry error by **`55.6×`** vs. `can_204` (`9.00e-9` vs. `5.00e-7`, beating `acc2335`'s `9.58e-9`), and `WR3B_a56` cuts it by **`66.7×`** (`7.51e-9`, `21.6%` better than `acc2335`).
* **Wall-clock speedups vs. cache-blocked AVX2/FMA schoolbook GEMM** (full JSON in [`c_avx2/benchmark_results.json`](c_avx2/benchmark_results.json)):
  * `1-Thr f64 n=2048`: **`WR3A_halfint` = `1.472×`** (`12.08` eff-GF, `3×` more accurate than `can_204`), `WR1_inner168` = `1.467×`
  * `1-Thr f32 n=2048`: **`WR3A_halfint` = `2.080×`** (`29.69` eff-GF)
  * `1-Thr f32 n=4096`: **`WR1_inner168` (pre-encoded) = `1.727×`** (`26.04` eff-GF, fastest overall)
  * `8-Thr OMP f32 n=2048`: **`WR1_inner168` (pre-encoded) = `1.116×`** (`69.78` eff-GF, fastest overall)
  * `8-Thr OMP f32 n=4096`: **`WR3A_halfint` = `2.265×`** (`58.10` eff-GF, **`9.2×` lower error than `can_204`**), `WR1_inner168` = `2.210×`

---

## Dual-Kernel Independent Verification

### 1. 100% Zero-Float Pure-Python Master Verifier (~2 seconds, zero third-party packages)
```bash
python3 verify_all.py
```
Verifies every Brent identity (`4,096/4,096` and `729/729`), SLP gate replay (`0` unary negations on every `4×4:48` SLP), basis factorization, determinant, recurrence, exact $\mathbb{Q}(\sqrt{2})$ stability certificate, and all `4,096` symbolic $\mathbb{Q}[t,t^{-1}]$ Brent equations + `64` $K_{8,8}$ invariants using pure `fractions.Fraction` (zero IEEE-754 floats).

### 2. Standalone Zero-Mathlib Lean 4.37.1 Formalization (~153 seconds, 0 external deps)
```bash
cd lean4
python3 gen_lean_proofs.py   # optional: deterministically regenerates modules from ../certs/
lake build
```
* **8 standalone modules** (`FmmCore`, `WR1_Square16`, `WR2_Rect18`, `WR3_Stability`, `Thm4_LWH2Adic`, `Thm5_3x3_23`, `Recurrences`, `FastMatmulWorldRecords`)
* **41 headline theorems** audited via `#print axioms` (strictly standard core axioms `[propext, Classical.choice, Quot.sound]` only)
* **30,859 kernel-checked Brent tensor equations** (scalar + symbolic $\mathbb{Q}[t,t^{-1}]$) via a formally proved balanced base-$B$ 2D/3D Kronecker uniqueness theorem — **zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`, zero custom axioms**.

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
├── lean4/                            # Standalone zero-Mathlib Lean 4.37.1 formalization (8 modules)
├── paper/
│   ├── fast_matmul_world_records.pdf # Full 11-page publication manuscript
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
  doi          = {10.5281/zenodo.25539297},
  url          = {https://zenodo.org/records/25539297}
}
```
