# Improved Alternative-Basis Circuits, Walsh–Hadamard Stability Equilibration, and 2-Adic Obstructions for `<4×4×4 : 48>` Matrix Multiplication

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25539296-blue.svg)](https://doi.org/10.5281/zenodo.25539296)
[![Verify CI](https://github.com/AxionProofs/fast-matmul-4x4-48/actions/workflows/verify.yml/badge.svg)](https://github.com/AxionProofs/fast-matmul-4x4-48/actions/workflows/verify.yml)
![Lean 4.37.1](https://img.shields.io/badge/Lean%204.37.1-42%20Theorems%20%7C%200%20sorry%20%7C%20CI%20Built-purple.svg)
![C11 / C++20](https://img.shields.io/badge/C11%20%2F%20C%2B%2B20-Single%20Header%20%2B%20CBLAS-00bcd4.svg)
![License](https://img.shields.io/badge/License-MIT%20(Code)%20%2F%20CC--BY--4.0%20(Paper)-green.svg)

**Author:** Kias Henry (Independent Mathematical & Systems Research)  
**Preprint (Zenodo v3.0):** https://zenodo.org/records/25544503 (v3.0 DOI `10.5281/zenodo.25544503`, Concept DOI `10.5281/zenodo.25539296`)

Exact rational/symbolic **JSON certificates**, a **100% zero-float pure-Python verifier**, a **standalone zero-Mathlib Lean 4.37.1 formalization** (compiled from scratch in CI), a **reproducible C11/OpenMP $\mathrm{GL}_9(\mathbb{Z})$ verifier**, and a **single-header C11/C++20 reference implementation** (with pluggable OpenBLAS/CBLAS leaf kernels and arbitrary-size dynamic peeling) improving arithmetic constants, lower-order conversion complexity, and numerical stability bounds for $\langle 4\times 4\times 4 : 48\rangle$ fast matrix multiplication ($\omega_{4,48} = \log_4 48 \approx 2.79248$).

> **Honest Scope Note:** This work refines known rank-$48$ $\langle 4\times 4\times 4 : 48\rangle$ bilinear decompositions (it does not reduce the rank below $48$ or replace production BLAS). The bundled C header is a reference verification and benchmarking harness: with its standalone fallback microkernel, OpenBLAS is $1.5$–$3\times$ faster; even with OpenBLAS 0.3.33 plugged in as the leaf kernel (`-DFMM_USE_CBLAS`), raw OpenBLAS still outperforms single-level $4\times 4:48$ at $n \le 2048$ (reaching $0.77\times$ in `float32` and $0.91\times$ in `float64` at $n = 2048$), and as expected for fast bilinear algorithms, $O(n^3)$ OpenBLAS remains more accurate in floating point.

---

## Summary of Verified Results (vs. December 2026 Baselines)

| Track | Prior 2026 Baseline (Papers + Dec 18 PLinOpt) | This Work (v3, Exact Verified) | Comparison |
| :--- | :--- | :--- | :--- |
| **`<4×4×4:48>` Square Alt-Basis (`d=16`, $\mathbb{Z}[1/2]$)** | `169` res + `43` conv, $\lambda = 6.28125$ ([PLinOpt `71b73568`](https://github.com/jgdumas/plinopt/tree/71b73568df83a52956e5050e9cc8a4f69c2da9d1/data)); `173+109` ([arXiv:2609.12027](https://arxiv.org/abs/2609.12027)) | **`168` pure-$\mathbb{Z}$ res (`44+44+80`, entries in `{-2,-1,0,1,2}`, 0 scales, 0 unegs) + `38` conv (`14+14+10`, $\det P_{\mathrm{16cob}} = -1$)**, **$\lambda = \frac{25}{4} = 6.25000$** | **`-1` res, `-5` conv vs. Dec 18 PLinOpt** (`-413.1M` ops at `n=4096`; `-5` res, `-71` conv vs. Sept paper); strictly fewer ops at every $n=4^k$ ($k\ge 1$) |
| **`<4×4×4:48>` Rectangular at $\lambda = \frac{17}{3}$** | `d=(24,24,32)`, `112+141` ([arXiv:2609.12027](https://arxiv.org/abs/2609.12027)); `203-24ALT` `122+144` (PLinOpt) | **`d=(18,18,32)`**, `112` strictly `{-1,0,1}` res (`40+40+32`, 0 scales, 0 unegs) + **`115` conv** (`26+26+63`) | Ties $\lambda=\frac{17}{3}$; **`-26` conv ops**, input conv exp `-0.2075`, `-832.7M` ops at `n=4096` |
| **`<4×4×4:48>` Half-Integer Equilibration ($\{-1,-\frac12,0,\frac12,1\}$)** | `284` ops, `2.3350 / 3.2556` ([arXiv:2603.18699](https://arxiv.org/abs/2603.18699)); `accurate_261` (`261` ops, `/4` coeffs, `2.2500 / 3.2500`, PLinOpt) | **Strictly `{-1,-1/2,0,1/2,1}`** (zero `/4`), **`265` ops** (`78+79+108`, 0 unegs), $\log_4\gamma_{\infty,2} = \mathbf{2.27155}$, $\log_4\gamma_{2,2} = \mathbf{3.21002}$, global min $\gamma_2 = 64(1+\sqrt{2})$ preserved | `-19` ops & lower exponents vs. `acc2335`; vs. `accurate_261`: `+4` ops & `+0.0216` $\gamma_{\infty,2}$, trading for zero `/4` coeffs & `-0.0400` lower Frobenius $\gamma_{2,2}$ |
| **`<4×4×4:48>` Rational Equilibration ($\mathbb{Q}$)** | `2.3350 / 3.2556` ([arXiv:2603.18699](https://arxiv.org/abs/2603.18699)); `2.2500 / 3.2500` (PLinOpt `accurate_261`) | Exact Walsh–Hadamard family $X(a) = H_{\mathrm{sym}}\mathrm{diag}(a,1,a,1)$: **`2.21007`** ($a=\frac{29}{35}$) / **`2.21176`** ($a=\frac{5}{6}$); Frobenius **`3.20717`** ($a=\frac{15}{16}$) | Strictly improves on **both** `acc2335` and Dec 18 PLinOpt `accurate_261` on **both** exponents simultaneously (`-0.0399` $\log_4\gamma_{\infty,2}$, `-0.0428` $\log_4\gamma_{2,2}$) |
| **`<4×4×4:48>` Li–Wang–Hu Curve $s(t)$ over $\mathbb{Z}$** | Open ([arXiv:2607.15069](https://arxiv.org/abs/2607.15069) §6.4) | **Impossible for all $t \in \mathbb{C}^\times$**: all `64` $K_{8,8}$ two-layer $\mathcal{I}(4,4,4\mid 48)$-invariants $\equiv \frac{1}{4} \notin \mathbb{Z}_{(2)}$ in $\mathbb{Q}[t,t^{-1}]$ | Settled negatively on $s(t)$ + exact $\mathbb{F}_2 \to \mathbb{Z}/4\mathbb{Z}$ Hensel obstructions on all 4 published `4×4:47` mod-2 schemes |
| **`<3×3×3:23>` Alt-Basis (`{-1,0,1}`)** | `51+5=56` on `i12w219c23ci-008` ([arXiv:2609.32388](https://arxiv.org/abs/2609.32388), [arXiv:2611.12907](https://arxiv.org/abs/2611.12907) — 4 `i12` classes); `52` ([arXiv:2609.06588](https://arxiv.org/abs/2609.06588)) | Independent zero-Mathlib Lean 4 cert + C11 $\mathrm{GL}_9(\mathbb{Z})$ verifier for known `i12w219c23ci` (`51+5=56`), plus **single-shear Pareto tradeoff `52+3=55`** (`1` shear/side) | Reproduces known `51` optimum without Mathlib; **`-1` single-level total** (`55` vs `56`) |

---

## C11 / C++20 Reference Header (`c_avx2/fast_matmul_4x4_48.h`)

Supports **pluggable OpenBLAS / CBLAS leaf kernels** (`-DFMM_USE_CBLAS -lopenblas`) as well as a zero-dependency AVX2/FMA fallback, and **dynamic border peeling** for arbitrary square sizes $n \ge 1$ (including $n \not\equiv 0 \pmod 4$). Compiles cleanly under `-Wall -Wextra -Werror` in both C11 and C++20.

```c
#define FMM_USE_CBLAS            // optional: dispatch leaf GEMMs to OpenBLAS / BLIS cblas_{s,d}gemm
#include "fast_matmul_4x4_48.h"

// 1. Half-integer equilibrated 4x4:48 (265 ops, strictly {-1,-1/2,0,1/2,1}; handles any square n)
fmm_wr3a_halfint_f32(A, B, C, n, 512);
fmm_wr3a_halfint_f64(A, B, C, n, 512);

// 2. Square alternative-basis 4x4:48 (168 pure-integer res + 38 conv, lambda = 6.25; handles any n)
fmm_wr1_square16_f32(A, B, C, n, 512);      // full cold call (auto encodes & decodes)
fmm_wr1_res_f32(At, Bt, Ct, n, 512);        // pre-encoded inner 168-op kernel (amortized mode)
```

Compile and run the OpenBLAS comparison suite:
```bash
cd c_avx2
gcc -std=c11 -O3 -march=native -mavx2 -mfma -fopenmp -DFMM_USE_CBLAS -Wall -Wextra -Werror \
    bench_openblas.c -lopenblas -lm -o bench_openblas
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./bench_openblas
```

---

## Honest Empirical Benchmarks (Intel Core i5-10210U, GCC 16.1.0, OpenBLAS 0.3.33)

### 1. Throughput & Accuracy vs. Production OpenBLAS (`1T`, `-DFMM_USE_CBLAS`)
Full raw measurements in [`c_avx2/openblas_benchmark_results.json`](c_avx2/openblas_benchmark_results.json):

| Regime (1-Thread AVX2/FMA) | `OpenBLAS 1T` | `Strassen + OBLAS` | `can_204 + OBLAS` | `sq16 (168+38) + OBLAS` | `sq16 (pre-enc) + OBLAS` | `halfint (265) + OBLAS` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`f32`, `n=1024` (`cut=256`)** | **`93.86 GF` (`1.00×`)** | `43.20 GF` (`0.46×`) | `55.37 GF` (`0.59×`) | `40.33 GF` (`0.43×`) | `54.79 GF` (`0.58×`) | `27.03 GF` (`0.29×`) |
| **`f32`, `n=2048` (`cut=512`)** | **`92.23 GF` (`1.00×`)** | `59.93 GF` (`0.65×`) | `54.06 GF` (`0.59×`) | `60.33 GF` (`0.65×`) | `70.71 GF` (`0.77×`) | `68.43 GF` (`0.74×`) |
| **`f32`, `n=2049` (peeled `r=1`)** | **`89.74 GF` (`1.00×`)** | — | `68.66 GF` (`0.77×`) | `30.53 GF` (`0.34×`) | — | `68.83 GF` (`0.77×`) |
| **`f64`, `n=1024` (`cut=256`)** | **`34.05 GF` (`1.00×`)** | `24.81 GF` (`0.73×`) | `26.53 GF` (`0.78×`) | `19.74 GF` (`0.58×`) | `26.98 GF` (`0.79×`) | `13.95 GF` (`0.41×`) |
| **`f64`, `n=2048` (`cut=512`)** | **`40.61 GF` (`1.00×`)** | `30.05 GF` (`0.74×`) | `36.70 GF` (`0.90×`) | `28.91 GF` (`0.71×`) | `36.34 GF` (`0.90×`) | `37.07 GF` (`0.91×`) |
| **`f32` `rel_max` err @ `n=2048`** | **`2.73e-11`** | `7.35e-11` | `2.17e-10` | `2.48e-10` | `2.48e-10` | `5.85e-11` |

* **Takeaway:** Even using OpenBLAS itself at the leaves, raw OpenBLAS remains faster at $n \le 2048$ (though `halfint_265+OpenBLAS` reaches `0.91×` of raw OpenBLAS in `float64` at `n=2048` and `sq16_preenc+OpenBLAS` reaches `0.77×` in `float32`, both ahead of 1-level Strassen at `n=2048`). At 1 level (`n=2048`, `f32`), `halfint_265+OpenBLAS` cuts max error by `3.7×` relative to `can_204+OpenBLAS` (`5.85e-11` vs `2.17e-10`) while remaining `2.1×` above $O(n^3)$ OpenBLAS (`2.73e-11`).

### 2. Pure-Recursion Accuracy (`cutoff=1`, `n=256`, depth 4, 20 trials, `float32`)
Full measurements in [`c_avx2/benchmark_results.json`](c_avx2/benchmark_results.json):
* **Exact integer recursion (`cutoff=1`, `n = 4, 5, 7, 16, 17, 20, 21, 64, 65`):** bit-for-bit `0.000e+00` error across power-of-4 and dynamically peeled sizes for `sq16 (168+38)`, `halfint (265)`, and `can_204` ($\le 2.42\times 10^{-13}$ for rational `a=5/6`).
* **Depth-4 `float32` `rel_max` / `rel_frob` error (`n=256`, 20 trials):**
  * $O(n^3)$ Schoolbook: `6.60e-10` / `1.79e-8` (most accurate baseline)
  * `can_204` (`4×4:48`, non-equilibrated): `4.79e-7` / `1.44e-5`
  * `sq16 (168+38)`: `4.56e-7` / `1.36e-5`
  * `acc2335` ([arXiv:2603.18699](https://arxiv.org/abs/2603.18699), `284` ops): `9.17e-9` / **`3.97e-7`**
  * **`halfint (a=1, 265 ops)`**: `8.95e-9` / `4.11e-7` (`53.5×` lower max error than `can_204`, `2.4%` lower max error and `3.4%` higher Frobenius error than `acc2335`, with `19` fewer ops)
  * **`rational (a=5/6)`**: **`8.69e-9`** / `4.08e-7` (`55.1×` lower max error than `can_204`, `5.2%` lower max error than `acc2335`)

---

## Independent Verification (All Run in GitHub Actions CI)

### 1. 100% Zero-Float Pure-Python Master Verifier (~2 seconds, stdlib only)
```bash
python3 verify_all.py
```
Verifies every Brent identity (`4,096/4,096` and `729/729`), SLP gate replay (`0` unary negations on every `4×4:48` SLP), basis factorization, determinant, recurrence, exact $\mathbb{Q}(\sqrt{2})$ stability certificate, and all `4,096` symbolic $\mathbb{Q}[t,t^{-1}]$ Brent equations + `64` $K_{8,8}$ invariants using pure `fractions.Fraction`.

### 2. Standalone Zero-Mathlib Lean 4.37.1 Formalization (Built from Scratch in CI)
```bash
cd lean4
python3 gen_lean_proofs.py   # deterministically regenerates modules from ../certs/
lake build
lake env lean FastMatmulWorldRecords.lean
```
* **8 standalone modules**, **42 headline theorems** audited via `#print axioms` in both local builds and GitHub Actions CI (`verify-lean4` job): strictly standard core axioms `[propext, Classical.choice, Quot.sound]` only.
* **30,859 kernel-checked Brent tensor equations** (scalar + symbolic $\mathbb{Q}[t,t^{-1}]$) via a formally proved balanced base-$B$ 2D/3D Kronecker uniqueness theorem — **zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`, zero custom axioms**.

### 3. Exhaustive C11/OpenMP $\mathrm{GL}_9(\mathbb{Z})$ Optimality Verifier (~5–20 seconds)
```bash
python3 tools/gl9_verify/verify_gl9_optimality.py
```
Compiles (`-Wall -Wextra -Werror`) and executes exact coordinate-free Bareiss unimodular searchers over all $9$-row bases ($h \le 2$) and all exact $8+1$ bases ($h = 0$) on `i12w219c23ci`, independently confirming `51` inner additions ($12 + 13 + 26$) is globally optimal over all $9$-row unimodular bases on this class.

---

## Repository Structure

```text
├── c_avx2/
│   ├── fast_matmul_4x4_48.h            # Single-header C11/C++20 reference library (+ FMM_USE_CBLAS & peeling)
│   ├── gen_fast_matmul_header.py       # Byte-for-byte reproducible header generator
│   ├── baselines_bundled.json          # Self-contained 2026 baseline definitions
│   ├── bench_openblas.c                # OpenBLAS 0.3.33 apples-to-apples benchmark & peeling audit
│   ├── openblas_benchmark_results.json # Raw OpenBLAS 0.3.33 comparison measurements
│   ├── bench_fast_matmul.c             # Pure-recursion accuracy & standalone fallback suite
│   └── benchmark_results.json          # Raw pure-recursion accuracy measurements
├── certs/                              # 8 exact machine-readable JSON certificates
├── lean4/                              # Standalone zero-Mathlib Lean 4.37.1 formalization (8 modules, 42 theorems)
├── tools/
│   └── gl9_verify/                     # Standalone C11/OpenMP exhaustive GL_9(Z) verifier for 3x3:23
├── paper/
│   ├── fast_matmul_world_records.pdf   # Full publication manuscript
│   └── fast_matmul_world_records.tex   # LaTeX source
├── .github/workflows/verify.yml        # GitHub Actions CI (verify_all + C11/C++20 OpenBLAS + GL9 + full Lean 4 lake build)
├── verify_all.py                       # 100% zero-float pure-Python master verifier
└── LICENSE                             # MIT (code/certs/Lean) & CC-BY-4.0 (manuscript)
```

---

## Citation

```bibtex
@misc{henry2026fastmatmul48,
  author       = {Henry, Kias},
  title        = {Improved Alternative-Basis Circuits, Exact Walsh--Hadamard Stability Equilibration, and 2-Adic Obstructions for {$\langle 4\times 4\times 4 : 48\rangle$} Matrix Multiplication (with Lean 4 Certificates)},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {3.0},
  doi          = {10.5281/zenodo.25544503},
  url          = {https://zenodo.org/records/25544503}
}
```
