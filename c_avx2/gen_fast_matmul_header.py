#!/usr/bin/env python3
"""
Code-generates the single-header C11/C++20 AVX2/FMA <4x4x4 : 48> GEMM library
`fast_matmul_4x4_48.h` directly from the frozen exact JSON certificates
(zero manual transcription!) and the bundled 2026 baseline SLPs (`can_204`,
`arXiv:2609.12027` square16-173, `arXiv:2603.18699` accurate_2335).

Supports pluggable BLAS leaf kernels (`#define FMM_USE_CBLAS` for OpenBLAS/BLIS
`cblas_sgemm`/`cblas_dgemm`) as well as a zero-dependency AVX2/FMA fallback, and
dynamic border peeling for arbitrary square sizes n (including n % 4 != 0).
"""

from __future__ import annotations
from fractions import Fraction
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERTS = os.path.join(REPO, "certs")
BUNDLED_BASELINES = os.path.join(REPO, "c_avx2", "baselines_bundled.json")
OUT_H = os.path.join(REPO, "c_avx2", "fast_matmul_4x4_48.h")


def parse_slp_to_ops(lines, n_in, n_out):
    """
    Parse standardized SLP (inputs n0..n{n_in-1}, outputs o0..o{n_out-1}) into
    a list of clean C vector-block operations on contiguous arrays of length `len`
    (SIMD-vectorized over `k = 0..len-1`!).
    """
    ops = []
    out_map = [None] * n_out
    max_node = n_in - 1
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        s = s.rstrip(";").strip()
        lhs, rhs = [x.strip() for x in s.split(":=", 1)]
        if lhs.startswith("o"):
            oi = int(lhs[1:])
            m = re.fullmatch(r"([+-]?)(n(\d+))", rhs)
            assert m, f"Bad output: {s}"
            sgn = -1 if m.group(1) == "-" else 1
            out_map[oi] = (sgn, int(m.group(3)))
        else:
            li = int(lhs[1:])
            max_node = max(max_node, li)
            m_bin = re.fullmatch(r"n(\d+)\s*([+-])\s*n(\d+)", rhs)
            m_sc = re.fullmatch(r"n(\d+)\s*([*/])\s*(\d+)", rhs)
            if m_bin:
                ops.append(("bin", li, int(m_bin.group(1)), m_bin.group(2), int(m_bin.group(3))))
            elif m_sc:
                ops.append(("scale", li, int(m_sc.group(1)), m_sc.group(2), int(m_sc.group(3))))
            else:
                raise ValueError(f"Unsupported SLP op: {s}")
    assert all(x is not None for x in out_map)
    return ops, out_map, max_node + 1


def load_can204_slps(bundled):
    """Load exact bundled can_204 SLPs (arXiv:2609.12027) from baselines_bundled.json."""
    c = bundled["can_204_slps"]
    def unpack(side):
        ops = [tuple(x) for x in side["ops"]]
        out_map = [tuple(x) for x in side["out_map"]]
        return ops, out_map, int(side["n_nodes"])
    return unpack(c["L"]), unpack(c["R"]), unpack(c["P"])


def emit_slp_func_c(func_name, n_in, n_out, ops, out_map, n_nodes, scalar_type="double", ptr_mode="blocks"):
    """
    Emit an L1/L2-cache-resident tile-strip-mined, AVX2-auto-vectorizable C static inline
    function applying an SLP to `n_in` contiguous blocks of length `Blen` -> `n_out` blocks.
    Strip-mining in tiles of `FMM_SLP_TILE = 2048` elements keeps ALL intermediate DAG nodes
    100% resident in L1/L2 cache (8-16 KB per tile) instead of thrashing DRAM!
    """
    T = scalar_type
    half = "0.5f" if T == "float" else "0.5"
    two = "2.0f" if T == "float" else "2.0"

    first_out_for_node = {}
    for oi, (sgn, ni) in enumerate(out_map):
        if sgn == 1 and ni >= n_in and ni not in first_out_for_node:
            first_out_for_node[ni] = oi

    pool_idx = 0
    node_target = {}
    for op in ops:
        li = op[1]
        if li in first_out_for_node:
            oi = first_out_for_node[li]
            node_target[li] = f"(out_b[{oi}] + base)"
        else:
            node_target[li] = f"(tmp_tile + (size_t){pool_idx} * tlen)"
            pool_idx += 1

    lines = []
    lines.append(f"static inline void {func_name}(")
    lines.append(f"    {T} * const * __restrict__ in_b,")
    lines.append(f"    {T} * const * __restrict__ out_b,")
    lines.append(f"    {T} * __restrict__ tmp_tile,")
    lines.append(f"    size_t Blen)")
    lines.append("{")
    lines.append(f"    const size_t TILE = 2048;")
    lines.append(f"    for (size_t base = 0; base < Blen; base += TILE) {{")
    lines.append(f"        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);")
    lines.append(f"        const {T} * __restrict__ nd[{n_nodes}];")
    for i in range(n_in):
        lines.append(f"        nd[{i}] = in_b[{i}] + base;")

    for op in ops:
        if op[0] == "bin":
            _, li, a, sym, b = op
            dst = node_target[li]
            lines.append(f"        {{ {T} * __restrict__ d = {dst}; const {T} * __restrict__ x = nd[{a}]; const {T} * __restrict__ y = nd[{b}];")
            lines.append(f"          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] {sym} y[k];")
            lines.append(f"          nd[{li}] = d; }}")
        else:
            _, li, a, sym, c = op
            dst = node_target[li]
            if sym == "/" and c == 2:
                expr = f"x[k] * ({half})"
            elif sym == "*" and c == 2:
                expr = f"x[k] * ({two})"
            elif sym == "/":
                val = f"(1.0f / (float){c})" if T == "float" else f"(1.0 / (double){c})"
                expr = f"x[k] * {val}"
            else:
                val = f"(float){c}" if T == "float" else f"(double){c}"
                expr = f"x[k] * {val}"
            lines.append(f"        {{ {T} * __restrict__ d = {dst}; const {T} * __restrict__ x = nd[{a}];")
            lines.append(f"          for (size_t k = 0; k < tlen; ++k) d[k] = {expr};")
            lines.append(f"          nd[{li}] = d; }}")

    for oi, (sgn, ni) in enumerate(out_map):
        if ni in first_out_for_node and first_out_for_node[ni] == oi:
            continue
        if sgn == 1:
            lines.append(f"        memcpy(out_b[{oi}] + base, nd[{ni}], tlen * sizeof({T}));")
        else:
            lines.append(f"        {{ {T} * __restrict__ d = out_b[{oi}] + base; const {T} * __restrict__ x = nd[{ni}]; for (size_t k = 0; k < tlen; ++k) d[k] = -x[k]; }}")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines), pool_idx


def emit_matrix_apply_c(func_name, mat_str, n_in, n_out, scalar_type="double"):
    """Emit direct exact sparse linear map for rational schemes without dedicated SLP (e.g. a=5/6, accurate_2335 comparison)."""
    T = scalar_type
    lines = []
    lines.append(f"static inline void {func_name}({T} * const * __restrict__ in_b, {T} * const * __restrict__ out_b, size_t Blen) {{")
    for oi in range(n_out):
        terms = []
        for ii in range(n_in):
            f = Fraction(mat_str[oi][ii])
            if f != 0:
                terms.append((ii, f))
        lines.append(f"    {{ {T} * __restrict__ d = out_b[{oi}];")
        lines.append(f"      for (size_t k = 0; k < Blen; ++k) {{")
        expr_parts = []
        for ii, f in terms:
            if f == 1:
                expr_parts.append(f"+ in_b[{ii}][k]")
            elif f == -1:
                expr_parts.append(f"- in_b[{ii}][k]")
            else:
                lit = f"({f.numerator}.0f/{f.denominator}.0f)" if T == "float" else f"({f.numerator}.0/{f.denominator}.0)"
                expr_parts.append(f"+ {lit} * in_b[{ii}][k]")
        expr = " ".join(expr_parts)
        if expr.startswith("+ "):
            expr = expr[2:]
        lines.append(f"        d[k] = {expr};")
        lines.append("      } }")
    lines.append("}")
    return "\n".join(lines)


def main():
    with open(os.path.join(CERTS, "cert_4x4_48_square16_168ops.json")) as f:
        sq = json.load(f)
    with open(os.path.join(CERTS, "cert_4x4_48_stab_halfint_265ops.json")) as f:
        s6 = json.load(f)
    with open(os.path.join(CERTS, "cert_4x4_48_stab_rational_family.json")) as f:
        fam = json.load(f)
    with open(BUNDLED_BASELINES, encoding="utf-8") as f:
        bl = json.load(f)

    canL, canR, canP = load_can204_slps(bl)
    sq_La = parse_slp_to_ops(sq["slps"]["L_16alt"], 16, 48)
    sq_Ra = parse_slp_to_ops(sq["slps"]["R_16alt"], 16, 48)
    sq_Pa = parse_slp_to_ops(sq["slps"]["P_16alt"], 48, 16)
    sq_Lc = parse_slp_to_ops(sq["slps"]["L_16cob"], 16, 16)
    sq_Rc = parse_slp_to_ops(sq["slps"]["R_16cob"], 16, 16)
    sq_Pc = parse_slp_to_ops(sq["slps"]["P_16cob"], 16, 16)

    s6_L = parse_slp_to_ops(s6["slps"]["L"], 16, 48)
    s6_R = parse_slp_to_ops(s6["slps"]["R"], 16, 48)
    s6_P = parse_slp_to_ops(s6["slps"]["P"], 48, 16)

    os.makedirs(os.path.dirname(OUT_H), exist_ok=True)
    parts = []
    parts.append("""/*
 * fast_matmul_4x4_48.h — Single-Header C11/C++20 <4x4x4 : 48> Fast Matrix Multiplication
 * ======================================================================================
 * Auto-generated directly from zero-float verified exact rational certificates.
 *
 * Included <4x4x4 : 48> Recursive GEMM Kernels (exponent log4(48) ~= 2.79248):
 *   1. fmm_wr1_square16_{f32,f64}: Square Alternative-Basis (d=16, 168 pure-integer +/-
 *      residual ops in {-2,-1,0,1,2} + 38 conv ops, 0 scales, 0 unary negations,
 *      lambda = 25/4 = 6.25; improves on Dec 18 PLinOpt 169+43 and arXiv:2609.12027 173+109).
 *   2. fmm_wr3a_halfint_{f32,f64}: Strictly Half-Integer {-1,-1/2,0,1/2,1} Equilibrated
 *      Kernel (265 ops, 0 uneg, log4(gamma_{inf,2}) = 2.27155, log4(gamma_{2,2}) = 3.21002,
 *      preserving global min gamma_2 = 64(1+sqrt(2))).
 *   3. fmm_wr3b_a56_{f32,f64}: Rational Walsh-Hadamard Equilibrated Scheme a = 5/6
 *      (log4(gamma_{inf,2}) = 2.21176, log4(gamma_{2,2}) = 3.20963).
 *
 * Leaf GEMM Backend:
 *   - Define FMM_USE_CBLAS before including this header (and link -lopenblas or BLIS)
 *     to dispatch all leaf multiplications to production cblas_sgemm / cblas_dgemm.
 *   - Without FMM_USE_CBLAS, falls back to a portable self-contained AVX2/FMA microkernel
 *     (intended for zero-dependency verification; slower than tuned OpenBLAS/BLIS).
 *
 * Arbitrary Square Sizes:
 *   - Supports any square n >= 1 via dynamic border peeling (n = 4*q + r, r in {1,2,3}).
 *
 * Compile (with OpenBLAS):
 *   gcc -O3 -march=native -mavx2 -mfma -fopenmp -DFMM_USE_CBLAS prog.c -lopenblas -lm
 * Compile (standalone zero-dependency):
 *   gcc -O3 -march=native -mavx2 -mfma -fopenmp prog.c -lm
 */
#ifndef FAST_MATMUL_4X4_48_H
#define FAST_MATMUL_4X4_48_H

#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#ifdef FMM_USE_CBLAS
#if defined(__has_include)
#if __has_include(<cblas.h>)
#include <cblas.h>
#elif __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif
#else
#include <cblas.h>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline void *fmm_aligned_alloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    size_t sz = ((bytes + 63) / 64) * 64;
#ifdef _WIN32
    return _aligned_malloc(sz, 64);
#else
    return aligned_alloc(64, sz);
#endif
}

static inline void fmm_aligned_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

/* =========================================================================
 * Optimized AVX2 + FMA Register-Blocked Base-Case GEMM Microkernels
 * C[m x n] = A[m x k] * B[k x n] (row-major, contiguous square n x n)
 * ========================================================================= */
static inline void fmm_gemm_avx2_f64(const double * __restrict__ A,
                              const double * __restrict__ B,
                              double * __restrict__ C,
                              size_t n) {
    memset(C, 0, n * n * sizeof(double));
    const size_t BK = 64;
    const size_t BN = 64;
    for (size_t kk = 0; kk < n; kk += BK) {
        size_t kmax = (kk + BK < n) ? kk + BK : n;
        for (size_t jj = 0; jj < n; jj += BN) {
            size_t jmax = (jj + BN < n) ? jj + BN : n;
            size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                size_t j = jj;
                for (; j + 8 <= jmax; j += 8) {
                    __m256d c00 = _mm256_loadu_pd(&C[(i+0)*n + j]);
                    __m256d c01 = _mm256_loadu_pd(&C[(i+0)*n + j + 4]);
                    __m256d c10 = _mm256_loadu_pd(&C[(i+1)*n + j]);
                    __m256d c11 = _mm256_loadu_pd(&C[(i+1)*n + j + 4]);
                    __m256d c20 = _mm256_loadu_pd(&C[(i+2)*n + j]);
                    __m256d c21 = _mm256_loadu_pd(&C[(i+2)*n + j + 4]);
                    __m256d c30 = _mm256_loadu_pd(&C[(i+3)*n + j]);
                    __m256d c31 = _mm256_loadu_pd(&C[(i+3)*n + j + 4]);
                    for (size_t k = kk; k < kmax; ++k) {
                        __m256d b0 = _mm256_loadu_pd(&B[k*n + j]);
                        __m256d b1 = _mm256_loadu_pd(&B[k*n + j + 4]);
                        __m256d a0 = _mm256_broadcast_sd(&A[(i+0)*n + k]);
                        __m256d a1 = _mm256_broadcast_sd(&A[(i+1)*n + k]);
                        __m256d a2 = _mm256_broadcast_sd(&A[(i+2)*n + k]);
                        __m256d a3 = _mm256_broadcast_sd(&A[(i+3)*n + k]);
                        c00 = _mm256_fmadd_pd(a0, b0, c00);
                        c01 = _mm256_fmadd_pd(a0, b1, c01);
                        c10 = _mm256_fmadd_pd(a1, b0, c10);
                        c11 = _mm256_fmadd_pd(a1, b1, c11);
                        c20 = _mm256_fmadd_pd(a2, b0, c20);
                        c21 = _mm256_fmadd_pd(a2, b1, c21);
                        c30 = _mm256_fmadd_pd(a3, b0, c30);
                        c31 = _mm256_fmadd_pd(a3, b1, c31);
                    }
                    _mm256_storeu_pd(&C[(i+0)*n + j], c00);
                    _mm256_storeu_pd(&C[(i+0)*n + j + 4], c01);
                    _mm256_storeu_pd(&C[(i+1)*n + j], c10);
                    _mm256_storeu_pd(&C[(i+1)*n + j + 4], c11);
                    _mm256_storeu_pd(&C[(i+2)*n + j], c20);
                    _mm256_storeu_pd(&C[(i+2)*n + j + 4], c21);
                    _mm256_storeu_pd(&C[(i+3)*n + j], c30);
                    _mm256_storeu_pd(&C[(i+3)*n + j + 4], c31);
                }
                for (; j < jmax; ++j) {
                    double s0 = C[(i+0)*n + j], s1 = C[(i+1)*n + j], s2 = C[(i+2)*n + j], s3 = C[(i+3)*n + j];
                    for (size_t k = kk; k < kmax; ++k) {
                        double bk = B[k*n + j];
                        s0 += A[(i+0)*n + k] * bk; s1 += A[(i+1)*n + k] * bk;
                        s2 += A[(i+2)*n + k] * bk; s3 += A[(i+3)*n + k] * bk;
                    }
                    C[(i+0)*n + j] = s0; C[(i+1)*n + j] = s1; C[(i+2)*n + j] = s2; C[(i+3)*n + j] = s3;
                }
            }
            for (; i < n; ++i) {
                for (size_t k = kk; k < kmax; ++k) {
                    double aik = A[i*n + k];
                    for (size_t j = jj; j < jmax; ++j) C[i*n + j] += aik * B[k*n + j];
                }
            }
        }
    }
}

static inline void fmm_gemm_avx2_f32(const float * __restrict__ A,
                              const float * __restrict__ B,
                              float * __restrict__ C,
                              size_t n) {
    memset(C, 0, n * n * sizeof(float));
    const size_t BK = 64;
    const size_t BN = 64;
    for (size_t kk = 0; kk < n; kk += BK) {
        size_t kmax = (kk + BK < n) ? kk + BK : n;
        for (size_t jj = 0; jj < n; jj += BN) {
            size_t jmax = (jj + BN < n) ? jj + BN : n;
            size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                size_t j = jj;
                for (; j + 16 <= jmax; j += 16) {
                    __m256 c00 = _mm256_loadu_ps(&C[(i+0)*n + j]);
                    __m256 c01 = _mm256_loadu_ps(&C[(i+0)*n + j + 8]);
                    __m256 c10 = _mm256_loadu_ps(&C[(i+1)*n + j]);
                    __m256 c11 = _mm256_loadu_ps(&C[(i+1)*n + j + 8]);
                    __m256 c20 = _mm256_loadu_ps(&C[(i+2)*n + j]);
                    __m256 c21 = _mm256_loadu_ps(&C[(i+2)*n + j + 8]);
                    __m256 c30 = _mm256_loadu_ps(&C[(i+3)*n + j]);
                    __m256 c31 = _mm256_loadu_ps(&C[(i+3)*n + j + 8]);
                    for (size_t k = kk; k < kmax; ++k) {
                        __m256 b0 = _mm256_loadu_ps(&B[k*n + j]);
                        __m256 b1 = _mm256_loadu_ps(&B[k*n + j + 8]);
                        __m256 a0 = _mm256_broadcast_ss(&A[(i+0)*n + k]);
                        __m256 a1 = _mm256_broadcast_ss(&A[(i+1)*n + k]);
                        __m256 a2 = _mm256_broadcast_ss(&A[(i+2)*n + k]);
                        __m256 a3 = _mm256_broadcast_ss(&A[(i+3)*n + k]);
                        c00 = _mm256_fmadd_ps(a0, b0, c00);
                        c01 = _mm256_fmadd_ps(a0, b1, c01);
                        c10 = _mm256_fmadd_ps(a1, b0, c10);
                        c11 = _mm256_fmadd_ps(a1, b1, c11);
                        c20 = _mm256_fmadd_ps(a2, b0, c20);
                        c21 = _mm256_fmadd_ps(a2, b1, c21);
                        c30 = _mm256_fmadd_ps(a3, b0, c30);
                        c31 = _mm256_fmadd_ps(a3, b1, c31);
                    }
                    _mm256_storeu_ps(&C[(i+0)*n + j], c00);
                    _mm256_storeu_ps(&C[(i+0)*n + j + 8], c01);
                    _mm256_storeu_ps(&C[(i+1)*n + j], c10);
                    _mm256_storeu_ps(&C[(i+1)*n + j + 8], c11);
                    _mm256_storeu_ps(&C[(i+2)*n + j], c20);
                    _mm256_storeu_ps(&C[(i+2)*n + j + 8], c21);
                    _mm256_storeu_ps(&C[(i+3)*n + j], c30);
                    _mm256_storeu_ps(&C[(i+3)*n + j + 8], c31);
                }
                for (; j < jmax; ++j) {
                    float s0 = C[(i+0)*n + j], s1 = C[(i+1)*n + j], s2 = C[(i+2)*n + j], s3 = C[(i+3)*n + j];
                    for (size_t k = kk; k < kmax; ++k) {
                        float bk = B[k*n + j];
                        s0 += A[(i+0)*n + k] * bk; s1 += A[(i+1)*n + k] * bk;
                        s2 += A[(i+2)*n + k] * bk; s3 += A[(i+3)*n + k] * bk;
                    }
                    C[(i+0)*n + j] = s0; C[(i+1)*n + j] = s1; C[(i+2)*n + j] = s2; C[(i+3)*n + j] = s3;
                }
            }
            for (; i < n; ++i) {
                for (size_t k = kk; k < kmax; ++k) {
                    float aik = A[i*n + k];
                    for (size_t j = jj; j < jmax; ++j) C[i*n + j] += aik * B[k*n + j];
                }
            }
        }
    }
}

/* =========================================================================
 * Pluggable Leaf GEMM & Rectangular Border-Peeling Helpers
 * ========================================================================= */
static inline void fmm_leaf_gemm_f64(const double * __restrict__ A,
                                     const double * __restrict__ B,
                                     double * __restrict__ C,
                                     size_t n) {
#ifdef FMM_USE_CBLAS
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)n, (int)n, (int)n, 1.0, A, (int)n, B, (int)n, 0.0, C, (int)n);
#else
    fmm_gemm_avx2_f64(A, B, C, n);
#endif
}

static inline void fmm_leaf_gemm_f32(const float * __restrict__ A,
                                     const float * __restrict__ B,
                                     float * __restrict__ C,
                                     size_t n) {
#ifdef FMM_USE_CBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)n, (int)n, (int)n, 1.0f, A, (int)n, B, (int)n, 0.0f, C, (int)n);
#else
    fmm_gemm_avx2_f32(A, B, C, n);
#endif
}

static inline void fmm_rect_gemm_f64(const double *A, size_t lda,
                                     const double *B, size_t ldb,
                                     double *C, size_t ldc,
                                     size_t M, size_t N, size_t K, int add_to_c) {
#ifdef FMM_USE_CBLAS
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K, 1.0, A, (int)lda, B, (int)ldb,
                add_to_c ? 1.0 : 0.0, C, (int)ldc);
#else
    if (!add_to_c) {
        for (size_t i = 0; i < M; ++i) memset(C + i * ldc, 0, N * sizeof(double));
    }
    for (size_t i = 0; i < M; ++i) {
        double *ci = C + i * ldc;
        const double *ai = A + i * lda;
        for (size_t k = 0; k < K; ++k) {
            double aik = ai[k];
            const double *bk = B + k * ldb;
            for (size_t j = 0; j < N; ++j) ci[j] += aik * bk[j];
        }
    }
#endif
}

static inline void fmm_rect_gemm_f32(const float *A, size_t lda,
                                     const float *B, size_t ldb,
                                     float *C, size_t ldc,
                                     size_t M, size_t N, size_t K, int add_to_c) {
#ifdef FMM_USE_CBLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K, 1.0f, A, (int)lda, B, (int)ldb,
                add_to_c ? 1.0f : 0.0f, C, (int)ldc);
#else
    if (!add_to_c) {
        for (size_t i = 0; i < M; ++i) memset(C + i * ldc, 0, N * sizeof(float));
    }
    for (size_t i = 0; i < M; ++i) {
        float *ci = C + i * ldc;
        const float *ai = A + i * lda;
        for (size_t k = 0; k < K; ++k) {
            float aik = ai[k];
            const float *bk = B + k * ldb;
            for (size_t j = 0; j < N; ++j) ci[j] += aik * bk[j];
        }
    }
#endif
}

/* Dynamic border peeling: executes core_fn on leading m x m block (m = n - (n % 4)),
 * then completes O(r * n^2) border strips for r = n % 4 in {1, 2, 3}. */
#define FMM_DEFINE_PEEL_HELPER(SUF, T) \\
typedef void (*fmm_sq_kernel_##SUF)(const T*, const T*, T*, size_t, size_t); \\
static inline void fmm_peel4_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff, fmm_sq_kernel_##SUF core_fn) { \\
    size_t r = n & 3; \\
    size_t m = n - r; \\
    if (m == 0) { fmm_leaf_gemm_##SUF(A, B, C, n); return; } \\
    T *A00 = (T*)fmm_aligned_alloc(m * m * sizeof(T)); \\
    T *B00 = (T*)fmm_aligned_alloc(m * m * sizeof(T)); \\
    T *C00 = (T*)fmm_aligned_alloc(m * m * sizeof(T)); \\
    for (size_t i = 0; i < m; ++i) { \\
        memcpy(A00 + i * m, A + i * n, m * sizeof(T)); \\
        memcpy(B00 + i * m, B + i * n, m * sizeof(T)); \\
    } \\
    core_fn(A00, B00, C00, m, cutoff); \\
    for (size_t i = 0; i < m; ++i) memcpy(C + i * n, C00 + i * m, m * sizeof(T)); \\
    fmm_aligned_free(A00); fmm_aligned_free(B00); fmm_aligned_free(C00); \\
    /* C00 += A01 * B10 */ \\
    fmm_rect_gemm_##SUF(A + m, n, B + m * n, n, C, n, m, m, r, 1); \\
    /* C01 = A[0:m, 0:n] * B[0:n, m:n] */ \\
    fmm_rect_gemm_##SUF(A, n, B + m, n, C + m, n, m, r, n, 0); \\
    /* C1* = A[m:n, 0:n] * B[0:n, 0:n] */ \\
    fmm_rect_gemm_##SUF(A + m * n, n, B, n, C + m * n, n, r, n, n, 0); \\
}

FMM_DEFINE_PEEL_HELPER(f64, double)
FMM_DEFINE_PEEL_HELPER(f32, float)

/* Split / merge 4x4 block quadrants (row-major n x n <-> 16 contiguous q x q blocks, q = n/4) */
#define FMM_DEFINE_SPLIT_MERGE(SUF, T) \\
static inline void fmm_split4_##SUF(const T * __restrict__ M, T * __restrict__ out16, size_t n) { \\
    size_t q = n >> 2; \\
    size_t q2 = q * q; \\
    for (size_t bi = 0; bi < 4; ++bi) { \\
        for (size_t bj = 0; bj < 4; ++bj) { \\
            T *dst = out16 + (bi * 4 + bj) * q2; \\
            const T *src = M + (bi * q) * n + (bj * q); \\
            for (size_t r = 0; r < q; ++r) memcpy(dst + r * q, src + r * n, q * sizeof(T)); \\
        } \\
    } \\
} \\
static inline void fmm_merge4_##SUF(const T * __restrict__ in16, T * __restrict__ M, size_t n) { \\
    size_t q = n >> 2; \\
    size_t q2 = q * q; \\
    for (size_t bi = 0; bi < 4; ++bi) { \\
        for (size_t bj = 0; bj < 4; ++bj) { \\
            const T *src = in16 + (bi * 4 + bj) * q2; \\
            T *dst = M + (bi * q) * n + (bj * q); \\
            for (size_t r = 0; r < q; ++r) memcpy(dst + r * n, src + r * q, q * sizeof(T)); \\
        } \\
    } \\
}

FMM_DEFINE_SPLIT_MERGE(f64, double)
FMM_DEFINE_SPLIT_MERGE(f32, float)
""")

    # Emit SLP functions for both f64 and f32
    pool_sizes = {}
    for suf, T in [("f64", "double"), ("f32", "float")]:
        specs = [
            (f"slp_can204_L_{suf}", 16, 48, canL),
            (f"slp_can204_R_{suf}", 16, 48, canR),
            (f"slp_can204_P_{suf}", 48, 16, canP),
            (f"slp_wr1_Lalt_{suf}", 16, 48, sq_La),
            (f"slp_wr1_Ralt_{suf}", 16, 48, sq_Ra),
            (f"slp_wr1_Palt_{suf}", 48, 16, sq_Pa),
            (f"slp_wr1_Lcob_{suf}", 16, 16, sq_Lc),
            (f"slp_wr1_Rcob_{suf}", 16, 16, sq_Rc),
            (f"slp_wr1_Pcob_{suf}", 16, 16, sq_Pc),
            (f"slp_wr3a_L_{suf}",   16, 48, s6_L),
            (f"slp_wr3a_R_{suf}",   16, 48, s6_R),
            (f"slp_wr3a_P_{suf}",   48, 16, s6_P),
        ]
        for fname, ni, no, (ops, omap, nn) in specs:
            code, psz = emit_slp_func_c(fname, ni, no, ops, omap, nn, scalar_type=T)
            parts.append(code)
            pool_sizes[fname] = max(psz, 1)

        # Direct linear maps for accurate_2335 baseline and WR3B a=5/6 accuracy comparisons
        accL = bl["accurate_2335"]["L"]
        accR = bl["accurate_2335"]["R"]
        accP = bl["accurate_2335"]["P"]
        parts.append(emit_matrix_apply_c(f"mat_acc2335_L_{suf}", accL, 16, 48, T))
        parts.append(emit_matrix_apply_c(f"mat_acc2335_R_{suf}", accR, 16, 48, T))
        parts.append(emit_matrix_apply_c(f"mat_acc2335_P_{suf}", accP, 48, 16, T))

        m56 = fam["members"]["a_5_6"]["matrices"]
        parts.append(emit_matrix_apply_c(f"mat_wr3b_a56_L_{suf}", m56["L"], 16, 48, T))
        parts.append(emit_matrix_apply_c(f"mat_wr3b_a56_R_{suf}", m56["R"], 16, 48, T))
        parts.append(emit_matrix_apply_c(f"mat_wr3b_a56_P_{suf}", m56["P"], 48, 16, T))

    # Emit recursive drivers:
    # 1. Generic 4x4:48 standard-basis recursion (can204, wr3a_265, acc2335, wr3b_a56)
    # 2. WR #1 Square Alternative-Basis global CoB + 168-op pure-integer residual recursion!
    # 3. Strassen-Winograd 2x2:7 (15 adds)
    parts.append(f"""
#define FMM_POOL_CAN204_L {pool_sizes['slp_can204_L_f64']}
#define FMM_POOL_CAN204_R {pool_sizes['slp_can204_R_f64']}
#define FMM_POOL_CAN204_P {pool_sizes['slp_can204_P_f64']}
#define FMM_POOL_WR1_LA   {pool_sizes['slp_wr1_Lalt_f64']}
#define FMM_POOL_WR1_RA   {pool_sizes['slp_wr1_Ralt_f64']}
#define FMM_POOL_WR1_PA   {pool_sizes['slp_wr1_Palt_f64']}
#define FMM_POOL_WR1_LC   {pool_sizes['slp_wr1_Lcob_f64']}
#define FMM_POOL_WR1_RC   {pool_sizes['slp_wr1_Rcob_f64']}
#define FMM_POOL_WR1_PC   {pool_sizes['slp_wr1_Pcob_f64']}
#define FMM_POOL_WR3A_L   {pool_sizes['slp_wr3a_L_f64']}
#define FMM_POOL_WR3A_R   {pool_sizes['slp_wr3a_R_f64']}
#define FMM_POOL_WR3A_P   {pool_sizes['slp_wr3a_P_f64']}

#define FMM_DEFINE_RECURSIVE_DRIVERS(SUF, T) \\
/* ---- 1. Standard-basis 4x4:48 can_204 (arXiv:2609.12027) ---- */ \\
static inline void fmm_can204_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    if ((n & 3) != 0) {{ fmm_peel4_##SUF(A, B, C, n, cutoff, fmm_can204_##SUF); return; }} \\
    size_t q = n >> 2, q2 = q * q; \\
    size_t max_p = FMM_POOL_CAN204_P; if (FMM_POOL_CAN204_L > max_p) max_p = FMM_POOL_CAN204_L; if (FMM_POOL_CAN204_R > max_p) max_p = FMM_POOL_CAN204_R; \\
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *tmp    = (T*)fmm_aligned_alloc(max_p * 2048 * sizeof(T)); \\
    fmm_split4_##SUF(A, bufA16, n); \\
    fmm_split4_##SUF(B, bufB16, n); \\
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \\
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; }} \\
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; }} \\
    slp_can204_L_##SUF(pA16, pLA, tmp, q2); \\
    slp_can204_R_##SUF(pB16, pRB, tmp, q2); \\
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); \\
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    for (int i = 0; i < 48; ++i) pP[i] = bufP + i*q2; \\
    for (int i = 0; i < 48; ++i) fmm_can204_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \\
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); \\
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    for (int i = 0; i < 16; ++i) pC16[i] = bufC16 + i*q2; \\
    slp_can204_P_##SUF(pP, pC16, tmp, q2); \\
    fmm_merge4_##SUF(bufC16, C, n); \\
    fmm_aligned_free(bufC16); fmm_aligned_free(bufP); fmm_aligned_free(tmp); \\
}} \\
\\
/* ---- 2. OUR WR #1: Square d=16 Alternative-Basis (168 pure-integer res + 38 conv) ---- */ \\
/* Recursive multi-level basis transform phi_k = (M_cob)^{{\\otimes k}} on block-split layout! */ \\
static inline void fmm_wr1_cob_L_##SUF(T *X, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff || (n & 3) != 0) return; \\
    size_t q = n >> 2, q2 = q * q; \\
    T *in16  = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *out16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *tmp   = (T*)fmm_aligned_alloc(FMM_POOL_WR1_LC * 2048 * sizeof(T)); \\
    fmm_split4_##SUF(X, in16, n); \\
    /* Recurse on each 16 subblock first (tensor product Kronecker commute!) */ \\
    for (int i = 0; i < 16; ++i) fmm_wr1_cob_L_##SUF(in16 + i*q2, q, cutoff); \\
    T *pin[16], *pout[16]; \\
    for (int i = 0; i < 16; ++i) {{ pin[i] = in16 + i*q2; pout[i] = out16 + i*q2; }} \\
    slp_wr1_Lcob_##SUF(pin, pout, tmp, q2); \\
    fmm_merge4_##SUF(out16, X, n); \\
    fmm_aligned_free(in16); fmm_aligned_free(out16); fmm_aligned_free(tmp); \\
}} \\
static inline void fmm_wr1_cob_R_##SUF(T *X, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff || (n & 3) != 0) return; \\
    size_t q = n >> 2, q2 = q * q; \\
    T *in16  = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *out16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *tmp   = (T*)fmm_aligned_alloc(FMM_POOL_WR1_RC * 2048 * sizeof(T)); \\
    fmm_split4_##SUF(X, in16, n); \\
    for (int i = 0; i < 16; ++i) fmm_wr1_cob_R_##SUF(in16 + i*q2, q, cutoff); \\
    T *pin[16], *pout[16]; \\
    for (int i = 0; i < 16; ++i) {{ pin[i] = in16 + i*q2; pout[i] = out16 + i*q2; }} \\
    slp_wr1_Rcob_##SUF(pin, pout, tmp, q2); \\
    fmm_merge4_##SUF(out16, X, n); \\
    fmm_aligned_free(in16); fmm_aligned_free(out16); fmm_aligned_free(tmp); \\
}} \\
static inline void fmm_wr1_cob_P_##SUF(T *X, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff || (n & 3) != 0) return; \\
    size_t q = n >> 2, q2 = q * q; \\
    T *in16  = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *out16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *tmp   = (T*)fmm_aligned_alloc(FMM_POOL_WR1_PC * 2048 * sizeof(T)); \\
    fmm_split4_##SUF(X, in16, n); \\
    T *pin[16], *pout[16]; \\
    for (int i = 0; i < 16; ++i) {{ pin[i] = in16 + i*q2; pout[i] = out16 + i*q2; }} \\
    slp_wr1_Pcob_##SUF(pin, pout, tmp, q2); \\
    for (int i = 0; i < 16; ++i) fmm_wr1_cob_P_##SUF(out16 + i*q2, q, cutoff); \\
    fmm_merge4_##SUF(out16, X, n); \\
    fmm_aligned_free(in16); fmm_aligned_free(out16); fmm_aligned_free(tmp); \\
}} \\
static inline void fmm_wr1_res_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff || (n & 3) != 0) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    size_t q = n >> 2, q2 = q * q; \\
    size_t max_p = FMM_POOL_WR1_PA; if (FMM_POOL_WR1_LA > max_p) max_p = FMM_POOL_WR1_LA; if (FMM_POOL_WR1_RA > max_p) max_p = FMM_POOL_WR1_RA; \\
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *tmp    = (T*)fmm_aligned_alloc(max_p * 2048 * sizeof(T)); \\
    fmm_split4_##SUF(A, bufA16, n); \\
    fmm_split4_##SUF(B, bufB16, n); \\
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \\
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; }} \\
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; }} \\
    slp_wr1_Lalt_##SUF(pA16, pLA, tmp, q2); \\
    slp_wr1_Ralt_##SUF(pB16, pRB, tmp, q2); \\
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); \\
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    for (int i = 0; i < 48; ++i) pP[i] = bufP + i*q2; \\
    for (int i = 0; i < 48; ++i) fmm_wr1_res_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \\
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); \\
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    for (int i = 0; i < 16; ++i) pC16[i] = bufC16 + i*q2; \\
    slp_wr1_Palt_##SUF(pP, pC16, tmp, q2); \\
    fmm_merge4_##SUF(bufC16, C, n); \\
    fmm_aligned_free(bufC16); fmm_aligned_free(bufP); fmm_aligned_free(tmp); \\
}} \\
static inline void fmm_wr1_square16_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    if ((n & 3) != 0) {{ fmm_peel4_##SUF(A, B, C, n, cutoff, fmm_wr1_square16_##SUF); return; }} \\
    T *At = (T*)fmm_aligned_alloc(n * n * sizeof(T)); \\
    T *Bt = (T*)fmm_aligned_alloc(n * n * sizeof(T)); \\
    memcpy(At, A, n * n * sizeof(T)); \\
    memcpy(Bt, B, n * n * sizeof(T)); \\
    fmm_wr1_cob_L_##SUF(At, n, cutoff); \\
    fmm_wr1_cob_R_##SUF(Bt, n, cutoff); \\
    fmm_wr1_res_##SUF(At, Bt, C, n, cutoff); \\
    fmm_wr1_cob_P_##SUF(C, n, cutoff); \\
    fmm_aligned_free(At); fmm_aligned_free(Bt); \\
}} \\
\\
/* ---- 3. Half-Integer Equilibrated Scheme (a=1, 265 ops) ---- */ \\
static inline void fmm_wr3a_halfint_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    if ((n & 3) != 0) {{ fmm_peel4_##SUF(A, B, C, n, cutoff, fmm_wr3a_halfint_##SUF); return; }} \\
    size_t q = n >> 2, q2 = q * q; \\
    size_t max_p = FMM_POOL_WR3A_P; if (FMM_POOL_WR3A_L > max_p) max_p = FMM_POOL_WR3A_L; if (FMM_POOL_WR3A_R > max_p) max_p = FMM_POOL_WR3A_R; \\
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *tmp    = (T*)fmm_aligned_alloc(max_p * 2048 * sizeof(T)); \\
    fmm_split4_##SUF(A, bufA16, n); \\
    fmm_split4_##SUF(B, bufB16, n); \\
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \\
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; }} \\
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; }} \\
    slp_wr3a_L_##SUF(pA16, pLA, tmp, q2); \\
    slp_wr3a_R_##SUF(pB16, pRB, tmp, q2); \\
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); \\
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    for (int i = 0; i < 48; ++i) pP[i] = bufP + i*q2; \\
    for (int i = 0; i < 48; ++i) fmm_wr3a_halfint_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \\
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); \\
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    for (int i = 0; i < 16; ++i) pC16[i] = bufC16 + i*q2; \\
    slp_wr3a_P_##SUF(pP, pC16, tmp, q2); \\
    fmm_merge4_##SUF(bufC16, C, n); \\
    fmm_aligned_free(bufC16); fmm_aligned_free(bufP); fmm_aligned_free(tmp); \\
}} \\
\\
/* ---- 4. Prior Stability SOTA (arXiv:2603.18699 accurate_2335) & Rational a=5/6 ---- */ \\
static inline void fmm_acc2335_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    if ((n & 3) != 0) {{ fmm_peel4_##SUF(A, B, C, n, cutoff, fmm_acc2335_##SUF); return; }} \\
    size_t q = n >> 2, q2 = q * q; \\
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    fmm_split4_##SUF(A, bufA16, n); \\
    fmm_split4_##SUF(B, bufB16, n); \\
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \\
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }} \\
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }} \\
    mat_acc2335_L_##SUF(pA16, pLA, q2); \\
    mat_acc2335_R_##SUF(pB16, pRB, q2); \\
    for (int i = 0; i < 48; ++i) fmm_acc2335_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \\
    mat_acc2335_P_##SUF(pP, pC16, q2); \\
    fmm_merge4_##SUF(bufC16, C, n); \\
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \\
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); \\
}} \\
static inline void fmm_wr3b_a56_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    if ((n & 3) != 0) {{ fmm_peel4_##SUF(A, B, C, n, cutoff, fmm_wr3b_a56_##SUF); return; }} \\
    size_t q = n >> 2, q2 = q * q; \\
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \\
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \\
    fmm_split4_##SUF(A, bufA16, n); \\
    fmm_split4_##SUF(B, bufB16, n); \\
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \\
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }} \\
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }} \\
    mat_wr3b_a56_L_##SUF(pA16, pLA, q2); \\
    mat_wr3b_a56_R_##SUF(pB16, pRB, q2); \\
    for (int i = 0; i < 48; ++i) fmm_wr3b_a56_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \\
    mat_wr3b_a56_P_##SUF(pP, pC16, q2); \\
    fmm_merge4_##SUF(bufC16, C, n); \\
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \\
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); \\
}} \\
\\
/* ---- 5. Strassen-Winograd <2x2x2 : 7> (15 additions) ---- */ \\
static inline void fmm_strassen_winograd_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) {{ \\
    if (n <= cutoff || (n & 1) != 0) {{ fmm_leaf_gemm_##SUF(A, B, C, n); return; }} \\
    size_t h = n >> 1, h2 = h * h; \\
    T *W = (T*)fmm_aligned_alloc(20 * h2 * sizeof(T)); \\
    T *A11=W+0*h2, *A12=W+1*h2, *A21=W+2*h2, *A22=W+3*h2; \\
    T *B11=W+4*h2, *B12=W+5*h2, *B21=W+6*h2, *B22=W+7*h2; \\
    T *S1=W+8*h2, *S2=W+9*h2, *S3=W+10*h2, *S4=W+11*h2; \\
    T *T1=W+12*h2, *T2=W+13*h2, *T3=W+14*h2, *T4=W+15*h2; \\
    T *M1=W+16*h2, *M2=W+17*h2, *M3=W+18*h2, *M4=W+19*h2; \\
    for (size_t r = 0; r < h; ++r) {{ \\
        memcpy(A11+r*h, A+r*n, h*sizeof(T)); memcpy(A12+r*h, A+r*n+h, h*sizeof(T)); \\
        memcpy(A21+r*h, A+(r+h)*n, h*sizeof(T)); memcpy(A22+r*h, A+(r+h)*n+h, h*sizeof(T)); \\
        memcpy(B11+r*h, B+r*n, h*sizeof(T)); memcpy(B12+r*h, B+r*n+h, h*sizeof(T)); \\
        memcpy(B21+r*h, B+(r+h)*n, h*sizeof(T)); memcpy(B22+r*h, B+(r+h)*n+h, h*sizeof(T)); \\
    }} \\
    for (size_t k = 0; k < h2; ++k) {{ \\
        S1[k] = A21[k] + A22[k]; S2[k] = S1[k] - A11[k]; S3[k] = A11[k] - A21[k]; S4[k] = A12[k] - S2[k]; \\
        T1[k] = B12[k] - B11[k]; T2[k] = B22[k] - T1[k]; T3[k] = B22[k] - B12[k]; T4[k] = T2[k] - B21[k]; \\
    }} \\
    T *M5 = (T*)fmm_aligned_alloc(3 * h2 * sizeof(T)); T *M6 = M5 + h2, *M7 = M5 + 2*h2; \\
    fmm_strassen_winograd_##SUF(A11, B11, M1, h, cutoff); \\
    fmm_strassen_winograd_##SUF(A12, B21, M2, h, cutoff); \\
    fmm_strassen_winograd_##SUF(S4,  B22, M3, h, cutoff); \\
    fmm_strassen_winograd_##SUF(A22, T4,  M4, h, cutoff); \\
    fmm_strassen_winograd_##SUF(S1,  T1,  M5, h, cutoff); \\
    fmm_strassen_winograd_##SUF(S2,  T2,  M6, h, cutoff); \\
    fmm_strassen_winograd_##SUF(S3,  T3,  M7, h, cutoff); \\
    for (size_t r = 0; r < h; ++r) {{ \\
        for (size_t c = 0; c < h; ++c) {{ \\
            size_t k = r*h + c; \\
            T u1 = M1[k] + M2[k]; \\
            T u2 = M1[k] + M6[k]; \\
            T u3 = u2 + M7[k]; \\
            T u4 = u2 + M5[k]; \\
            C[r*n + c]         = u1; \\
            C[r*n + c + h]     = u4 + M3[k]; \\
            C[(r+h)*n + c]     = u3 - M4[k]; \\
            C[(r+h)*n + c + h] = u3 + M5[k]; \\
        }} \\
    }} \\
    fmm_aligned_free(M5); fmm_aligned_free(W); \\
}}

FMM_DEFINE_RECURSIVE_DRIVERS(f64, double)
FMM_DEFINE_RECURSIVE_DRIVERS(f32, float)

/* ---- Parallel OpenMP Top-Level Wrapper (parallelizes the 48 independent recursive products!) ---- */
#ifdef _OPENMP
static inline void fmm_wr1_square16_omp_f32(const float *A, const float *B, float *C, size_t n, size_t cutoff) {{
    if (n <= cutoff) {{ fmm_leaf_gemm_f32(A, B, C, n); return; }}
    if ((n & 3) != 0) {{ fmm_peel4_f32(A, B, C, n, cutoff, fmm_wr1_square16_omp_f32); return; }}
    size_t q = n >> 2, q2 = q * q;
    float *At = (float*)fmm_aligned_alloc(n * n * sizeof(float));
    float *Bt = (float*)fmm_aligned_alloc(n * n * sizeof(float));
    memcpy(At, A, n * n * sizeof(float));
    memcpy(Bt, B, n * n * sizeof(float));
    #pragma omp parallel sections
    {{
        #pragma omp section
        fmm_wr1_cob_L_f32(At, n, cutoff);
        #pragma omp section
        fmm_wr1_cob_R_f32(Bt, n, cutoff);
    }}
    size_t max_p = FMM_POOL_WR1_PA; if (FMM_POOL_WR1_LA > max_p) max_p = FMM_POOL_WR1_LA; if (FMM_POOL_WR1_RA > max_p) max_p = FMM_POOL_WR1_RA;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(At, bufA16, n);
    fmm_split4_f32(Bt, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }}
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }}
    #pragma omp parallel sections
    {{
        #pragma omp section
        slp_wr1_Lalt_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_wr1_Ralt_f32(pB16, pRB, tmp2, q2);
    }}
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_wr1_res_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_wr1_Palt_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, C, n);
    fmm_wr1_cob_P_f32(C, n, cutoff);
    fmm_aligned_free(At); fmm_aligned_free(Bt);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}}

/* Parallel OpenMP inner-only WR1 wrapper (for amortized/pre-encoded A, B in alternative basis!) */
static inline void fmm_wr1_res_omp_f32(const float *At, const float *Bt, float *Ct, size_t n, size_t cutoff) {{
    if (n <= cutoff || (n & 3) != 0) {{ fmm_leaf_gemm_f32(At, Bt, Ct, n); return; }}
    size_t q = n >> 2, q2 = q * q;
    size_t max_p = FMM_POOL_WR1_PA; if (FMM_POOL_WR1_LA > max_p) max_p = FMM_POOL_WR1_LA; if (FMM_POOL_WR1_RA > max_p) max_p = FMM_POOL_WR1_RA;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(At, bufA16, n);
    fmm_split4_f32(Bt, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }}
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }}
    #pragma omp parallel sections
    {{
        #pragma omp section
        slp_wr1_Lalt_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_wr1_Ralt_f32(pB16, pRB, tmp2, q2);
    }}
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_wr1_res_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_wr1_Palt_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, Ct, n);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}}

/* Parallel OpenMP can_204 and WR3A wrappers for apples-to-apples multi-threaded comparison */
static inline void fmm_can204_omp_f32(const float *A, const float *B, float *C, size_t n, size_t cutoff) {{
    if (n <= cutoff) {{ fmm_leaf_gemm_f32(A, B, C, n); return; }}
    if ((n & 3) != 0) {{ fmm_peel4_f32(A, B, C, n, cutoff, fmm_can204_omp_f32); return; }}
    size_t q = n >> 2, q2 = q * q;
    size_t max_p = FMM_POOL_CAN204_P; if (FMM_POOL_CAN204_L > max_p) max_p = FMM_POOL_CAN204_L; if (FMM_POOL_CAN204_R > max_p) max_p = FMM_POOL_CAN204_R;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(A, bufA16, n); fmm_split4_f32(B, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }}
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }}
    #pragma omp parallel sections
    {{
        #pragma omp section
        slp_can204_L_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_can204_R_f32(pB16, pRB, tmp2, q2);
    }}
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_can204_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_can204_P_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, C, n);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}}

static inline void fmm_wr3a_halfint_omp_f32(const float *A, const float *B, float *C, size_t n, size_t cutoff) {{
    if (n <= cutoff) {{ fmm_leaf_gemm_f32(A, B, C, n); return; }}
    if ((n & 3) != 0) {{ fmm_peel4_f32(A, B, C, n, cutoff, fmm_wr3a_halfint_omp_f32); return; }}
    size_t q = n >> 2, q2 = q * q;
    size_t max_p = FMM_POOL_WR3A_P; if (FMM_POOL_WR3A_L > max_p) max_p = FMM_POOL_WR3A_L; if (FMM_POOL_WR3A_R > max_p) max_p = FMM_POOL_WR3A_R;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(A, bufA16, n); fmm_split4_f32(B, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) {{ pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }}
    for (int i = 0; i < 48; ++i) {{ pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }}
    #pragma omp parallel sections
    {{
        #pragma omp section
        slp_wr3a_L_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_wr3a_R_f32(pB16, pRB, tmp2, q2);
    }}
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_wr3a_halfint_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_wr3a_P_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, C, n);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}}

static inline void fmm_gemm_avx2_omp_f32(const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C, size_t n) {{
    memset(C, 0, n * n * sizeof(float));
    const size_t BK = 64, BN = 64;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 4) {{
        for (size_t kk = 0; kk < n; kk += BK) {{
            size_t kmax = (kk + BK < n) ? kk + BK : n;
            for (size_t jj = 0; jj < n; jj += BN) {{
                size_t jmax = (jj + BN < n) ? jj + BN : n;
                for (size_t j = jj; j + 16 <= jmax; j += 16) {{
                    __m256 c00 = _mm256_loadu_ps(&C[(i+0)*n + j]);     __m256 c01 = _mm256_loadu_ps(&C[(i+0)*n + j + 8]);
                    __m256 c10 = _mm256_loadu_ps(&C[(i+1)*n + j]);     __m256 c11 = _mm256_loadu_ps(&C[(i+1)*n + j + 8]);
                    __m256 c20 = _mm256_loadu_ps(&C[(i+2)*n + j]);     __m256 c21 = _mm256_loadu_ps(&C[(i+2)*n + j + 8]);
                    __m256 c30 = _mm256_loadu_ps(&C[(i+3)*n + j]);     __m256 c31 = _mm256_loadu_ps(&C[(i+3)*n + j + 8]);
                    for (size_t k = kk; k < kmax; ++k) {{
                        __m256 b0 = _mm256_loadu_ps(&B[k*n + j]);     __m256 b1 = _mm256_loadu_ps(&B[k*n + j + 8]);
                        __m256 a0 = _mm256_broadcast_ss(&A[(i+0)*n + k]); __m256 a1 = _mm256_broadcast_ss(&A[(i+1)*n + k]);
                        __m256 a2 = _mm256_broadcast_ss(&A[(i+2)*n + k]); __m256 a3 = _mm256_broadcast_ss(&A[(i+3)*n + k]);
                        c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
                        c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
                        c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
                        c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
                    }}
                    _mm256_storeu_ps(&C[(i+0)*n + j], c00);     _mm256_storeu_ps(&C[(i+0)*n + j + 8], c01);
                    _mm256_storeu_ps(&C[(i+1)*n + j], c10);     _mm256_storeu_ps(&C[(i+1)*n + j + 8], c11);
                    _mm256_storeu_ps(&C[(i+2)*n + j], c20);     _mm256_storeu_ps(&C[(i+2)*n + j + 8], c21);
                    _mm256_storeu_ps(&C[(i+3)*n + j], c30);     _mm256_storeu_ps(&C[(i+3)*n + j + 8], c31);
                }}
            }}
        }}
    }}
}}
#endif

#ifdef __cplusplus
}}
#endif
#endif /* FAST_MATMUL_4X4_48_H */
""")

    with open(OUT_H, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts) + "\n")
    print(f"Generated {OUT_H} ({os.path.getsize(OUT_H)} bytes)")


if __name__ == "__main__":
    main()
