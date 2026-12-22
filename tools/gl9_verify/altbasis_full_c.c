#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "sidemin_lib.h"

/* Ultra-fast coordinate-free exact unimodular GL_9(Z) alt-basis optimizer!
   Supports h=0 (cost d-9), h=1 (cost d-8), AND h=2 (cost d-7) on 9-row bases,
   plus exact conversion-cost optimization across the best hits! */

static inline bool invert_unimodular_9x9(const int8_t B[9][9], int64_t B_inv[9][9]) {
    int64_t M[9][18];
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++) { M[i][j] = B[i][j]; M[i][9 + j] = (i == j) ? 1 : 0; }
    int64_t prev_piv = 1;
    for (int col = 0; col < 9; col++) {
        int piv_row = -1; int64_t best_abs = INT64_MAX;
        for (int r = col; r < 9; r++) {
            int64_t v = M[r][col];
            if (v != 0) {
                int64_t av = v < 0 ? -v : v;
                if (av < best_abs) { best_abs = av; piv_row = r; if (av == 1) break; }
            }
        }
        if (piv_row < 0) return false;
        if (piv_row != col) {
            for (int c = 0; c < 18; c++) { int64_t tmp = M[col][c]; M[col][c] = M[piv_row][c]; M[piv_row][c] = tmp; }
        }
        int64_t piv = M[col][col];
        for (int r = 0; r < 9; r++) {
            if (r == col) continue;
            int64_t factor = M[r][col];
            for (int c = col + 1; c < 18; c++) {
                __int128 num = (__int128)piv * M[r][c] - (__int128)factor * M[col][c];
                M[r][c] = (int64_t)(num / prev_piv);
            }
            M[r][col] = 0;
        }
        prev_piv = piv;
    }
    int64_t det = prev_piv;
    if (det != 1 && det != -1) return false;
    for (int r = 0; r < 9; r++)
        for (int j = 0; j < 9; j++)
            B_inv[r][j] = M[r][9 + j] * det;
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++) {
            int64_t s = 0;
            for (int k = 0; k < 9; k++) s += (int64_t)B[i][k] * B_inv[k][j];
            if (s != ((i == j) ? 1 : 0)) return false;
        }
    return true;
}

typedef struct { int idx[9]; } Combo9;
static Combo9 *g_combos = NULL;
static int g_n_combos = 0, g_cap_combos = 0;

static void gen_f2_indep_combos(int n_dist, const uint16_t *f2_rows,
                                int start, int depth, int cur[9],
                                uint16_t bpiv[9], int bbit[9]) {
    if (depth == 9) {
        if (g_n_combos >= g_cap_combos) {
            g_cap_combos = g_cap_combos ? g_cap_combos * 2 : 65536;
            g_combos = (Combo9 *)realloc(g_combos, (size_t)g_cap_combos * sizeof(Combo9));
        }
        memcpy(g_combos[g_n_combos++].idx, cur, 9 * sizeof(int));
        return;
    }
    int need = 9 - depth;
    for (int i = start; i <= n_dist - need; i++) {
        uint16_t x = f2_rows[i];
        for (int b = 0; b < depth; b++) if (x & (1U << bbit[b])) x ^= bpiv[b];
        if (x == 0) continue;
        cur[depth] = i;
        bpiv[depth] = x;
        bbit[depth] = __builtin_ctz((unsigned)x);
        gen_f2_indep_combos(n_dist, f2_rows, i + 1, depth + 1, cur, bpiv, bbit);
    }
}

/* Coordinate-free closure from 9 chosen rows of dist */
static inline bool cf_close0(const int8_t dist[][9], int n_dist, const TargetMap *tmap,
                             uint32_t all_m, const int idx[9],
                             int8_t pool[32][9], int *out_plen, uint32_t *out_mask) {
    (void)n_dist;
    int plen = 9; uint32_t cmask = 0;
    for (int r = 0; r < 9; r++) { memcpy(pool[r], dist[idx[r]], 9); cmask |= (1U << idx[r]); }
    int q = 0;
    while (q < plen && cmask != all_m) {
        int i = q++;
        for (int j = 0; j <= i; j++) {
            int8_t oc[9], ls, rs;
            for (int sub = 0; sub <= (j < i ? 1 : 0); sub++) {
                uint64_t k = vec9_comb(pool[i], pool[j], sub, oc, &ls, &rs);
                if (k == 0ULL || k == UINT64_MAX) continue;
                int tid = tmap_get(tmap, k);
                if (tid >= 0 && !(cmask & (1U << tid))) {
                    cmask |= (1U << tid);
                    memcpy(pool[plen++], dist[tid], 9);
                    if (cmask == all_m) { *out_plen = plen; *out_mask = cmask; return true; }
                }
            }
        }
    }
    *out_plen = plen; *out_mask = cmask;
    return (cmask == all_m);
}

static inline bool cf_check_h1(const int8_t dist[][9], int n_dist, const TargetMap *tmap,
                               uint32_t all_m, const int8_t pool0[32][9], int plen0, uint32_t cmask0) {
    HashSet2K s2; hset_clear(&s2);
    for (int t = 0; t < n_dist; t++) {
        if (cmask0 & (1U << t)) continue;
        for (int j = 0; j < plen0; j++) {
            int8_t oc[9], ls, rs;
            uint64_t k1 = vec9_comb(dist[t], pool0[j], 0, oc, &ls, &rs);
            if (k1 != 0ULL && k1 != UINT64_MAX) hset_insert(&s2, k1);
            uint64_t k2 = vec9_comb(dist[t], pool0[j], 1, oc, &ls, &rs);
            if (k2 != 0ULL && k2 != UINT64_MAX) hset_insert(&s2, k2);
        }
    }
    HashSet2K seen; hset_clear(&seen);
    for (int i = 0; i < plen0; i++) {
        for (int j = 0; j <= i; j++) {
            for (int sub = 0; sub <= (j < i ? 1 : 0); sub++) {
                int8_t hv[9], ls, rs;
                uint64_t kh = vec9_comb(pool0[i], pool0[j], sub, hv, &ls, &rs);
                if (kh == 0ULL || kh == UINT64_MAX) continue;
                if (!hset_has(&s2, kh)) continue;
                if (!hset_insert(&seen, kh)) continue;
                int8_t pool[32][9]; memcpy(pool, pool0, (size_t)plen0 * 9);
                memcpy(pool[plen0], hv, 9);
                int plen = plen0 + 1; uint32_t cmask = cmask0;
                int q = plen0;
                while (q < plen && cmask != all_m) {
                    int ii = q++;
                    for (int jj = 0; jj <= ii; jj++) {
                        int8_t oc[9], l2, r2;
                        for (int s2i = 0; s2i <= (jj < ii ? 1 : 0); s2i++) {
                            uint64_t k2 = vec9_comb(pool[ii], pool[jj], s2i, oc, &l2, &r2);
                            if (k2 == 0ULL || k2 == UINT64_MAX) continue;
                            int tid = tmap_get(tmap, k2);
                            if (tid >= 0 && !(cmask & (1U << tid))) {
                                cmask |= (1U << tid);
                                memcpy(pool[plen++], dist[tid], 9);
                                if (cmask == all_m) return true;
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}

typedef struct {
    int ci;
    int inner_g, inner_h;
    int conv_lb, b_nnz, max_mp, max_bi;
    int8_t B[9][9];
    int64_t B_inv[9][9];
} Hit;

#define TOP_K 64
static inline bool hit_better(const Hit *a, const Hit *b) {
    if (a->inner_g != b->inner_g) return a->inner_g < b->inner_g;
    if (a->conv_lb != b->conv_lb) return a->conv_lb < b->conv_lb;
    if (a->b_nnz != b->b_nnz) return a->b_nnz < b->b_nnz;
    if (a->max_mp != b->max_mp) return a->max_mp < b->max_mp;
    return a->max_bi < b->max_bi;
}
static void add_hit(Hit arr[TOP_K], int *cnt, const Hit *h) {
    int n = *cnt;
    if (n < TOP_K) { arr[n++] = *h; *cnt = n; }
    else if (hit_better(h, &arr[n - 1])) arr[n - 1] = *h;
    else return;
    int pos = n - 1;
    while (pos > 0 && hit_better(&arr[pos], &arr[pos - 1])) {
        Hit tmp = arr[pos - 1]; arr[pos - 1] = arr[pos]; arr[pos] = tmp; pos--;
    }
}
static inline void b_proxy(const int8_t B[9][9], int *nb, int *nnz) {
    int a = 0, b = 0;
    for (int r = 0; r < 9; r++) {
        int rz = 0, rs = 0;
        for (int c = 0; c < 9; c++) {
            int av = B[r][c] < 0 ? -B[r][c] : B[r][c];
            if (av) { rz++; rs += av; b++; }
        }
        if (!(rz == 1 && rs == 1)) a++;
    }
    *nb = a; *nnz = b;
}

int main(int argc, char **argv) {
    int max_h_req = 2;
    if (argc > 1) max_h_req = atoi(argv[1]);
    int n_rows;
    if (scanf("%d", &n_rows) != 1 || n_rows <= 0 || n_rows > 64) return 1;
    int8_t M[64][9];
    for (int i = 0; i < n_rows; i++)
        for (int j = 0; j < 9; j++) { int v; if (scanf("%d", &v) != 1) return 1; M[i][j] = (int8_t)v; }

    int8_t dist[32][9];
    uint16_t f2_rows[32];
    TargetMap tmap; tmap_init(&tmap);
    int n_dist = 0;
    for (int i = 0; i < n_rows; i++) {
        int8_t oc[9], sgn;
        uint64_t k = vec9_pack_canon(M[i], &sgn, oc);
        if (k == 0ULL || k == UINT64_MAX) continue;
        if (tmap_get(&tmap, k) >= 0) continue;
        if (n_dist >= 32) return 1;
        memcpy(dist[n_dist], oc, 9);
        tmap_put(&tmap, k, (int8_t)n_dist);
        uint16_t mask = 0;
        for (int c = 0; c < 9; c++) if (oc[c] & 1) mask |= (uint16_t)(1U << c);
        f2_rows[n_dist++] = mask;
    }
    uint32_t all_m = (n_dist == 32) ? 0xFFFFFFFFU : ((1U << n_dist) - 1U);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int cur[9]; uint16_t bpiv[9]; int bbit[9];
    g_n_combos = 0;
    gen_f2_indep_combos(n_dist, f2_rows, 0, 0, cur, bpiv, bbit);

    Hit top[TOP_K]; int cnt = 0;
    int found_h = -1;

    /* Pass 0: h=0 coordinate-free (blazing ~5ms!) */
    int hits_h0 = 0;
    #pragma omp parallel reduction(+:hits_h0)
    {
        Hit loc[TOP_K]; int lcnt = 0;
        #pragma omp for schedule(dynamic, 512)
        for (int ci = 0; ci < g_n_combos; ci++) {
            int8_t pool[32][9]; int plen; uint32_t cmask;
            if (!cf_close0(dist, n_dist, &tmap, all_m, g_combos[ci].idx, pool, &plen, &cmask)) continue;
            int8_t B[9][9];
            for (int r = 0; r < 9; r++) memcpy(B[r], dist[g_combos[ci].idx[r]], 9);
            int64_t B_inv[9][9];
            if (!invert_unimodular_9x9(B, B_inv)) continue;
            int mp = 0, mbi = 0; bool ovf = false;
            for (int r = 0; r < n_dist && !ovf; r++)
                for (int c = 0; c < 9; c++) {
                    int64_t s = 0;
                    for (int k = 0; k < 9; k++) s += (int64_t)dist[r][k] * B_inv[k][c];
                    int64_t as = s < 0 ? -s : s;
                    if (as > SM_COORD_LIMIT) { ovf = true; break; }
                    if ((int)as > mp) mp = (int)as;
                }
            if (ovf) continue;
            for (int r = 0; r < 9; r++) for (int c = 0; c < 9; c++) {
                int64_t av = B_inv[r][c] < 0 ? -B_inv[r][c] : B_inv[r][c];
                if ((int)av > mbi) mbi = (int)av;
            }
            hits_h0++;
            Hit h; h.ci = ci; h.inner_g = n_dist - 9; h.inner_h = 0;
            b_proxy(B, &h.conv_lb, &h.b_nnz);
            h.max_mp = mp; h.max_bi = mbi;
            memcpy(h.B, B, sizeof(B)); memcpy(h.B_inv, B_inv, sizeof(B_inv));
            add_hit(loc, &lcnt, &h);
        }
        #pragma omp critical
        { for (int i = 0; i < lcnt; i++) add_hit(top, &cnt, &loc[i]); }
    }
    if (cnt > 0) found_h = 0;

    /* Pass 1: h=1 coordinate-free (if h=0 failed and max_h_req >= 1) */
    int hits_h1 = 0;
    if (found_h < 0 && max_h_req >= 1) {
        #pragma omp parallel reduction(+:hits_h1)
        {
            Hit loc[TOP_K]; int lcnt = 0;
            #pragma omp for schedule(dynamic, 256)
            for (int ci = 0; ci < g_n_combos; ci++) {
                int8_t pool[32][9]; int plen; uint32_t cmask;
                cf_close0(dist, n_dist, &tmap, all_m, g_combos[ci].idx, pool, &plen, &cmask);
                if (!cf_check_h1(dist, n_dist, &tmap, all_m, pool, plen, cmask)) continue;
                int8_t B[9][9];
                for (int r = 0; r < 9; r++) memcpy(B[r], dist[g_combos[ci].idx[r]], 9);
                int64_t B_inv[9][9];
                if (!invert_unimodular_9x9(B, B_inv)) continue;
                int mp = 0, mbi = 0; bool ovf = false;
                for (int r = 0; r < n_dist && !ovf; r++)
                    for (int c = 0; c < 9; c++) {
                        int64_t s = 0;
                        for (int k = 0; k < 9; k++) s += (int64_t)dist[r][k] * B_inv[k][c];
                        int64_t as = s < 0 ? -s : s;
                        if (as > SM_COORD_LIMIT) { ovf = true; break; }
                        if ((int)as > mp) mp = (int)as;
                    }
                if (ovf) continue;
                for (int r = 0; r < 9; r++) for (int c = 0; c < 9; c++) {
                    int64_t av = B_inv[r][c] < 0 ? -B_inv[r][c] : B_inv[r][c];
                    if ((int)av > mbi) mbi = (int)av;
                }
                hits_h1++;
                Hit h; h.ci = ci; h.inner_g = n_dist - 8; h.inner_h = 1;
                b_proxy(B, &h.conv_lb, &h.b_nnz);
                h.max_mp = mp; h.max_bi = mbi;
                memcpy(h.B, B, sizeof(B)); memcpy(h.B_inv, B_inv, sizeof(B_inv));
                add_hit(loc, &lcnt, &h);
            }
            #pragma omp critical
            { for (int i = 0; i < lcnt; i++) add_hit(top, &cnt, &loc[i]); }
        }
        if (cnt > 0) found_h = 1;
    }

    /* Pass 2: h=2 on top 256 bases sorted by (max closure0 coverage, min conv_lb) if h=0,1 failed! */
    if (found_h < 0 && max_h_req >= 2) {
        typedef struct { int ci; int cov0; int conv_lb; int b_nnz; } RankB;
        RankB *rb = (RankB *)malloc((size_t)g_n_combos * sizeof(RankB));
        int n_rb = 0;
        #pragma omp parallel for schedule(dynamic, 512)
        for (int ci = 0; ci < g_n_combos; ci++) {
            int8_t pool[32][9]; int plen; uint32_t cmask;
            cf_close0(dist, n_dist, &tmap, all_m, g_combos[ci].idx, pool, &plen, &cmask);
            int8_t B[9][9];
            for (int r = 0; r < 9; r++) memcpy(B[r], dist[g_combos[ci].idx[r]], 9);
            int nb, nnz; b_proxy(B, &nb, &nnz);
            rb[ci] = (RankB){ci, __builtin_popcount(cmask), nb, nnz};
        }
        n_rb = g_n_combos;
        /* Pick top 256 by highest cov0, then lowest conv_lb */
        int limit = n_rb < 256 ? n_rb : 256;
        for (int i = 0; i < limit; i++) {
            int best = i;
            for (int j = i + 1; j < n_rb; j++) {
                if (rb[j].cov0 > rb[best].cov0 ||
                    (rb[j].cov0 == rb[best].cov0 && rb[j].conv_lb < rb[best].conv_lb) ||
                    (rb[j].cov0 == rb[best].cov0 && rb[j].conv_lb == rb[best].conv_lb && rb[j].b_nnz < rb[best].b_nnz))
                    best = j;
            }
            RankB tmp = rb[i]; rb[i] = rb[best]; rb[best] = tmp;
        }
        #pragma omp parallel
        {
            Hit loc[TOP_K]; int lcnt = 0;
            #pragma omp for schedule(dynamic, 4)
            for (int ri = 0; ri < limit; ri++) {
                int ci = rb[ri].ci;
                int8_t B[9][9];
                for (int r = 0; r < 9; r++) memcpy(B[r], dist[g_combos[ci].idx[r]], 9);
                int64_t B_inv[9][9];
                if (!invert_unimodular_9x9(B, B_inv)) continue;
                int8_t dist_p[32][9]; int mp = 0, mbi = 0; bool ovf = false;
                for (int r = 0; r < n_dist && !ovf; r++)
                    for (int c = 0; c < 9; c++) {
                        int64_t s = 0;
                        for (int k = 0; k < 9; k++) s += (int64_t)dist[r][k] * B_inv[k][c];
                        int64_t as = s < 0 ? -s : s;
                        if (as > SM_COORD_LIMIT) { ovf = true; break; }
                        if ((int)as > mp) mp = (int)as;
                        dist_p[r][c] = (int8_t)s;
                    }
                if (ovf) continue;
                SideMinResult sm = sidemin_solve(dist_p, n_dist, 2, 15000);
                if (sm.best_helpers >= 0 && sm.best_helpers <= 2) {
                    for (int r = 0; r < 9; r++) for (int c = 0; c < 9; c++) {
                        int64_t av = B_inv[r][c] < 0 ? -B_inv[r][c] : B_inv[r][c];
                        if ((int)av > mbi) mbi = (int)av;
                    }
                    Hit h; h.ci = ci; h.inner_g = sm.total_gates; h.inner_h = sm.best_helpers;
                    b_proxy(B, &h.conv_lb, &h.b_nnz);
                    h.max_mp = mp; h.max_bi = mbi;
                    memcpy(h.B, B, sizeof(B)); memcpy(h.B_inv, B_inv, sizeof(B_inv));
                    add_hit(loc, &lcnt, &h);
                }
            }
            #pragma omp critical
            { for (int i = 0; i < lcnt; i++) add_hit(top, &cnt, &loc[i]); }
        }
        free(rb);
        if (cnt > 0) found_h = 2;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("n_dist=%d f2_indep=%d hits_h0=%d hits_h1=%d found_h=%d time_ms=%.1f\n",
           n_dist, g_n_combos, hits_h0, hits_h1, found_h, ms);

    if (cnt > 0) {
        int best_i = 0, best_conv = 999, best_mp = 999;
        for (int i = 0; i < cnt; i++) {
            SideMinResult sc = sidemin_solve(top[i].B, 9, 3, 10000);
            int cg = sc.best_helpers >= 0 ? sc.total_gates : (top[i].conv_lb + 4);
            if (cg < best_conv || (cg == best_conv && top[i].max_mp < best_mp)) {
                best_i = i; best_conv = cg; best_mp = top[i].max_mp;
            }
        }
        const Hit *b = &top[best_i];
        printf("BEST: inner=%d (h=%d) conv=%d (lb=%d nnzB=%d) sum=%d max|M'|=%d max|B^-1|=%d\n",
               b->inner_g, b->inner_h, best_conv, b->conv_lb, b->b_nnz,
               b->inner_g + best_conv, b->max_mp, b->max_bi);
        printf("BASIS:\n");
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++) printf("%2d%s", b->B[r][c], c == 8 ? "\n" : " ");
    } else {
        printf("BEST: NONE\n");
    }
    free(g_combos);
    return 0;
}
