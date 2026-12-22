#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "sidemin_lib.h"

/* Exact 8-rows-of-M + 1-arbitrary-helper unimodular GL_9(Z) basis finder!
   Theorem: If B = S_8 U {v} in GL_9(Z) gives h=0 on M*B^{-1} (achieving d - 8 inner adds!),
   then v MUST equal canon(t +- w) for some uncovered target t not in span(S_8) and some w in cl_T(S_8).
   Furthermore, det(S_8 U {v}) == +-1 iff det(S_8 U {t}) == +-1! */

static inline bool invert_unimodular_9x9(const int8_t B[9][9], int64_t B_inv[9][9]) {
    int64_t M[9][18];
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            M[i][j] = B[i][j];
            M[i][9 + j] = (i == j) ? 1 : 0;
        }
    }
    int64_t prev_piv = 1;
    for (int col = 0; col < 9; col++) {
        int piv_row = -1;
        int64_t best_abs = INT64_MAX;
        for (int r = col; r < 9; r++) {
            int64_t v = M[r][col];
            if (v != 0) {
                int64_t av = (v < 0) ? -v : v;
                if (av < best_abs) { best_abs = av; piv_row = r; if (av == 1) break; }
            }
        }
        if (piv_row < 0) return false;
        if (piv_row != col) {
            for (int c = 0; c < 18; c++) {
                int64_t tmp = M[col][c]; M[col][c] = M[piv_row][c]; M[piv_row][c] = tmp;
            }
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

typedef struct { int idx[8]; } Combo8;
static Combo8 *g_c8 = NULL;
static int g_nc8 = 0, g_cap8 = 0;

static void gen_f2_indep_8(int n_dist, const uint16_t *f2_rows,
                           int start, int depth, int cur[8],
                           uint16_t bpiv[8], int bbit[8]) {
    if (depth == 8) {
        if (g_nc8 >= g_cap8) {
            g_cap8 = g_cap8 ? g_cap8 * 2 : 65536;
            g_c8 = (Combo8 *)realloc(g_c8, (size_t)g_cap8 * sizeof(Combo8));
        }
        memcpy(g_c8[g_nc8++].idx, cur, 8 * sizeof(int));
        return;
    }
    int need = 8 - depth;
    for (int i = start; i <= n_dist - need; i++) {
        uint16_t x = f2_rows[i];
        for (int b = 0; b < depth; b++) if (x & (1U << bbit[b])) x ^= bpiv[b];
        if (x == 0) continue;
        cur[depth] = i;
        bpiv[depth] = x;
        bbit[depth] = __builtin_ctz((unsigned)x);
        gen_f2_indep_8(n_dist, f2_rows, i + 1, depth + 1, cur, bpiv, bbit);
    }
}

/* Close pool starting from initial vectors (arbitrary size pool_len <= 9) against dist[0..n_dist-1] */
static void close_arbitrary(const int8_t dist[][9], int n_dist,
                            const uint64_t *dist_keys, const TargetMap *tmap,
                            int8_t pool[][9], int *pool_len, uint32_t *cov_mask) {
    int q = 0;
    uint32_t all_m = (n_dist == 32) ? 0xFFFFFFFFU : ((1U << n_dist) - 1U);
    while (q < *pool_len && *cov_mask != all_m) {
        int i = q++;
        for (int j = 0; j <= i; j++) {
            int8_t oc[9], ls, rs;
            for (int sub = 0; sub <= (j < i ? 1 : 0); sub++) {
                uint64_t k = vec9_comb(pool[i], pool[j], sub, oc, &ls, &rs);
                if (k == 0ULL || k == UINT64_MAX) continue;
                int tid = tmap_get(tmap, k);
                if (tid >= 0 && !(*cov_mask & (1U << tid))) {
                    *cov_mask |= (1U << tid);
                    memcpy(pool[*pool_len], dist[tid], 9);
                    (*pool_len)++;
                    if (*cov_mask == all_m) return;
                }
            }
        }
    }
    (void)dist_keys;
}

int main(void) {
    int n_rows;
    if (scanf("%d", &n_rows) != 1 || n_rows <= 0 || n_rows > 64) return 1;
    int8_t M[64][9];
    for (int i = 0; i < n_rows; i++)
        for (int j = 0; j < 9; j++) { int v; if (scanf("%d", &v) != 1) return 1; M[i][j] = (int8_t)v; }

    int8_t dist[64][9];
    uint64_t dist_keys[64];
    uint16_t f2_rows[64];
    int n_dist = 0;
    TargetMap tmap;
    tmap_init(&tmap);
    for (int i = 0; i < n_rows; i++) {
        int8_t oc[9], sgn;
        uint64_t k = vec9_pack_canon(M[i], &sgn, oc);
        if (k == 0ULL || k == UINT64_MAX) continue;
        if (tmap_get(&tmap, k) >= 0) continue;
        memcpy(dist[n_dist], oc, 9);
        dist_keys[n_dist] = k;
        tmap_put(&tmap, k, (int8_t)n_dist);
        uint16_t mask = 0;
        for (int c = 0; c < 9; c++) if (oc[c] & 1) mask |= (uint16_t)(1U << c);
        f2_rows[n_dist] = mask;
        n_dist++;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int cur[8]; uint16_t bpiv[8]; int bbit[8];
    g_nc8 = 0;
    gen_f2_indep_8(n_dist, f2_rows, 0, 0, cur, bpiv, bbit);

    int found_total = 0;
    int best_conv = 999;
    int8_t best_B[9][9];
    int best_mp = 999;
    bool has_best = false;

    uint32_t all_m = (n_dist == 32) ? 0xFFFFFFFFU : ((1U << n_dist) - 1U);

    #pragma omp parallel reduction(+:found_total)
    {
        int loc_conv = 999, loc_mp = 999;
        int8_t loc_B[9][9];
        bool loc_has = false;

        #pragma omp for schedule(dynamic, 256)
        for (int ci = 0; ci < g_nc8; ci++) {
            int8_t pool0[32][9];
            int plen0 = 8;
            uint32_t cmask0 = 0;
            for (int r = 0; r < 8; r++) {
                int id = g_c8[ci].idx[r];
                memcpy(pool0[r], dist[id], 9);
                cmask0 |= (1U << id);
            }
            /* Close the 8 rows alone! */
            close_arbitrary(dist, n_dist, dist_keys, &tmap, pool0, &plen0, &cmask0);

            /* Build F2 basis of the 8 rows to quickly check if candidate v is F2-indep! */
            uint16_t f2b[8]; int f2bit[8];
            for (int r = 0; r < 8; r++) {
                uint16_t x = f2_rows[g_c8[ci].idx[r]];
                for (int b = 0; b < r; b++) if (x & (1U << f2bit[b])) x ^= f2b[b];
                f2b[r] = x;
                f2bit[r] = __builtin_ctz((unsigned)x);
            }

            /* Candidate v = canon(t +- w) for uncovered t and w in pool0! */
            HashSet2K seen_v;
            hset_clear(&seen_v);

            for (int t = 0; t < n_dist; t++) {
                if (cmask0 & (1U << t)) continue;
                /* Check if t is F2-independent of S_8; if not, t +- w (w in span(S_8)) is ALSO not F2-indep! */
                uint16_t xt = f2_rows[t];
                for (int b = 0; b < 8; b++) if (xt & (1U << f2bit[b])) xt ^= f2b[b];
                if (xt == 0) continue;

                for (int wi = 0; wi < plen0; wi++) {
                    for (int sub = 0; sub <= 1; sub++) {
                        int8_t v[9], ls, rs;
                        uint64_t kv = vec9_comb(dist[t], pool0[wi], sub, v, &ls, &rs);
                        if (kv == 0ULL || kv == UINT64_MAX) continue;
                        if (tmap_get(&tmap, kv) >= 0) continue; /* skip if v is already a row of M (9-row case) */
                        if (!hset_insert(&seen_v, kv)) continue;

                        /* Test closure of pool0 U {v}!
                           NOTE: closure in original coordinates is IDENTICAL to closure in B^{-1} coordinates! */
                        int8_t pool1[32][9];
                        memcpy(pool1, pool0, (size_t)plen0 * 9);
                        memcpy(pool1[plen0], v, 9);
                        int plen1 = plen0 + 1;
                        uint32_t cmask1 = cmask0;
                        /* Only need to propagate from index plen0! */
                        int q = plen0;
                        while (q < plen1 && cmask1 != all_m) {
                            int ii = q++;
                            for (int jj = 0; jj <= ii; jj++) {
                                int8_t oc[9], l2, r2;
                                for (int s2 = 0; s2 <= (jj < ii ? 1 : 0); s2++) {
                                    uint64_t k2 = vec9_comb(pool1[ii], pool1[jj], s2, oc, &l2, &r2);
                                    if (k2 == 0ULL || k2 == UINT64_MAX) continue;
                                    int tid = tmap_get(&tmap, k2);
                                    if (tid >= 0 && !(cmask1 & (1U << tid))) {
                                        cmask1 |= (1U << tid);
                                        memcpy(pool1[plen1++], dist[tid], 9);
                                        if (cmask1 == all_m) break;
                                    }
                                }
                                if (cmask1 == all_m) break;
                            }
                        }

                        if (cmask1 == all_m) {
                            /* HIT!! Check exact unimodularity of B = S_8 U {v}! */
                            int8_t B[9][9];
                            for (int r = 0; r < 8; r++) memcpy(B[r], dist[g_c8[ci].idx[r]], 9);
                            memcpy(B[8], v, 9);
                            int64_t B_inv[9][9];
                            if (!invert_unimodular_9x9(B, B_inv)) continue;
                            found_total++;

                            int mp = 0;
                            for (int r = 0; r < n_dist; r++)
                                for (int c = 0; c < 9; c++) {
                                    int64_t s = 0;
                                    for (int k = 0; k < 9; k++) s += (int64_t)dist[r][k] * B_inv[k][c];
                                    int64_t as = s < 0 ? -s : s;
                                    if ((int)as > mp) mp = (int)as;
                                }
                            /* Quick conv proxy: nonbasis rows + nnz */
                            int nb = 0;
                            for (int r = 0; r < 9; r++) {
                                int nz = 0, ab = 0;
                                for (int c = 0; c < 9; c++) if (B[r][c]) { nz++; ab += abs(B[r][c]); }
                                if (!(nz == 1 && ab == 1)) nb++;
                            }
                            if (!loc_has || nb < loc_conv || (nb == loc_conv && mp < loc_mp)) {
                                loc_has = true;
                                loc_conv = nb;
                                loc_mp = mp;
                                memcpy(loc_B, B, sizeof(B));
                            }
                        }
                    }
                }
            }
        }

        #pragma omp critical
        {
            if (loc_has && (!has_best || loc_conv < best_conv || (loc_conv == best_conv && loc_mp < best_mp))) {
                has_best = true;
                best_conv = loc_conv;
                best_mp = loc_mp;
                memcpy(best_B, loc_B, sizeof(loc_B));
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("8+1 SEARCH: n_dist=%d c8=%d unimod_h0_hits=%d (inner=%d!) time_ms=%.1f\n",
           n_dist, g_nc8, found_total, n_dist - 8, ms);
    if (has_best) {
        SideMinResult sc = sidemin_solve(best_B, 9, 3, 20000);
        printf("BEST_8+1: inner=%d conv=%d (lb=%d) max|M'|=%d\n",
               n_dist - 8, sc.best_helpers >= 0 ? sc.total_gates : -1, best_conv, best_mp);
        for (int r = 0; r < 9; r++) {
            for (int c = 0; c < 9; c++) printf("%2d%s", best_B[r][c], c == 8 ? "\n" : " ");
        }
    }
    free(g_c8);
    return 0;
}
