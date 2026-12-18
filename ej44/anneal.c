/*
 * anneal.c — simulirano kaljenje cijelog skupa redaka (ej44), FAZA 4.
 *
 * Ciljna funkcija (po poslu):  f = wa·P_any + wr·P_ret + wh·P_hi − lam·max(0, amin − P_any)
 *   P_any  : tijekom kaljenja procjena iz stratificiranog uzorka (M glavnih izvlačenja × svih 66 Euro parova;
 *            glavni dio uravnotežen: svaki od 50 brojeva točno M/10 puta), brojač pokrivenosti po izvlačenju.
 *            U načinu M=0 (polish/eval) uzorak = SVA 2.118.760 glavnih izvlačenja -> TOČNO.
 *   P_hi   : P(razredi I–VII) — TOČNO, inkrementalno (samo izvlačenja gdje redak ima >=3 glavna pogotka).
 *   P_ret  : P(ukupni dobitak >= prag ili razred I–III) — TOČNO, inkrementalno: po izvlačenju se drže brojači
 *            redaka s 2,3,4,5 glavnih pogodaka; iz njih gornja granica dobitka; izvlačenja čija granica ne
 *            dosiže prag dokazano nemaju povrata, a "vruća" se izvlačenja preračunavaju točno.
 * Potezi: zamjena jednog glavnog / jednog Euro broja u jednom retku; složeni potez = dvije koordinirane
 *   zamjene u dva retka (razmjena brojeva), čuva korištenje brojeva točno.
 * Načini: sa (kaljenje), polish (pohlepno, točno, M=0), selftest (provjera inkrementalnog stanja), eval.
 *
 * Uporaba: anneal --jobs JOBFILE [--prizes c1,..,c12] [--threshold c] [--played FILE] [--threads n]
 */
#include <ctype.h>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NMAIN 50
#define NEURO 12
#define NDRAWS 2118760
#define NPAIRS 66
#define NTOTAL 139838160LL
#define MAXR 64
#define NPER1 211876 /* C(49,4): izvlačenja koja sadrže zadani broj */
#define NPER2 17296  /* C(48,3): ... zadani par */
#define NPER3 1081   /* C(47,2): ... zadanu trojku */
#define NP2 1225
#define NP3 19600

typedef unsigned __int128 u128;
#define ALL66 ((((u128)1) << 66) - 1)
#define BIT(x) (1ULL << (x))

static inline int pc64(uint64_t x) { return __builtin_popcountll(x); }
static inline int pc128(u128 x) { return pc64((uint64_t)x) + pc64((uint64_t)(x >> 64)); }

static void die(const char *m) {
    fprintf(stderr, "anneal: %s\n", m);
    exit(2);
}

/* ------------------------------------------------------------------ zajedničke tablice */
static int B2[64], B3[64];
static uint64_t *g_mask;
static uint32_t *g_num, *g_pair, *g_trip;

static const int CLASS[6][3] = {{0, 0, 0}, {0, 0, 11}, {0, 12, 8}, {10, 9, 7}, {6, 5, 4}, {3, 2, 1}};
static int64_t g_prize[13] = {0, 1000000000LL, 50000000LL, 5000000LL, 200000LL, 13000LL, 5000LL, 4000LL,
                              1500LL, 1200LL, 1000LL, 700LL, 600LL};
static int32_t g_T = 8800;
static int g_big[13];
static int64_t g_sp[13];
static int64_t gA[6], gB[6];
static int g_mbig = 4;

static int pairA[NPAIRS], pairB[NPAIRS];
static int pidxE[NEURO][NEURO];
static int ecat[NPAIRS][NPAIRS];
static u128 M1[NPAIRS], CM[NPAIRS][6], HM[NPAIRS][6], BIGM[NPAIRS][6];
static int32_t SPV[NPAIRS][6][80] __attribute__((aligned(64)));

static int g_nplayed = 0;
static uint64_t *g_played = NULL;

static inline int pidx2(int x, int y) {
    if (x > y) { int t = x; x = y; y = t; }
    return B2[y] + x;
}
static inline int tidx3(int x, int y, int z) {
    int t;
    if (x > y) { t = x; x = y; y = t; }
    if (y > z) { t = y; y = z; z = t; }
    if (x > y) { t = x; x = y; y = t; }
    return B3[z] + B2[y] + x;
}

static void build_tables(void) {
    for (int n = 0; n < 64; n++) { B2[n] = n * (n - 1) / 2; B3[n] = n * (n - 1) * (n - 2) / 6; }
    g_mask = malloc(sizeof(uint64_t) * NDRAWS);
    g_num = malloc(sizeof(uint32_t) * (size_t)NMAIN * NPER1);
    g_pair = malloc(sizeof(uint32_t) * (size_t)NP2 * NPER2);
    g_trip = malloc(sizeof(uint32_t) * (size_t)NP3 * NPER3);
    if (!g_mask || !g_num || !g_pair || !g_trip) die("nema memorije za tablice");
    int *fn = calloc(NMAIN, sizeof(int)), *fp = calloc(NP2, sizeof(int)), *ft = calloc(NP3, sizeof(int));
    uint32_t r = 0;
    int d[5];
    for (d[4] = 4; d[4] < NMAIN; d[4]++)
        for (d[3] = 3; d[3] < d[4]; d[3]++)
            for (d[2] = 2; d[2] < d[3]; d[2]++)
                for (d[1] = 1; d[1] < d[2]; d[1]++)
                    for (d[0] = 0; d[0] < d[1]; d[0]++, r++) {
                        uint64_t m = 0;
                        for (int k = 0; k < 5; k++) m |= BIT(d[k]);
                        g_mask[r] = m;
                        for (int k = 0; k < 5; k++) g_num[(size_t)d[k] * NPER1 + fn[d[k]]++] = r;
                        for (int a = 0; a < 5; a++)
                            for (int b = a + 1; b < 5; b++) {
                                int pi = B2[d[b]] + d[a];
                                g_pair[(size_t)pi * NPER2 + fp[pi]++] = r;
                                for (int c = b + 1; c < 5; c++) {
                                    int ti = B3[d[c]] + B2[d[b]] + d[a];
                                    g_trip[(size_t)ti * NPER3 + ft[ti]++] = r;
                                }
                            }
                    }
    if (r != NDRAWS) die("pogrešan broj izvlačenja");
    for (int i = 0; i < NMAIN; i++) if (fn[i] != NPER1) die("num list");
    for (int i = 0; i < NP2; i++) if (fp[i] != NPER2) die("pair list");
    for (int i = 0; i < NP3; i++) if (ft[i] != NPER3) die("trip list");
    free(fn); free(fp); free(ft);

    int p = 0;
    for (int y = 1; y < NEURO; y++)
        for (int x = 0; x < y; x++) { pairA[p] = x; pairB[p] = y; pidxE[x][y] = pidxE[y][x] = p; p++; }
    for (int a = 0; a < NPAIRS; a++) {
        M1[a] = (u128)1 << a;
        for (int q = 0; q < NPAIRS; q++) {
            unsigned ma = BIT(pairA[a]) | BIT(pairB[a]), mq = BIT(pairA[q]) | BIT(pairB[q]);
            ecat[a][q] = __builtin_popcount(ma & mq);
        }
    }
    /* iznosi: "veliki" = I–III (sigurni povrat) ili iznos >= prag; ostali "mali" */
    for (int c = 1; c <= 12; c++) {
        g_big[c] = (c <= 3) || (g_prize[c] >= g_T);
        g_sp[c] = g_big[c] ? 0 : g_prize[c];
    }
    g_mbig = 6;
    for (int m = 5; m >= 0; m--)
        for (int e = 0; e < 3; e++)
            if (CLASS[m][e] && g_big[CLASS[m][e]] && m < g_mbig) g_mbig = m;
    for (int m = 0; m <= 5; m++) {
        int64_t s0 = CLASS[m][0] ? g_sp[CLASS[m][0]] : 0, s1 = CLASS[m][1] ? g_sp[CLASS[m][1]] : 0;
        int64_t s2 = CLASS[m][2] ? g_sp[CLASS[m][2]] : 0;
        gA[m] = s0 > s1 ? s0 : s1;
        gB[m] = s2 - gA[m] > 0 ? s2 - gA[m] : 0;
    }
    for (int a = 0; a < NPAIRS; a++)
        for (int m = 0; m <= 5; m++) {
            CM[a][m] = HM[a][m] = BIGM[a][m] = 0;
            for (int q = 0; q < 80; q++) SPV[a][m][q] = 0;
            for (int q = 0; q < NPAIRS; q++) {
                int c = CLASS[m][ecat[a][q]];
                if (!c) continue;
                CM[a][m] |= (u128)1 << q;
                if (c <= 7) HM[a][m] |= (u128)1 << q;
                if (g_big[c]) BIGM[a][m] |= (u128)1 << q;
                SPV[a][m][q] = (int32_t)g_sp[c];
            }
        }
}

/* ------------------------------------------------------------------ RNG (xoshiro256**) */
typedef struct { uint64_t s[4]; } Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t rnext(Rng *g) {
    uint64_t *s = g->s;
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}
static void rseed(Rng *g, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        g->s[i] = z ^ (z >> 31);
    }
}
static inline uint32_t rbelow(Rng *g, uint32_t n) { return (uint32_t)(((rnext(g) >> 32) * (uint64_t)n) >> 32); }
static inline double runif(Rng *g) { return (double)(rnext(g) >> 11) * 0x1.0p-53; }

/* ------------------------------------------------------------------ stanje posla */
typedef struct {
    int n;
    uint64_t L[MAXR];
    int p[MAXR];
    int um[NMAIN], ue[NEURO], pm[NPAIRS];
    int balanced, umin_m, umax_m, umin_e, umax_e;
    /* uzorak / sva izvlačenja */
    int M, full;
    const uint64_t *smask;
    const uint32_t *slist;
    size_t sstride;
    int slen;
    uint64_t *own_mask;
    uint32_t *own_list;
    uint8_t *c64, *c2;
    int64_t wins;
    /* točni dio */
    int thi, tret;
    uint32_t *cnt;
    int64_t hi, ret;
    int32_t *hpos;
    uint32_t *hlist;
    int nhot;
    int cceil;
    int64_t hotlim;
    Rng rng;
} St;

typedef struct { int64_t dw, dh, dr; } Delta;

/* ---------- brojači pokrivenosti (P_any) */
static inline int cell(St *S, uint32_t s, u128 co, u128 cn, int apply) {
    u128 lost = co & ~cn, gain = cn & ~co;
    if (!(lost | gain)) return 0;
    uint64_t llo = (uint64_t)lost, glo = (uint64_t)gain;
    unsigned lhi = (unsigned)(lost >> 64), ghi = (unsigned)(gain >> 64);
    int d = 0;
    if (llo | glo) {
        uint8_t *row = S->c64 + (size_t)s * 64;
#ifdef __AVX512BW__
        __m512i v = _mm512_load_si512((const void *)row);
        uint64_t z0 = _mm512_cmpeq_epi8_mask(v, _mm512_setzero_si512());
        uint64_t z1 = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(1));
        d += pc64(glo & z0) - pc64(llo & z1);
        if (apply) {
            __m512i one = _mm512_set1_epi8(1);
            v = _mm512_mask_add_epi8(v, glo, v, one);
            v = _mm512_mask_sub_epi8(v, llo, v, one);
            _mm512_store_si512((void *)row, v);
        }
#else
        for (int t = 0; t < 64; t++) {
            if ((glo >> t) & 1) { if (row[t] == 0) d++; if (apply) row[t]++; }
            if ((llo >> t) & 1) { if (row[t] == 1) d--; if (apply) row[t]--; }
        }
#endif
    }
    if (lhi | ghi) {
        uint8_t *r2 = S->c2 + (size_t)s * 2;
        for (int t = 0; t < 2; t++) {
            if ((ghi >> t) & 1) { if (r2[t] == 0) d++; if (apply) r2[t]++; }
            if ((lhi >> t) & 1) { if (r2[t] == 1) d--; if (apply) r2[t]--; }
        }
    }
    return d;
}

static int64_t samp_main(St *S, int i, int a, int b, int apply) {
    const uint64_t Lo = S->L[i];
    const int pi = S->p[i];
    int64_t dw = 0;
    for (int side = 0; side < 2; side++) {
        int c = side ? b : a, o = side ? a : b;
        const uint32_t *lst = S->slist + (size_t)c * S->sstride;
        for (int k = 0; k < S->slen; k++) {
            uint32_t s = lst[k];
            uint64_t D = S->smask[s];
            if ((D >> o) & 1) continue;
            int m = pc64(D & Lo);
            int mn = side ? m + 1 : m - 1;
            dw += cell(S, s, CM[pi][m], CM[pi][mn], apply);
        }
    }
    return dw;
}

static int64_t samp_euro(St *S, int i, int pn, int apply) {
    const uint64_t Li = S->L[i];
    const int po = S->p[i];
    int64_t dw = 0;
    uint64_t t = Li;
    while (t) {
        int x = __builtin_ctzll(t);
        t &= t - 1;
        const uint32_t *lst = S->slist + (size_t)x * S->sstride;
        for (int k = 0; k < S->slen; k++) {
            uint32_t s = lst[k];
            uint64_t inter = S->smask[s] & Li;
            if ((inter & (~inter + 1)) != BIT(x)) continue; /* svako izvlačenje jednom: preko najmanjeg zajedničkog broja */
            int m = pc64(inter);
            if (m >= 3) continue;
            dw += cell(S, s, CM[po][m], CM[pn][m], apply);
        }
    }
    return dw;
}

/* ---------- brojači po izvlačenju: n2 | n3<<8 | n4<<16 | n5<<24 */
static inline uint32_t cnt_adj(uint32_t c, int mo, int mn, int with2) {
    if (mo > 2 || (mo == 2 && with2)) c -= 1u << (8 * (mo - 2));
    if (mn > 2 || (mn == 2 && with2)) c += 1u << (8 * (mn - 2));
    return c;
}
static inline int64_t ub_small(const St *S, uint32_t c) {
    int n2 = c & 255, n3 = (c >> 8) & 255, n4 = (c >> 16) & 255;
    int64_t mb = gB[1];
    if (n2 && gB[2] > mb) mb = gB[2];
    if (n3 && gB[3] > mb) mb = gB[3];
    if (n4 && gB[4] > mb) mb = gB[4];
    return gA[2] * n2 + gA[3] * n3 + gA[4] * n4 + (int64_t)S->cceil * mb;
}
static inline int bigpos(uint32_t c) {
    int n2 = c & 255, n3 = (c >> 8) & 255, n4 = (c >> 16) & 255, n5 = c >> 24;
    return n5 || (g_mbig <= 4 && n4) || (g_mbig <= 3 && n3) || (g_mbig <= 2 && n2) || (g_mbig <= 1);
}
static inline int hot_exact(const St *S, uint32_t c) { return bigpos(c) || ub_small(S, c) >= g_T; }
static inline int hot_crit(const St *S, uint32_t c) { return bigpos(c) || ub_small(S, c) >= S->hotlim; }

static void hot_insert(St *S, uint32_t d) {
    S->hpos[d] = S->nhot;
    S->hlist[S->nhot++] = d;
}
static void hot_remove(St *S, uint32_t d) {
    int k = S->hpos[d];
    uint32_t last = S->hlist[--S->nhot];
    S->hlist[k] = last;
    S->hpos[last] = k;
    S->hpos[d] = -1;
}
static inline void hot_upd(St *S, uint32_t d, uint32_t c0, uint32_t c1) {
    int was = S->hpos[d] >= 0, now = hot_crit(S, c1);
    (void)c0;
    if (was && !now) hot_remove(S, d);
    else if (!was && now) hot_insert(S, d);
}
static void set_hotlim(St *S) {
    int64_t dB = gB[2] - gB[1];
    if (dB < 0) dB = 0;
    S->hotlim = (int64_t)g_T - (gA[2] + (int64_t)S->cceil * dB);
}
static void rebuild_hot(St *S) {
    S->nhot = 0;
    for (uint32_t d = 0; d < NDRAWS; d++) {
        S->hpos[d] = -1;
        if (hot_crit(S, S->cnt[d])) hot_insert(S, d);
    }
}

/* broj ćelija s povratom za izvlačenje D, uz zamjenu retka iov s (Lov, pov) */
static int retcells(const St *S, uint64_t D, int iov, uint64_t Lov, int pov) {
    u128 big = 0;
#ifdef __AVX512F__
    __m512i t0 = _mm512_setzero_si512(), t1 = t0, t2 = t0, t3 = t0, t4 = t0;
    for (int j = 0; j < S->n; j++) {
        uint64_t Lj = S->L[j];
        int pj = S->p[j];
        if (j == iov) { Lj = Lov; pj = pov; }
        int m = pc64(Lj & D);
        if (!m) continue;
        const int32_t *v = SPV[pj][m];
        t0 = _mm512_add_epi32(t0, _mm512_load_si512((const void *)v));
        t1 = _mm512_add_epi32(t1, _mm512_load_si512((const void *)(v + 16)));
        t2 = _mm512_add_epi32(t2, _mm512_load_si512((const void *)(v + 32)));
        t3 = _mm512_add_epi32(t3, _mm512_load_si512((const void *)(v + 48)));
        t4 = _mm512_add_epi32(t4, _mm512_load_si512((const void *)(v + 64)));
        big |= BIGM[pj][m];
    }
    __m512i Tv = _mm512_set1_epi32(g_T);
    uint64_t k = (uint64_t)_mm512_cmpge_epi32_mask(t0, Tv) | ((uint64_t)_mm512_cmpge_epi32_mask(t1, Tv) << 16) |
                 ((uint64_t)_mm512_cmpge_epi32_mask(t2, Tv) << 32) | ((uint64_t)_mm512_cmpge_epi32_mask(t3, Tv) << 48);
    uint64_t k4 = (uint64_t)_mm512_cmpge_epi32_mask(t4, Tv) & 3u;
    u128 ge = (u128)k | ((u128)k4 << 64);
#else
    int32_t tot[NPAIRS];
    memset(tot, 0, sizeof tot);
    for (int j = 0; j < S->n; j++) {
        uint64_t Lj = S->L[j];
        int pj = S->p[j];
        if (j == iov) { Lj = Lov; pj = pov; }
        int m = pc64(Lj & D);
        if (!m) continue;
        for (int q = 0; q < NPAIRS; q++) tot[q] += SPV[pj][m][q];
        big |= BIGM[pj][m];
    }
    u128 ge = 0;
    for (int q = 0; q < NPAIRS; q++) if (tot[q] >= g_T) ge |= (u128)1 << q;
#endif
    return pc128((big | ge) & ALL66);
}

/* I–VII pokrivenost izvlačenja D iz nule */
static int hicov(const St *S, uint64_t D) {
    u128 sm = 0;
    for (int j = 0; j < S->n; j++) {
        int m = pc64(S->L[j] & D);
        if (m >= 4) return NPAIRS;
        if (m == 3) sm |= M1[S->p[j]];
    }
    return pc128(sm);
}

static int64_t hi_delta(const St *S, int i, uint64_t D, uint32_t c0, int mo, int mn, int po, int pn) {
    int n3 = (c0 >> 8) & 255, n45 = ((c0 >> 16) & 255) + (int)(c0 >> 24);
    if (n45 - (mo >= 4) > 0) return 0;
    u128 co = HM[po][mo], cn = HM[pn][mn];
    if (co == cn) return 0;
    if (n3 - (mo == 3) == 0) return pc128(cn) - pc128(co);
    u128 sm = 0;
    for (int j = 0; j < S->n; j++)
        if (j != i && pc64(S->L[j] & D) == 3) sm |= M1[S->p[j]];
    return pc128(sm | cn) - pc128(sm | co);
}

/* ---------- procjena poteza: redak i, glavni a -> b */
static void eval_main(St *S, int i, int a, int b, Delta *o) {
    const uint64_t Lo = S->L[i], R = Lo & ~BIT(a), Ln = R | BIT(b);
    const int pi = S->p[i];
    int64_t dh = 0, dr = 0;
    o->dw = samp_main(S, i, a, b, 0);
    if (S->thi || S->tret) {
        int r[4], nr = 0;
        for (uint64_t t = R; t; t &= t - 1) r[nr++] = __builtin_ctzll(t);
        for (int side = 0; side < 2; side++) {
            int c = side ? b : a, ot = side ? a : b;
            for (int u = 0; u < 4; u++)
                for (int v = u + 1; v < 4; v++) {
                    const uint32_t *lst = g_trip + (size_t)tidx3(c, r[u], r[v]) * NPER3;
                    for (int k = 0; k < NPER3; k++) {
                        uint32_t d = lst[k];
                        uint64_t D = g_mask[d];
                        if ((D >> ot) & 1) continue;
                        uint64_t inter = D & R, l1 = inter & (~inter + 1), rest = inter ^ l1, l2 = rest & (~rest + 1);
                        if (l1 != BIT(r[u]) || l2 != BIT(r[v])) continue;
                        int q = pc64(inter), mo = side ? q : q + 1, mn = side ? q + 1 : q;
                        uint32_t c0 = S->cnt[d];
                        if (S->thi) dh += hi_delta(S, i, D, c0, mo, mn, pi, pi);
                        if (S->tret) {
                            uint32_t c1 = cnt_adj(c0, mo, mn, 1);
                            if (hot_exact(S, c0) || hot_exact(S, c1))
                                dr += retcells(S, D, i, Ln, pi) - retcells(S, D, -1, 0, 0);
                        }
                    }
                }
        }
        if (S->tret) {
            for (int k = 0; k < S->nhot; k++) {
                uint32_t d = S->hlist[k];
                uint64_t D = g_mask[d];
                int ina = (D >> a) & 1, inb = (D >> b) & 1;
                if (ina == inb) continue;
                int q = pc64(D & R);
                if (q >= 2) continue; /* već obrađeno gore */
                int mo = ina ? q + 1 : q, mn = ina ? q : q + 1;
                uint32_t c0 = S->cnt[d], c1 = cnt_adj(c0, mo, mn, 1);
                if (hot_exact(S, c0) || hot_exact(S, c1)) dr += retcells(S, D, i, Ln, pi) - retcells(S, D, -1, 0, 0);
            }
        }
    }
    o->dh = dh;
    o->dr = dr;
}

static void apply_main(St *S, int i, int a, int b, const Delta *dl) {
    const uint64_t Lo = S->L[i], R = Lo & ~BIT(a);
    samp_main(S, i, a, b, 1);
    S->wins += dl->dw;
    int r[4], nr = 0;
    for (uint64_t t = R; t; t &= t - 1) r[nr++] = __builtin_ctzll(t);
    if (S->tret) {
        for (int side = 0; side < 2; side++) {
            int c = side ? b : a, ot = side ? a : b;
            for (int u = 0; u < 4; u++) {
                const uint32_t *lst = g_pair + (size_t)pidx2(c, r[u]) * NPER2;
                for (int k = 0; k < NPER2; k++) {
                    uint32_t d = lst[k];
                    uint64_t D = g_mask[d];
                    if ((D >> ot) & 1) continue;
                    uint64_t inter = D & R;
                    if ((inter & (~inter + 1)) != BIT(r[u])) continue;
                    int q = pc64(inter), mo = side ? q : q + 1, mn = side ? q + 1 : q;
                    uint32_t c0 = S->cnt[d], c1 = cnt_adj(c0, mo, mn, 1);
                    S->cnt[d] = c1;
                    hot_upd(S, d, c0, c1);
                }
            }
        }
    } else if (S->thi) {
        for (int side = 0; side < 2; side++) {
            int c = side ? b : a, ot = side ? a : b;
            for (int u = 0; u < 4; u++)
                for (int v = u + 1; v < 4; v++) {
                    const uint32_t *lst = g_trip + (size_t)tidx3(c, r[u], r[v]) * NPER3;
                    for (int k = 0; k < NPER3; k++) {
                        uint32_t d = lst[k];
                        uint64_t D = g_mask[d];
                        if ((D >> ot) & 1) continue;
                        uint64_t inter = D & R, l1 = inter & (~inter + 1), rest = inter ^ l1, l2 = rest & (~rest + 1);
                        if (l1 != BIT(r[u]) || l2 != BIT(r[v])) continue;
                        int q = pc64(inter), mo = side ? q : q + 1, mn = side ? q + 1 : q;
                        S->cnt[d] = cnt_adj(S->cnt[d], mo, mn, 0);
                    }
                }
        }
    }
    S->hi += dl->dh;
    S->ret += dl->dr;
    S->L[i] = R | BIT(b);
    S->um[a]--;
    S->um[b]++;
}

/* ---------- procjena poteza: redak i, Euro par -> pn */
static void eval_euro(St *S, int i, int pn, Delta *o) {
    const uint64_t Li = S->L[i];
    const int po = S->p[i];
    int64_t dh = 0, dr = 0;
    o->dw = samp_euro(S, i, pn, 0);
    if (S->thi || S->tret) {
        int lv[5], k5 = 0;
        for (uint64_t t = Li; t; t &= t - 1) lv[k5++] = __builtin_ctzll(t);
        for (int u = 0; u < 5; u++)
            for (int v = u + 1; v < 5; v++)
                for (int w = v + 1; w < 5; w++) {
                    const uint32_t *lst = g_trip + (size_t)tidx3(lv[u], lv[v], lv[w]) * NPER3;
                    for (int k = 0; k < NPER3; k++) {
                        uint32_t d = lst[k];
                        uint64_t D = g_mask[d], inter = D & Li;
                        uint64_t l1 = inter & (~inter + 1), r1 = inter ^ l1, l2 = r1 & (~r1 + 1), r2 = r1 ^ l2,
                                 l3 = r2 & (~r2 + 1);
                        if (l1 != BIT(lv[u]) || l2 != BIT(lv[v]) || l3 != BIT(lv[w])) continue;
                        int m = pc64(inter);
                        uint32_t c0 = S->cnt[d];
                        if (S->thi && m == 3) dh += hi_delta(S, i, D, c0, 3, 3, po, pn);
                        if (S->tret && hot_exact(S, c0)) dr += retcells(S, D, i, Li, pn) - retcells(S, D, -1, 0, 0);
                    }
                }
        if (S->tret) {
            for (int k = 0; k < S->nhot; k++) {
                uint32_t d = S->hlist[k];
                uint64_t D = g_mask[d];
                int m = pc64(D & Li);
                if (m != 1 && m != 2) continue;
                if (hot_exact(S, S->cnt[d])) dr += retcells(S, D, i, Li, pn) - retcells(S, D, -1, 0, 0);
            }
        }
    }
    o->dh = dh;
    o->dr = dr;
}

static void apply_euro(St *S, int i, int pn, const Delta *dl) {
    samp_euro(S, i, pn, 1);
    S->wins += dl->dw;
    S->hi += dl->dh;
    S->ret += dl->dr;
    int po = S->p[i];
    S->pm[po]--;
    S->pm[pn]++;
    S->ue[pairA[po]]--; S->ue[pairB[po]]--;
    S->ue[pairA[pn]]++; S->ue[pairB[pn]]++;
    S->p[i] = pn;
    if (S->tret && S->pm[pn] > S->cceil - (S->balanced ? 0 : 1)) { /* održava invarijantu za cceil */
        S->cceil = S->balanced ? S->pm[pn] : S->pm[pn] + 1;
        set_hotlim(S);
        rebuild_hot(S);
    }
}

/* ------------------------------------------------------------------ inicijalizacija */
static void init_sample(St *S, int M, uint64_t seed) {
    if (M == 0) {
        S->full = 1;
        S->M = NDRAWS;
        S->smask = g_mask;
        S->slist = g_num;
        S->sstride = NPER1;
        S->slen = NPER1;
    } else {
        if (M % 10) M += 10 - M % 10;
        S->full = 0;
        S->M = M;
        int P = M / 10;
        S->own_mask = malloc(sizeof(uint64_t) * M);
        S->own_list = malloc(sizeof(uint32_t) * (size_t)NMAIN * P);
        Rng g;
        rseed(&g, seed ^ 0x5eed5a3b1e5ULL);
        int perm[NMAIN];
        for (int k = 0; k < P; k++) {
            for (int x = 0; x < NMAIN; x++) perm[x] = x;
            for (int x = NMAIN - 1; x > 0; x--) {
                int y = (int)rbelow(&g, (uint32_t)(x + 1));
                int t = perm[x]; perm[x] = perm[y]; perm[y] = t;
            }
            for (int blk = 0; blk < 10; blk++) {
                uint64_t m = 0;
                uint32_t s = (uint32_t)(k * 10 + blk);
                for (int t = 0; t < 5; t++) {
                    int x = perm[blk * 5 + t];
                    m |= BIT(x);
                    S->own_list[(size_t)x * P + k] = s;
                }
                S->own_mask[s] = m;
            }
        }
        S->smask = S->own_mask;
        S->slist = S->own_list;
        S->sstride = (size_t)P;
        S->slen = P;
    }
    S->c64 = aligned_alloc(64, (size_t)S->M * 64);
    S->c2 = calloc((size_t)S->M, 2);
    if (!S->c64 || !S->c2) die("nema memorije za brojače");
    memset(S->c64, 0, (size_t)S->M * 64);
    int64_t w = 0;
    for (int s = 0; s < S->M; s++) {
        uint64_t D = S->smask[s];
        uint8_t *row = S->c64 + (size_t)s * 64, *r2 = S->c2 + (size_t)s * 2;
        u128 any = 0;
        for (int j = 0; j < S->n; j++) {
            int m = pc64(S->L[j] & D);
            if (!m) continue;
            u128 c = CM[S->p[j]][m];
            any |= c;
            uint64_t lo = (uint64_t)c;
            while (lo) { row[__builtin_ctzll(lo)]++; lo &= lo - 1; }
            if ((c >> 64) & 1) r2[0]++;
            if ((c >> 65) & 1) r2[1]++;
        }
        w += pc128(any);
    }
    S->wins = w;
}

static void init_exact(St *S) {
    if (!S->thi && !S->tret) return;
    S->cnt = malloc(sizeof(uint32_t) * NDRAWS);
    if (S->tret) {
        S->hpos = malloc(sizeof(int32_t) * NDRAWS);
        S->hlist = malloc(sizeof(uint32_t) * NDRAWS);
        if (!S->hpos || !S->hlist) die("nema memorije (hot)");
    }
    if (!S->cnt) die("nema memorije (cnt)");
    int64_t hi = 0, ret = 0;
    for (uint32_t d = 0; d < NDRAWS; d++) {
        uint64_t D = g_mask[d];
        uint32_t c = 0;
        for (int j = 0; j < S->n; j++) {
            int m = pc64(S->L[j] & D);
            if (m > 2 || (m == 2 && S->tret)) c += 1u << (8 * (m - 2));
        }
        S->cnt[d] = c;
        if (S->thi && (c >> 8)) hi += hicov(S, D);
    }
    S->hi = hi;
    if (S->tret) {
        int cm = 0;
        for (int q = 0; q < NPAIRS; q++) if (S->pm[q] > cm) cm = S->pm[q];
        /* cceil >= višestrukost svakog Euro para u svakom procjenjivanom stanju.
           uravnoteženo: parovi ostaju različiti (cceil = 1); slobodno: invarijanta max višestrukost < cceil */
        S->cceil = S->balanced ? (cm > 1 ? cm : 1) : cm + 1;
        set_hotlim(S);
        rebuild_hot(S);
        for (uint32_t d = 0; d < NDRAWS; d++)
            if (hot_exact(S, S->cnt[d])) ret += retcells(S, g_mask[d], -1, 0, 0);
    }
    S->ret = ret;
}

static void free_state(St *S) {
    free(S->own_mask); free(S->own_list); free(S->c64); free(S->c2);
    free(S->cnt); free(S->hpos); free(S->hlist);
    S->own_mask = NULL; S->own_list = NULL; S->c64 = S->c2 = NULL; S->cnt = NULL; S->hpos = NULL; S->hlist = NULL;
}

/* ------------------------------------------------------------------ ograde i potezi */
static int is_played(uint64_t m) {
    int lo = 0, hi = g_nplayed - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (g_played[mid] == m) return 1;
        if (g_played[mid] < m) lo = mid + 1; else hi = mid - 1;
    }
    return 0;
}
static int row_clash(const St *S, uint64_t Lm, int p, int skip1, int skip2) {
    for (int j = 0; j < S->n; j++)
        if (j != skip1 && j != skip2 && S->L[j] == Lm && S->p[j] == p) return 1;
    return 0;
}

typedef struct { int type, r, s, a, b, pr, ps, order; } Mv;

static int rand_bit(Rng *g, uint64_t m) {
    int n = pc64(m);
    if (!n) return -1;
    int k = (int)rbelow(g, (uint32_t)n);
    while (k--) m &= m - 1;
    return __builtin_ctzll(m);
}

/* 0: glavni zamjena, 1: glavni razmjena dva retka, 2: Euro zamjena, 3: Euro razmjena dva retka */
static int propose(St *S, const double *pmv, Mv *mv) {
    Rng *g = &S->rng;
    double u = runif(g);
    int r = (int)rbelow(g, (uint32_t)S->n);
    mv->r = r;
    if (u < pmv[0]) {
        mv->type = 0;
        int a = rand_bit(g, S->L[r]);
        if (S->balanced && S->um[a] - 1 < S->umin_m) return 0;
        uint64_t cand = ((1ULL << NMAIN) - 1) & ~S->L[r];
        if (S->balanced) {
            uint64_t ok = 0;
            for (uint64_t t = cand; t; t &= t - 1) { int x = __builtin_ctzll(t); if (S->um[x] + 1 <= S->umax_m) ok |= BIT(x); }
            cand = ok;
        }
        int b = rand_bit(g, cand);
        if (b < 0) return 0;
        uint64_t Ln = (S->L[r] & ~BIT(a)) | BIT(b);
        if (g_nplayed && is_played(Ln)) return 0;
        if (!S->balanced && row_clash(S, Ln, S->p[r], r, -1)) return 0;
        mv->a = a; mv->b = b;
        return 1;
    } else if (u < pmv[0] + pmv[1]) {
        mv->type = 1;
        int s = (int)rbelow(g, (uint32_t)(S->n - 1));
        if (s >= r) s++;
        int a = rand_bit(g, S->L[r] & ~S->L[s]), b = rand_bit(g, S->L[s] & ~S->L[r]);
        if (a < 0 || b < 0) return 0;
        uint64_t Lr = (S->L[r] & ~BIT(a)) | BIT(b), Ls = (S->L[s] & ~BIT(b)) | BIT(a);
        if (g_nplayed && (is_played(Lr) || is_played(Ls))) return 0;
        if (!S->balanced) {
            if (row_clash(S, Lr, S->p[r], r, s) || row_clash(S, Ls, S->p[s], r, s)) return 0;
            if (Lr == Ls && S->p[r] == S->p[s]) return 0;
        }
        mv->s = s; mv->a = a; mv->b = b;
        return 1;
    } else if (u < pmv[0] + pmv[1] + pmv[2]) {
        mv->type = 2;
        int po = S->p[r];
        int k = (int)rbelow(g, 2);
        int x = k ? pairB[po] : pairA[po], keep = k ? pairA[po] : pairB[po];
        if (S->balanced && S->ue[x] - 1 < S->umin_e) return 0;
        unsigned cand = ((1u << NEURO) - 1) & ~(1u << pairA[po]) & ~(1u << pairB[po]);
        if (S->balanced) {
            unsigned ok = 0;
            for (int y = 0; y < NEURO; y++)
                if (((cand >> y) & 1) && S->ue[y] + 1 <= S->umax_e && S->pm[pidxE[keep][y]] == 0) ok |= 1u << y;
            cand = ok;
        }
        int y = rand_bit(g, cand);
        if (y < 0) return 0;
        int pn = pidxE[keep][y];
        if (!S->balanced && row_clash(S, S->L[r], pn, r, -1)) return 0;
        mv->pr = pn;
        return 1;
    } else {
        mv->type = 3;
        int s = (int)rbelow(g, (uint32_t)(S->n - 1));
        if (s >= r) s++;
        int pr = S->p[r], ps = S->p[s];
        unsigned Er = (1u << pairA[pr]) | (1u << pairB[pr]), Es = (1u << pairA[ps]) | (1u << pairB[ps]);
        int x = rand_bit(g, Er & ~Es), y = rand_bit(g, Es & ~Er);
        if (x < 0 || y < 0) return 0;
        unsigned Nr = (Er & ~(1u << x)) | (1u << y), Ns = (Es & ~(1u << y)) | (1u << x);
        int pnr = pidxE[__builtin_ctz(Nr)][31 - __builtin_clz(Nr)], pns = pidxE[__builtin_ctz(Ns)][31 - __builtin_clz(Ns)];
        if (S->balanced) {
            /* konačno: svi parovi različiti; međustanje također (redoslijed) */
            if (pnr == pns) return 0;
            int fr = S->pm[pnr] - (pnr == pr) - (pnr == ps), fs = S->pm[pns] - (pns == pr) - (pns == ps);
            if (fr != 0 || fs != 0) return 0;
            int ok1 = S->pm[pnr] - (pnr == pr) == 0; /* najprije r */
            int ok2 = S->pm[pns] - (pns == ps) == 0; /* najprije s */
            if (!ok1 && !ok2) return 0;
            mv->order = ok1 && ok2 ? (int)rbelow(g, 2) : (ok1 ? 0 : 1);
        } else {
            if (row_clash(S, S->L[r], pnr, r, s) || row_clash(S, S->L[s], pns, r, s)) return 0;
            if (S->L[r] == S->L[s] && pnr == pns) return 0;
            mv->order = (int)rbelow(g, 2);
        }
        mv->s = s; mv->pr = pnr; mv->ps = pns;
        return 1;
    }
}

/* ------------------------------------------------------------------ ciljna funkcija */
typedef struct { double wa, wr, wh, amin, lam; } Obj;

static double fval(const St *S, const Obj *O, int64_t w, int64_t h, int64_t r) {
    double A = (double)w / ((double)S->M * NPAIRS);
    double f = O->wa * A + O->wh * (double)h / (double)NTOTAL + O->wr * (double)r / (double)NTOTAL;
    if (A < O->amin) f -= O->lam * (O->amin - A);
    return f;
}

static inline Delta dneg(Delta d) { Delta n = {-d.dw, -d.dh, -d.dr}; return n; }

/* Izvrši potez s odlukom: vraća 1 ako je prihvaćen. accept(df) poziva se s promjenom f. */
typedef struct { const Obj *O; double T; int greedy; double tol; } Crit;

static int decide(St *S, const Crit *C, double df) {
    if (C->greedy) return df > C->tol;
    if (df >= 0) return 1;
    return runif(&S->rng) < exp(df / C->T);
}

static int do_move(St *S, const Mv *mv, const Crit *C, double *fcur, double *dfout) {
    Delta d1, d2;
    const Obj *O = C->O;
    double f0 = *fcur, f1;
    switch (mv->type) {
    case 0:
        eval_main(S, mv->r, mv->a, mv->b, &d1);
        f1 = fval(S, O, S->wins + d1.dw, S->hi + d1.dh, S->ret + d1.dr);
        if (dfout) *dfout = f1 - f0;
        if (decide(S, C, f1 - f0)) { apply_main(S, mv->r, mv->a, mv->b, &d1); *fcur = f1; return 1; }
        return 0;
    case 1:
        eval_main(S, mv->r, mv->a, mv->b, &d1);
        apply_main(S, mv->r, mv->a, mv->b, &d1);
        eval_main(S, mv->s, mv->b, mv->a, &d2);
        f1 = fval(S, O, S->wins + d2.dw, S->hi + d2.dh, S->ret + d2.dr);
        if (dfout) *dfout = f1 - f0;
        if (decide(S, C, f1 - f0)) { apply_main(S, mv->s, mv->b, mv->a, &d2); *fcur = f1; return 1; }
        { Delta inv = dneg(d1); apply_main(S, mv->r, mv->b, mv->a, &inv); }
        return 0;
    case 2:
        eval_euro(S, mv->r, mv->pr, &d1);
        f1 = fval(S, O, S->wins + d1.dw, S->hi + d1.dh, S->ret + d1.dr);
        if (dfout) *dfout = f1 - f0;
        if (decide(S, C, f1 - f0)) { apply_euro(S, mv->r, mv->pr, &d1); *fcur = f1; return 1; }
        return 0;
    default: {
        int r1 = mv->order ? mv->s : mv->r, r2 = mv->order ? mv->r : mv->s;
        int p1 = mv->order ? mv->ps : mv->pr, p2 = mv->order ? mv->pr : mv->ps;
        int old1 = S->p[r1];
        eval_euro(S, r1, p1, &d1);
        apply_euro(S, r1, p1, &d1);
        eval_euro(S, r2, p2, &d2);
        f1 = fval(S, O, S->wins + d2.dw, S->hi + d2.dh, S->ret + d2.dr);
        if (dfout) *dfout = f1 - f0;
        if (decide(S, C, f1 - f0)) { apply_euro(S, r2, p2, &d2); *fcur = f1; return 1; }
        { Delta inv = dneg(d1); apply_euro(S, r1, old1, &inv); }
        return 0;
    }
    }
}

/* ------------------------------------------------------------------ I/O */
static int read_set(const char *path, St *S) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[512];
    S->n = 0;
    while (fgets(buf, sizeof buf, f)) {
        char *s = buf;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s || *s == '#') continue;
        int a[5], e[2];
        if (sscanf(s, "%d %d %d %d %d | %d %d", &a[0], &a[1], &a[2], &a[3], &a[4], &e[0], &e[1]) != 7) { fclose(f); return 0; }
        if (S->n >= MAXR) { fclose(f); return 0; }
        uint64_t m = 0;
        for (int k = 0; k < 5; k++) { if (a[k] < 1 || a[k] > NMAIN) { fclose(f); return 0; } m |= BIT(a[k] - 1); }
        if (pc64(m) != 5 || e[0] < 1 || e[0] > NEURO || e[1] < 1 || e[1] > NEURO || e[0] == e[1]) { fclose(f); return 0; }
        S->L[S->n] = m;
        S->p[S->n] = pidxE[e[0] - 1][e[1] - 1];
        S->n++;
    }
    fclose(f);
    return S->n > 0;
}

static void write_set(const char *path, const uint64_t *L, const int *p, int n, const char *hdr) {
    FILE *f = fopen(path, "w");
    if (!f) die("ne mogu pisati izlaz");
    if (hdr) fprintf(f, "# %s\n", hdr);
    for (int i = 0; i < n; i++) {
        int first = 1;
        for (uint64_t t = L[i]; t; t &= t - 1) { fprintf(f, first ? "%d" : " %d", __builtin_ctzll(t) + 1); first = 0; }
        fprintf(f, " | %d %d\n", pairA[p[i]] + 1, pairB[p[i]] + 1);
    }
    fclose(f);
}

static void setup_counts(St *S) {
    memset(S->um, 0, sizeof S->um);
    memset(S->ue, 0, sizeof S->ue);
    memset(S->pm, 0, sizeof S->pm);
    for (int i = 0; i < S->n; i++) {
        for (uint64_t t = S->L[i]; t; t &= t - 1) S->um[__builtin_ctzll(t)]++;
        S->ue[pairA[S->p[i]]]++;
        S->ue[pairB[S->p[i]]]++;
        S->pm[S->p[i]]++;
    }
    int tm = S->n * 5, te = S->n * 2;
    S->umin_m = tm / NMAIN; S->umax_m = (tm + NMAIN - 1) / NMAIN;
    S->umin_e = te / NEURO; S->umax_e = (te + NEURO - 1) / NEURO;
}

/* ------------------------------------------------------------------ provjera (selftest) */
static int verify(St *S, char *why, size_t wl) {
    /* uzorak */
    uint8_t *t64 = aligned_alloc(64, (size_t)S->M * 64), *t2 = calloc((size_t)S->M, 2);
    memset(t64, 0, (size_t)S->M * 64);
    int64_t w = 0;
    for (int s = 0; s < S->M; s++) {
        uint64_t D = S->smask[s];
        u128 any = 0;
        for (int j = 0; j < S->n; j++) {
            int m = pc64(S->L[j] & D);
            if (!m) continue;
            u128 c = CM[S->p[j]][m];
            any |= c;
            for (int q = 0; q < 64; q++) if ((c >> q) & 1) t64[(size_t)s * 64 + q]++;
            if ((c >> 64) & 1) t2[s * 2]++;
            if ((c >> 65) & 1) t2[s * 2 + 1]++;
        }
        w += pc128(any);
    }
    int ok = memcmp(t64, S->c64, (size_t)S->M * 64) == 0 && memcmp(t2, S->c2, (size_t)S->M * 2) == 0;
    free(t64); free(t2);
    if (!ok) { snprintf(why, wl, "brojači uzorka"); return 0; }
    if (w != S->wins) { snprintf(why, wl, "wins %lld != %lld", (long long)S->wins, (long long)w); return 0; }
    if (!S->thi && !S->tret) return 1;
    int64_t hi = 0, ret = 0;
    int nhot = 0;
    for (uint32_t d = 0; d < NDRAWS; d++) {
        uint64_t D = g_mask[d];
        uint32_t c = 0;
        for (int j = 0; j < S->n; j++) {
            int m = pc64(S->L[j] & D);
            if (m > 2 || (m == 2 && S->tret)) c += 1u << (8 * (m - 2));
        }
        if (c != S->cnt[d]) { snprintf(why, wl, "cnt[%u]", d); return 0; }
        if (S->thi) hi += hicov(S, D);
        if (S->tret) {
            int rc = retcells(S, D, -1, 0, 0); /* bez prečaca: SVA izvlačenja */
            if (rc && !hot_exact(S, c)) { snprintf(why, wl, "granica ne pokriva izvlačenje %u", d); return 0; }
            ret += rc;
            int in = S->hpos[d] >= 0;
            if (in != hot_crit(S, c)) { snprintf(why, wl, "hot lista %u", d); return 0; }
            if (in) { nhot++; if (S->hlist[S->hpos[d]] != d) { snprintf(why, wl, "hpos %u", d); return 0; } }
        }
    }
    if (S->thi && hi != S->hi) { snprintf(why, wl, "hi %lld != %lld", (long long)S->hi, (long long)hi); return 0; }
    if (S->tret && ret != S->ret) { snprintf(why, wl, "ret %lld != %lld", (long long)S->ret, (long long)ret); return 0; }
    if (S->tret && nhot != S->nhot) { snprintf(why, wl, "nhot"); return 0; }
    return 1;
}

/* ------------------------------------------------------------------ posao */
typedef struct {
    char mode[16], init[1024], out[1024];
    uint64_t seed;
    int balanced, M, thi, tret, swaps, checkevery;
    long moves;
    double seconds, T0, T1, tratio, q;
    Obj O;
    double pmv[4];
} Job;

static void job_defaults(Job *J) {
    memset(J, 0, sizeof *J);
    strcpy(J->mode, "sa");
    J->balanced = 1;
    J->M = 60000;
    J->moves = 200000;
    J->seconds = 0;
    J->tratio = 1e-4;
    J->q = 0.5;
    J->O.wa = 1; J->O.wr = 0; J->O.wh = 0; J->O.amin = 0; J->O.lam = 10;
    J->pmv[0] = 0.40; J->pmv[1] = 0.30; J->pmv[2] = 0.15; J->pmv[3] = 0.15;
    J->thi = -1; J->tret = -1;
    J->swaps = 2000;
    J->checkevery = 50;
}

static int parse_job(char *line, Job *J) {
    job_defaults(J);
    char *tok = strtok(line, " \t\r\n");
    int any = 0;
    while (tok) {
        char *eq = strchr(tok, '=');
        if (eq) {
            *eq = 0;
            const char *k = tok, *v = eq + 1;
            any = 1;
            if (!strcmp(k, "mode")) snprintf(J->mode, sizeof J->mode, "%s", v);
            else if (!strcmp(k, "init")) snprintf(J->init, sizeof J->init, "%s", v);
            else if (!strcmp(k, "out")) snprintf(J->out, sizeof J->out, "%s", v);
            else if (!strcmp(k, "seed")) J->seed = strtoull(v, NULL, 10);
            else if (!strcmp(k, "balanced")) J->balanced = atoi(v);
            else if (!strcmp(k, "M")) J->M = atoi(v);
            else if (!strcmp(k, "moves")) J->moves = atol(v);
            else if (!strcmp(k, "seconds")) J->seconds = atof(v);
            else if (!strcmp(k, "T0")) J->T0 = atof(v);
            else if (!strcmp(k, "T1")) J->T1 = atof(v);
            else if (!strcmp(k, "tratio")) J->tratio = atof(v);
            else if (!strcmp(k, "q")) J->q = atof(v);
            else if (!strcmp(k, "wa")) J->O.wa = atof(v);
            else if (!strcmp(k, "wr")) J->O.wr = atof(v);
            else if (!strcmp(k, "wh")) J->O.wh = atof(v);
            else if (!strcmp(k, "amin")) J->O.amin = atof(v);
            else if (!strcmp(k, "lam")) J->O.lam = atof(v);
            else if (!strcmp(k, "pm0")) J->pmv[0] = atof(v);
            else if (!strcmp(k, "pm1")) J->pmv[1] = atof(v);
            else if (!strcmp(k, "pm2")) J->pmv[2] = atof(v);
            else if (!strcmp(k, "pm3")) J->pmv[3] = atof(v);
            else if (!strcmp(k, "thi")) J->thi = atoi(v);
            else if (!strcmp(k, "tret")) J->tret = atoi(v);
            else if (!strcmp(k, "swaps")) J->swaps = atoi(v);
            else if (!strcmp(k, "checkevery")) J->checkevery = atoi(v);
            else { fprintf(stderr, "anneal: nepoznat ključ %s\n", k); return 0; }
        }
        tok = strtok(NULL, " \t\r\n");
    }
    double s = J->pmv[0] + J->pmv[1] + J->pmv[2] + J->pmv[3];
    for (int k = 0; k < 4; k++) J->pmv[k] /= s;
    if (J->thi < 0) J->thi = J->O.wh != 0;
    if (J->tret < 0) J->tret = J->O.wr != 0;
    return any;
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void run_job(Job *J, FILE *lg) {
    St *S = calloc(1, sizeof(St));
    if (!read_set(J->init, S)) { fprintf(stderr, "anneal: ne mogu pročitati %s\n", J->init); free(S); return; }
    S->balanced = J->balanced;
    S->thi = J->thi;
    S->tret = J->tret;
    rseed(&S->rng, J->seed);
    setup_counts(S);
    int Muse = (!strcmp(J->mode, "polish") || !strcmp(J->mode, "eval")) ? 0 : J->M;
    double t0 = omp_get_wtime();
    init_sample(S, Muse, J->seed);
    init_exact(S);
    double tinit = omp_get_wtime() - t0;
    Crit Cr = {&J->O, 0, 0, 0};
    double f = fval(S, &J->O, S->wins, S->hi, S->ret);
    double fbest = f;
    uint64_t bestL[MAXR];
    int bestp[MAXR];
    memcpy(bestL, S->L, sizeof bestL);
    memcpy(bestp, S->p, sizeof bestp);
    int64_t bw = S->wins, bh = S->hi, br = S->ret;
    long it = 0, acc = 0, prop = 0;
    double T0 = J->T0, T1 = J->T1;
    char why[256] = "";
    int ok = 1;

    if (!strcmp(J->mode, "sa")) {
        if (T0 <= 0) { /* kalibracija: kvantil |Δf| pogoršanja */
            int K = 300, nd = 0;
            double *ds = malloc(sizeof(double) * K);
            Crit Cc = {&J->O, 0, 1, 1e300};   /* nikad ne prihvaća: samo mjeri */
            for (int k = 0; k < K * 4 && nd < K; k++) {
                Mv mv;
                if (!propose(S, J->pmv, &mv)) continue;
                double df = 0, fc = f;
                do_move(S, &mv, &Cc, &fc, &df);
                if (df < -1e-15) ds[nd++] = -df;
            }
            if (nd) { qsort(ds, nd, sizeof(double), cmp_dbl); T0 = ds[(int)(J->q * (nd - 1))] / log(2.0); }
            else T0 = 1e-6;
            free(ds);
        }
        if (T1 <= 0) T1 = T0 * J->tratio;
        double lr = log(T1 / T0);
        for (it = 0; it < J->moves; it++) {
            if (J->seconds > 0 && (it & 255) == 0 && omp_get_wtime() - t0 > J->seconds) break;
            Cr.T = T0 * exp(lr * (double)it / (double)J->moves);
            Mv mv;
            if (!propose(S, J->pmv, &mv)) continue;
            prop++;
            if (do_move(S, &mv, &Cr, &f, NULL)) {
                acc++;
                if (f > fbest) {
                    fbest = f;
                    memcpy(bestL, S->L, sizeof bestL);
                    memcpy(bestp, S->p, sizeof bestp);
                    bw = S->wins; bh = S->hi; br = S->ret;
                }
            }
        }
    } else if (!strcmp(J->mode, "polish")) {
        Cr.greedy = 1;
        Cr.tol = 1e-13;
        int pass = 0;
        for (;;) {
            pass++;
            int improved = 0;
            /* sve dopuštene zamjene jednog broja u jednom retku, nasumičnim redom */
            int cap = S->n * 5 * NMAIN + S->n * 2 * NEURO;
            Mv *list = malloc(sizeof(Mv) * cap);
            int nc = 0;
            for (int r = 0; r < S->n; r++) {
                for (uint64_t t = S->L[r]; t; t &= t - 1) {
                    int a = __builtin_ctzll(t);
                    for (int b = 0; b < NMAIN; b++)
                        if (!((S->L[r] >> b) & 1)) { Mv m = {0, r, 0, a, b, 0, 0, 0}; list[nc++] = m; }
                }
                int po = S->p[r];
                for (int k = 0; k < 2; k++) {
                    int keep = k ? pairA[po] : pairB[po];
                    for (int y = 0; y < NEURO; y++)
                        if (y != pairA[po] && y != pairB[po]) { Mv m = {2, r, 0, 0, 0, pidxE[keep][y], 0, 0}; list[nc++] = m; }
                }
            }
            for (int k = nc - 1; k > 0; k--) { int j = (int)rbelow(&S->rng, (uint32_t)(k + 1)); Mv t = list[k]; list[k] = list[j]; list[j] = t; }
            for (int k = 0; k < nc; k++) {
                if (J->seconds > 0 && omp_get_wtime() - t0 > J->seconds) break;
                Mv mv = list[k];
                if (mv.type == 0) {
                    if (!((S->L[mv.r] >> mv.a) & 1) || ((S->L[mv.r] >> mv.b) & 1)) continue;
                    if (S->balanced && (S->um[mv.a] - 1 < S->umin_m || S->um[mv.b] + 1 > S->umax_m)) continue;
                    uint64_t Ln = (S->L[mv.r] & ~BIT(mv.a)) | BIT(mv.b);
                    if (g_nplayed && is_played(Ln)) continue;
                    if (row_clash(S, Ln, S->p[mv.r], mv.r, -1)) continue;
                } else {
                    int po = S->p[mv.r], pn = mv.pr;
                    unsigned eo = (1u << pairA[po]) | (1u << pairB[po]), en = (1u << pairA[pn]) | (1u << pairB[pn]);
                    if (__builtin_popcount(eo & en) != 1) continue;
                    int x = __builtin_ctz(eo & ~en), y = __builtin_ctz(en & ~eo);
                    if (S->balanced && (S->ue[x] - 1 < S->umin_e || S->ue[y] + 1 > S->umax_e || S->pm[pn] != 0)) continue;
                    if (!S->balanced && S->tret && S->pm[pn] + 1 > S->cceil) continue;
                    if (row_clash(S, S->L[mv.r], pn, mv.r, -1)) continue;
                }
                prop++;
                if (do_move(S, &mv, &Cr, &f, NULL)) { acc++; improved = 1; }
            }
            free(list);
            /* nasumične razmjene između dva retka (glavni i Euro) */
            for (int k = 0; k < J->swaps; k++) {
                if (J->seconds > 0 && omp_get_wtime() - t0 > J->seconds) break;
                double pm2[4] = {0, 0.6, 0, 0.4};
                Mv mv;
                if (!propose(S, pm2, &mv)) continue;
                prop++;
                if (do_move(S, &mv, &Cr, &f, NULL)) { acc++; improved = 1; }
            }
            it = pass;
            if (!improved || (J->seconds > 0 && omp_get_wtime() - t0 > J->seconds)) break;
        }
        fbest = f;
        memcpy(bestL, S->L, sizeof bestL);
        memcpy(bestp, S->p, sizeof bestp);
        bw = S->wins; bh = S->hi; br = S->ret;
    } else if (!strcmp(J->mode, "selftest")) {
        Crit Ca = {&J->O, 0, 1, -1e300}; /* prihvaća sve */
        for (it = 0; it < J->moves && ok; it++) {
            Mv mv;
            if (!propose(S, J->pmv, &mv)) continue;
            prop++;
            if (do_move(S, &mv, &Ca, &f, NULL)) {
                acc++;
                if (J->checkevery > 0 && (acc % J->checkevery) == 0) ok = verify(S, why, sizeof why);
            }
        }
        if (ok) ok = verify(S, why, sizeof why);
        bw = S->wins; bh = S->hi; br = S->ret;
        memcpy(bestL, S->L, sizeof bestL);
        memcpy(bestp, S->p, sizeof bestp);
        fbest = f;
    } else if (!strcmp(J->mode, "eval")) {
        /* samo točne vrijednosti iz načina M=0 */
    } else {
        fprintf(stderr, "anneal: nepoznat način %s\n", J->mode);
    }
    double tt = omp_get_wtime() - t0;
    if (J->out[0]) {
        char hdr[512];
        snprintf(hdr, sizeof hdr, "anneal mode=%s seed=%llu f=%.12g", J->mode, (unsigned long long)J->seed, fbest);
        write_set(J->out, bestL, bestp, S->n, hdr);
    }
#pragma omp critical
    {
        fprintf(lg,
                "{\"mode\": \"%s\", \"init\": \"%s\", \"out\": \"%s\", \"seed\": %llu, \"balanced\": %d, \"M\": %d, "
                "\"full\": %d, \"f\": %.15g, \"wins\": %lld, \"hi\": %lld, \"ret\": %lld, \"thi\": %d, \"tret\": %d, "
                "\"iters\": %ld, \"proposed\": %ld, \"accepted\": %ld, \"T0\": %.6g, \"T1\": %.6g, \"seconds\": %.2f, "
                "\"init_seconds\": %.2f, \"nhot\": %d, \"cceil\": %d, \"ok\": %s, \"why\": \"%s\"}\n",
                J->mode, J->init, J->out, (unsigned long long)J->seed, S->balanced, S->M, S->full, fbest, (long long)bw,
                (long long)bh, (long long)br, S->thi, S->tret, it, prop, acc, T0, T1, tt, tinit, S->nhot, S->cceil,
                ok ? "true" : "false", why);
        fflush(lg);
    }
    free_state(S);
    free(S);
}

static void load_played(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    char buf[512];
    int cap = 64;
    g_played = malloc(sizeof(uint64_t) * cap);
    while (fgets(buf, sizeof buf, f)) {
        char *s = buf;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s || *s == '#') continue;
        int a[5], e[2];
        if (sscanf(s, "%d %d %d %d %d | %d %d", &a[0], &a[1], &a[2], &a[3], &a[4], &e[0], &e[1]) != 7) die("played: neispravan redak");
        uint64_t m = 0;
        for (int k = 0; k < 5; k++) m |= BIT(a[k] - 1);
        if (g_nplayed == cap) { cap *= 2; g_played = realloc(g_played, sizeof(uint64_t) * cap); }
        g_played[g_nplayed++] = m;
    }
    fclose(f);
    for (int i = 1; i < g_nplayed; i++)
        for (int j = i; j > 0 && g_played[j - 1] > g_played[j]; j--) { uint64_t t = g_played[j]; g_played[j] = g_played[j - 1]; g_played[j - 1] = t; }
}

int main(int argc, char **argv) {
    const char *jobs = NULL, *played = NULL, *logp = NULL;
    int threads = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--jobs") && i + 1 < argc) jobs = argv[++i];
        else if (!strcmp(argv[i], "--played") && i + 1 < argc) played = argv[++i];
        else if (!strcmp(argv[i], "--log") && i + 1 < argc) logp = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threshold") && i + 1 < argc) g_T = (int32_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--prizes") && i + 1 < argc) {
            char *s = argv[++i];
            for (int c = 1; c <= 12; c++) { char *e; g_prize[c] = strtoll(s, &e, 10); if (e == s) die("--prizes"); s = e; if (*s == ',') s++; }
        } else die("nepoznat argument");
    }
    if (!jobs) die("uporaba: anneal --jobs FILE [--prizes ...] [--threshold c] [--played FILE] [--threads n] [--log FILE]");
    if (threads > 0) omp_set_num_threads(threads);
    if (played) load_played(played);
    build_tables();
    FILE *jf = fopen(jobs, "r");
    if (!jf) die("ne mogu otvoriti jobs");
    int cap = 16, nj = 0;
    Job *J = malloc(sizeof(Job) * cap);
    char line[4096];
    while (fgets(line, sizeof line, jf)) {
        char *s = line;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s || *s == '#') continue;
        if (nj == cap) { cap *= 2; J = realloc(J, sizeof(Job) * cap); }
        if (parse_job(s, &J[nj])) nj++;
    }
    fclose(jf);
    FILE *log = logp ? fopen(logp, "a") : stdout;
    if (!log) die("ne mogu otvoriti log");
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < nj; k++) run_job(&J[k], log);
    if (logp) fclose(log);
    free(J);
    return 0;
}
