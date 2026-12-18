/*
 * l7eval.c - Loto 7 (7 od 35 + dopunski iz preostalih 28)
 *
 * Nacini rada (prvi argument), ulaz na stdin, izlaz na stdout:
 *   eval      tocna evaluacija skupova kombinacija preko svih 6.724.520 x 28 ishoda
 *   sa        pocetni skup + simulirano kaljenje (uzorak ishoda), vise pokretanja paralelno
 *   init      samo pocetni skup (za testove)
 *   pairs     za par kombinacija s m zajednickih broja: koliko izvlacenja daje obje >= 4/5/6
 *   classify  razred svake kombinacije za zadane ishode (unakrsna provjera s Pythonom)
 *
 * Brojevi 1..35 su bitovi 0..34 64-bitne maske; pogoci = __builtin_popcountll(T & D).
 * Prevodenje: gcc -O3 -march=native -fopenmp -o l7eval l7eval.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define NN 35
#define KK 7
#define NDRAWS 6724520ULL
#define NBON 28ULL
#define ALL35 ((1ULL << NN) - 1)

static uint64_t BIN[64][9];

static void init_binom(void) {
    for (int n = 0; n < 64; n++) {
        BIN[n][0] = 1;
        for (int k = 1; k < 9; k++) BIN[n][k] = n == 0 ? 0 : BIN[n - 1][k - 1] + BIN[n - 1][k];
    }
}

/* colex rang 7-clanog podskupa (rastuci redoslijed maski) */
static uint64_t rank_mask(uint64_t m) {
    uint64_t r = 0;
    int i = 1;
    while (m) {
        int c = __builtin_ctzll(m);
        r += BIN[c][i++];
        m &= m - 1;
    }
    return r;
}

static uint64_t unrank(uint64_t r) {
    uint64_t m = 0;
    int c = NN - 1;
    for (int k = KK; k >= 1; k--) {
        while (BIN[c][k] > r) c--;
        m |= 1ULL << c;
        r -= BIN[c][k];
        c--;
    }
    return m;
}

/* sljedeca maska s istim brojem bitova (Gosper) */
static inline uint64_t next_comb(uint64_t x) {
    uint64_t u = x & (~x + 1);
    uint64_t v = x + u;
    return v | (((v ^ x) >> __builtin_ctzll(x)) >> 2);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---------- xoshiro256** (seed dolazi iz Pythonovog modula secrets) ---------- */
typedef struct {
    uint64_t s[4];
} Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(Rng *r) {
    uint64_t *s = r->s;
    uint64_t res = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return res;
}
static inline uint64_t rng_below(Rng *r, uint64_t n) { /* Lemire, bez pristranosti */
    uint64_t x = rng_next(r);
    __uint128_t m = (__uint128_t)x * n;
    uint64_t l = (uint64_t)m;
    if (l < n) {
        uint64_t t = (0 - n) % n;
        while (l < t) {
            x = rng_next(r);
            m = (__uint128_t)x * n;
            l = (uint64_t)m;
        }
    }
    return (uint64_t)(m >> 64);
}
static inline double rng_unif(Rng *r) { return (rng_next(r) >> 11) * 0x1.0p-53; }

/* ---------- ulaz ---------- */
static uint64_t rd_u64(void) {
    unsigned long long v;
    if (scanf("%llu", &v) != 1) {
        fprintf(stderr, "l7eval: neispravan ulaz\n");
        exit(2);
    }
    return (uint64_t)v;
}
static int64_t rd_i64(void) {
    long long v;
    if (scanf("%lld", &v) != 1) {
        fprintf(stderr, "l7eval: neispravan ulaz\n");
        exit(2);
    }
    return (int64_t)v;
}
static double rd_dbl(void) {
    double v;
    if (scanf("%lf", &v) != 1) {
        fprintf(stderr, "l7eval: neispravan ulaz\n");
        exit(2);
    }
    return v;
}
static void print_i128(__int128 v) {
    char buf[64];
    int p = 63, neg = v < 0;
    unsigned __int128 u = neg ? (unsigned __int128)(-v) : (unsigned __int128)v;
    buf[p] = 0;
    do {
        buf[--p] = (char)('0' + (int)(u % 10));
        u /= 10;
    } while (u);
    if (neg) buf[--p] = '-';
    fputs(buf + p, stdout);
}

/* =====================================================================
 * TOCNA EVALUACIJA
 * Za svako glavno izvlacenje D i svaki od 28 dopunskih b (b nije u D):
 *   k = |T & D|, "+1" ako je b medu nepogodenim brojevima kombinacije.
 *   Razredi: 7, 6+1, 6, 5+1, 5, 4+1, 4, 3+1, 0+1; ostalo ne dobiva.
 * Broji ishode (D,b): bilo kakav dobitak, 4+, 5+, 6+, 6+1 ili bolje, 7,
 * te uz iznose (u centima): ukupni dobitak >= ulog, >= prag, zbroj.
 * ===================================================================== */
typedef struct {
    uint64_t any, p4, p5, p6, p61, p7, ge_stake, ge_prag;
    uint64_t H[8]; /* zbroj po izvlacenjima: broj kombinacija s k pogodaka */
    __int128 sum;  /* zbroj ukupnih dobitaka po svim ishodima, u centima */
} Stats;

static void eval_set(const uint64_t *T, int n, int detail, int use_amt, const int64_t *A0,
                     const int64_t *DL, int64_t stake, int64_t prag, Stats *out) {
    Stats tot;
    memset(&tot, 0, sizeof tot);
    const uint64_t CH = 1u << 14;
    const uint64_t nch = (NDRAWS + CH - 1) / CH;
#pragma omp parallel
    {
        Stats loc;
        memset(&loc, 0, sizeof loc);
        int64_t extra[64];
        memset(extra, 0, sizeof extra);
        uint8_t *kk = malloc((size_t)n + 1);
#pragma omp for schedule(dynamic, 1)
        for (uint64_t ci = 0; ci < nch; ci++) {
            uint64_t r0 = ci * CH, r1 = r0 + CH;
            if (r1 > NDRAWS) r1 = NDRAWS;
            uint64_t D = unrank(r0);
            for (uint64_t r = r0; r < r1; r++) {
                const uint64_t nD = ~D;
                int maxk = 0;
                uint64_t m03 = 0, m6 = 0;
                for (int i = 0; i < n; i++) {
                    uint64_t t = T[i];
                    int k = __builtin_popcountll(t & D);
                    uint64_t miss = t & nD;
                    maxk = k > maxk ? k : maxk;
                    m03 |= (k == 0 || k == 3) ? miss : 0;
                    m6 |= (k == 6) ? miss : 0;
                    kk[i] = (uint8_t)k;
                }
                loc.any += maxk >= 4 ? NBON : (uint64_t)__builtin_popcountll(m03);
                loc.p4 += maxk >= 4 ? NBON : 0;
                loc.p5 += maxk >= 5 ? NBON : 0;
                loc.p6 += maxk >= 6 ? NBON : 0;
                loc.p7 += maxk == 7 ? NBON : 0;
                loc.p61 += maxk == 7 ? NBON : (uint64_t)__builtin_popcountll(m6);
                if (detail)
                    for (int i = 0; i < n; i++) loc.H[kk[i]]++;
                if (use_amt) {
                    int64_t base = 0;
                    for (int i = 0; i < n; i++) {
                        int k = kk[i];
                        base += A0[k];
                        int64_t dl = DL[k];
                        if (dl) {
                            uint64_t miss = T[i] & nD;
                            while (miss) {
                                extra[__builtin_ctzll(miss)] += dl;
                                miss &= miss - 1;
                            }
                        }
                    }
                    uint64_t nb = nD & ALL35;
                    while (nb) {
                        int b = __builtin_ctzll(nb);
                        nb &= nb - 1;
                        int64_t tt = base + extra[b];
                        extra[b] = 0;
                        loc.sum += tt;
                        loc.ge_stake += tt >= stake;
                        loc.ge_prag += tt >= prag;
                    }
                }
                D = next_comb(D);
            }
        }
        free(kk);
#pragma omp critical
        {
            tot.any += loc.any;
            tot.p4 += loc.p4;
            tot.p5 += loc.p5;
            tot.p6 += loc.p6;
            tot.p61 += loc.p61;
            tot.p7 += loc.p7;
            tot.ge_stake += loc.ge_stake;
            tot.ge_prag += loc.ge_prag;
            tot.sum += loc.sum;
            for (int k = 0; k < 8; k++) tot.H[k] += loc.H[k];
        }
    }
    *out = tot;
}

/* ulaz: detail use_amt  [a7 a61 a6 a51 a5 a41 a4 a31 a01 stake prag]  K  {n  maske...}*K */
static int mode_eval(void) {
    int detail = (int)rd_i64(), use_amt = (int)rd_i64();
    int64_t A0[8] = {0}, DL[8] = {0}, stake = 0, prag = 0;
    if (use_amt) {
        int64_t a[9];
        for (int i = 0; i < 9; i++) a[i] = rd_i64();
        stake = rd_i64();
        prag = rd_i64();
        /* a: 7, 6+1, 6, 5+1, 5, 4+1, 4, 3+1, 0+1 */
        A0[7] = a[0];
        A0[6] = a[2];
        DL[6] = a[1] - a[2];
        A0[5] = a[4];
        DL[5] = a[3] - a[4];
        A0[4] = a[6];
        DL[4] = a[5] - a[6];
        DL[3] = a[7];
        DL[0] = a[8];
    }
    int K = (int)rd_i64();
    for (int s = 0; s < K; s++) {
        int n = (int)rd_i64();
        uint64_t *T = malloc(sizeof(uint64_t) * (size_t)(n > 0 ? n : 1));
        for (int i = 0; i < n; i++) T[i] = rd_u64();
        double t0 = now_sec();
        Stats st;
        eval_set(T, n, detail, use_amt, A0, DL, stake, prag, &st);
        printf("STATS %d %llu %llu %llu %llu %llu %llu %llu %llu ", s, (unsigned long long)st.any,
               (unsigned long long)st.p4, (unsigned long long)st.p5, (unsigned long long)st.p6,
               (unsigned long long)st.p61, (unsigned long long)st.p7,
               (unsigned long long)st.ge_stake, (unsigned long long)st.ge_prag);
        print_i128(st.sum);
        for (int k = 0; k < 8; k++) printf(" %llu", (unsigned long long)st.H[k]);
        printf(" %.3f\n", now_sec() - t0);
        fflush(stdout);
        free(T);
    }
    return 0;
}

/* =====================================================================
 * POCETNI SKUP
 * Svaki broj koristi se N*7/35 puta (+-1): krece se od tocno floor/ceil,
 * a potezi drze svaki broj u pojasu [lo, hi]. Kaljenje na kazni parova:
 * kazna raste strmo s brojem zajednickih brojeva para (parovi dijele sto
 * manje brojeva). Krsenja pravila broje se odvojeno i imaju prednost:
 * potez koji dodaje krsenje odbacuje se, potez koji ga uklanja prihvaca se.
 * Ako krsenja ostanu, slijedi trazenje izvedivog rasporeda (samo krsenja,
 * uz sum), pa ponovno kaljenje kazne parova uz ocuvanu izvedivost.
 * ===================================================================== */
typedef struct {
    int n, M, nosusj, maxc; /* maxc: najvise zajednickih (6 = samo bez duplikata) */
    const uint64_t *P;      /* uplacene kombinacije (played.txt) */
} Rules;

static int64_t PAIRW[8] = {0, 1, 7, 2000, 4000000LL, 8000000000LL, 16000000000000LL, 0};
static double INIT_T0 = 300.0;

typedef struct {
    int64_t v, s; /* broj krsenja pravila, meka kazna parova */
} Pen;

static inline void pair_cost(int m, int maxc, Pen *p) {
    if (m >= 7)
        p->v += 10; /* duplikat kombinacije */
    else if (m > maxc)
        p->v += m - maxc;
    else
        p->s += PAIRW[m];
}
static inline int64_t self_viol(uint64_t t, int nosusj) {
    int64_t v = 7 - __builtin_popcountll(t); /* kombinacija nema 7 razlicitih brojeva */
    if (nosusj) v += __builtin_popcountll(t & (t >> 1));
    return v;
}
/* kazna kombinacije ta (na mjestu a) prema svim kombinacijama osim a i skip, te prema uplacenima */
static void ticket_cost(const uint64_t *T, int n, int a, int skip, uint64_t ta, const Rules *R, Pen *p) {
    for (int j = 0; j < n; j++)
        if (j != a && j != skip) pair_cost(__builtin_popcountll(ta & T[j]), R->maxc, p);
    for (int j = 0; j < R->M; j++) pair_cost(__builtin_popcountll(ta & R->P[j]), R->maxc, p);
}
static Pen total_cost(const uint64_t *T, int n, const Rules *R) {
    Pen p = {0, 0};
    for (int i = 0; i < n; i++) {
        p.v += self_viol(T[i], R->nosusj);
        for (int j = i + 1; j < n; j++) pair_cost(__builtin_popcountll(T[i] & T[j]), R->maxc, &p);
        for (int j = 0; j < R->M; j++) pair_cost(__builtin_popcountll(T[i] & R->P[j]), R->maxc, &p);
    }
    return p;
}
static inline uint64_t pick_bit(Rng *rng, uint64_t m) {
    int k = __builtin_popcountll(m);
    if (k == 0) return 0;
    int pick = (int)rng_below(rng, (uint64_t)k);
    for (int q = 0; q < pick; q++) m &= m - 1;
    return m & (~m + 1);
}

/* granice koristenja broja: |c - N/5| <= 1 */
static void usage_band(int n, int *lo, int *hi) {
    int l = (n - 5 + 4) / 5; /* ceil((n-5)/5) za n >= 5 */
    if (n - 5 < 0) l = 0;
    *lo = l < 0 ? 0 : l;
    *hi = (n + 5) / 5;
}

/* kombinacije koje krse neko pravilo (najvise max indeksa) */
static int find_violators(const uint64_t *T, int n, const Rules *R, int *out, int max) {
    int k = 0;
    for (int i = 0; i < n && k < max; i++) {
        int bad = self_viol(T[i], R->nosusj) > 0;
        for (int j = 0; j < n && !bad; j++)
            if (j != i && __builtin_popcountll(T[i] & T[j]) > R->maxc) bad = 1;
        for (int j = 0; j < R->M && !bad; j++)
            if (__builtin_popcountll(T[i] & R->P[j]) > R->maxc) bad = 1;
        if (bad) out[k++] = i;
    }
    return k;
}

/* stage 0: krsenja ne smiju rasti (smanjenje se uvijek prihvaca), meka kazna po Metropolisu;
   stage 1: samo krsenja, po Metropolisu (bocni potezi uvijek), meka kazna se ne gleda */
static inline int accept_move(Rng *rng, int stage, int64_t dv, int64_t ds, double temp) {
    if (stage == 0) {
        if (dv != 0) return dv < 0;
        return ds <= 0 || rng_unif(rng) < exp(-(double)ds / temp);
    }
    return dv <= 0 || rng_unif(rng) < exp(-(double)dv / temp);
}

/* jedna faza kaljenja, temperatura geometrijski od t_hi do t_lo kroz iters koraka.
   Dok postoje krsenja, pola koraka bira kombinaciju koja krsi pravilo. */
static void init_anneal(Rng *rng, const Rules *R, uint64_t *T, int *cnt, int lo, int hi, Pen *pen,
                        long long iters, double t_hi, double t_lo, int stage) {
    int n = R->n;
    int vlist[64], nv = 0;
    long long refresh = 5LL * n > 1000 ? 5LL * n : 1000, next_refresh = 0;
    for (long long it = 0; it < iters; it++) {
        if (stage == 1 && pen->v == 0) break;
        double temp = t_hi * pow(t_lo / t_hi, (double)it / (double)iters);
        if (pen->v > 0) {
            if (it >= next_refresh) {
                nv = find_violators(T, n, R, vlist, 64);
                next_refresh = it + refresh;
            }
        } else
            nv = 0;
        int a = (nv > 0 && (rng_next(rng) & 1)) ? vlist[rng_below(rng, (uint64_t)nv)]
                                               : (int)rng_below(rng, (uint64_t)n);
        uint64_t ta = T[a];
        int kind = (int)rng_below(rng, 4); /* 0,1 ciljano; 2,3 slucajno; parni = zamjena, neparni = premjestanje */
        uint64_t u;
        if (kind < 2) {
            /* susjedni broj u a, ili broj koji a dijeli s najgorim partnerom */
            uint64_t bad = R->nosusj ? (ta & ((ta >> 1) | (ta << 1))) : 0;
            if (bad)
                u = pick_bit(rng, bad);
            else {
                int best = -1, bm = -1, ties = 0;
                for (int j = 0; j < n + R->M; j++) {
                    if (j == a) continue;
                    uint64_t tj = j < n ? T[j] : R->P[j - n];
                    int mm = __builtin_popcountll(ta & tj);
                    if (mm > bm) {
                        bm = mm;
                        best = j;
                        ties = 1;
                    } else if (mm == bm && rng_below(rng, (uint64_t)++ties) == 0)
                        best = j;
                }
                uint64_t tb = best < 0 ? 0 : (best < n ? T[best] : R->P[best - n]);
                u = bm >= 2 ? pick_bit(rng, ta & tb) : pick_bit(rng, ta);
            }
        } else
            u = pick_bit(rng, ta);
        if (!u) continue;
        int ui = __builtin_ctzll(u);
        if ((kind & 1) == 0 && n >= 2) {
            /* zamjena brojeva izmedu a i c (koristenja se ne mijenjaju) */
            int c = (int)rng_below(rng, (uint64_t)n - 1);
            if (c >= a) c++;
            uint64_t tc = T[c];
            if (tc & u) continue;
            uint64_t v = pick_bit(rng, tc & ~ta);
            if (!v) continue;
            uint64_t na = (ta & ~u) | v, nc = (tc & ~v) | u;
            Pen b = {self_viol(ta, R->nosusj) + self_viol(tc, R->nosusj), 0};
            Pen f = {self_viol(na, R->nosusj) + self_viol(nc, R->nosusj), 0};
            ticket_cost(T, n, a, c, ta, R, &b);
            ticket_cost(T, n, c, a, tc, R, &b);
            pair_cost(__builtin_popcountll(ta & tc), R->maxc, &b);
            ticket_cost(T, n, a, c, na, R, &f);
            ticket_cost(T, n, c, a, nc, R, &f);
            pair_cost(__builtin_popcountll(na & nc), R->maxc, &f);
            if (accept_move(rng, stage, f.v - b.v, f.s - b.s, temp)) {
                T[a] = na;
                T[c] = nc;
                pen->v += f.v - b.v;
                pen->s += f.s - b.s;
            }
        } else {
            /* premjestanje: u -> v u kombinaciji a, uz lo <= koristenja <= hi */
            if (cnt[ui] <= lo) continue;
            int vi = (int)rng_below(rng, NN);
            if (cnt[vi] >= hi || ((ta >> vi) & 1)) continue;
            uint64_t na = (ta & ~u) | (1ULL << vi);
            Pen b = {self_viol(ta, R->nosusj), 0}, f = {self_viol(na, R->nosusj), 0};
            ticket_cost(T, n, a, -1, ta, R, &b);
            ticket_cost(T, n, a, -1, na, R, &f);
            if (accept_move(rng, stage, f.v - b.v, f.s - b.s, temp)) {
                T[a] = na;
                cnt[ui]--;
                cnt[vi]++;
                pen->v += f.v - b.v;
                pen->s += f.s - b.s;
            }
        }
    }
}

/* vraca 0 ako su sva pravila zadovoljena; pen_out = konacna krsenja i kazna */
static int build_initial(Rng *rng, const Rules *R, uint64_t *T, Pen *pen_out, long long imult) {
    int n = R->n;
    int base = (7 * n) / NN, rem = 7 * n - NN * base, lo, hi;
    usage_band(n, &lo, &hi);
    int cnt[NN], perm[NN];
    for (int v = 0; v < NN; v++) {
        cnt[v] = base;
        perm[v] = v;
    }
    for (int i = 0; i < rem; i++) { /* rem slucajnih brojeva koristi se base+1 puta */
        int j = i + (int)rng_below(rng, NN - i);
        int t = perm[i];
        perm[i] = perm[j];
        perm[j] = t;
        cnt[perm[i]]++;
    }
    /* dijeljenje: svaka kombinacija uzima 7 brojeva s najvise preostalih koristenja
       (slucajno medu jednakima) - nikad ne zapne i tocno cuva zadane brojeve koristenja */
    int rc[NN];
    memcpy(rc, cnt, sizeof rc);
    for (int t = 0; t < n; t++) {
        int ord[NN];
        for (int v = 0; v < NN; v++) ord[v] = v;
        for (int v = NN - 1; v > 0; v--) {
            int j = (int)rng_below(rng, (uint64_t)v + 1);
            int tmp = ord[v];
            ord[v] = ord[j];
            ord[j] = tmp;
        }
        for (int a = 1; a < NN; a++) { /* stabilno sortiranje po rc silazno */
            int v = ord[a], b = a - 1;
            while (b >= 0 && rc[ord[b]] < rc[v]) {
                ord[b + 1] = ord[b];
                b--;
            }
            ord[b + 1] = v;
        }
        uint64_t m = 0;
        for (int q = 0; q < 7; q++) {
            m |= 1ULL << ord[q];
            rc[ord[q]]--;
        }
        T[t] = m;
    }
    /* kaljenje na kazni parova; potezi drze koristenja u [lo, hi] */
    Pen pen = total_cost(T, n, R);
    long long iters = imult * n;
    if (iters < 200000) iters = 200000;
    long long cap = 2000000000LL / (n + R->M + 1);
    if (iters > cap) iters = cap;
    if (iters < 20000) iters = 20000;
    long long short_it = iters / 4 > 20000 ? iters / 4 : 20000;
    init_anneal(rng, R, T, cnt, lo, hi, &pen, iters, INIT_T0, 0.3, 0);
    /* ako krsenja ostanu: kraca ponovna zagrijavanja */
    for (int cyc = 0; cyc < 3 && pen.v > 0; cyc++)
        init_anneal(rng, R, T, cnt, lo, hi, &pen, short_it, INIT_T0 * 0.3, 0.3, 0);
    /* i dalje: trazenje izvedivog rasporeda (samo krsenja, uz sum), zatim kaljenje kazne parova */
    for (int cyc = 0; cyc < 3 && pen.v > 0; cyc++) {
        init_anneal(rng, R, T, cnt, lo, hi, &pen, iters, 0.6, 0.15, 1);
        if (pen.v == 0) init_anneal(rng, R, T, cnt, lo, hi, &pen, 2 * short_it, INIT_T0 * 0.3, 0.3, 0);
    }
    *pen_out = pen;
    return pen.v > 0;
}

/* =====================================================================
 * SIMULIRANO KALJENJE
 * Pojedinacne vjerojatnosti iste su za sve kombinacije, pa je
 * P(unija) = N*p - preklapanje/ukupno; minimizira se preklapanje
 * V = sum_ishodi max(0, c - 1), gdje je c brojac pokrivenosti ishoda
 * (koliko kombinacija ga pokriva; ukljucene su i uplacene iz played.txt kao
 * fiksne). Leksikografski: V5, zatim V4, zatim VA.
 *  - V5 je TOCAN preko svih 6.724.520 izvlacenja: dvije kombinacije mogu
 *    istodobno imati 5+ samo ako dijele >= 3 broja (cinjenica 4), pa se
 *    brojac racuna samo za izvlacenja iz tih preklapanja.
 *  - V4 i VA racunaju se na uzorku od S razlicitih glavnih izvlacenja,
 *    svako sa slucajnim dopunskim (S >= 1.000.000 ishoda), brojacem po ishodu.
 * Potez: zamjena jednog broja u jednoj kombinaciji. U svakom koraku za
 * odabranu kombinaciju izracunaju se promjene (dV5 tocno, dV4 i dVA na
 * uzorku) za svih 7 x 28 zamjena i bira se jedna po heat-bath pravilu,
 * uz geometrijski pad temperature; na kraju pohlepno poliranje.
 * ===================================================================== */

/* sva izvlacenja D s |D&A|>=5 i |D&B|>=5; vraca broj, upisuje u out (ako nije NULL) */
static int enum_pair5(uint64_t A, uint64_t B, uint64_t *out) {
    uint64_t U = A | B, out_u = ALL35 & ~U;
    int cnt = 0;
    for (uint64_t S = U;; S = (S - 1) & U) {
        int s = __builtin_popcountll(S);
        if (s <= 7 && s >= 5 && __builtin_popcountll(S & A) >= 5 && __builtin_popcountll(S & B) >= 5) {
            int need = 7 - s;
            if (need == 0) {
                if (out) out[cnt] = S;
                cnt++;
            } else if (need == 1) {
                for (uint64_t r = out_u; r; r &= r - 1) {
                    if (out) out[cnt] = S | (r & (~r + 1));
                    cnt++;
                }
            } else if (need == 2) {
                for (uint64_t r = out_u; r; r &= r - 1) {
                    uint64_t lo = r & (~r + 1);
                    for (uint64_t q = r & (r - 1); q; q &= q - 1) {
                        if (out) out[cnt] = S | lo | (q & (~q + 1));
                        cnt++;
                    }
                }
            }
        }
        if (S == 0) break;
    }
    return cnt;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

/* tocno V5 = sum_D max(0, c5(D)-1) preko svih izvlacenja */
static int64_t v5_exact(const uint64_t *T, int n) {
    size_t cap = 1024, len = 0;
    uint64_t *buf = malloc(cap * 8);
    uint64_t tmp[16384];
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            if (__builtin_popcountll(T[i] & T[j]) < 3) continue;
            int c = enum_pair5(T[i], T[j], tmp);
            if (len + (size_t)c > cap) {
                while (len + (size_t)c > cap) cap *= 2;
                buf = realloc(buf, cap * 8);
            }
            memcpy(buf + len, tmp, (size_t)c * 8);
            len += (size_t)c;
        }
    qsort(buf, len, 8, cmp_u64);
    int64_t V = 0;
    for (size_t a = 0; a < len;) {
        size_t b = a;
        while (b < len && buf[b] == buf[a]) b++;
        int c5 = 0;
        for (int k = 0; k < n; k++) c5 += __builtin_popcountll(T[k] & buf[a]) >= 5;
        V += c5 - 1;
        a = b;
    }
    free(buf);
    return V;
}

/* |{D = {pivot} u S4 u R2 : S4 c C, |S4|=4; R2 c Z, |R2|=2; |D & Tj| >= 5}|
   a = [pivot u Tj], c = |C & Tj| (|C| = 6), e = |Z & Tj| (|Z| = 27) */
static inline int64_t region5(int a, int c, int e) {
    int64_t tot = 0;
    int s0 = c - 2 > 0 ? c - 2 : 0, s1 = c < 4 ? c : 4;
    for (int s = s0; s <= s1; s++)
        for (int r = 0; r <= 2 && r <= e; r++)
            if (a + s + r >= 5)
                tot += (int64_t)(BIN[c][s] * BIN[6 - c][4 - s] * BIN[e][r] * BIN[27 - e][2 - r]);
    return tot;
}
/* isto, ali unija preko vise kombinacija (izravno prebrojavanje regije od 15*351 izvlacenja) */
static int64_t region5_union(uint64_t pivot, uint64_t C, uint64_t Z, const uint64_t *Tj, int nj) {
    int64_t tot = 0;
    for (uint64_t S = C;; S = (S - 1) & C) {
        if (__builtin_popcountll(S) == 4) {
            for (uint64_t r = Z; r; r &= r - 1) {
                uint64_t lo = r & (~r + 1);
                for (uint64_t q = r & (r - 1); q; q &= q - 1) {
                    uint64_t D = pivot | S | lo | (q & (~q + 1));
                    for (int j = 0; j < nj; j++)
                        if (__builtin_popcountll(D & Tj[j]) >= 5) {
                            tot++;
                            break;
                        }
                }
            }
        }
        if (S == 0) break;
    }
    return tot;
}

typedef struct {
    int S, W;
    uint64_t *X, *Y; /* [NN][W]: broj u izvlacenju / broj je dopunski */
    uint64_t *Dm;
    uint8_t *Bn;
    uint16_t *c4, *cA;
    uint64_t *G[4]; /* G1_4 G2_4 G1_A G2_A: brojac >=1 / >=2 */
    int64_t V5, V4, VA;
} Samp;

static void samp_alloc(Samp *sp, int S) {
    sp->S = S;
    sp->W = S / 64;
    size_t W = (size_t)sp->W;
    sp->X = aligned_alloc(64, NN * W * 8);
    sp->Y = aligned_alloc(64, NN * W * 8);
    sp->Dm = malloc((size_t)S * 8);
    sp->Bn = malloc((size_t)S);
    sp->c4 = calloc((size_t)S, 2);
    sp->cA = calloc((size_t)S, 2);
    for (int g = 0; g < 4; g++) sp->G[g] = aligned_alloc(64, W * 8);
}
static void samp_free(Samp *sp) {
    free(sp->X);
    free(sp->Y);
    free(sp->Dm);
    free(sp->Bn);
    free(sp->c4);
    free(sp->cA);
    for (int g = 0; g < 4; g++) free(sp->G[g]);
}

static void samp_generate(Samp *sp, Rng *rng) {
    size_t W = (size_t)sp->W;
    uint64_t *seen = calloc((NDRAWS + 63) / 64, 8);
    memset(sp->X, 0, NN * W * 8);
    memset(sp->Y, 0, NN * W * 8);
    for (int s = 0; s < sp->S;) {
        int a[NN];
        for (int i = 0; i < NN; i++) a[i] = i;
        for (int i = 0; i < 8; i++) {
            int j = i + (int)rng_below(rng, (uint64_t)(NN - i));
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
        uint64_t D = 0;
        for (int i = 0; i < 7; i++) D |= 1ULL << a[i];
        uint64_t r = rank_mask(D);
        if ((seen[r >> 6] >> (r & 63)) & 1) continue;
        seen[r >> 6] |= 1ULL << (r & 63);
        sp->Dm[s] = D;
        sp->Bn[s] = (uint8_t)a[7];
        uint64_t bit = 1ULL << (s & 63);
        size_t w = (size_t)(s >> 6);
        for (uint64_t m = D; m; m &= m - 1) sp->X[(size_t)__builtin_ctzll(m) * W + w] |= bit;
        sp->Y[(size_t)a[7] * W + w] |= bit;
        s++;
    }
    free(seen);
}

static void samp_counters(Samp *sp, const uint64_t *T, int n) {
    int64_t V4 = 0, VA = 0;
    for (int g = 0; g < 4; g++) memset(sp->G[g], 0, (size_t)sp->W * 8);
    for (int s = 0; s < sp->S; s++) {
        uint64_t D = sp->Dm[s], bm = 1ULL << sp->Bn[s];
        int a4 = 0, aA = 0;
        for (int i = 0; i < n; i++) {
            int k = __builtin_popcountll(T[i] & D);
            a4 += k >= 4;
            aA += k >= 4 || ((k == 0 || k == 3) && (T[i] & bm));
        }
        sp->c4[s] = (uint16_t)a4;
        sp->cA[s] = (uint16_t)aA;
        uint64_t bit = 1ULL << (s & 63);
        int w = s >> 6;
        if (a4 >= 1) sp->G[0][w] |= bit;
        if (a4 >= 2) sp->G[1][w] |= bit;
        if (aA >= 1) sp->G[2][w] |= bit;
        if (aA >= 2) sp->G[3][w] |= bit;
        V4 += a4 > 1 ? a4 - 1 : 0;
        VA += aA > 1 ? aA - 1 : 0;
    }
    sp->V4 = V4;
    sp->VA = VA;
}

/* broj brojeva iz C u izvlacenju, bit-sliced (6 ulaza -> b2 b1 b0) */
#define BITSLICE6(a, b, c, d, e, f)                                   \
    uint64_t s1_ = (a) ^ (b) ^ (c), k1_ = ((a) & (b)) | ((c) & ((a) ^ (b))); \
    uint64_t s2_ = (d) ^ (e) ^ (f), k2_ = ((d) & (e)) | ((f) & ((d) ^ (e))); \
    uint64_t b0 = s1_ ^ s2_, cc_ = s1_ & s2_;                         \
    uint64_t b1 = k1_ ^ k2_ ^ cc_, b2 = (k1_ & k2_) | (cc_ & (k1_ ^ k2_));

#define WB 64

/* promjene V4 i VA na uzorku za sve dopustene zamjene x->y u kombinaciji t */
static void step_deltas(const Samp *sp, uint64_t t, const uint64_t feas[7], int64_t d4[7][NN],
                        int64_t dA[7][NN]) {
    const size_t W = (size_t)sp->W;
    int xs[7];
    {
        uint64_t m = t;
        for (int p = 0; p < 7; p++) {
            xs[p] = __builtin_ctzll(m);
            m &= m - 1;
        }
    }
    memset(d4, 0, sizeof(int64_t) * 7 * NN);
    memset(dA, 0, sizeof(int64_t) * 7 * NN);
    int64_t L4c[7] = {0}, R2c[7] = {0};
    uint64_t ML4[WB] __attribute__((aligned(64)));
    uint64_t Q0[WB] __attribute__((aligned(64))), Q1[WB] __attribute__((aligned(64)));
    uint64_t Q2[WB] __attribute__((aligned(64))), Q3[WB] __attribute__((aligned(64)));
    uint64_t RR[WB] __attribute__((aligned(64)));
    const uint64_t *G14 = sp->G[0], *G24 = sp->G[1], *G1A = sp->G[2], *G2A = sp->G[3];
    for (size_t w0 = 0; w0 < W; w0 += WB) {
        for (int p = 0; p < 7; p++) {
            if (!feas[p]) continue;
            const uint64_t *xc[6], *yc[6];
            for (int q = 0, r = 0; q < 7; q++)
                if (q != p) {
                    xc[r] = sp->X + (size_t)xs[q] * W + w0;
                    yc[r] = sp->Y + (size_t)xs[q] * W + w0;
                    r++;
                }
            const uint64_t *xa = sp->X + (size_t)xs[p] * W + w0, *ya = sp->Y + (size_t)xs[p] * W + w0;
            int64_t l4 = 0, r2 = 0;
            for (int w = 0; w < WB; w++) {
                BITSLICE6(xc[0][w], xc[1][w], xc[2][w], xc[3][w], xc[4][w], xc[5][w]);
                uint64_t E0 = ~(b0 | b1 | b2), E2 = ~b0 & b1 & ~b2, E3 = b0 & b1 & ~b2, G4 = b2;
                uint64_t bC = yc[0][w] | yc[1][w] | yc[2][w] | yc[3][w] | yc[4][w] | yc[5][w];
                uint64_t A = xa[w], Bx = ya[w];
                uint64_t ko4 = G4 | (E3 & A);
                uint64_t ko03 = (E3 & ~A) | (E2 & A) | (E0 & ~A);
                uint64_t sAo = ko4 | (ko03 & (bC | Bx));
                uint64_t g14 = G14[w0 + w], g24 = G24[w0 + w], g1A = G1A[w0 + w], g2A = G2A[w0 + w];
                ML4[w] = E3 & ((A & g24) | (~A & g14));
                l4 += __builtin_popcountll(E3 & A & g24);
                Q0[w] = G4 | (E3 & bC);
                Q1[w] = E3 | (E2 & bC);
                Q2[w] = E0 & bC;
                Q3[w] = E3 | E0;
                RR[w] = (sAo & g2A) | (~sAo & g1A);
                r2 += __builtin_popcountll(sAo & g2A);
            }
            L4c[p] += l4;
            R2c[p] += r2;
            for (uint64_t fm = feas[p]; fm; fm &= fm - 1) {
                int y = __builtin_ctzll(fm);
                const uint64_t *xy = sp->X + (size_t)y * W + w0, *yy = sp->Y + (size_t)y * W + w0;
                int64_t a4 = 0, aA = 0;
                for (int w = 0; w < WB; w++) {
                    uint64_t B = xy[w], Yv = yy[w];
                    a4 += __builtin_popcountll(ML4[w] & B);
                    uint64_t sAn = Q0[w] | (B & Q1[w]) | (~B & Q2[w]) | (Yv & Q3[w]);
                    aA += __builtin_popcountll(sAn & RR[w]);
                }
                d4[p][y] += a4;
                dA[p][y] += aA;
            }
        }
    }
    for (int p = 0; p < 7; p++)
        for (uint64_t fm = feas[p]; fm; fm &= fm - 1) {
            int y = __builtin_ctzll(fm);
            d4[p][y] -= L4c[p];
            dA[p][y] -= R2c[p];
        }
}

/* tocne promjene V5 za sve dopustene zamjene u kombinaciji i */
static void step_d5(const uint64_t *T, int n, int i, const uint64_t feas[7], int64_t d5[7][NN]) {
    uint64_t t = T[i];
    memset(d5, 0, sizeof(int64_t) * 7 * NN);
    int *jo = malloc(sizeof(int) * (size_t)(n + 1)), njo = 0;
    for (int j = 0; j < n; j++)
        if (j != i && __builtin_popcountll(t & T[j]) >= 3) jo[njo++] = j;
    int oldmix = 0; /* dvije stare partnerice dijele >= 3 => moguce dvostruko brojanje */
    for (int a = 0; a < njo && !oldmix; a++)
        for (int b = a + 1; b < njo; b++)
            if (__builtin_popcountll(T[jo[a]] & T[jo[b]]) >= 3) {
                oldmix = 1;
                break;
            }
    int *j3 = malloc(sizeof(int) * (size_t)(n + 1));
    int *j2 = malloc(sizeof(int) * (size_t)(n + 1));
    uint64_t *buf = malloc(sizeof(uint64_t) * (size_t)(n + 1));
    uint64_t m = t;
    for (int p = 0; p < 7; p++) {
        int x = __builtin_ctzll(m);
        m &= m - 1;
        if (!feas[p]) continue;
        uint64_t xb = 1ULL << x, C = t & ~xb;
        int n3 = 0, n2 = 0;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            int cc = __builtin_popcountll(C & T[j]);
            if (cc >= 3)
                j3[n3++] = j;
            else if (cc == 2)
                j2[n2++] = j;
        }
        for (uint64_t fm = feas[p]; fm; fm &= fm - 1) {
            int y = __builtin_ctzll(fm);
            uint64_t yb = 1ULL << y, Z = ALL35 & ~(t | yb);
            /* izgubljeno preklapanje: izvlacenja koja su imala 5 s x, a sada 4 */
            int64_t lost = 0;
            if (njo) {
                if (!oldmix) {
                    for (int q = 0; q < njo; q++) {
                        uint64_t tj = T[jo[q]];
                        lost += region5((int)((tj >> x) & 1), __builtin_popcountll(C & tj),
                                        __builtin_popcountll(Z & tj));
                    }
                } else {
                    for (int q = 0; q < njo; q++) buf[q] = T[jo[q]];
                    lost = region5_union(xb, C, Z, buf, njo);
                }
            }
            /* dobiveno preklapanje: nova izvlacenja s 5 (s y) koja vec pokriva netko drugi */
            int nj = 0;
            for (int q = 0; q < n3; q++) buf[nj++] = T[j3[q]];
            for (int q = 0; q < n2; q++)
                if ((T[j2[q]] >> y) & 1) buf[nj++] = T[j2[q]];
            int64_t gained = 0;
            if (nj) {
                int mix = 0;
                for (int a = 0; a < nj && !mix; a++)
                    for (int b = a + 1; b < nj; b++)
                        if (__builtin_popcountll(buf[a] & buf[b]) >= 3) {
                            mix = 1;
                            break;
                        }
                if (!mix) {
                    for (int q = 0; q < nj; q++)
                        gained += region5((int)((buf[q] >> y) & 1), __builtin_popcountll(C & buf[q]),
                                          __builtin_popcountll(Z & buf[q]));
                } else
                    gained = region5_union(yb, C, Z, buf, nj);
            }
            d5[p][y] = gained - lost;
        }
    }
    free(jo);
    free(j3);
    free(j2);
    free(buf);
}

static inline void upd_cnt(uint16_t *c, uint64_t *G1, uint64_t *G2, size_t w, uint64_t gain,
                           uint64_t loss) {
    while (gain) {
        int b = __builtin_ctzll(gain);
        gain &= gain - 1;
        uint16_t v = ++c[w * 64 + (size_t)b];
        if (v == 1)
            G1[w] |= 1ULL << b;
        else if (v == 2)
            G2[w] |= 1ULL << b;
    }
    while (loss) {
        int b = __builtin_ctzll(loss);
        loss &= loss - 1;
        uint16_t v = --c[w * 64 + (size_t)b];
        if (v == 0)
            G1[w] &= ~(1ULL << b);
        else if (v == 1)
            G2[w] &= ~(1ULL << b);
    }
}

/* primijeni zamjenu x->y u kombinaciji t: azuriraj brojace i G ravnine uzorka */
static void apply_move(Samp *sp, uint64_t t, int x, int y) {
    const size_t W = (size_t)sp->W;
    int cs[6];
    {
        uint64_t m = t & ~(1ULL << x);
        for (int r = 0; r < 6; r++) {
            cs[r] = __builtin_ctzll(m);
            m &= m - 1;
        }
    }
    const uint64_t *xc[6], *yc[6];
    for (int r = 0; r < 6; r++) {
        xc[r] = sp->X + (size_t)cs[r] * W;
        yc[r] = sp->Y + (size_t)cs[r] * W;
    }
    const uint64_t *xa = sp->X + (size_t)x * W, *ya = sp->Y + (size_t)x * W;
    const uint64_t *xb = sp->X + (size_t)y * W, *yb = sp->Y + (size_t)y * W;
    for (size_t w = 0; w < W; w++) {
        BITSLICE6(xc[0][w], xc[1][w], xc[2][w], xc[3][w], xc[4][w], xc[5][w]);
        uint64_t E0 = ~(b0 | b1 | b2), E2 = ~b0 & b1 & ~b2, E3 = b0 & b1 & ~b2, G4 = b2;
        uint64_t bC = yc[0][w] | yc[1][w] | yc[2][w] | yc[3][w] | yc[4][w] | yc[5][w];
        uint64_t A = xa[w], Bx = ya[w], B = xb[w], By = yb[w];
        uint64_t s4o = G4 | (E3 & A), s4n = G4 | (E3 & B);
        uint64_t sAo = s4o | (((E3 & ~A) | (E2 & A) | (E0 & ~A)) & (bC | Bx));
        uint64_t sAn = s4n | (((E3 & ~B) | (E2 & B) | (E0 & ~B)) & (bC | By));
        if (!((s4o ^ s4n) | (sAo ^ sAn))) continue;
        upd_cnt(sp->c4, sp->G[0], sp->G[1], w, s4n & ~s4o, s4o & ~s4n);
        upd_cnt(sp->cA, sp->G[2], sp->G[3], w, sAn & ~sAo, sAo & ~sAn);
    }
}

/* dopustene zamjene za kombinaciju i (sva pravila tvrdo) */
static void feasible_moves(const uint64_t *T, int n, int i, const Rules *R, uint64_t feas[7]) {
    uint64_t t = T[i];
    int lim = R->maxc < 6 ? R->maxc : 6;
    uint64_t m = t;
    for (int p = 0; p < 7; p++) {
        int x = __builtin_ctzll(m);
        m &= m - 1;
        uint64_t Cm = t & ~(1ULL << x);
        uint64_t forbid = t;
        if (R->nosusj) forbid |= (Cm << 1) | (Cm >> 1);
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            if (__builtin_popcountll(Cm & T[j]) >= lim) forbid |= T[j];
        }
        for (int j = 0; j < R->M; j++)
            if (__builtin_popcountll(Cm & R->P[j]) >= lim) forbid |= R->P[j];
        feas[p] = ALL35 & ~forbid;
    }
}

typedef struct {
    int steps;
    double w5, epsA, t0f, t1;
    int polish;
    long long imult;
} SaCfg;

typedef struct {
    Pen pen_init;
    int init_fail;
    int64_t V5i, V4i, VAi, V5f, V4f, VAf;
    double T0;
    long moves, polish_moves;
    int selfcheck_ok;
    double secs;
} SaOut;

static inline double energy_d(const SaCfg *cfg, int64_t d5, int64_t d4, int64_t dA) {
    return cfg->w5 * (double)d5 + (double)d4 + cfg->epsA * (double)dA;
}

static void sa_run(const Rules *R, const SaCfg *cfg, int S, uint64_t seed[4], uint64_t *Tout, SaOut *o) {
    double t_start = now_sec();
    Rng rng;
    memcpy(rng.s, seed, sizeof rng.s);
    int n = R->n;
    memset(o, 0, sizeof *o);
    o->init_fail = build_initial(&rng, R, Tout, &o->pen_init, cfg->imult);
    if (o->init_fail) {
        o->secs = now_sec() - t_start;
        return;
    }
    /* T = nove kombinacije (0..n-1, mijenjaju se) + uplacene (n..nt-1, fiksne): pokrivenost i
       preklapanja racunaju se za cijeli portfelj, potezi samo na novima */
    const int nt = n + R->M;
    uint64_t *T = malloc(sizeof(uint64_t) * (size_t)nt);
    memcpy(T, Tout, sizeof(uint64_t) * (size_t)n);
    if (R->M) memcpy(T + n, R->P, sizeof(uint64_t) * (size_t)R->M);
    Samp sp;
    samp_alloc(&sp, S);
    samp_generate(&sp, &rng);
    samp_counters(&sp, T, nt);
    sp.V5 = v5_exact(T, nt);
    o->V5i = sp.V5;
    o->V4i = sp.V4;
    o->VAi = sp.VA;
    static __thread int64_t d5[7][NN], d4[7][NN], dA[7][NN];
    uint64_t feas[7];
    /* kalibracija T0: medijan |dE| zamjena koje ne mijenjaju V5 */
    double T0;
    {
        int ns = n < 12 ? n : 12, cntv = 0;
        double *vals = malloc(sizeof(double) * 7 * NN * (size_t)ns);
        for (int q = 0; q < ns; q++) {
            int i = (int)rng_below(&rng, (uint64_t)n);
            feasible_moves(T, n, i, R, feas);
            step_deltas(&sp, T[i], feas, d4, dA);
            step_d5(T, nt, i, feas, d5);
            for (int p = 0; p < 7; p++)
                for (uint64_t fm = feas[p]; fm; fm &= fm - 1) {
                    int y = __builtin_ctzll(fm);
                    if (d5[p][y] != 0) continue;
                    double de = energy_d(cfg, 0, d4[p][y], dA[p][y]);
                    if (de != 0) vals[cntv++] = fabs(de);
                }
        }
        double med = 1.0;
        if (cntv > 0) {
            for (int a = 0; a <= cntv / 2; a++) {
                int mi = a;
                for (int b = a + 1; b < cntv; b++)
                    if (vals[b] < vals[mi]) mi = b;
                double tmp = vals[a];
                vals[a] = vals[mi];
                vals[mi] = tmp;
            }
            med = vals[cntv / 2];
        }
        free(vals);
        T0 = cfg->t0f * med;
        if (T0 < cfg->t1 * 2) T0 = cfg->t1 * 2;
    }
    o->T0 = T0;
    int *order = malloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) order[i] = i;
    int pos = n;
    double cand_de[7 * NN];
    int cand_p[7 * NN], cand_y[7 * NN];
    long moves = 0;
    for (int step = 0; step < cfg->steps; step++) {
        double temp = cfg->steps > 1 ? T0 * pow(cfg->t1 / T0, (double)step / (cfg->steps - 1)) : cfg->t1;
        if (pos >= n) {
            for (int a = n - 1; a > 0; a--) {
                int b = (int)rng_below(&rng, (uint64_t)a + 1);
                int tmp = order[a];
                order[a] = order[b];
                order[b] = tmp;
            }
            pos = 0;
        }
        int i = order[pos++];
        feasible_moves(T, n, i, R, feas);
        step_deltas(&sp, T[i], feas, d4, dA);
        step_d5(T, nt, i, feas, d5);
        int nc = 0;
        double emin = 0;
        int xs[7];
        {
            uint64_t m = T[i];
            for (int p = 0; p < 7; p++) {
                xs[p] = __builtin_ctzll(m);
                m &= m - 1;
            }
        }
        for (int p = 0; p < 7; p++)
            for (uint64_t fm = feas[p]; fm; fm &= fm - 1) {
                int y = __builtin_ctzll(fm);
                double de = energy_d(cfg, d5[p][y], d4[p][y], dA[p][y]);
                cand_de[nc] = de;
                cand_p[nc] = p;
                cand_y[nc] = y;
                if (de < emin) emin = de;
                nc++;
            }
        if (nc == 0) continue;
        /* heat-bath: P(potez) ~ exp(-dE/T), ukljucujuci "bez poteza" (dE=0) */
        double wstay = exp(-(0 - emin) / temp), wsum = wstay;
        for (int c = 0; c < nc; c++) wsum += exp(-(cand_de[c] - emin) / temp);
        double u = rng_unif(&rng) * wsum, acc = wstay;
        int pick = -1;
        if (u >= acc) {
            pick = nc - 1;
            for (int c = 0; c < nc; c++) {
                acc += exp(-(cand_de[c] - emin) / temp);
                if (u < acc) {
                    pick = c;
                    break;
                }
            }
        }
        if (pick >= 0) {
            int p = cand_p[pick], y = cand_y[pick], x = xs[p];
            apply_move(&sp, T[i], x, y);
            sp.V5 += d5[p][y];
            sp.V4 += d4[p][y];
            sp.VA += dA[p][y];
            T[i] = (T[i] & ~(1ULL << x)) | (1ULL << y);
            moves++;
        }
    }
    /* zavrsno pohlepno poliranje: najbolja zamjena ako popravlja, dok ima popravaka */
    long pm = 0;
    for (int sweep = 0; sweep < cfg->polish; sweep++) {
        int improved = 0;
        for (int a = n - 1; a > 0; a--) {
            int b = (int)rng_below(&rng, (uint64_t)a + 1);
            int tmp = order[a];
            order[a] = order[b];
            order[b] = tmp;
        }
        for (int q = 0; q < n; q++) {
            int i = order[q];
            feasible_moves(T, n, i, R, feas);
            step_deltas(&sp, T[i], feas, d4, dA);
            step_d5(T, nt, i, feas, d5);
            double best = -1e-9;
            int bp = -1, by = -1;
            for (int p = 0; p < 7; p++)
                for (uint64_t fm = feas[p]; fm; fm &= fm - 1) {
                    int y = __builtin_ctzll(fm);
                    double de = energy_d(cfg, d5[p][y], d4[p][y], dA[p][y]);
                    if (de < best) {
                        best = de;
                        bp = p;
                        by = y;
                    }
                }
            if (bp >= 0) {
                uint64_t m = T[i];
                for (int r = 0; r < bp; r++) m &= m - 1;
                int x = __builtin_ctzll(m);
                apply_move(&sp, T[i], x, by);
                sp.V5 += d5[bp][by];
                sp.V4 += d4[bp][by];
                sp.VA += dA[bp][by];
                T[i] = (T[i] & ~(1ULL << x)) | (1ULL << by);
                pm++;
                improved = 1;
            }
        }
        if (!improved) break;
    }
    o->moves = moves;
    o->polish_moves = pm;
    o->V5f = sp.V5;
    o->V4f = sp.V4;
    o->VAf = sp.VA;
    /* samoprovjera: inkrementalni brojaci == brojaci izracunati iznova */
    {
        uint16_t *a4 = malloc((size_t)S * 2), *aA = malloc((size_t)S * 2);
        memcpy(a4, sp.c4, (size_t)S * 2);
        memcpy(aA, sp.cA, (size_t)S * 2);
        int64_t v5 = sp.V5, v4 = sp.V4, vA = sp.VA;
        samp_counters(&sp, T, nt);
        int64_t v5x = v5_exact(T, nt);
        o->selfcheck_ok = memcmp(a4, sp.c4, (size_t)S * 2) == 0 && memcmp(aA, sp.cA, (size_t)S * 2) == 0 &&
                          v5 == v5x && v4 == sp.V4 && vA == sp.VA;
        if (!o->selfcheck_ok)
            fprintf(stderr, "SELFCHECK c4 %d cA %d v5 %lld/%lld v4 %lld/%lld vA %lld/%lld\n",
                    memcmp(a4, sp.c4, (size_t)S * 2) == 0, memcmp(aA, sp.cA, (size_t)S * 2) == 0, (long long)v5,
                    (long long)v5x, (long long)v4, (long long)sp.V4, (long long)vA, (long long)sp.VA);
        free(a4);
        free(aA);
    }
    memcpy(Tout, T, sizeof(uint64_t) * (size_t)n);
    free(T);
    free(order);
    samp_free(&sp);
    o->secs = now_sec() - t_start;
}

/* ulaz: n M runs S steps nosusj maxc w5 epsA t0f t1 polish imult w3 initT0 ; M maski ; runs x 4 seeda */
static int mode_sa(int init_only) {
    Rules R;
    R.n = (int)rd_i64();
    R.M = (int)rd_i64();
    int runs = (int)rd_i64();
    int S = (int)rd_i64();
    SaCfg cfg;
    cfg.steps = (int)rd_i64();
    R.nosusj = (int)rd_i64();
    R.maxc = (int)rd_i64();
    cfg.w5 = rd_dbl();
    cfg.epsA = rd_dbl();
    cfg.t0f = rd_dbl();
    cfg.t1 = rd_dbl();
    cfg.polish = (int)rd_i64();
    cfg.imult = rd_i64();
    PAIRW[3] = rd_i64();
    INIT_T0 = rd_dbl();
    if (R.n < 1 || R.n > 60000 || S < 64 || S % 64 || runs < 1) {
        fprintf(stderr, "l7eval sa: neispravni parametri\n");
        return 2;
    }
    uint64_t *P = malloc(sizeof(uint64_t) * (size_t)(R.M + 1));
    for (int j = 0; j < R.M; j++) P[j] = rd_u64();
    R.P = P;
    uint64_t (*seeds)[4] = malloc(sizeof(uint64_t[4]) * (size_t)runs);
    for (int r = 0; r < runs; r++)
        for (int q = 0; q < 4; q++) seeds[r][q] = rd_u64();
    uint64_t *Tall = malloc(sizeof(uint64_t) * (size_t)R.n * (size_t)runs);
    SaOut *outs = calloc((size_t)runs, sizeof(SaOut));
#pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < runs; r++) {
        if (init_only) {
            Rng rng;
            memcpy(rng.s, seeds[r], sizeof rng.s);
            double t0 = now_sec();
            outs[r].init_fail = build_initial(&rng, &R, Tall + (size_t)r * R.n, &outs[r].pen_init, cfg.imult);
            outs[r].secs = now_sec() - t0;
        } else
            sa_run(&R, &cfg, S, seeds[r], Tall + (size_t)r * R.n, &outs[r]);
    }
    for (int r = 0; r < runs; r++) {
        SaOut *o = &outs[r];
        printf("RUN %d fail %d viol %lld pen %lld V0 %lld %lld %lld V1 %lld %lld %lld T0 %.6g moves %ld polish %ld check %d secs %.3f\n",
               r, o->init_fail, (long long)o->pen_init.v, (long long)o->pen_init.s, (long long)o->V5i, (long long)o->V4i,
               (long long)o->VAi, (long long)o->V5f, (long long)o->V4f, (long long)o->VAf, o->T0, o->moves,
               o->polish_moves, o->selfcheck_ok, o->secs);
        printf("SET %d", r);
        for (int i = 0; i < R.n; i++) printf(" %llu", (unsigned long long)Tall[(size_t)r * R.n + i]);
        printf("\n");
    }
    free(P);
    free(seeds);
    free(Tall);
    free(outs);
    return 0;
}

/* Cinjenica 4: za par s m zajednickih broja broji izvlacenja u kojima obje imaju >=4, >=5, >=6 */
static int mode_pairs(void) {
    for (int m = 0; m <= 6; m++) {
        uint64_t A = 0x7FULL, B = 0;
        for (int i = 0; i < m; i++) B |= 1ULL << i;
        for (int i = 0; i < 7 - m; i++) B |= 1ULL << (7 + i);
        uint64_t c4 = 0, c5 = 0, c6 = 0;
#pragma omp parallel for reduction(+ : c4, c5, c6) schedule(static)
        for (uint64_t ci = 0; ci < 64; ci++) {
            uint64_t r0 = ci * (NDRAWS / 64), r1 = ci == 63 ? NDRAWS : r0 + NDRAWS / 64;
            uint64_t D = unrank(r0);
            for (uint64_t r = r0; r < r1; r++) {
                int ka = __builtin_popcountll(A & D), kb = __builtin_popcountll(B & D);
                int mn = ka < kb ? ka : kb;
                c4 += mn >= 4;
                c5 += mn >= 5;
                c6 += mn >= 6;
                D = next_comb(D);
            }
        }
        printf("PAIR %d %llu %llu %llu\n", m, (unsigned long long)c4, (unsigned long long)c5,
               (unsigned long long)c6);
    }
    return 0;
}

/* ulaz: n maske ; q {Dmaska b} ; izlaz: kod razreda po kombinaciji
 * kodovi: 0 nista, 1 "7", 2 "6+1", 3 "6", 4 "5+1", 5 "5", 6 "4+1", 7 "4", 8 "3+1", 9 "0+1" */
static int class_code(uint64_t t, uint64_t D, int b) {
    int k = __builtin_popcountll(t & D);
    int plus = (t >> b) & 1;
    switch (k) {
    case 7: return 1;
    case 6: return plus ? 2 : 3;
    case 5: return plus ? 4 : 5;
    case 4: return plus ? 6 : 7;
    case 3: return plus ? 8 : 0;
    case 0: return plus ? 9 : 0;
    default: return 0;
    }
}
static int mode_classify(void) {
    int n = (int)rd_i64();
    uint64_t *T = malloc(sizeof(uint64_t) * (size_t)(n + 1));
    for (int i = 0; i < n; i++) T[i] = rd_u64();
    int q = (int)rd_i64();
    for (int j = 0; j < q; j++) {
        uint64_t D = rd_u64();
        int b = (int)rd_i64();
        printf("C");
        for (int i = 0; i < n; i++) printf(" %d", class_code(T[i], D, b));
        printf("\n");
    }
    free(T);
    return 0;
}

int main(int argc, char **argv) {
    init_binom();
    if (argc < 2) {
        fprintf(stderr, "upotreba: l7eval eval|sa|init|pairs|classify < ulaz\n");
        return 2;
    }
    if (!strcmp(argv[1], "eval")) return mode_eval();
    if (!strcmp(argv[1], "sa")) return mode_sa(0);
    if (!strcmp(argv[1], "init")) return mode_sa(1);
    if (!strcmp(argv[1], "pairs")) return mode_pairs();
    if (!strcmp(argv[1], "classify")) return mode_classify();
    fprintf(stderr, "nepoznat nacin rada: %s\n", argv[1]);
    return 2;
}
