/* sustav.c - Loto 6 (6 od 45): pretraga N punih sustava od K brojeva (K = 6 .. 12; K = 6 je jednostavna
 * kombinacija).
 *
 * Puni sustav S od K brojeva sadrzi svih C(K,6) kombinacija od 6 brojeva iz S.  Za glavno izvlacenje D
 * neka kombinacija iz S ima >= k pogodaka (k <= 6) tocno kada je |D n S| >= k.  Zato se V5, V4, V3 =
 * broj glavnih izvlacenja (od 8.145.060) u kojima neka kombinacija nekog sustava ima >= 5, >= 4, >= 3
 * pogotka mogu tocno brojati brojacima po izvlacenju.  Cilj je leksikografski: V5, zatim V4, zatim V3.
 * P(6) i P(5+1 ili bolje) tocno racuna l6eval na razvijenim kombinacijama (u Pythonu).
 *
 * Nacini (ulaz stdin, izlaz stdout):
 *   count  "N K" i N maski                        -> "V V5 V4 V3"
 *   pairs  "K"                                     -> za m = 0..K "P m o5 o4 o3": izvlacenja s >= k pogodaka
 *                                                     u oba od dva sustava s m zajednickih brojeva
 *   sa     "N K R KORACI NOSUSJ MAXC T0 T1 W5", zatim R redaka s po 4 sjemena (64 bita)
 *          -> za svaki pokusaj "RUN r V5 V4 V3 E1 PREMJESTAJA PRIHVACENO SEK OK" i "SYS maske..."
 *   check  "N K NOSUSJ MAXC" i N maski             -> "CHECK V5 V4 V3 susjeda bolji": svaki dopusten susjed
 *          (jedan broj jednog sustava zamijenjen) prebrojen ispocetka, broj leksikografski boljih
 *   refine "N K M R KORACI NOSUSJ MAXC T0 T1", M fiksnih maski (npr. uplacene kombinacije), zatim R redaka
 *          s po 4 sjemena i N maski pocetnog skupa
 *          -> za svaki "RUN r V5 V4 V3 V3POC PREMJESTAJA POLIRANJA SEK OK" i "SYS maske..." (samo N novih)
 *
 * Pretraga (sa): (1) kaljenje na tocnim parnim preklapanjima: E = sum po parovima sustava
 * W5*o5(m) + o4(m), gdje je m broj zajednickih brojeva para (parni presjeci pokrivenosti, bez
 * visestrukih); (2) lokalna pretraga s tocnim brojacima V5, V4, V3 preko svih izvlacenja: za svaki
 * (sustav, izbaceni broj x) racunaju se promjene za sve ubacene brojeve y odjednom i primjenjuje se
 * leksikografski najbolja zamjena dok poboljsanja ima; (3) brojaci se prebroje ispocetka i moraju
 * se slagati.  Pravila: NOSUSJ = nijedan sustav nema dva uzastopna broja; MAXC = najvise zajednickih
 * brojeva dvaju sustava (uvijek najvise 5: dva sustava ne smiju dijeliti kombinaciju).
 *
 * Dorada (refine), za skup koji je vec dobar na razinama 5 i 4: kaljenje s tocnim brojacima preko svih
 * izvlacenja.  U svakom koraku slucajan (sustav i, izbaceni broj x); potez koji popravlja V5 ili V4 uzima
 * se odmah (leksikografski najbolji); inace se medu zamjenama koje ne mijenjaju V5 ni V4 bira toplinskom
 * kupelji P(y) ~ exp(d3(y) / T), ukljucujuci ostanak.  Pamti se leksikografski najbolje stanje; na kraju
 * se ono vraca i polira kao gore.  Fiksni sustavi ulaze u brojace i u pravila, ali se ne mijenjaju.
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

#define NN 45
#define KK 6
#define NDRAWS 8145060
#define FULL ((1ULL << NN) - 1)
#define KMIN 6
#define KMAX 12
#define NMAX 250
#define OBUF 82251 /* C(39,4): najvise podskupova brojeva izvan sustava (K = 6, razina 3) */
#define ABUF 924   /* C(12,6): najvise podskupova brojeva sustava */

static uint64_t BIN[64][13];

static void init_binom(void) {
    for (int n = 0; n < 64; n++) {
        BIN[n][0] = 1;
        for (int k = 1; k < 13; k++) BIN[n][k] = n == 0 ? 0 : BIN[n - 1][k - 1] + BIN[n - 1][k];
    }
}

/* colex rang 6-clanog podskupa (0 .. 8.145.059) */
static inline uint32_t rank6(uint64_t m) {
    uint64_t r = 0;
    int i = 1;
    while (m) {
        int c = __builtin_ctzll(m);
        r += BIN[c][i++];
        m &= m - 1;
    }
    return (uint32_t)r;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ----------------------------------------------------------------------------- slucajni brojevi */
typedef struct {
    uint64_t s[4];
} Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(Rng *r) { /* xoshiro256** */
    uint64_t *s = r->s;
    uint64_t res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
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
        uint64_t t = -n % n;
        while (l < t) {
            x = rng_next(r);
            m = (__uint128_t)x * n;
            l = (uint64_t)m;
        }
    }
    return (uint64_t)(m >> 64);
}
static inline double rng_unif(Rng *r) { return (rng_next(r) >> 11) * 0x1.0p-53; }
static inline uint64_t pick_bit(Rng *r, uint64_t m) {
    int k = (int)rng_below(r, (uint64_t)__builtin_popcountll(m));
    while (k--) m &= m - 1;
    return m & (~m + 1);
}

/* ----------------------------------------------------------------------------- podskupovi */
static int bits_of(uint64_t m, uint64_t *out) {
    int n = 0;
    while (m) {
        out[n++] = m & (~m + 1);
        m &= m - 1;
    }
    return n;
}

/* maske svih t-clanih podskupova od bits[0..n-1] (leksikografski); vraca C(n,t) */
static int gen_subsets(const uint64_t *bits, int n, int t, uint64_t *out) {
    int idx[KK + 2], cnt = 0;
    if (t == 0) {
        out[0] = 0;
        return 1;
    }
    if (t > n) return 0;
    for (int i = 0; i < t; i++) idx[i] = i;
    for (;;) {
        uint64_t m = 0;
        for (int i = 0; i < t; i++) m |= bits[idx[i]];
        out[cnt++] = m;
        int i = t - 1;
        while (i >= 0 && idx[i] == n - t + i) i--;
        if (i < 0) break;
        idx[i]++;
        for (int j = i + 1; j < t; j++) idx[j] = idx[j - 1] + 1;
    }
    return cnt;
}

/* ----------------------------------------------------------------------------- brojaci */
static const int LVL[3] = {5, 4, 3};
typedef struct {
    uint8_t *c[3]; /* [0] razina 5, [1] razina 4, [2] razina 3: koliko sustava pokriva izvlacenje */
    int64_t V[3];  /* broj pokrivenih izvlacenja */
} Cnt;
typedef struct {
    uint64_t *A, *O;
} Buf;

static int cnt_alloc(Cnt *C) {
    for (int l = 0; l < 3; l++) {
        C->c[l] = calloc(NDRAWS, 1);
        if (!C->c[l]) return 0;
        C->V[l] = 0;
    }
    return 1;
}
static void cnt_free(Cnt *C) {
    for (int l = 0; l < 3; l++) free(C->c[l]);
}
static void cnt_clear(Cnt *C) {
    for (int l = 0; l < 3; l++) {
        memset(C->c[l], 0, NDRAWS);
        C->V[l] = 0;
    }
}
static int buf_alloc(Buf *b) {
    b->A = malloc(sizeof(uint64_t) * ABUF);
    b->O = malloc(sizeof(uint64_t) * OBUF);
    return b->A && b->O;
}
static void buf_free(Buf *b) {
    free(b->A);
    free(b->O);
}

/* doda (sgn = +1) ili ukloni (-1) pokrivenost sustava S: izvlacenja s |D n S| = j, j = 3..6 */
static void sys_cover(Cnt *C, uint64_t S, int sgn, Buf *bf) {
    uint64_t sb[KMAX], ob[NN];
    int ns = bits_of(S, sb), no = bits_of(FULL & ~S, ob);
    for (int j = 3; j <= KK; j++) {
        int na = gen_subsets(sb, ns, j, bf->A), nb = gen_subsets(ob, no, KK - j, bf->O);
        for (int a = 0; a < na; a++)
            for (int b = 0; b < nb; b++) {
                uint32_t r = rank6(bf->A[a] | bf->O[b]);
                for (int l = 0; l < 3; l++) {
                    if (j < LVL[l]) continue;
                    if (sgn > 0) {
                        if (C->c[l][r]++ == 0) C->V[l]++;
                    } else {
                        if (--C->c[l][r] == 0) C->V[l]--;
                    }
                }
            }
    }
}

static void count_all(Cnt *C, const uint64_t *S, int n, Buf *bf) {
    cnt_clear(C);
    for (int i = 0; i < n; i++) sys_cover(C, S[i], +1, bf);
}

/* Promjena V na razini k (polje c) za sve zamjene x -> y, y iz Om (brojevi izvan sustava), sustav
 * S = Cm + x.  Gubitak: D = x + A + B (A iz Cm, |A| = k-1; B iz Om, |B| = 6-k, y ne u B) s c[D] == 1.
 * Dobitak: D = A + E (|E| = 7-k, E iz Om) s c[D] == 0 i y u E.  d[y] = dobitak - gubitak. */
static void eval_level(const uint8_t *c, int k, uint64_t Cm, uint64_t xb, uint64_t Om, int64_t d[NN], Buf *bf) {
    uint64_t cb[KMAX], ob[NN];
    int nc = bits_of(Cm, cb), no = bits_of(Om, ob);
    int na = gen_subsets(cb, nc, k - 1, bf->A);
    int64_t tot = 0, hit[NN], gain[NN];
    memset(hit, 0, sizeof hit);
    memset(gain, 0, sizeof gain);
    int nb = gen_subsets(ob, no, KK - k, bf->O);
    for (int q = 0; q < nb; q++) {
        uint64_t B = bf->O[q], Bx = B | xb;
        int64_t s = 0;
        for (int a = 0; a < na; a++) s += c[rank6(bf->A[a] | Bx)] == 1;
        if (!s) continue;
        tot += s;
        while (B) {
            hit[__builtin_ctzll(B)] += s;
            B &= B - 1;
        }
    }
    int ne = gen_subsets(ob, no, KK + 1 - k, bf->O);
    for (int q = 0; q < ne; q++) {
        uint64_t E = bf->O[q];
        int64_t s = 0;
        for (int a = 0; a < na; a++) s += c[rank6(bf->A[a] | E)] == 0;
        if (!s) continue;
        while (E) {
            gain[__builtin_ctzll(E)] += s;
            E &= E - 1;
        }
    }
    for (int y = 0; y < NN; y++) d[y] = (Om >> y) & 1 ? gain[y] - (tot - hit[y]) : 0;
}

/* primijeni zamjenu x -> y na razini l; vraca stvarnu promjenu V */
static int64_t apply_level(Cnt *C, int l, uint64_t Cm, uint64_t xb, uint64_t yb, uint64_t Om, Buf *bf) {
    int k = LVL[l];
    uint64_t cb[KMAX], rb[NN];
    int nc = bits_of(Cm, cb), nr = bits_of(Om & ~yb, rb);
    int na = gen_subsets(cb, nc, k - 1, bf->A), nb = gen_subsets(rb, nr, KK - k, bf->O);
    int64_t before = C->V[l];
    uint8_t *c = C->c[l];
    for (int a = 0; a < na; a++)
        for (int b = 0; b < nb; b++) {
            uint64_t base = bf->A[a] | bf->O[b];
            uint32_t rl = rank6(base | xb), rg = rank6(base | yb);
            if (--c[rl] == 0) C->V[l]--;
            if (c[rg]++ == 0) C->V[l]++;
        }
    return C->V[l] - before;
}

/* ----------------------------------------------------------------------------- pravila */
typedef struct {
    int n, K, nosusj, maxc; /* n sustava koji se mijenjaju; maxc vec ogranicen na najvise 5 */
    int M;                  /* fiksni sustavi S[n .. n+M-1]: u brojacima i pravilima, ne mijenjaju se */
} Rules;

static inline int has_consec(uint64_t m) { return (m & (m >> 1)) != 0; }

/* dopusteni y za sustav i bez broja x (Cm = S_i - x) */
static uint64_t feasible_y(const uint64_t *S, const Rules *R, int i, uint64_t Cm) {
    uint64_t F = FULL & ~S[i];
    if (R->nosusj) F &= ~((Cm << 1) | (Cm >> 1));
    for (int j = 0; j < R->n + R->M && F; j++) {
        if (j == i) continue;
        int m = __builtin_popcountll(Cm & S[j]);
        if (m > R->maxc) return 0;
        if (m == R->maxc) F &= ~S[j];
    }
    return F & FULL;
}

static int rules_ok(const uint64_t *S, const Rules *R) {
    for (int i = 0; i < R->n; i++) {
        if (__builtin_popcountll(S[i]) != R->K || (S[i] & ~FULL)) return 0;
        if (R->nosusj && has_consec(S[i])) return 0;
        for (int j = 0; j < i; j++)
            if (__builtin_popcountll(S[i] & S[j]) > R->maxc) return 0;
        for (int j = R->n; j < R->n + R->M; j++)
            if (__builtin_popcountll(S[i] & S[j]) > R->maxc) return 0;
    }
    return 1;
}

/* broj izvlacenja s >= k pogodaka u oba sustava (|S1| = |S2| = K, |S1 n S2| = m) */
static int64_t ov_formula(int K, int m, int k) {
    int64_t tot = 0;
    int rest = NN - 2 * K + m;
    for (int a = 0; a <= m && a <= KK; a++)
        for (int b1 = 0; b1 <= K - m && a + b1 <= KK; b1++)
            for (int b2 = 0; b2 <= K - m && a + b1 + b2 <= KK; b2++) {
                int r = KK - a - b1 - b2;
                if (r > rest || a + b1 < k || a + b2 < k) continue;
                tot += (int64_t)(BIN[m][a] * BIN[K - m][b1] * BIN[K - m][b2] * BIN[rest][r]);
            }
    return tot;
}

/* ----------------------------------------------------------------------------- pretraga */
static int random_init(Rng *rng, const Rules *R, uint64_t *S) {
    for (int i = 0; i < R->n; i++) {
        long tries = 0;
        for (;;) {
            if (++tries > 2000000) return 0;
            int v[NN];
            for (int t = 0; t < NN; t++) v[t] = t;
            uint64_t m = 0;
            for (int t = 0; t < R->K; t++) {
                int u = t + (int)rng_below(rng, NN - t);
                int tmp = v[t];
                v[t] = v[u];
                v[u] = tmp;
                m |= 1ULL << v[t];
            }
            if (R->nosusj && has_consec(m)) continue;
            int ok = 1;
            for (int j = 0; j < i && ok; j++)
                if (__builtin_popcountll(m & S[j]) > R->maxc) ok = 0;
            if (!ok) continue;
            S[i] = m;
            break;
        }
    }
    return 1;
}

typedef struct {
    double t0, t1;
    long steps;
    int64_t w[KMAX + 1]; /* W5*o5(m) + o4(m) */
} Anneal;

static int64_t anneal(Rng *rng, const Rules *R, const Anneal *A, uint64_t *S, uint8_t *M, long *acc_out) {
    int n = R->n;
    int64_t E = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++) {
            int m = __builtin_popcountll(S[i] & S[j]);
            M[i * n + j] = M[j * n + i] = (uint8_t)m;
            E += A->w[m];
        }
    uint64_t best[NMAX];
    memcpy(best, S, sizeof(uint64_t) * n);
    int64_t bestE = E;
    double T = A->t0, f = A->steps > 1 ? pow(A->t1 / A->t0, 1.0 / (double)(A->steps - 1)) : 1.0;
    long acc = 0;
    for (long s = 0; s < A->steps; s++, T *= f) {
        int i = (int)rng_below(rng, n);
        uint64_t xb = pick_bit(rng, S[i]), yb = pick_bit(rng, FULL & ~S[i]);
        uint64_t Cm = S[i] & ~xb;
        if (R->nosusj && (((Cm << 1) | (Cm >> 1)) & yb)) continue;
        int64_t dE = 0;
        int ok = 1;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            int m = M[i * n + j];
            int m2 = m - ((S[j] & xb) != 0) + ((S[j] & yb) != 0);
            if (m2 == m) continue;
            if (m2 > R->maxc) {
                ok = 0;
                break;
            }
            dE += A->w[m2] - A->w[m];
        }
        if (!ok) continue;
        if (dE <= 0 || rng_unif(rng) < exp(-(double)dE / T)) {
            S[i] = Cm | yb;
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                M[i * n + j] = M[j * n + i] = (uint8_t)__builtin_popcountll(S[i] & S[j]);
            }
            E += dE;
            acc++;
            if (E < bestE) {
                bestE = E;
                memcpy(best, S, sizeof(uint64_t) * n);
            }
        }
    }
    memcpy(S, best, sizeof(uint64_t) * n);
    *acc_out = acc;
    return bestE;
}

/* leksikografska lokalna pretraga s tocnim brojacima; vraca broj zamjena (ili -1 ako se predvidena
 * i stvarna promjena ne slazu) */
static long polish(Rng *rng, const Rules *R, uint64_t *S, Cnt *C, Buf *bf) {
    int n = R->n, K = R->K, np = n * K;
    int *order = malloc(sizeof(int) * np);
    long moves = 0;
    for (;;) {
        int improved = 0;
        for (int t = 0; t < np; t++) order[t] = t;
        for (int t = np - 1; t > 0; t--) {
            int u = (int)rng_below(rng, (uint64_t)t + 1), tmp = order[t];
            order[t] = order[u];
            order[u] = tmp;
        }
        for (int t = 0; t < np; t++) {
            int i = order[t] / K, xi = order[t] % K;
            uint64_t m = S[i];
            for (int q = 0; q < xi; q++) m &= m - 1;
            uint64_t xb = m & (~m + 1), Cm = S[i] & ~xb, Om = FULL & ~S[i];
            uint64_t F = feasible_y(S, R, i, Cm);
            if (!F) continue;
            int64_t d5[NN], d4[NN], d3[NN];
            eval_level(C->c[0], 5, Cm, xb, Om, d5, bf);
            eval_level(C->c[1], 4, Cm, xb, Om, d4, bf);
            int64_t b5 = INT64_MIN, b4 = INT64_MIN;
            for (int y = 0; y < NN; y++) {
                if (!((F >> y) & 1)) continue;
                if (d5[y] > b5 || (d5[y] == b5 && d4[y] > b4)) {
                    b5 = d5[y];
                    b4 = d4[y];
                }
            }
            uint64_t cand = 0;
            if (b5 > 0 || (b5 == 0 && b4 > 0)) {
                for (int y = 0; y < NN; y++)
                    if (((F >> y) & 1) && d5[y] == b5 && d4[y] == b4) cand |= 1ULL << y;
                memset(d3, 0, sizeof d3);
            } else if (b5 == 0 && b4 == 0) {
                uint64_t Y0 = 0;
                for (int y = 0; y < NN; y++)
                    if (((F >> y) & 1) && d5[y] == 0 && d4[y] == 0) Y0 |= 1ULL << y;
                eval_level(C->c[2], 3, Cm, xb, Om, d3, bf);
                int64_t b3 = 0;
                for (int y = 0; y < NN; y++)
                    if (((Y0 >> y) & 1) && d3[y] > b3) b3 = d3[y];
                if (b3 > 0)
                    for (int y = 0; y < NN; y++)
                        if (((Y0 >> y) & 1) && d3[y] == b3) cand |= 1ULL << y;
            }
            if (!cand) continue;
            uint64_t yb = pick_bit(rng, cand);
            int y = __builtin_ctzll(yb);
            int64_t pred[3] = {d5[y], d4[y], 0}, got[3];
            int need3 = !(pred[0] > 0 || (pred[0] == 0 && pred[1] > 0));
            if (need3) pred[2] = d3[y];
            for (int l = 0; l < 3; l++) got[l] = apply_level(C, l, Cm, xb, yb, Om, bf);
            S[i] = Cm | yb;
            if (got[0] != pred[0] || got[1] != pred[1] || (need3 && got[2] != pred[2])) {
                free(order);
                return -1;
            }
            moves++;
            improved = 1;
        }
        if (!improved) break;
    }
    free(order);
    return moves;
}

/* ----------------------------------------------------------------------------- nacini */
static int read_masks(int n, int K, uint64_t *S) {
    for (int i = 0; i < n; i++) {
        unsigned long long v;
        if (scanf("%llu", &v) != 1) return 0;
        S[i] = v;
        if ((S[i] & ~FULL) || __builtin_popcountll(S[i]) != K) return 0;
    }
    return 1;
}

static int mode_count(void) {
    int n, K;
    if (scanf("%d %d", &n, &K) != 2 || n < 0 || n > NMAX || K < KMIN || K > KMAX) return 2;
    uint64_t S[NMAX];
    if (!read_masks(n, K, S)) return 2;
    Cnt C;
    Buf bf;
    if (!cnt_alloc(&C) || !buf_alloc(&bf)) return 3;
    count_all(&C, S, n, &bf);
    printf("V %lld %lld %lld\n", (long long)C.V[0], (long long)C.V[1], (long long)C.V[2]);
    cnt_free(&C);
    buf_free(&bf);
    return 0;
}

static int mode_pairs(void) {
    int K;
    if (scanf("%d", &K) != 1 || K < KMIN || K > KMAX) return 2;
    for (int m = 0; m <= K; m++)
        printf("P %d %lld %lld %lld\n", m, (long long)ov_formula(K, m, 5), (long long)ov_formula(K, m, 4),
               (long long)ov_formula(K, m, 3));
    return 0;
}

static int lex_better(const int64_t *a, const int64_t *b) {
    for (int l = 0; l < 3; l++)
        if (a[l] != b[l]) return a[l] > b[l];
    return 0;
}

static int mode_check(void) {
    Rules R;
    if (scanf("%d %d %d %d", &R.n, &R.K, &R.nosusj, &R.maxc) != 4 || R.n < 1 || R.n > NMAX || R.K < KMIN ||
        R.K > KMAX)
        return 2;
    R.M = 0;
    if (R.maxc > KK - 1) R.maxc = KK - 1;
    uint64_t S[NMAX], T[NMAX];
    if (!read_masks(R.n, R.K, S) || !rules_ok(S, &R)) return 2;
    Cnt C;
    Buf bf;
    if (!cnt_alloc(&C) || !buf_alloc(&bf)) return 3;
    count_all(&C, S, R.n, &bf);
    int64_t base[3] = {C.V[0], C.V[1], C.V[2]};
    long nb = 0, better = 0;
    for (int i = 0; i < R.n; i++) {
        uint64_t xs = S[i];
        while (xs) {
            uint64_t xb = xs & (~xs + 1);
            xs &= xs - 1;
            for (int y = 0; y < NN; y++) {
                uint64_t yb = 1ULL << y;
                if (S[i] & yb) continue;
                memcpy(T, S, sizeof(uint64_t) * R.n);
                T[i] = (S[i] & ~xb) | yb;
                if (!rules_ok(T, &R)) continue;
                count_all(&C, T, R.n, &bf);
                int64_t v[3] = {C.V[0], C.V[1], C.V[2]};
                nb++;
                better += lex_better(v, base);
            }
        }
    }
    printf("CHECK %lld %lld %lld %ld %ld\n", (long long)base[0], (long long)base[1], (long long)base[2], nb, better);
    cnt_free(&C);
    buf_free(&bf);
    return 0;
}

typedef struct {
    uint64_t S[NMAX];
    int64_t V[3], E1;
    long moves, acc;
    double secs;
    int ok;
} RunOut;

static int mode_sa(void) {
    Rules R;
    int runs;
    Anneal A;
    double w5;
    if (scanf("%d %d %d %ld %d %d %lf %lf %lf", &R.n, &R.K, &runs, &A.steps, &R.nosusj, &R.maxc, &A.t0, &A.t1, &w5) !=
            9 ||
        R.n < 1 || R.n > NMAX || R.K < KMIN || R.K > KMAX || runs < 1 || runs > 1000 || A.steps < 0 || A.t0 <= 0 ||
        A.t1 <= 0)
        return 2;
    R.M = 0;
    if (R.maxc > KK - 1) R.maxc = KK - 1;
    for (int m = 0; m <= R.K; m++)
        A.w[m] = (int64_t)llround(w5 * (double)ov_formula(R.K, m, 5)) + ov_formula(R.K, m, 4);
    uint64_t(*seeds)[4] = malloc(sizeof(uint64_t[4]) * runs);
    for (int r = 0; r < runs; r++)
        for (int q = 0; q < 4; q++) {
            unsigned long long v;
            if (scanf("%llu", &v) != 1) return 2;
            seeds[r][q] = v;
        }
    RunOut *out = calloc(runs, sizeof(RunOut));
    int fail = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < runs; r++) {
        double t0 = now_sec();
        Rng rng;
        memcpy(rng.s, seeds[r], sizeof rng.s);
        if (!(rng.s[0] | rng.s[1] | rng.s[2] | rng.s[3])) rng.s[0] = 1;
        RunOut *o = &out[r];
        uint8_t *M = malloc((size_t)R.n * R.n);
        Cnt C, C2;
        Buf bf;
        if (!M || !cnt_alloc(&C) || !cnt_alloc(&C2) || !buf_alloc(&bf) || !random_init(&rng, &R, o->S)) {
            o->ok = 0;
#pragma omp atomic write
            fail = 1;
            continue;
        }
        o->E1 = anneal(&rng, &R, &A, o->S, M, &o->acc);
        count_all(&C, o->S, R.n, &bf);
        o->moves = polish(&rng, &R, o->S, &C, &bf);
        count_all(&C2, o->S, R.n, &bf);
        o->ok = o->moves >= 0 && rules_ok(o->S, &R);
        for (int l = 0; l < 3; l++) {
            o->V[l] = C2.V[l];
            if (C.V[l] != C2.V[l]) o->ok = 0;
        }
        o->secs = now_sec() - t0;
        cnt_free(&C);
        cnt_free(&C2);
        buf_free(&bf);
        free(M);
    }
    for (int r = 0; r < runs; r++) {
        RunOut *o = &out[r];
        printf("RUN %d %lld %lld %lld %lld %ld %ld %.2f %d\nSYS", r, (long long)o->V[0], (long long)o->V[1],
               (long long)o->V[2], (long long)o->E1, o->moves, o->acc, o->secs, o->ok);
        for (int i = 0; i < R.n; i++) printf(" %llu", (unsigned long long)o->S[i]);
        printf("\n");
    }
    free(out);
    free(seeds);
    return fail ? 4 : 0;
}

/* dorada: kaljenje na razini 3 s tocnim brojacima (opis na pocetku datoteke); S ima n + M maski.
 * Vraca broj primijenjenih zamjena ili -1 ako se predvidena i stvarna promjena ne slazu. */
static long anneal3(Rng *rng, const Rules *R, uint64_t *S, Cnt *C, Buf *bf, long steps, double t0, double t1) {
    int n = R->n;
    uint64_t best[NMAX];
    int64_t bestV[3] = {C->V[0], C->V[1], C->V[2]};
    memcpy(best, S, sizeof(uint64_t) * n);
    long moves = 0;
    double T = t0, f = steps > 1 ? pow(t1 / t0, 1.0 / (double)(steps - 1)) : 1.0;
    for (long s = 0; s < steps; s++, T *= f) {
        int i = (int)rng_below(rng, (uint64_t)n);
        uint64_t xb = pick_bit(rng, S[i]), Cm = S[i] & ~xb, Om = FULL & ~S[i];
        uint64_t F = feasible_y(S, R, i, Cm);
        if (!F) continue;
        int64_t d5[NN], d4[NN], d3[NN];
        eval_level(C->c[0], 5, Cm, xb, Om, d5, bf);
        eval_level(C->c[1], 4, Cm, xb, Om, d4, bf);
        int64_t b5 = INT64_MIN, b4 = INT64_MIN;
        for (int y = 0; y < NN; y++) {
            if (!((F >> y) & 1)) continue;
            if (d5[y] > b5 || (d5[y] == b5 && d4[y] > b4)) {
                b5 = d5[y];
                b4 = d4[y];
            }
        }
        uint64_t yb;
        int need3 = 0;
        if (b5 > 0 || (b5 == 0 && b4 > 0)) {
            uint64_t cand = 0;
            for (int y = 0; y < NN; y++)
                if (((F >> y) & 1) && d5[y] == b5 && d4[y] == b4) cand |= 1ULL << y;
            yb = pick_bit(rng, cand);
        } else {
            uint64_t Y0 = 0;
            for (int y = 0; y < NN; y++)
                if (((F >> y) & 1) && d5[y] == 0 && d4[y] == 0) Y0 |= 1ULL << y;
            if (!Y0) continue;
            eval_level(C->c[2], 3, Cm, xb, Om, d3, bf);
            double mx = 0, w[NN], wsum;
            for (uint64_t q = Y0; q; q &= q - 1) {
                int y = __builtin_ctzll(q);
                if ((double)d3[y] > mx) mx = (double)d3[y];
            }
            double wstay = exp(-mx / T);
            wsum = wstay;
            for (uint64_t q = Y0; q; q &= q - 1) {
                int y = __builtin_ctzll(q);
                w[y] = exp(((double)d3[y] - mx) / T);
                wsum += w[y];
            }
            double u = rng_unif(rng) * wsum, acc = wstay;
            if (u < acc) continue; /* ostanak */
            yb = 0;
            uint64_t last = 0;
            for (uint64_t q = Y0; q; q &= q - 1) {
                int y = __builtin_ctzll(q);
                last = 1ULL << y;
                acc += w[y];
                if (u < acc) {
                    yb = last;
                    break;
                }
            }
            if (!yb) yb = last;
            need3 = 1;
        }
        int y = __builtin_ctzll(yb);
        int64_t pred[3] = {d5[y], d4[y], need3 ? d3[y] : 0}, got[3];
        for (int l = 0; l < 3; l++) got[l] = apply_level(C, l, Cm, xb, yb, Om, bf);
        S[i] = Cm | yb;
        if (got[0] != pred[0] || got[1] != pred[1] || (need3 && got[2] != pred[2])) return -1;
        moves++;
        if (lex_better(C->V, bestV)) {
            memcpy(bestV, C->V, sizeof bestV);
            memcpy(best, S, sizeof(uint64_t) * n);
        }
    }
    if (lex_better(bestV, C->V)) {
        memcpy(S, best, sizeof(uint64_t) * n);
        count_all(C, S, n + R->M, bf);
    }
    return moves;
}

typedef struct {
    uint64_t S[NMAX];
    uint64_t seed[4];
    int64_t V[3], V0[3];
    long moves, pmoves;
    double secs;
    int ok;
} RefOut;

static int mode_refine(void) {
    Rules R;
    int runs;
    long steps;
    double t0, t1;
    if (scanf("%d %d %d %d %ld %d %d %lf %lf", &R.n, &R.K, &R.M, &runs, &steps, &R.nosusj, &R.maxc, &t0, &t1) != 9 ||
        R.n < 1 || R.M < 0 || R.n + R.M > NMAX || R.K < KMIN || R.K > KMAX || runs < 1 || runs > 1000 || steps < 0 ||
        !(t0 > 0) || !(t1 > 0))
        return 2;
    if (R.maxc > KK - 1) R.maxc = KK - 1;
    const int nt = R.n + R.M;
    uint64_t fixed[NMAX];
    if (!read_masks(R.M, R.K, fixed)) return 2;
    RefOut *out = calloc(runs, sizeof(RefOut));
    if (!out) return 3;
    for (int r = 0; r < runs; r++) {
        for (int q = 0; q < 4; q++) {
            unsigned long long v;
            if (scanf("%llu", &v) != 1) return 2;
            out[r].seed[q] = v;
        }
        if (!read_masks(R.n, R.K, out[r].S)) return 2;
        memcpy(out[r].S + R.n, fixed, sizeof(uint64_t) * (size_t)R.M);
        if (!rules_ok(out[r].S, &R)) return 2;
    }
    int fail = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < runs; r++) {
        double ts = now_sec();
        RefOut *o = &out[r];
        Rng rng;
        memcpy(rng.s, o->seed, sizeof rng.s);
        if (!(rng.s[0] | rng.s[1] | rng.s[2] | rng.s[3])) rng.s[0] = 1;
        Cnt C, C2;
        Buf bf;
        if (!cnt_alloc(&C) || !cnt_alloc(&C2) || !buf_alloc(&bf)) {
            o->ok = 0;
#pragma omp atomic write
            fail = 1;
            continue;
        }
        count_all(&C, o->S, nt, &bf);
        memcpy(o->V0, C.V, sizeof o->V0);
        o->moves = anneal3(&rng, &R, o->S, &C, &bf, steps, t0, t1);
        o->pmoves = o->moves >= 0 ? polish(&rng, &R, o->S, &C, &bf) : -1;
        count_all(&C2, o->S, nt, &bf);
        o->ok = o->moves >= 0 && o->pmoves >= 0 && rules_ok(o->S, &R) && !lex_better(o->V0, C2.V);
        for (int l = 0; l < 3; l++) {
            o->V[l] = C2.V[l];
            if (C.V[l] != C2.V[l]) o->ok = 0;
        }
        o->secs = now_sec() - ts;
        cnt_free(&C);
        cnt_free(&C2);
        buf_free(&bf);
    }
    for (int r = 0; r < runs; r++) {
        RefOut *o = &out[r];
        printf("RUN %d %lld %lld %lld %lld %ld %ld %.2f %d\nSYS", r, (long long)o->V[0], (long long)o->V[1],
               (long long)o->V[2], (long long)o->V0[2], o->moves, o->pmoves, o->secs, o->ok);
        for (int i = 0; i < R.n; i++) printf(" %llu", (unsigned long long)o->S[i]);
        printf("\n");
    }
    free(out);
    return fail ? 4 : 0;
}

int main(int argc, char **argv) {
    init_binom();
    if (argc < 2) {
        fprintf(stderr, "upotreba: sustav count|pairs|sa|check|refine < ulaz\n");
        return 2;
    }
    if (!strcmp(argv[1], "count")) return mode_count();
    if (!strcmp(argv[1], "pairs")) return mode_pairs();
    if (!strcmp(argv[1], "sa")) return mode_sa();
    if (!strcmp(argv[1], "check")) return mode_check();
    if (!strcmp(argv[1], "refine")) return mode_refine();
    fprintf(stderr, "nepoznat nacin: %s\n", argv[1]);
    return 2;
}
