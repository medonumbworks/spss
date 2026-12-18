/*
 * evaluator.c — TOČNI evaluator skupa Eurojackpot redaka (5 od 50 + 2 od 12).
 *
 * Prolaz 1 (P bilo kakav dobitak): petlja po svih C(50,5) = 2.118.760 glavnih izvlačenja.
 *   Glavni brojevi su 64-bitne maske, pogoci m_i = __builtin_popcountll(L_i & D).
 *   Za svaki redak unaprijed: 66-bitne maske Euro parova (unsigned __int128):
 *     mask2[i] = parovi koji dijele bar 1 Euro broj s retkom i,
 *     mask1[i] = samo bit para jednakog paru retka i.
 *   Ako je neki m_i >= 3, svih 66 parova je dobitno; inače OR(mask2[i] za m_i==2, mask1[i] za m_i==1)
 *   i broj dobitnih parova = popcount(OR).
 *
 * Prolaz 2: petlja po svih 2.118.760 x 66 = 139.838.160 izvlačenja; za svaku ćeliju (glavno, Euro par)
 *   ukupni dobitak (zbroj iznosa po retcima iz prizes tablice), prisutni razredi, povrat uloga
 *   (ukupno >= prag ILI bilo koji redak u razredu I-III = "sigurni povrat").
 *
 * Izlaz: JSON s TOČNIM cjelobrojnim brojačima (vjerojatnost = brojač / nazivnik).
 *
 * Uporaba: evaluator SET_FILE [--prizes c1,...,c12 (u centima)] [--threshold centi] [--threads n]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <omp.h>

#define NMAIN 50
#define NEURO 12
#define NDRAWS 2118760
#define NPAIRS 66
#define NTOTAL 139838160LL
#define MAXLINES 512

typedef unsigned __int128 u128;

/* razred po (glavni pogoci m, Euro pogoci e); 0 = bez dobitka, 1..12 = I..XII */
static const int CLASS[6][3] = {
    {0, 0, 0},   /* m=0 */
    {0, 0, 11},  /* m=1: 1+2 = XI */
    {0, 12, 8},  /* m=2: 2+1 = XII, 2+2 = VIII */
    {10, 9, 7},  /* m=3: 3+0 = X, 3+1 = IX, 3+2 = VII */
    {6, 5, 4},   /* m=4: 4+0 = VI, 4+1 = V, 4+2 = IV */
    {3, 2, 1}    /* m=5: 5+0 = III, 5+1 = II, 5+2 = I */
};

static int nl = 0;
static uint64_t L[MAXLINES];
static int EA[MAXLINES], EB[MAXLINES];
static u128 mask1[MAXLINES], mask2[MAXLINES];
static uint8_t ecat[MAXLINES][NPAIRS];
static int pair_a[NPAIRS], pair_b[NPAIRS];
static int64_t prize[13] = {0, 1000000000LL, 50000000LL, 5000000LL, 200000LL, 13000LL, 5000LL,
                            4000LL, 1500LL, 1200LL, 1000LL, 700LL, 600LL};
static int64_t threshold = 8800;     /* 88,00 EUR u centima */
#define SUREMASK ((1u << 1) | (1u << 2) | (1u << 3))   /* razredi I-III: sigurni povrat */
#define HIMASK   (0xFEu)                                 /* razredi I-VII: bitovi 1..7 */
#define IVMASK   ((1u << 1) | (1u << 2) | (1u << 3) | (1u << 4))

static uint64_t *draws;

static inline int pc128(u128 x) {
    return __builtin_popcountll((uint64_t)x) + __builtin_popcountll((uint64_t)(x >> 64));
}

static void die(const char *m) { fprintf(stderr, "evaluator: %s\n", m); exit(2); }

static void parse_set(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) die("ne mogu otvoriti datoteku skupa");
    char buf[1024];
    while (fgets(buf, sizeof buf, f)) {
        char *s = buf;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s || *s == '#') continue;
        int a[5], e[2];
        if (sscanf(s, "%d %d %d %d %d | %d %d", &a[0], &a[1], &a[2], &a[3], &a[4], &e[0], &e[1]) != 7)
            die("neispravan redak (očekivano: a b c d e | x y)");
        if (nl >= MAXLINES) die("previše redaka");
        uint64_t m = 0;
        for (int k = 0; k < 5; k++) {
            if (a[k] < 1 || a[k] > NMAIN) die("glavni broj izvan 1-50");
            if (m & (1ULL << (a[k] - 1))) die("ponovljen glavni broj u retku");
            m |= 1ULL << (a[k] - 1);
        }
        for (int k = 0; k < 2; k++)
            if (e[k] < 1 || e[k] > NEURO) die("Euro broj izvan 1-12");
        if (e[0] == e[1]) die("ponovljen Euro broj u retku");
        L[nl] = m;
        EA[nl] = (e[0] < e[1] ? e[0] : e[1]) - 1;
        EB[nl] = (e[0] < e[1] ? e[1] : e[0]) - 1;
        nl++;
    }
    fclose(f);
    if (nl == 0) die("prazan skup");
}

static void build_tables(void) {
    int p = 0;
    for (int y = 1; y < NEURO; y++)
        for (int x = 0; x < y; x++) { pair_a[p] = x; pair_b[p] = y; p++; }   /* colex: p = y(y-1)/2 + x */
    for (int i = 0; i < nl; i++) {
        mask1[i] = 0; mask2[i] = 0;
        unsigned em = (1u << EA[i]) | (1u << EB[i]);
        for (int q = 0; q < NPAIRS; q++) {
            unsigned qm = (1u << pair_a[q]) | (1u << pair_b[q]);
            int e = __builtin_popcount(em & qm);
            ecat[i][q] = (uint8_t)e;
            if (e >= 1) mask2[i] |= (u128)1 << q;
            if (e == 2) mask1[i] |= (u128)1 << q;
        }
    }
    draws = (uint64_t *)malloc(sizeof(uint64_t) * NDRAWS);
    if (!draws) die("nema memorije");
    size_t n = 0;
    for (int d4 = 4; d4 < NMAIN; d4++)
        for (int d3 = 3; d3 < d4; d3++)
            for (int d2 = 2; d2 < d3; d2++)
                for (int d1 = 1; d1 < d2; d1++)
                    for (int d0 = 0; d0 < d1; d0++)
                        draws[n++] = (1ULL << d0) | (1ULL << d1) | (1ULL << d2) | (1ULL << d3) | (1ULL << d4);
    if (n != NDRAWS) die("pogrešan broj glavnih izvlačenja");
}

int main(int argc, char **argv) {
    const char *setpath = NULL;
    int threads = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--prizes") && i + 1 < argc) {
            char *s = argv[++i];
            for (int c = 1; c <= 12; c++) {
                char *end;
                prize[c] = strtoll(s, &end, 10);
                if (end == s) die("neispravan --prizes");
                s = end;
                if (*s == ',') s++;
            }
        } else if (!strcmp(argv[i], "--threshold") && i + 1 < argc) {
            threshold = strtoll(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (!setpath) {
            setpath = argv[i];
        } else die("nepoznat argument");
    }
    if (!setpath) die("uporaba: evaluator SET_FILE [--prizes ...] [--threshold c] [--threads n]");
    if (threads > 0) omp_set_num_threads(threads);
    parse_set(setpath);
    build_tables();

    /* ---------------- PROLAZ 1: P(bilo kakav dobitak) bitmaskama ---------------- */
    double t0 = omp_get_wtime();
    long long win1 = 0;
    long long maxge[6] = {0, 0, 0, 0, 0, 0};   /* broj glavnih izvlačenja s max_i m_i >= k */
#pragma omp parallel for schedule(static) reduction(+ : win1) reduction(+ : maxge[:6])
    for (long d = 0; d < NDRAWS; d++) {
        const uint64_t D = draws[d];
        u128 orm = 0;
        int mx = 0;
        for (int i = 0; i < nl; i++) {
            int m = __builtin_popcountll(L[i] & D);
            if (m > mx) mx = m;
            if (m == 2) orm |= mask2[i];
            else if (m == 1) orm |= mask1[i];
        }
        for (int k = 1; k <= mx; k++) maxge[k]++;
        win1 += (mx >= 3) ? NPAIRS : pc128(orm);
    }
    double t1 = omp_get_wtime();

    /* ---------------- PROLAZ 2: svih 139.838.160 izvlačenja ---------------- */
    /* po retku i po m: vektor iznosa (centi) i zastavica razreda za svaki od 66 Euro parova */
    static int64_t pv[MAXLINES][6][NPAIRS];
    static uint16_t fv[MAXLINES][6][NPAIRS];
    static int ccount[MAXLINES][6][13];
    memset(ccount, 0, sizeof ccount);
    for (int i = 0; i < nl; i++)
        for (int m = 0; m <= 5; m++)
            for (int q = 0; q < NPAIRS; q++) {
                int c = CLASS[m][ecat[i][q]];
                pv[i][m][q] = c ? prize[c] : 0;
                fv[i][m][q] = c ? (uint16_t)(1u << c) : 0;
                ccount[i][m][c]++;
            }
    long long hist_flags[8192];
    memset(hist_flags, 0, sizeof hist_flags);
    long long ret = 0, ret_sure = 0, ret_small_only = 0;
    long long class_hits[13];
    memset(class_hits, 0, sizeof class_hits);
    __int128 prize_sum = 0;
    long long cells = 0;
#pragma omp parallel
    {
        long long h_l[8192];
        memset(h_l, 0, sizeof h_l);
        long long ret_l = 0, sure_l = 0, small_l = 0, cells_l = 0;
        long long hits_l[13];
        memset(hits_l, 0, sizeof hits_l);
        __int128 psum_l = 0;
        int64_t tot[NPAIRS];
        uint16_t fl[NPAIRS];
#pragma omp for schedule(static)
        for (long d = 0; d < NDRAWS; d++) {
            const uint64_t D = draws[d];
            for (int q = 0; q < NPAIRS; q++) { tot[q] = 0; fl[q] = 0; }
            for (int i = 0; i < nl; i++) {
                int m = __builtin_popcountll(L[i] & D);
                if (!m) continue;
                const int64_t *pvv = pv[i][m];
                const uint16_t *fvv = fv[i][m];
                for (int q = 0; q < NPAIRS; q++) { tot[q] += pvv[q]; fl[q] |= fvv[q]; }
                for (int c = 1; c <= 12; c++) hits_l[c] += ccount[i][m][c];
            }
            for (int q = 0; q < NPAIRS; q++) {   /* svaka ćelija = jedno od 139.838.160 izvlačenja */
                const unsigned f = fl[q];
                h_l[f]++;
                psum_l += tot[q];
                const int sure = (f & SUREMASK) != 0;
                const int big = tot[q] >= threshold;
                if (sure || big) ret_l++;
                if (sure) sure_l++;
                if (!sure && big) small_l++;
                cells_l++;
            }
        }
#pragma omp critical
        {
            for (int k = 0; k < 8192; k++) hist_flags[k] += h_l[k];
            ret += ret_l; ret_sure += sure_l; ret_small_only += small_l; cells += cells_l;
            for (int c = 0; c < 13; c++) class_hits[c] += hits_l[c];
            prize_sum += psum_l;
        }
    }
    double t2 = omp_get_wtime();

    long long any2 = 0, hi = 0, ivplus = 0, jack = 0, presence[13];
    memset(presence, 0, sizeof presence);
    for (unsigned f = 0; f < 8192; f++) {
        long long h = hist_flags[f];
        if (!h) continue;
        if (f) any2 += h;
        if (f & HIMASK) hi += h;
        if (f & IVMASK) ivplus += h;
        if (f & 2u) jack += h;
        for (int c = 1; c <= 12; c++) if (f & (1u << c)) presence[c] += h;
    }

    printf("{\n");
    printf("  \"lines\": %d,\n", nl);
    printf("  \"total_draws\": %lld,\n", (long long)NTOTAL);
    printf("  \"main_draws\": %d,\n", NDRAWS);
    printf("  \"cells_pass2\": %lld,\n", cells);
    printf("  \"threshold_cents\": %lld,\n", (long long)threshold);
    printf("  \"prizes_cents\": [");
    for (int c = 1; c <= 12; c++) printf("%s%lld", c > 1 ? ", " : "", (long long)prize[c]);
    printf("],\n");
    printf("  \"any_pass1\": %lld,\n", win1);
    printf("  \"any_pass2\": %lld,\n", any2);
    printf("  \"ret\": %lld,\n", ret);
    printf("  \"ret_sure_I_III\": %lld,\n", ret_sure);
    printf("  \"ret_by_amount_only\": %lld,\n", ret_small_only);
    printf("  \"hi_I_VII\": %lld,\n", hi);
    printf("  \"iv_or_better\": %lld,\n", ivplus);
    printf("  \"jackpot_I\": %lld,\n", jack);
    printf("  \"class_presence\": [");
    for (int c = 1; c <= 12; c++) printf("%s%lld", c > 1 ? ", " : "", presence[c]);
    printf("],\n");
    printf("  \"class_line_hits\": [");
    for (int c = 1; c <= 12; c++) printf("%s%lld", c > 1 ? ", " : "", class_hits[c]);
    printf("],\n");
    printf("  \"prize_sum_cents\": %lld,\n", (long long)prize_sum);
    printf("  \"main_draws_max_hits_ge\": [%lld, %lld, %lld, %lld, %lld],\n", maxge[1], maxge[2], maxge[3], maxge[4], maxge[5]);
    printf("  \"seconds_pass1\": %.3f,\n", t1 - t0);
    printf("  \"seconds_pass2\": %.3f,\n", t2 - t1);
    printf("  \"threads\": %d\n", omp_get_max_threads());
    printf("}\n");
    free(draws);
    return 0;
}
