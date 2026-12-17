/* Loto 6/45 cover optimizer: exact objective via per-draw coverage counter.
 * Modes:
 *   loto_cover eval  K < tickets   -> exact brute force over all C(45,6) draws (64-bit masks + popcount)
 *   loto_cover sa SEED N K MOVES   -> simulated annealing, prints best set + exact coverage count
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#define NN 45
#define KK 6
static uint64_t C[64][8];
static void init_binom(void){ for(int n=0;n<64;n++){C[n][0]=1; for(int k=1;k<8;k++) C[n][k]= n? C[n-1][k-1]+C[n-1][k]:0;} }
static uint32_t rank_mask(uint64_t m){ uint32_t r=0; int i=1; while(m){ int b=__builtin_ctzll(m); r+=C[b][i]; i++; m&=m-1;} return r; }
static uint64_t rs; static uint64_t rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static double urand(void){ return (rnd()>>11)*(1.0/9007199254740992.0); }

/* all draws with >=T hits on ticket t */
static int list_hits(uint64_t t, int T, uint32_t *out){
  int tb[KK], ob[NN-KK], a=0,b=0;
  for(int i=0;i<NN;i++){ if(t>>i&1) tb[a++]=i; else ob[b++]=i; }
  int cnt=0;
  for(uint32_t s=0;s<64;s++){ int h=__builtin_popcount(s); if(h<T) continue;
    uint64_t base=0; for(int i=0;i<KK;i++) if(s>>i&1) base|=1ULL<<tb[i];
    int need=KK-h; int idx[KK];
    for(int i=0;i<need;i++) idx[i]=i;
    while(1){ uint64_t m=base; for(int i=0;i<need;i++) m|=1ULL<<ob[idx[i]]; out[cnt++]=rank_mask(m);
      int i=need-1; while(i>=0 && idx[i]==NN-KK-need+i) i--; if(i<0) break; idx[i]++; for(int j=i+1;j<need;j++) idx[j]=idx[j-1]+1; }
  }
  return cnt;
}

static int do_eval(int ntk, uint64_t *tk){
  long long tot=0, cov[7]={0};
  for(int a=0;a<NN;a++)for(int b=a+1;b<NN;b++)for(int c=b+1;c<NN;c++)for(int d=c+1;d<NN;d++)for(int e=d+1;e<NN;e++)for(int f=e+1;f<NN;f++){
    uint64_t m=(1ULL<<a)|(1ULL<<b)|(1ULL<<c)|(1ULL<<d)|(1ULL<<e)|(1ULL<<f); int best=0;
    for(int i=0;i<ntk;i++){ int h=__builtin_popcountll(m&tk[i]); if(h>best) best=h; }
    tot++; cov[best]++; }
  long long ge[8]={0}; for(int h=6;h>=0;h--) ge[h]=ge[h+1]+cov[h];
  printf("total %lld\nge3 %lld\nge4 %lld\nge5 %lld\nge6 %lld\n", tot, ge[3],ge[4],ge[5],ge[6]);
  return 0;
}

int main(int argc,char**argv){
  init_binom();
  if(!strcmp(argv[1],"eval")){
    uint64_t tk[1000]; int n=0, x[6];
    while(scanf("%d %d %d %d %d %d",&x[0],&x[1],&x[2],&x[3],&x[4],&x[5])==6){ uint64_t m=0; for(int i=0;i<6;i++) m|=1ULL<<(x[i]-1); tk[n++]=m; }
    return do_eval(n,tk);
  }
  /* SA */
  rs=strtoull(argv[2],0,10); if(!rs) rs=88172645463325252ULL; for(int i=0;i<20;i++) rnd();
  int N=atoi(argv[3]); int T=atoi(argv[4]); long moves=atol(argv[5]);
  uint32_t total=(uint32_t)C[NN][KK];
  uint16_t *cnt=calloc(total,sizeof(uint16_t));
  uint32_t *L1=malloc(sizeof(uint32_t)*200000), *L2=malloc(sizeof(uint32_t)*200000);
  uint64_t tk[64];
  /* initial: balanced usage (2 or 3 times each), greedy min shared numbers, random tie-break */
  int use[NN]={0}; int maxuse=(N*KK+NN-1)/NN;
  for(int t=0;t<N;t++){ uint64_t m=0;
    for(int j=0;j<KK;j++){ int bestv=-1; double bs=1e18;
      for(int v=0;v<NN;v++){ if(m>>v&1) continue; if(use[v]>=maxuse) continue;
        double sc=0; for(int u=0;u<t;u++){ int sh=__builtin_popcountll(tk[u]&(m|1ULL<<v)); sc+=sh*sh*sh; }
        sc+=use[v]*1000.0 + urand();
        if(sc<bs){bs=sc;bestv=v;} }
      m|=1ULL<<bestv; use[bestv]++; }
    tk[t]=m; }
  long long covered=0;
  for(int t=0;t<N;t++){ int n=list_hits(tk[t],T,L1); for(int i=0;i<n;i++) if(cnt[L1[i]]++==0) covered++; }
  long long init_cov=covered;
  uint64_t best[64]; memcpy(best,tk,sizeof(tk)); long long bestc=covered;
  double T0=200.0, T1=0.2;
  for(long it=0;it<moves;it++){
    double temp=T0*pow(T1/T0,(double)it/moves);
    int t=rnd()%N; uint64_t m=tk[t];
    int pos=rnd()%KK, k=0, oldv=-1; for(int v=0;v<NN;v++) if(m>>v&1){ if(k==pos){oldv=v;break;} k++; }
    int newv; do newv=rnd()%NN; while(m>>newv&1);
    uint64_t nm=(m&~(1ULL<<oldv))|(1ULL<<newv);
    int dup=0; for(int u=0;u<N;u++) if(tk[u]==nm) dup=1; if(dup) continue;
    int n1=list_hits(m,T,L1), n2=list_hits(nm,T,L2); long long d=0;
    for(int i=0;i<n1;i++) if(--cnt[L1[i]]==0) d--;
    for(int i=0;i<n2;i++) if(cnt[L2[i]]++==0) d++;
    if(d>=0 || urand()<exp(d/temp)){ tk[t]=nm; covered+=d; if(covered>bestc){bestc=covered; memcpy(best,tk,sizeof(tk));} }
    else { for(int i=0;i<n2;i++) cnt[L2[i]]--; for(int i=0;i<n1;i++) cnt[L1[i]]++; }
  }
  printf("init %lld best %lld total %u\n", init_cov, bestc, total);
  for(int t=0;t<N;t++){ for(int v=0;v<NN;v++) if(best[t]>>v&1) printf("%d ",v+1); printf("\n"); }
  return 0;
}
