/* pack.c (shared library) - maximum-weight packings: 30 seven-number tickets, no two sharing more than 2 numbers, additive ticket weights w[colex rank].
 *   price():     reduced costs of ALL 6,724,520 tickets for the LP dual (column generation, proves the upper bound)
 *   anneal():    simulated annealing over all tickets
 *   greedy():    best-first greedy over all tickets with random perturbation
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
#ifndef V
#define V 35
#endif
typedef int64_t i64; typedef uint64_t u64;
static i64 B[64][9]; static int8_t*TK; static i64 NC; static u64*MS;
void init(void){ if(TK)return; for(int n=0;n<64;n++){B[n][0]=1;for(int k=1;k<9;k++)B[n][k]=n?B[n-1][k-1]+B[n-1][k]:0;} NC=B[V][7]; int8_t*T=malloc(NC*7); u64*M=malloc(NC*8); i64 r=0; int t[7]; for(int i=0;i<7;i++)t[i]=i;
  while(1){ u64 m=0; for(int i=0;i<7;i++){T[r*7+i]=t[i];m|=1ULL<<t[i];} M[r]=m; r++; int i=0; while(i<6&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[6]>=V)break; } MS=M; TK=T; }
static inline i64 rk(u64 m){ i64 r=0; int k=0; while(m){int x=__builtin_ctzll(m); m&=m-1; k++; r+=B[x][k];} return r; }
/* returns the number of tickets with positive reduced cost, writes the best `cap` (rank, value); *maxrc = largest reduced cost */
i64 price(const float*w,const double*y,double z,double eps,int cap,i64*rank,double*val,double*maxrc){
  init(); double mx=-1e300; i64 npos=0; double th=eps;
  double*RC=malloc(NC*sizeof(double));
  #pragma omp parallel for reduction(max:mx) reduction(+:npos) schedule(static)
  for(i64 r=0;r<NC;r++){ const int8_t*t=TK+r*7; double s=w[r]-z; for(int a=0;a<7;a++)for(int b=a+1;b<7;b++){i64 q=B[t[a]][1]+B[t[b]][2]; for(int c=b+1;c<7;c++)s-=y[q+B[t[c]][3]];} RC[r]=s; if(s>mx)mx=s; if(s>eps)npos++; }
  *maxrc=mx; int n=0;
  if(npos>cap){ /* threshold by histogram */ int H[4096]={0}; for(i64 r=0;r<NC;r++)if(RC[r]>eps){int h=(int)((RC[r]-eps)/(mx-eps+1e-300)*4095); H[h]++;} i64 c=0; int h=4095; while(h>=0&&c+H[h]<=cap){c+=H[h];h--;} th=eps+(h+1)/4095.0*(mx-eps); }
  for(i64 r=0;r<NC&&n<cap;r++)if(RC[r]>eps&&RC[r]>=th){rank[n]=r;val[n++]=RC[r];}
  free(RC); return npos*0+n; }
static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
typedef struct{u64 s[4];}Rng; static u64 nx(Rng*g){u64*s=g->s;u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static double ru(Rng*g){return (nx(g)>>11)*0x1.0p-53;}
static void sd(Rng*g,u64 s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;u64 z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;g->s[i]=z^(z>>31);}}
/* one annealing run per thread; best set returned as masks */
double anneal(const float*w,u64 seed,i64 iters,double T0,double T1,int N,int maxov,int runs,u64*best){
  init(); double B_=-1e300;
  #pragma omp parallel for schedule(dynamic,1)
  for(int run=0;run<runs;run++){ Rng g; sd(&g,seed*1000+run); u64 T[64],bT[64]; int n=0; long tr=0; while(n<N){u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(nx(&g)%V); int ok=1; for(int i=0;i<n;i++)if(__builtin_popcountll(T[i]&m)>maxov){ok=0;break;} if(ok)T[n++]=m; else if(++tr>2000000){tr=0;n=0;}}
    double cur=0; double W[64]; for(int i=0;i<N;i++){W[i]=w[rk(T[i])];cur+=W[i];} double bst=cur; memcpy(bT,T,sizeof T);
    for(i64 it=0;it<iters;it++){ double te=T0*pow(T1/T0,(double)it/iters); int s=nx(&g)%N; u64 t=T[s]; double p=ru(&g); int ch=p<.6?1:p<.9?2:3; if(p>.985){ t=MS[nx(&g)%NC]; } else for(int c=0;c<ch;c++){int x,y; do x=nx(&g)%V; while(!(t>>x&1)); do y=nx(&g)%V; while(t>>y&1); t^=(1ULL<<x)|(1ULL<<y);} 
      int ok=1; for(int i=0;i<N;i++)if(i!=s&&__builtin_popcountll(T[i]&t)>maxov){ok=0;break;} if(!ok)continue; double v=w[rk(t)],d=v-W[s]; if(d>=0||ru(&g)<exp(d/te)){T[s]=t;W[s]=v;cur+=d; if(cur>bst+1e-15){bst=cur;memcpy(bT,T,sizeof T);} } }
    double chk=0; for(int i=0;i<N;i++)chk+=w[rk(bT[i])];
    #pragma omp critical
    if(chk>B_){B_=chk; memcpy(best,bT,N*8);} }
  return B_; }
/* randomised greedy: visit tickets in decreasing w*(1+noise) */
typedef struct{float v;i64 r;}P_; static int cmp(const void*a,const void*b){float x=((P_*)a)->v,y=((P_*)b)->v;return x<y?1:x>y?-1:0;}
double greedy(const float*w,const i64*cand,i64 nc,double noise,u64 seed,int N,int maxov,int runs,u64*best){
  init(); double B_=-1e300;
  #pragma omp parallel for schedule(dynamic,1)
  for(int run=0;run<runs;run++){ Rng g; sd(&g,seed*7777+run); P_*p=malloc(nc*sizeof(P_)); for(i64 i=0;i<nc;i++){p[i].r=cand[i];p[i].v=w[cand[i]]*(1+noise*(ru(&g)+ru(&g)-1));} qsort(p,nc,sizeof(P_),cmp); u64 T[64]; int n=0; double s=0; for(i64 i=0;i<nc&&n<N;i++){u64 m=MS[p[i].r]; int ok=1; for(int j=0;j<n;j++)if(__builtin_popcountll(T[j]&m)>maxov){ok=0;break;} if(ok){T[n++]=m;s+=w[p[i].r];}} free(p); if(n==N)
    #pragma omp critical
    if(s>B_){B_=s;memcpy(best,T,N*8);} }
  return B_; }
/* annealing on  sum w[T_i] - sum_{i<j} q[|T_i n T_j|]   (q = cost of a pair overlap, stand-in for lost any-prize outcomes); returns every run's best set */
void anneal2(const float*w,const double*q,u64 seed,i64 iters,double T0,double T1,int N,int maxov,int runs,const u64*start,u64*sets,double*vals){
  init();
  #pragma omp parallel for schedule(dynamic,1)
  for(int run=0;run<runs;run++){ Rng g; sd(&g,seed*1000003+run); u64 T[64],bT[64]; int n=0; long tr=0; if(start){memcpy(T,start,N*8);n=N;} while(n<N){u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(nx(&g)%V); int ok=w[rk(m)]>-900; for(int i=0;i<n&&ok;i++)if(__builtin_popcountll(T[i]&m)>maxov)ok=0; if(ok)T[n++]=m; else if(++tr>5000000){tr=0;n=0;}}
    double cur=0,W[64]; for(int i=0;i<N;i++){W[i]=w[rk(T[i])];cur+=W[i]; for(int j=0;j<i;j++)cur-=q[__builtin_popcountll(T[i]&T[j])];} double bst=cur; memcpy(bT,T,sizeof T); double te=T0;
    for(i64 it=0;it<iters;it++){ if((it&1023)==0)te=T0*pow(T1/T0,(double)it/iters); int s=nx(&g)%N; u64 t=T[s]; double p=ru(&g); int ch=p<.7?1:p<.95?2:3; for(int c=0;c<ch;c++){int x,y; do x=nx(&g)%V; while(!(t>>x&1)); do y=nx(&g)%V; while(t>>y&1); t^=(1ULL<<x)|(1ULL<<y);} if(t==T[s])continue;
      int ok=1; double c1=0,c0=0; for(int i=0;i<N;i++)if(i!=s){int o=__builtin_popcountll(T[i]&t); if(o>maxov){ok=0;break;} c1+=q[o]; c0+=q[__builtin_popcountll(T[i]&T[s])];} if(!ok)continue; double v=w[rk(t)]; if(v<-900)continue; double d=v-W[s]-c1+c0; if(d>=0||ru(&g)<exp(d/te)){T[s]=t;W[s]=v;cur+=d; if(cur>bst+1e-12){bst=cur;memcpy(bT,T,sizeof T);} } }
    vals[run]=bst; memcpy(sets+(size_t)run*N,bT,N*8); } }
/* pricing with clique cuts: rc[T] = w[T] - z - sum_{triples in T} y - sum_{cuts F} v_F [ |T n F| >= need_F ] ; same output as price() */
i64 price2(const float*w,const double*y,double z,const u64*F,const int*need,const double*v,int nf,double eps,int cap,i64*rank,double*val,double*maxrc){
  init(); double mx=-1e300; i64 npos=0; double*RC=malloc(NC*sizeof(double));
  #pragma omp parallel for reduction(max:mx) reduction(+:npos) schedule(static)
  for(i64 r=0;r<NC;r++){ if(w[r]<-900){RC[r]=-1e9;continue;} const int8_t*t=TK+r*7; double s=w[r]-z; for(int a=0;a<7;a++)for(int b=a+1;b<7;b++){i64 q=B[t[a]][1]+B[t[b]][2]; for(int c=b+1;c<7;c++)s-=y[q+B[t[c]][3]];} if(s>eps)for(int f=0;f<nf;f++)if(__builtin_popcountll(MS[r]&F[f])>=need[f])s-=v[f]; RC[r]=s; if(s>mx)mx=s; if(s>eps)npos++; }
  *maxrc=mx; double th=eps; if(npos>cap){ int H[4096]={0}; for(i64 r=0;r<NC;r++)if(RC[r]>eps)H[(int)((RC[r]-eps)/(mx-eps+1e-300)*4095)]++; i64 c=0; int h=4095; while(h>=0&&c+H[h]<=cap){c+=H[h];h--;} th=eps+(h+1)/4095.0*(mx-eps); }
  int n=0; for(i64 r=0;r<NC&&n<cap;r++)if(RC[r]>eps&&RC[r]>=th){rank[n]=r;val[n++]=RC[r];} free(RC); return n; }
/* separation: load of every 5-set (tickets with >=4 numbers in it) and every 7-set (>=5 numbers in it) under a fractional solution */
void loads(const u64*S,const double*x,int n,double*L5,double*L7){
  init(); static u64*M5=NULL; if(!M5){ M5=malloc(B[V][5]*8); i64 r=0; int t[5]; for(int i=0;i<5;i++)t[i]=i; while(1){u64 m=0; for(int i=0;i<5;i++)m|=1ULL<<t[i]; M5[r++]=m; int i=0; while(i<4&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[4]>=V)break;} }
  #pragma omp parallel for schedule(static)
  for(i64 r=0;r<B[V][5];r++){double s=0; for(int i=0;i<n;i++)if(__builtin_popcountll(M5[r]&S[i])>=4)s+=x[i]; L5[r]=s;}
  #pragma omp parallel for schedule(static)
  for(i64 r=0;r<NC;r++){double s=0; for(int i=0;i<n;i++)if(__builtin_popcountll(MS[r]&S[i])>=5)s+=x[i]; L7[r]=s;} }
