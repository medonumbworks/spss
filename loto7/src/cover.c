/* cover.c - maximise P(any prize) over packings (pairwise intersections <= 2) of N tickets, exact counts over all draws and bonus numbers.
 * Exact evaluation with AVX-512 popcounts; simulated annealing with one-ticket moves, optional additive ticket weights with a floor constraint.
 * Modes:
 *   eval  tickets.txt                      -> exact number of outcomes (of 188,286,560) with at least one prize
 *   sa    seed seconds T0 T1 N maxov out [start.txt]   -> annealing on exact counts; restartable through the start file
 * A move changes 1 number of one ticket (90 %) or 2 numbers (10 %); a draw sample is NOT used: every accepted value is exact.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
typedef uint64_t u64; typedef int64_t i64;
static int VV=35; static u64 *DR; static i64 ND; static int NT=30, MAXOV=2;
static u64 rs[4]; static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
static u64 rnd(void){u64 r=rotl(rs[1]*5,7)*9,t=rs[1]<<17; rs[2]^=rs[0];rs[3]^=rs[1];rs[1]^=rs[2];rs[0]^=rs[3];rs[2]^=t;rs[3]=rotl(rs[3],45);return r;}
static double ru(void){return (rnd()>>11)*0x1.0p-53;}
static void seed(u64 s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;u64 z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;rs[i]=z^(z>>31);}}
static void draws(void){ ND=1; for(int i=0;i<7;i++)ND=ND*(VV-i)/(i+1); DR=aligned_alloc(64,(ND+8)*8); int t[7]; for(int i=0;i<7;i++)t[i]=i; i64 r=0; while(1){u64 m=0; for(int i=0;i<7;i++)m|=1ULL<<t[i]; DR[r++]=m; int i=0; while(i<6&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[6]>=VV)break;} for(int i=0;i<8;i++)DR[r+i]=0; }
/* base[D]: all ones if some ticket (except skip) has >=4 hits, else union of numbers of tickets with 0 or 3 hits */
static void base(const u64*T,int n,int skip,u64*B){
  #pragma omp parallel for schedule(static)
  for(i64 r=0;r<ND;r+=8){ __m512i D=_mm512_load_si512(DR+r),un=_mm512_setzero_si512(); __mmask8 f=0;
    for(int i=0;i<n;i++){ if(i==skip)continue; __m512i t=_mm512_set1_epi64(T[i]),k=_mm512_popcnt_epi64(_mm512_and_si512(t,D)); f|=_mm512_cmpge_epu64_mask(k,_mm512_set1_epi64(4)); __mmask8 m=_mm512_cmpeq_epi64_mask(k,_mm512_set1_epi64(3))|_mm512_testn_epi64_mask(k,k); un=_mm512_mask_or_epi64(un,m,un,t); }
    _mm512_store_si512(B+r,_mm512_mask_mov_epi64(un,f,_mm512_set1_epi64(-1))); } }
static i64 count(const u64*B,u64 tk,int add){ /* outcomes with a prize for base B plus ticket tk (if add) */
  i64 s=0; const __m512i all=_mm512_set1_epi64((1ULL<<VV)-1); i64 lim=ND;
  #pragma omp parallel for reduction(+:s) schedule(static)
  for(i64 r=0;r<lim;r+=8){ __m512i D=_mm512_load_si512(DR+r),un=_mm512_load_si512(B+r); __mmask8 v=lim-r>=8?0xff:(__mmask8)((1u<<(lim-r))-1);
    if(add){ __m512i t=_mm512_set1_epi64(tk),k=_mm512_popcnt_epi64(_mm512_and_si512(t,D)); __mmask8 f=_mm512_cmpge_epu64_mask(k,_mm512_set1_epi64(4)),m=_mm512_cmpeq_epi64_mask(k,_mm512_set1_epi64(3))|_mm512_testn_epi64_mask(k,k); un=_mm512_mask_or_epi64(un,m,un,t); un=_mm512_mask_mov_epi64(un,f,_mm512_set1_epi64(-1)); }
    s+=_mm512_mask_reduce_add_epi64(v,_mm512_popcnt_epi64(_mm512_and_si512(_mm512_andnot_si512(D,un),all))); }
  return s; }
static int rd(const char*fn,u64*T){ FILE*f=fopen(fn,"r"); if(!f)return 0; int a[8],n=0; while(fscanf(f,"%d %d %d %d %d %d %d %d",a,a+1,a+2,a+3,a+4,a+5,a+6,a+7)==8){u64 m=0; for(int i=1;i<8;i++)m|=1ULL<<(a[i]-1); T[n++]=m;} fclose(f); return n; }
static void wr(const char*fn,const u64*T,int n,i64 val){ char tmp[512]; snprintf(tmp,512,"%s.tmp",fn); FILE*f=fopen(tmp,"w"); for(int i=0;i<n;i++){fprintf(f,"%d",i+1); for(int j=0;j<VV;j++)if(T[i]>>j&1)fprintf(f," %d",j+1); fprintf(f,"\n");} fclose(f); rename(tmp,fn); snprintf(tmp,512,"%s.val",fn); f=fopen(tmp,"w"); fprintf(f,"%lld\n",(long long)val); fclose(f); }
static int okpack(const u64*T,int n,int skip,u64 t){ for(int i=0;i<n;i++)if(i!=skip&&__builtin_popcountll(T[i]&t)>MAXOV)return 0; return 1; }
int main(int argc,char**argv){
  u64 T[64]; if(argc<3)return 1;
  if(!strcmp(argv[1],"eval")){ if(argc>3)VV=atoi(argv[3]); draws(); u64*B=aligned_alloc(64,(ND+8)*8); int n=rd(argv[2],T); base(T,n,-1,B); int mo=0; for(int i=0;i<n;i++)for(int j=0;j<i;j++){int o=__builtin_popcountll(T[i]&T[j]); if(o>mo)mo=o;} printf("{\"tickets\": %d, \"max_overlap\": %d, \"any\": %lld, \"outcomes\": %lld}\n",n,mo,(long long)count(B,0,0),(long long)(ND*(VV-7))); return 0; }
  if(getenv("LOTO_V"))VV=atoi(getenv("LOTO_V")); seed(strtoull(argv[2],0,10)); double secs=atof(argv[3]),T0=atof(argv[4]),T1=atof(argv[5]); NT=atoi(argv[6]); MAXOV=atoi(argv[7]); const char*out=argv[8]; draws();
  int n=argc>9?rd(argv[9],T):0; if(n!=NT){ n=0; long tries=0; while(n<NT){ u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(rnd()%VV); if(okpack(T,n,-1,m))T[n++]=m; else if(++tries>2000000){tries=0;n=0;} } }
  u64*B=aligned_alloc(64,(ND+8)*8); base(T,NT,-1,B); i64 cur=count(B,0,0),best=cur; u64 BT[64]; memcpy(BT,T,sizeof T); struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a); long ev=0,acc=0; double el=0; printf("start %lld\n",(long long)cur); fflush(stdout); double nextp=10;
  while(el<secs){ int s=rnd()%NT; base(T,NT,s,B); for(int rep=0;rep<12;rep++){ u64 t=T[s]; int ch=ru()<.1?2:1; for(int c=0;c<ch;c++){int x,y; do x=rnd()%VV; while(!(t>>x&1)); do y=rnd()%VV; while(t>>y&1); t^=(1ULL<<x)|(1ULL<<y);} if(__builtin_popcountll(t)!=7||!okpack(T,NT,s,t))continue; i64 v=count(B,t,1); ev++; clock_gettime(CLOCK_MONOTONIC,&b); el=(b.tv_sec-a.tv_sec)+1e-9*(b.tv_nsec-a.tv_nsec); double te=T0*pow(T1/T0,el/secs); if(v>=cur||ru()<exp((v-cur)/te)){ if(t!=T[s])acc++; T[s]=t; cur=v; if(v>best){best=v; memcpy(BT,T,sizeof T);} } }
    if(el>nextp){ printf("%.0fs evals %ld accepted %ld current %lld best %lld (%.6f)\n",el,ev,acc,(long long)cur,(long long)best,best/(double)(ND*(VV-7))); fflush(stdout); wr(out,BT,NT,best); nextp+=secs/10; } }
  wr(out,BT,NT,best); printf("end evals %ld best %lld (%.8f)\n",ev,(long long)best,best/(double)(ND*(VV-7))); return 0;
}
