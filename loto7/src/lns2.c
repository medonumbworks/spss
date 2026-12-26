/* lns.c - full-neighbourhood search for N tickets (7 of V, bonus from the rest).
 *   maximise  any(X) - K1*max(0,F1 - sum w1) - K3*max(0,F3 - sum w3)      any(X) = exact number of winning outcomes (of C(V,7)*(V-7))
 *   subject to pairwise intersections <= maxov; tickets with w1 < -900 or w3 < -900 are excluded.
 * For one slot the exact gain of EVERY admissible replacement ticket is computed at once: uncovered outcomes -> subset sums -> inclusion-exclusion.
 *   [k>=4]         = e4 - 4 e5 + 10 e6 - 20 e7            e_j = number of j-subsets of the ticket inside the draw
 *   [k=3]+[k=0]    = e0 - e1 + e2 + 0 e3 - 3 e4 + 9 e5 - 19 e6   (ticket contains the bonus number b, subsets without b)
 * Phases: heat-bath annealing (samples the replacement from the exact Boltzmann distribution), then best replacement until no slot can be improved
 * (certified optimal against every single swap), then kicks + descent until the time is up.
 * usage: lns2 seed seconds N maxov out start|- w1|- F1 K1 w3|- F3 K3 T0 T1 sweeps kick       LOTO_V sets V.  Restartable through out -> start.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
typedef uint64_t u64; typedef int64_t i64; typedef int32_t i32;
static int VV=35,NT,MAXOV; static i64 ND,NY,Bn[64][9]; static u64*DR; static int8_t*TK,*Y6; static float*W1,*W3; static double F1,K1,F3,K3; static i32*G; static uint32_t*AL; static i64 nA; static u64*CR; static uint32_t*CI; static i64 nC;
static u64 rs[4]; static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
static u64 rnd(void){u64 r=rotl(rs[1]*5,7)*9,t=rs[1]<<17; rs[2]^=rs[0];rs[3]^=rs[1];rs[1]^=rs[2];rs[0]^=rs[3];rs[2]^=t;rs[3]=rotl(rs[3],45);return r;}
static double ru(void){return ((rnd()>>11)+0.5)*0x1.0p-53;}
static void seed(u64 s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;u64 z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;rs[i]=z^(z>>31);}}
static i64 rk(u64 m){i64 r=0;int k=0;while(m){int x=__builtin_ctzll(m);m&=m-1;k++;r+=Bn[x][k];}return r;}
static int PC[128],HI[128],PV[128];
static inline void ranks(const int8_t*d,int n,i32*R){ R[0]=0; for(int s=1;s<(1<<n);s++)R[s]=R[PV[s]]+(i32)Bn[d[HI[s]]][PC[s]]; }
static int8_t*enumk(int n,int k,i64 cnt){ int8_t*T=malloc(cnt*k); int t[8]; i64 r=0; for(int i=0;i<k;i++)t[i]=i; while(1){ for(int i=0;i<k;i++)T[r*k+i]=t[i]; r++; int i=0; while(i<k-1&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[k-1]>=n)break; } if(r!=cnt)exit(3); return T; }
static void setup(void){ for(int n=0;n<64;n++){Bn[n][0]=1;for(int k=1;k<9;k++)Bn[n][k]=n?Bn[n-1][k-1]+Bn[n-1][k]:0;} for(int s=1;s<128;s++){PC[s]=__builtin_popcount(s); int h=0; for(int i=0;i<7;i++)if(s>>i&1)h=i; HI[s]=h; PV[s]=s^(1<<h);}
  ND=Bn[VV][7]; NY=Bn[VV-1][6]; TK=enumk(VV,7,ND); Y6=enumk(VV-1,6,NY); DR=aligned_alloc(64,(ND/8+2)*64); for(i64 r=0;r<ND;r++){u64 m=0; for(int i=0;i<7;i++)m|=1ULL<<TK[r*7+i]; DR[r]=m;} for(i64 r=ND;r%8;r++)DR[r]=0; G=malloc(ND*4); AL=malloc((ND+64)*4); CR=malloc((ND+64)*8); CI=malloc((ND+64)*4); }
/* uncovered outcomes of the set without ticket `skip`: list of draws CI with masks CR of uncovered bonus numbers; returns their number */
static i64 base(const u64*T,int n,int skip){
  const __m512i all=_mm512_set1_epi64((1ULL<<VV)-1),four=_mm512_set1_epi64(4),three=_mm512_set1_epi64(3); int nt=omp_get_max_threads(); i64 off[256]={0},un=0; static u64**lr=NULL; static uint32_t**li=NULL; if(!lr){lr=calloc(256,sizeof*lr);li=calloc(256,sizeof*li);} 
  #pragma omp parallel num_threads(nt) reduction(+:un)
  { int id=omp_get_thread_num(),nn=omp_get_num_threads(); i64 a=(ND/8+1)*id/nn*8,b=(ND/8+1)*(id+1)/nn*8; if(b>ND)b=ND; i64 cap=b-a+32; if(!lr[id]){lr[id]=malloc(cap*8);li[id]=malloc(cap*4);} i64 c=0;
    for(i64 r=a;r<b;r+=8){ __m512i D=_mm512_loadu_si512(DR+r),u=_mm512_setzero_si512(); __mmask8 f=0;
      for(int i=0;i<n;i++){ if(i==skip)continue; __m512i t=_mm512_set1_epi64(T[i]),k=_mm512_popcnt_epi64(_mm512_and_si512(t,D)); f|=_mm512_cmpge_epu64_mask(k,four); u=_mm512_mask_or_epi64(u,_mm512_cmpeq_epi64_mask(k,three)|_mm512_testn_epi64_mask(k,k),u,t); }
      __mmask8 v=b-r>=8?0xff:(__mmask8)((1u<<(b-r))-1); __m512i rem=_mm512_andnot_si512(_mm512_or_si512(u,D),all); __mmask8 m=v&~f&_mm512_test_epi64_mask(rem,rem); if(!m)continue;
      _mm512_storeu_si512(lr[id]+c,_mm512_maskz_compress_epi64(m,rem)); __m256i ix=_mm256_add_epi32(_mm256_set1_epi32((int)r),_mm256_setr_epi32(0,1,2,3,4,5,6,7)); _mm256_storeu_si256((__m256i*)(li[id]+c),_mm256_maskz_compress_epi32(m,ix)); un+=_mm512_mask_reduce_add_epi64(m,_mm512_popcnt_epi64(rem)); c+=__builtin_popcount(m); }
    off[id+1]=c;
    #pragma omp barrier
    #pragma omp single
    { for(int i=0;i<nn;i++)off[i+1]+=off[i]; nC=off[nn]; }
    memcpy(CR+off[id],lr[id],c*8); memcpy(CI+off[id],li[id],c*4); }
  return un; }
/* admissible replacements for slot s: overlap <= MAXOV with the other tickets, not excluded */
static void admissible(const u64*T,int s){ static uint32_t**li=NULL; if(!li)li=calloc(256,sizeof*li); i64 off[257]={0}; const __m512i mo=_mm512_set1_epi64(MAXOV);
  #pragma omp parallel
  { int id=omp_get_thread_num(),nn=omp_get_num_threads(); i64 a=(ND/8+1)*id/nn*8,b=(ND/8+1)*(id+1)/nn*8; if(b>ND)b=ND; if(!li[id])li[id]=malloc((b-a+32)*4); i64 c=0;
    for(i64 r=a;r<b;r+=8){ __m512i D=_mm512_loadu_si512(DR+r); __mmask8 ok=b-r>=8?0xff:(__mmask8)((1u<<(b-r))-1); for(int i=0;i<NT&&ok;i++)if(i!=s)ok&=_mm512_cmple_epu64_mask(_mm512_popcnt_epi64(_mm512_and_si512(_mm512_set1_epi64(T[i]),D)),mo); while(ok){int z=__builtin_ctz(ok); ok&=ok-1; i64 q=r+z; if((W1&&W1[q]<-900)||(W3&&W3[q]<-900))continue; li[id][c++]=q;} }
    off[id+1]=c;
    #pragma omp barrier
    #pragma omp single
    { for(int i=0;i<nn;i++)off[i+1]+=off[i]; nA=off[nn]; }
    memcpy(AL+off[id],li[id],c*4); } }
/* G[t] = number of uncovered outcomes that ticket t would win, for every admissible ticket */
static void gains(void){
  static const int c4[8]={0,0,0,0,1,-4,10,-20}, c0[7]={1,-1,1,0,-3,9,-19}; static int l4[64],n4=0,l0[128],n0=0,q0[64],m0=0; if(!n4){for(int s=0;s<128;s++)if(PC[s]>=4)l4[n4++]=s; for(int s=0;s<128;s++)if(PC[s]!=3&&PC[s]<7)l0[n0++]=s; for(int s=0;s<64;s++)if(PC[s]!=3)q0[m0++]=s;}
  static i32*A[8]={0},*TB[64][7]; static i32**LL=NULL; if(!A[4]){ for(int j=4;j<=7;j++)A[j]=malloc(Bn[VV][j]*4); for(int b=0;b<VV;b++)for(int j=0;j<7;j++)if(j!=3)TB[b][j]=malloc(Bn[VV-1][j]*4); LL=calloc(256*8,sizeof(i32*)); } for(int j=4;j<=7;j++)memset(A[j],0,Bn[VV][j]*4); for(i64 i=0;i<nC;i++)A[7][CI[i]]=__builtin_popcountll(CR[i]);
  #pragma omp parallel
  { i32**L=LL+8*omp_get_thread_num(); for(int j=4;j<=6;j++){ if(!L[j])L[j]=malloc(Bn[VV][j]*4); memset(L[j],0,Bn[VV][j]*4); }
    #pragma omp for schedule(static)
    for(i64 i=0;i<nC;i++){ i32 R[128]; ranks(TK+(i64)CI[i]*7,7,R); i32 x=__builtin_popcountll(CR[i]); for(int j=0;j<n4;j++){int s=l4[j]; if(PC[s]<7)L[PC[s]][R[s]]+=x;} }
    #pragma omp critical
    for(int j=4;j<=6;j++){for(i64 q=0;q<Bn[VV][j];q++)A[j][q]+=L[j][q]; }
    #pragma omp for schedule(dynamic,1)
    for(int b=0;b<VV;b++){ const u64 bit=1ULL<<b; i32**T=TB[b]; for(int j=0;j<7;j++)if(j!=3)memset(T[j],0,Bn[VV-1][j]*4);
      for(i64 i=0;i<nC;i++)if(CR[i]&bit){ const int8_t*d=TK+(i64)CI[i]*7; int8_t e[7]; for(int z=0;z<7;z++)e[z]=d[z]-(d[z]>b); i32 R[128]; ranks(e,7,R); for(int j=0;j<n0;j++){int s=l0[j]; T[PC[s]][R[s]]++;} } }
    #pragma omp for schedule(static)
    for(i64 i=0;i<nA;i++){ const i64 r=AL[i]; const int8_t*t=TK+r*7; i32 R[128]; ranks(t,7,R); i32 x=0; for(int j=0;j<n4;j++){int s=l4[j]; x+=c4[PC[s]]*A[PC[s]][R[s]];}
      for(int z=0;z<7;z++){ int8_t y[6]; int b=t[z]; for(int k=0,m=0;k<7;k++)if(k!=z)y[m++]=t[k]-(t[k]>b); i32 Q[64]; ranks(y,6,Q); for(int j=0;j<m0;j++){int s=q0[j]; x+=c0[PC[s]]*TB[b][PC[s]][Q[s]];} } G[r]=x; } } }
static inline double pen(double x,double y){ return (W1&&x<F1?K1*(F1-x):0)+(W3&&y<F3?K3*(F3-y):0); }
/* choose the replacement for slot s: best value (Te=0) or Boltzmann sample at temperature Te; o1,o3 = weight sums of the other tickets */
static i64 choose(double o1,double o3,double Te,double*val){
  double best=-1e300; i64 bi=-1; const u64 sd=rnd();
  #pragma omp parallel
  { double lb=-1e300; i64 li=-1; u64 h=sd^(0x9e3779b97f4a7c15ULL*(omp_get_thread_num()+1));
    #pragma omp for schedule(static) nowait
    for(i64 i=0;i<nA;i++){ const i64 r=AL[i]; double v=G[r]-pen(o1+(W1?W1[r]:0),o3+(W3?W3[r]:0)),k=v; if(Te>0){ h+=0x9e3779b97f4a7c15ULL; u64 z=h; z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; z^=z>>31; if(v+40*Te<=lb)continue; k-=Te*log(-log(((z>>11)+.5)*0x1.0p-53)); } if(k>lb){lb=k;li=r;} }
    #pragma omp critical
    if(lb>best){best=lb;bi=li;} }
  *val=G[bi]-pen(o1+(W1?W1[bi]:0),o3+(W3?W3[bi]:0)); return bi; }
static int rd(const char*fn,u64*T){ FILE*f=fopen(fn,"r"); if(!f)return 0; int a[8],n=0; while(fscanf(f,"%d %d %d %d %d %d %d %d",a,a+1,a+2,a+3,a+4,a+5,a+6,a+7)==8){u64 m=0; for(int i=1;i<8;i++)m|=1ULL<<(a[i]-1); T[n++]=m;} fclose(f); return n; }
static void wr(const char*fn,const u64*T,i64 any,double x,double y,const char*sd,int cert){ char tmp[600]; snprintf(tmp,600,"%s.tmp",fn); FILE*f=fopen(tmp,"w"); for(int i=0;i<NT;i++){fprintf(f,"%d",i+1); for(int j=0;j<VV;j++)if(T[i]>>j&1)fprintf(f," %d",j+1); fprintf(f,"\n");} fclose(f); rename(tmp,fn); snprintf(tmp,600,"%s.json",fn); f=fopen(tmp,"w"); fprintf(f,"{\"method\": \"full-neighbourhood\", \"seed\": \"%s\", \"any\": %lld, \"p_any\": %.9f, \"sum_w1\": %.6f, \"sum_w3\": %.6f, \"objective\": %.3f, \"one_swap_optimal\": %s}\n",sd,(long long)any,any/(double)(ND*(VV-7)),x,y,any-pen(x,y),cert?"true":"false"); fclose(f); }
static float*rdw(const char*f){ if(!strcmp(f,"-"))return NULL; FILE*h=fopen(f,"rb"); float*w=malloc(ND*4); if(!h||fread(w,4,ND,h)!=(size_t)ND){fprintf(stderr,"weights %s\n",f);exit(1);} fclose(h); return w; }
int main(int c,char**a){ if(c<17){fprintf(stderr,"usage: lns2 seed seconds N maxov out start|- w1|- F1 K1 w3|- F3 K3 T0 T1 sweeps kick\n");return 1;} if(getenv("LOTO_V"))VV=atoi(getenv("LOTO_V")); setup(); seed(strtoull(a[1],0,10)); double secs=atof(a[2]),T0=atof(a[13]),T1=atof(a[14]); NT=atoi(a[3]); MAXOV=atoi(a[4]); const char*out=a[5]; int sweeps=atoi(a[15]),kick=atoi(a[16]);
  W1=rdw(a[7]);F1=atof(a[8]);K1=atof(a[9]);W3=rdw(a[10]);F3=atof(a[11]);K3=atof(a[12]);
  #define V1(r) (W1?W1[r]:0.0)
  #define V3(r) (W3?W3[r]:0.0)
  u64 T[64],BT[64]; int n=strcmp(a[6],"-")?rd(a[6],T):0; if(n!=NT){ n=0; long tr=0; while(n<NT){ u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(rnd()%VV); i64 q=rk(m); int ok=V1(q)>-900&&V3(q)>-900; for(int i=0;i<n&&ok;i++)if(__builtin_popcountll(T[i]&m)>MAXOV)ok=0; if(ok)T[n++]=m; else if(++tr>5000000){tr=0;n=0;} } }
  const i64 TOT=ND*(VV-7); struct timespec p,q; clock_gettime(CLOCK_MONOTONIC,&p);
  #define EL (clock_gettime(CLOCK_MONOTONIC,&q),(q.tv_sec-p.tv_sec)+1e-9*(q.tv_nsec-p.tv_nsec))
  double s1=0,s3=0; for(int i=0;i<NT;i++){s1+=V1(rk(T[i]));s3+=V3(rk(T[i]));} i64 any=TOT-base(T,NT,-1); double cur=any-pen(s1,s3),best=-1e300,b1=0,b3=0; i64 bany=0; long steps=0; printf("start any %lld w1 %.4f w3 %.4f\n",(long long)any,s1,s3); fflush(stdout);
  int phase=sweeps>0?0:1,stable=0,perm[64],pi=NT,cert=0; long total=(long)sweeps*NT; double lastp=0;
  while(1){ double el=EL; if(el>secs&&(phase==0||best>-1e299||el>2*secs))break; double Te=0; if(pi>=NT){pi=0; for(int i=0;i<NT;i++)perm[i]=i; for(int i=NT-1;i>0;i--){int j=rnd()%(i+1),x=perm[i];perm[i]=perm[j];perm[j]=x;}} int s=perm[pi++];
    if(phase==0){ double f=(double)steps/total,g=el/(secs*0.6); if(g>f)f=g; if(f>=1){phase=1;stable=0;} else Te=T0*pow(T1/T0,f); }
    i64 un=base(T,NT,s); admissible(T,s); gains(); i64 old=rk(T[s]); double o1=s1-V1(old),o3=s3-V3(old),v,vo=G[old]-pen(o1+V1(old),o3+V3(old)); i64 r=choose(o1,o3,Te,&v); if(Te==0&&v<=vo+1e-6){r=old;v=vo;}
    any=TOT-un+G[r]; s1=o1+V1(r); s3=o3+V3(r); T[s]=DR[r]; cur=any-pen(s1,s3); steps++; if(Te==0){ if(r==old)stable++; else stable=1; } else stable=0;
    if(EL-lastp>secs/12){ lastp=EL; printf("%.0fs step %ld admissible %lld T %.0f any %.6f w1 %.4f w3 %.4f obj %.0f best %.0f\n",lastp,steps,(long long)nA,Te,any/(double)TOT,s1,s3,cur,best>-1e299?best:0); fflush(stdout); }
    if(phase==1&&stable>=NT){ if(cur>best+1e-3){best=cur;bany=any;b1=s1;b3=s3;cert=1;memcpy(BT,T,sizeof T);wr(out,BT,bany,b1,b3,a[1],1); printf("%.0fs local optimum any %.7f w1 %.4f w3 %.4f obj %.0f\n",EL,any/(double)TOT,s1,s3,cur); fflush(stdout);}
      if(kick<=0)break; memcpy(T,BT,sizeof T); s1=b1; s3=b3; for(int k=0;k<kick;k++){ int z=rnd()%NT; base(T,NT,z); admissible(T,z); gains(); double vv; i64 o=rk(T[z]),rr=choose(s1-V1(o),s3-V3(o),T0*(0.5+ru()),&vv); s1+=V1(rr)-V1(o); s3+=V3(rr)-V3(o); T[z]=DR[rr]; } stable=0; pi=NT; }
  }
  if(best<-1e299){bany=any;b1=s1;b3=s3;memcpy(BT,T,sizeof T);cert=0;} i64 chk=TOT-base(BT,NT,-1); int mo=0; for(int i=0;i<NT;i++)for(int j=0;j<i;j++){int o=__builtin_popcountll(BT[i]&BT[j]); if(o>mo)mo=o;} wr(out,BT,chk,b1,b3,a[1],cert);
  printf("end %.0fs steps %ld best any %lld (%.8f) w1 %.5f w3 %.5f max overlap %d certified %d recount %s\n",EL,steps,(long long)bany,bany/(double)TOT,b1,b3,mo,cert,chk==bany?"ok":"MISMATCH"); return 0; }
