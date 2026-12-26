/* opt.c - annealing for sets of N tickets (7 of V, bonus from the rest): exact P(any prize) plus additive ticket values with floors.
 *   maximise  any(X) - K1*max(0, F1 - sum w1) - K3*max(0, F3 - sum w3)      any(X) = exact number of winning outcomes (of C(V,7)*(V-7))
 *   subject to pairwise intersections <= maxov and ticket not on the exclusion list.
 * One slot at a time: base (other N-1 tickets) once, then a batch of candidates in one cache-friendly pass; every value is exact.
 * usage: opt seed seconds T0 T1 N maxov out start|- w1file F1 K1 w3file F3 K3 exclfile|-      (w files: float32[C(V,7)] in colex order, or "-")
 * Restartable: writes the best set to `out` regularly; pass it as start.   LOTO_V changes V (tiny test lottery).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
typedef uint64_t u64; typedef int64_t i64;
static int VV=35,NT,MAXOV; static u64*DR; static i64 ND; static i64 Bn[64][9];
static u64 rs[4]; static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
static u64 rnd(void){u64 r=rotl(rs[1]*5,7)*9,t=rs[1]<<17; rs[2]^=rs[0];rs[3]^=rs[1];rs[1]^=rs[2];rs[0]^=rs[3];rs[2]^=t;rs[3]=rotl(rs[3],45);return r;}
static double ru(void){return (rnd()>>11)*0x1.0p-53;}
static void seed(u64 s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;u64 z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;rs[i]=z^(z>>31);}}
static i64 rk(u64 m){i64 r=0;int k=0;while(m){int x=__builtin_ctzll(m);m&=m-1;k++;r+=Bn[x][k];}return r;}
static void setup(void){ for(int n=0;n<64;n++){Bn[n][0]=1;for(int k=1;k<9;k++)Bn[n][k]=n?Bn[n-1][k-1]+Bn[n-1][k]:0;} ND=Bn[VV][7]; DR=aligned_alloc(64,(ND/8+2)*64); int t[7]; for(int i=0;i<7;i++)t[i]=i; i64 r=0; while(1){u64 m=0; for(int i=0;i<7;i++)m|=1ULL<<t[i]; DR[r++]=m; int i=0; while(i<6&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[6]>=VV)break;} while(r%8)DR[r++]=~0ULL; }
static u64*CD,*CR; static i64 nC;      /* compressed: draws with uncovered bonus numbers, mask of uncovered bonus numbers */
static i64 base(const u64*T,int n,int skip){ /* returns uncovered outcomes */
  const __m512i all=_mm512_set1_epi64((1ULL<<VV)-1),four=_mm512_set1_epi64(4),three=_mm512_set1_epi64(3); i64 c=0,un=0;
  for(i64 r=0;r<ND;r+=8){ __m512i D=_mm512_load_si512(DR+r),u=_mm512_setzero_si512(); __mmask8 f=0;
    for(int i=0;i<n;i++){ if(i==skip)continue; __m512i t=_mm512_set1_epi64(T[i]),k=_mm512_popcnt_epi64(_mm512_and_si512(t,D)); f|=_mm512_cmpge_epu64_mask(k,four); u=_mm512_mask_or_epi64(u,_mm512_cmpeq_epi64_mask(k,three)|_mm512_testn_epi64_mask(k,k),u,t); }
    __mmask8 v=ND-r>=8?0xff:(__mmask8)((1u<<(ND-r))-1); __m512i rem=_mm512_andnot_si512(_mm512_or_si512(u,D),all); __mmask8 m=v&~f&_mm512_test_epi64_mask(rem,rem);
    _mm512_storeu_si512(CD+c,_mm512_maskz_compress_epi64(m,D)); _mm512_storeu_si512(CR+c,_mm512_maskz_compress_epi64(m,rem)); un+=_mm512_mask_reduce_add_epi64(m,_mm512_popcnt_epi64(rem)); c+=__builtin_popcount(m); }
  nC=c; for(int i=0;i<16;i++){CD[c+i]=0;CR[c+i]=0;} return un; }
#define KB 24
static void gains(const u64*t,int K,i64*g){ memset(g,0,K*sizeof(i64)); const __m512i four=_mm512_set1_epi64(4),three=_mm512_set1_epi64(3); const i64 BL=2048;
  for(i64 s=0;s<nC;s+=BL){ i64 e=s+BL<nC?s+BL:nC; for(int j=0;j<K;j++){ __m512i T=_mm512_set1_epi64(t[j]),a=_mm512_setzero_si512(); for(i64 r=s;r<e;r+=8){ __m512i D=_mm512_loadu_si512(CD+r),R=_mm512_loadu_si512(CR+r),k=_mm512_popcnt_epi64(_mm512_and_si512(T,D)); __mmask8 f=_mm512_cmpge_epu64_mask(k,four),m=_mm512_cmpeq_epi64_mask(k,three)|_mm512_testn_epi64_mask(k,k);
        __m512i x=_mm512_maskz_and_epi64(m,R,T); x=_mm512_mask_mov_epi64(x,f,R); if(e-r<8)x=_mm512_maskz_mov_epi64((__mmask8)((1u<<(e-r))-1),x); a=_mm512_add_epi64(a,_mm512_popcnt_epi64(x)); } g[j]+=_mm512_reduce_add_epi64(a); } } }
static float*rdw(const char*f){ if(!strcmp(f,"-"))return NULL; FILE*h=fopen(f,"rb"); if(!h){perror(f);exit(1);} float*w=malloc(ND*4); if(fread(w,4,ND,h)!=(size_t)ND){fprintf(stderr,"short file %s\n",f);exit(1);} fclose(h); return w; }
static int rd(const char*fn,u64*T){ FILE*f=fopen(fn,"r"); if(!f)return 0; int a[8],n=0; while(fscanf(f,"%d %d %d %d %d %d %d %d",a,a+1,a+2,a+3,a+4,a+5,a+6,a+7)==8){u64 m=0; for(int i=1;i<8;i++)m|=1ULL<<(a[i]-1); T[n++]=m;} fclose(f); return n; }
static void wr(const char*fn,const u64*T,int n,i64 any,double s1,double s3,const char*sd){ char tmp[600]; snprintf(tmp,600,"%s.tmp",fn); FILE*f=fopen(tmp,"w"); for(int i=0;i<n;i++){fprintf(f,"%d",i+1); for(int j=0;j<VV;j++)if(T[i]>>j&1)fprintf(f," %d",j+1); fprintf(f,"\n");} fclose(f); rename(tmp,fn); snprintf(tmp,600,"%s.json",fn); f=fopen(tmp,"w"); fprintf(f,"{\"seed\": \"%s\", \"any\": %lld, \"p_any\": %.9f, \"sum_w1\": %.9g, \"sum_w3\": %.9g}\n",sd,(long long)any,any/(double)(ND*(VV-7)),s1,s3); fclose(f); }
int main(int c,char**a){ if(c<16){fprintf(stderr,"usage\n");return 1;} if(getenv("LOTO_V"))VV=atoi(getenv("LOTO_V")); setup(); seed(strtoull(a[1],0,10)); double secs=atof(a[2]),T0=atof(a[3]),T1=atof(a[4]); NT=atoi(a[5]); MAXOV=atoi(a[6]); const char*out=a[7];
  float*w1=rdw(a[9]),*w3=rdw(a[12]); double F1=atof(a[10]),K1=atof(a[11]),F3=atof(a[13]),K3=atof(a[14]); unsigned char*ex=NULL; if(strcmp(a[15],"-")){ex=malloc(ND); FILE*h=fopen(a[15],"rb"); if(!h||fread(ex,1,ND,h)!=(size_t)ND)return 1; fclose(h);}
  CD=aligned_alloc(64,(ND/8+4)*64); CR=aligned_alloc(64,(ND/8+4)*64); u64 T[64]; int n=strcmp(a[8],"-")?rd(a[8],T):0;
  if(n!=NT){ n=0; long tr=0; while(n<NT){ u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(rnd()%VV); int ok=!(ex&&ex[rk(m)]); for(int i=0;i<n&&ok;i++)if(__builtin_popcountll(T[i]&m)>MAXOV)ok=0; if(ok)T[n++]=m; else if(++tr>5000000){tr=0;n=0;} } }
  double W1[64]={0},W3[64]={0},s1=0,s3=0; for(int i=0;i<NT;i++){i64 r=rk(T[i]); if(w1)W1[i]=w1[r]; if(w3)W3[i]=w3[r]; s1+=W1[i]; s3+=W3[i];}
  const i64 TOT=ND*(VV-7); i64 any=TOT-base(T,NT,-1); 
  #define OBJ(A,x,y) ((double)(A)-(w1&&(x)<F1?K1*(F1-(x)):0)-(w3&&(y)<F3?K3*(F3-(y)):0))
  double cur=OBJ(any,s1,s3),best=cur; u64 BT[64]; memcpy(BT,T,sizeof T); i64 bany=any; double b1=s1,b3=s3; struct timespec p,q; clock_gettime(CLOCK_MONOTONIC,&p); double el=0,np=secs/6; long ev=0,ac=0; printf("start any %lld obj %.0f\n",(long long)any,cur); fflush(stdout);
  while(el<secs){ int s=rnd()%NT; i64 un=base(T,NT,s),g[KB]; u64 t[KB]; double x1[KB],x3[KB]; int K=0; for(int tries=0;K<KB&&tries<4000;tries++){ u64 m=T[s]; double z=ru(); int ch=z<.75?1:z<.95?2:z<.99?3:7; if(ch==7){m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(rnd()%VV);} else for(int i=0;i<ch;i++){int x,y; do x=rnd()%VV; while(!(m>>x&1)); do y=rnd()%VV; while(m>>y&1); m^=(1ULL<<x)|(1ULL<<y);} if(m==T[s])continue; i64 r=rk(m); if(ex&&ex[r])continue; int ok=1; for(int i=0;i<NT;i++)if(i!=s&&__builtin_popcountll(T[i]&m)>MAXOV){ok=0;break;} if(!ok)continue; x1[K]=w1?w1[r]:0; x3[K]=w3?w3[r]:0; t[K++]=m; }
    if(K)gains(t,K,g); clock_gettime(CLOCK_MONOTONIC,&q); el=(q.tv_sec-p.tv_sec)+1e-9*(q.tv_nsec-p.tv_nsec); double te=T0*pow(T1/T0,el<secs?el/secs:1);
    for(int j=0;j<K;j++){ i64 na=TOT-un+g[j]; double n1=s1-W1[s]+x1[j],n3=s3-W3[s]+x3[j],v=OBJ(na,n1,n3); ev++; if(v>=cur||ru()<exp((v-cur)/te)){ T[s]=t[j]; s1=n1;s3=n3;W1[s]=x1[j];W3[s]=x3[j]; any=na; cur=v; ac++; if(v>best){best=v;bany=any;b1=s1;b3=s3;memcpy(BT,T,sizeof T);} } }
    if(el>np){ printf("%.0fs evals %ld acc %ld any %lld (%.6f) w1 %.6g w3 %.6g | best obj %.0f any %.6f w1 %.6g w3 %.6g\n",el,ev,ac,(long long)any,any/(double)TOT,s1,s3,best,bany/(double)TOT,b1,b3); fflush(stdout); wr(out,BT,NT,bany,b1,b3,a[1]); np+=secs/6; } }
  /* final check from scratch */ i64 chk=TOT-base(BT,NT,-1); wr(out,BT,NT,chk,b1,b3,a[1]); printf("end evals %ld best any %lld (%.8f) check %s w1 %.8g w3 %.8g\n",ev,(long long)bany,bany/(double)TOT,chk==bany?"ok":"MISMATCH",b1,b3); return 0; }
