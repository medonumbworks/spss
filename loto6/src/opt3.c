// Large-neighbourhood search: take out r = 2..5 tickets, list every candidate that fits the rest, find the best refill by branch and bound, accept by simulated annealing.
// Maximise F = sum V - c*(ticket pairs with a common number), c = lam*3300; every two tickets have at most one common number.
// usage: opt3 cand2.bin n K lam seed seconds nrestart [start file]     cand2.bin as for opt2 (sorted by reduced cost).   gcc -O3 -march=native -o opt3 src/opt3.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef uint64_t u64; typedef struct{u64 m; double v,g;} cand; static cand*C; static long n; static int K; static double c0;
static u64 s[4]; static u64 rotl(u64 x,int k){return x<<k|x>>(64-k);} static u64 rnd(void){u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;} static double U(void){return (rnd()>>11)*0x1p-53;}
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static u64 used[45]; static int R[45];
static inline int ok(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; if(used[a]&m) return 0; } return 1; }
static inline void put(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; used[a]|=m&~(1ULL<<a); R[a]++; } }
static inline void del(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; used[a]&=~m; R[a]--; } }
static inline int deg(u64 m){ int d=0; while(m){ d+=R[__builtin_ctzll(m)]; m&=m-1; } return d; }
typedef struct{double w; u64 m; int i;} item; static item*L; static int nl; static int cmp(const void*a,const void*b){ double x=((item*)a)->w,y=((item*)b)->w; return x<y?1:x>y?-1:0; }
static int r,ch[8],bc[8]; static double bw; static long nodes,lim; static u64 old[8];
static void rec(int st,int d,double cur){ for(int i=st;i<nl;i++){ if(cur+L[i].w*(r-d)<=bw+1e-12||nodes>lim) return; nodes++; u64 m=L[i].m; double x=cur+L[i].w; int g=1; for(int j=0;j<d;j++){ int p=__builtin_popcountll(L[ch[j]].m&m); if(p>1){ g=0; break; } x-=c0*p; } if(!g) continue; ch[d]=i;
   if(d==r-1){ if(x>bw){ int same=0; for(int a=0;a<r;a++) for(int b=0;b<r;b++) same+=L[ch[a]].m==old[b]; if(same<r){ bw=x; memcpy(bc,ch,sizeof ch); } } } else rec(i+1,d+1,x); } }
int main(int c,char**v){ n=atol(v[2]); K=atoi(v[3]); c0=atof(v[4])*3300; u64 z=strtoull(v[5],0,10); for(int i=0;i<4;i++){ z+=0x9e3779b97f4a7c15ULL; u64 y=z; y=(y^y>>30)*0xbf58476d1ce4e5b9ULL; y=(y^y>>27)*0x94d049bb133111ebULL; s[i]=y^y>>31; }
 double T1=atof(v[6]); int nr=atoi(v[7]); C=malloc(n*sizeof(cand)); L=malloc(n*sizeof(item)); FILE*f=fopen(v[1],"rb"); if(fread(C,sizeof(cand),n,f)!=(size_t)n) return 2; fclose(f); u64 S[64],B[64]; double W[64]; double bv=-1e18; long it=0; double RB[64];
 for(int q=0;q<nr;q++){ memset(used,0,sizeof used); memset(R,0,sizeof R); double cv=0;
  for(int k=0;k<K;k++){ long b=-1; double bx=-1e18; for(long i=0;i<n;i++){ if(C[i].g+.003<=bx) break; if(!ok(C[i].m)) continue; double x=C[i].g-.0004*log(U()+1e-300); if(x>bx){ bx=x; b=i; } } if(b<0){ memset(used,0,sizeof used); memset(R,0,sizeof R); k=-1; cv=0; continue; } S[k]=C[b].m; W[k]=C[b].v; cv+=W[k]-c0*deg(C[b].m); put(C[b].m); }
  double t0=now(),tl=T1/nr,Th=.0025,Tl=.00005,cb=cv; if(cv>bv){ bv=cv; memcpy(B,S,sizeof S); }
  for(;;){ double fr=(now()-t0)/tl; if(fr>=1) break; double T=Th*pow(Tl/Th,fr); it++; r=2+(int)(rnd()%4); 
   if(rnd()&1){ for(int i=0;i<r;i++){ int j=i+rnd()%(K-i); u64 x=S[i]; S[i]=S[j]; S[j]=x; double y=W[i]; W[i]=W[j]; W[j]=y; } }
   else { int a=rnd()%45; int k=0; for(int i=0;i<K&&k<r;i++) if(S[i]>>a&1){ u64 x=S[k]; S[k]=S[i]; S[i]=x; double y=W[k]; W[k]=W[i]; W[i]=y; k++; } for(;k<r;k++){ int j=k+rnd()%(K-k); u64 x=S[k]; S[k]=S[j]; S[j]=x; double y=W[k]; W[k]=W[j]; W[j]=y; } }     // tickets that share a number
   double out=0; for(int i=0;i<r;i++) del(S[i]); for(int i=0;i<r;i++){ out+=W[i]-c0*deg(S[i]); for(int j=0;j<i;j++) out-=c0*__builtin_popcountll(S[i]&S[j]); old[i]=S[i]; }
   nl=0; for(long i=0;i<n;i++) if(ok(C[i].m)){ L[nl].m=C[i].m; L[nl].w=C[i].v-c0*deg(C[i].m); L[nl++].i=i; } qsort(L,nl,sizeof(item),cmp);
   double target=out+T*log(U()+1e-300); bw=target; nodes=0; lim=300000; bc[0]=-1; rec(0,0,0);
   if(bc[0]>=0){ for(int i=0;i<r;i++){ S[i]=L[bc[i]].m; W[i]=C[L[bc[i]].i].v; } cv+=bw-out; } for(int i=0;i<r;i++) put(S[i]);
   if(cv>cb) cb=cv; if(cv>bv+1e-12){ bv=cv; memcpy(B,S,sizeof S); } } if(q<64) RB[q]=cb; }
 for(int i=0;i<K;i++) for(int j=0;j<i;j++) if(__builtin_popcountll(B[i]&B[j])>1){ fprintf(stderr,"overlap error\n"); return 9; }
 double sv=0; long pr=0; memset(R,0,sizeof R); memset(used,0,sizeof used); for(int j=0;j<K;j++){ for(long i=0;i<n;i++) if(C[i].m==B[j]){ sv+=C[i].v; break; } put(B[j]); } for(int a=0;a<45;a++) pr+=R[a]*(R[a]-1)/2; if(fabs(sv-c0*pr-bv)>1e-7){ fprintf(stderr,"value error %f %f\n",sv-c0*pr,bv); return 8; }
 printf("{\"seed\":%s,\"lam\":%s,\"F\":%.8f,\"sumV\":%.8f,\"pairs\":%ld,\"iter\":%ld,\"restarts\":[",v[5],v[4],bv,sv,pr,it); for(int q=0;q<nr&&q<64;q++) printf("%s%.6f",q?",":"",RB[q]); printf("],\"tickets\":["); for(int j=0;j<K;j++){ printf("%s[",j?",":""); u64 m=B[j]; int a=0; while(m){ printf("%s%d",a++?",":"",__builtin_ctzll(m)+1); m&=m-1; } printf("]"); } printf("]}\n"); return 0; }
