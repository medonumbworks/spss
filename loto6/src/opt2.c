// Guided ruin and recreate: K tickets, pairwise at most one common number, maximise F = sum V - lam*3300*(ticket pairs with a common number).
// Refill order follows the reduced cost g of the linear programme (dual prices of number pairs and numbers), acceptance uses the true F.
// usage: opt2 cand2.bin n K lam seed seconds nrestart     cand2.bin: n x (uint64 mask, double V, double g) sorted by g descending.   gcc -O3 -march=native -o opt2 src/opt2.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef uint64_t u64; typedef struct{u64 m; double v,g;} cand; static cand*C; static long n; static int K; static double lam;
static u64 s[4]; static u64 rotl(u64 x,int k){return x<<k|x>>(64-k);} static u64 rnd(void){u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;} static double U(void){return (rnd()>>11)*0x1p-53;}
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static u64 used[45]; static int R[45];
static inline int ok(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; if(used[a]&m) return 0; } return 1; }
static inline void put(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; used[a]|=m&~(1ULL<<a); R[a]++; } }
static inline void del(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; used[a]&=~m; R[a]--; } }
static double val(const int*S){ double f=0; long p=0; for(int i=0;i<K;i++) f+=C[S[i]].v; for(int a=0;a<45;a++) p+=R[a]*(R[a]-1)/2; return f-lam*3300.*p; }
static int best(double noise){ int b=-1; double bv=-1e18; for(long i=0;i<n;i++){ double g=C[i].g; if(g+noise*5<=bv) break; if(!ok(C[i].m)) continue; double x=g+(noise>0?-noise*log(U()+1e-300):0); if(x>bv){ bv=x; b=i; } } return b; }
int main(int c,char**v){ n=atol(v[2]); K=atoi(v[3]); lam=atof(v[4]); u64 z=strtoull(v[5],0,10); for(int i=0;i<4;i++){ z+=0x9e3779b97f4a7c15ULL; u64 y=z; y=(y^y>>30)*0xbf58476d1ce4e5b9ULL; y=(y^y>>27)*0x94d049bb133111ebULL; s[i]=y^y>>31; }
 double T1=atof(v[6]); int nr=c>7?atoi(v[7]):1; C=malloc(n*sizeof(cand)); FILE*f=fopen(v[1],"rb"); if(fread(C,sizeof(cand),n,f)!=(size_t)n) return 2; fclose(f); int S[64],B[64],W[64]; double bv=-1e18; long it=0; int hits=0;
 for(int q=0;q<nr;q++){ memset(used,0,sizeof used); memset(R,0,sizeof R); for(int k=0;k<K;k++){ int b=best(.0004); if(b<0){ memset(used,0,sizeof used); memset(R,0,sizeof R); k=-1; continue; } S[k]=b; put(C[b].m); }
  double cv=val(S),t0=now(),Th=.004,Tl=.00004,T=Th; double tl=T1/nr; double cb=cv; if(cv>bv){ bv=cv; memcpy(B,S,sizeof S); }
  for(long j0=0;;j0++){ if((j0&15)==0){ double fr=(now()-t0)/tl; if(fr>=1) break; T=Th*pow(Tl/Th,fr); } it++; int r=1+(int)(rnd()%7);
   for(int i=0;i<r;i++){ int j=i+rnd()%(K-i); int x=S[i]; S[i]=S[j]; S[j]=x; del(C[S[i]].m); }
   memcpy(W,S,sizeof S); int i,good=1;       // saved after the shuffle: the first r are the removed ones
 double ns=.00002+.0008*U()*U(); for(i=0;i<r;i++){ int b=best(ns); if(b<0){ good=0; break; } S[i]=b; put(C[b].m); }
   double nv=good?val(S):-1e18; if(good&&(nv>=cv||U()<exp((nv-cv)/T))){ cv=nv; if(cv>cb) cb=cv; if(cv>bv+1e-12){ bv=cv; memcpy(B,S,sizeof S); } }
   else { for(int j=0;j<i;j++) del(C[S[j]].m); memcpy(S,W,sizeof S); for(int j=0;j<r;j++) put(C[S[j]].m); } } if(fabs(cb-bv)<1e-9) hits++; }
 for(int i=0;i<K;i++) for(int j=0;j<i;j++) if(__builtin_popcountll(C[B[i]].m&C[B[j]].m)>1){ fprintf(stderr,"overlap error\n"); return 9; }
 double sv=0; long pr=0; memset(R,0,sizeof R); memset(used,0,sizeof used); for(int j=0;j<K;j++){ sv+=C[B[j]].v; put(C[B[j]].m); } for(int a=0;a<45;a++) pr+=R[a]*(R[a]-1)/2;
 printf("{\"seed\":%s,\"lam\":%g,\"F\":%.8f,\"sumV\":%.8f,\"pairs\":%ld,\"iter\":%ld,\"tickets\":[",v[5],lam,bv,sv,pr,it); for(int j=0;j<K;j++){ printf("%s[",j?",":""); u64 m=C[B[j]].m; int a=0; while(m){ printf("%s%d",a++?",":"",__builtin_ctzll(m)+1); m&=m-1; } printf("]"); } printf("]}\n"); return 0; }
