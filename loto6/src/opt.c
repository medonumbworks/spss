// Search for K tickets, pairwise at most one common number, maximising  sum V_t + lam * covered,
// covered = number of draws in which at least one ticket has 3 or more hits (exact, via a counter per draw, 8,145,060 bytes).
// Phase 1 (ruin and recreate with simulated annealing) uses the pair approximation of covered; phase 2 (polish) uses the exact count.
// usage: opt cand.bin ncand K lam seed seconds_phase1 seconds_phase2 [start.txt]     cand.bin: ncand x (uint64 mask, double V), sorted by V descending
// gcc -O3 -march=native -o opt src/opt.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifndef NUM
#define NUM 45       // numbers in the drum
#define PICK 6       // numbers on a ticket
#define WIN 3        // hits needed for the lowest prize
#endif
typedef uint64_t u64; typedef struct{u64 m; double v;} cand; static cand*C; static long n; static int K; static double lam; static long ND,PT; static double P0c,P1c; static int CB[NUM+1][PICK+1];   // draws, winning draws per ticket, draws shared by a pair with 0 / 1 common numbers
static u64 s[4]; static u64 rotl(u64 x,int k){return x<<k|x>>(64-k);} static u64 rnd(void){u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;} static double U(void){return (rnd()>>11)*0x1p-53;}
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static u64 used[NUM]; static int R[NUM];           // used[a]: partners of number a already used in a common ticket
static inline int ok(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; if(used[a]&m) return 0; } return 1; }
static inline void put(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; used[a]|=m&~(1ULL<<a); R[a]++; } }
static inline void del(u64 m){ u64 x=m; while(x){ int a=__builtin_ctzll(x); x&=x-1; used[a]&=~m; R[a]--; } }
static inline int deg(u64 m){ int d=0; while(m){ d+=R[__builtin_ctzll(m)]; m&=m-1; } return d; }
static double val(const int*S,int k){ double f=0; for(int i=0;i<k;i++) f+=C[S[i]].v; long p=0; int r[NUM]={0}; for(int i=0;i<k;i++){ u64 m=C[S[i]].m; while(m){ r[__builtin_ctzll(m)]++; m&=m-1; } } for(int a=0;a<NUM;a++) p+=r[a]*(r[a]-1)/2; return f-lam*(P1c-P0c)*p; }
// best compatible candidate by V - lam*3300*deg + noise
static int best(double noise,long lim){ int b=-1; double bv=-1e18; double c=lam*(P1c-P0c); for(long i=0;i<lim;i++){ double v=C[i].v; if(v+noise*6<=bv) break; if(!ok(C[i].m)) continue; double x=v-c*deg(C[i].m)+(noise>0?-noise*log(U()+1e-300)*.5:0); if(x>bv){ bv=x; b=i; } } return b; }
static uint8_t*cnt;
static int hits(u64 m,int*out){ int t[PICK],o[NUM],a=0,b=0; for(int i=0;i<NUM;i++) if(m>>i&1) t[a++]=i; else o[b++]=i; int q=0;
 for(int sub=0;sub<1<<PICK;sub++){ int h=__builtin_popcount(sub); if(h<WIN) continue; u64 base=0; for(int i=0;i<PICK;i++) if(sub>>i&1) base|=1ULL<<t[i]; int nd=PICK-h; int ix[PICK]; for(int i=0;i<PICK;i++) ix[i]=i;
  for(;;){ u64 D=base; for(int i=0;i<nd;i++) D|=1ULL<<o[ix[i]]; int r=0,j=1; while(D){ r+=CB[__builtin_ctzll(D)][j++]; D&=D-1; } out[q++]=r; int i=nd-1; while(i>=0&&ix[i]==b-nd+i) i--; if(i<0) break; ix[i]++; for(int k=i+1;k<nd;k++) ix[k]=ix[k-1]+1; } } return q; }
static long gain(const int*L,int q){ long g=0; for(int i=0;i<q;i++) g+=cnt[L[i]]==0; return g; }
int main(int c,char**v){ for(int x=0;x<=NUM;x++) for(int k=0;k<=PICK;k++){ double q=1; for(int i=0;i<k;i++) q=q*(x-i)/(i+1); CB[x][k]=(int)(q+.5); } ND=CB[NUM][PICK];
 { u64 A=(1ULL<<PICK)-1,B0=A<<PICK,B1=A<<(PICK-1); int*X=malloc(ND*sizeof(int)),*Y=malloc(ND*sizeof(int)); char*z=calloc(ND,1); PT=hits(A,X); for(long i=0;i<PT;i++) z[X[i]]=1; int q=hits(B0,Y); for(int i=0;i<q;i++) P0c+=z[Y[i]]; q=hits(B1,Y); for(int i=0;i<q;i++) P1c+=z[Y[i]]; free(X); free(Y); free(z); }
 n=atol(v[2]); K=atoi(v[3]); lam=atof(v[4]); u64 z=strtoull(v[5],0,10); for(int i=0;i<4;i++){ z+=0x9e3779b97f4a7c15ULL; u64 y=z; y=(y^y>>30)*0xbf58476d1ce4e5b9ULL; y=(y^y>>27)*0x94d049bb133111ebULL; s[i]=y^y>>31; }
 double T1=atof(v[6]),T2=atof(v[7]); C=malloc(n*sizeof(cand)); FILE*f=fopen(v[1],"rb"); if(fread(C,sizeof(cand),n,f)!=(size_t)n) return 2; fclose(f);
 int S[64],B[64],W[64]; double bv=-1e18,cv; int k=0;
 if(c>8){ f=fopen(v[8],"r"); int a[PICK]; for(;k<K;){ int g=0; while(g<PICK&&fscanf(f,"%d",a+g)==1) g++; if(g<PICK) break; u64 m=0; for(int i=0;i<PICK;i++) m|=1ULL<<(a[i]-1); long i=0; while(i<n&&C[i].m!=m) i++; if(i==n||!ok(m)) return 5; put(m); S[k++]=i; } fclose(f); }
 double sd=C[0].v-C[n/20].v; for(;k<K;k++){ int b=best(sd*.3,n); if(b<0){ fprintf(stderr,"stuck\n"); memset(used,0,sizeof used); memset(R,0,sizeof R); k=-1; continue; } S[k]=b; put(C[b].m); }
 cv=val(S,K); bv=cv; memcpy(B,S,sizeof S); double t0=now(); long it=0; double Th=sd*.15,Tl=sd*.0015;
 while(now()-t0<T1){ double fr=(now()-t0)/T1,T=Th*pow(Tl/Th,fr); for(int rep=0;rep<20;rep++){ it++; memcpy(W,S,sizeof S); int r=1+(int)(rnd()%5); if(r>K) r=K; 
   for(int i=0;i<r;i++){ int j=i+rnd()%(K-i); int x=S[i]; S[i]=S[j]; S[j]=x; del(C[S[i]].m); }
   int good=1,i; for(i=0;i<r;i++){ int b=best(T*(.3+U()),n); if(b<0){ good=0; break; } S[i]=b; put(C[b].m); }
   double nv=good?val(S,K):-1e18; if(good&&(nv>=cv||U()<exp((nv-cv)/T))){ cv=nv; if(cv>bv+1e-12){ bv=cv; memcpy(B,S,sizeof S); } }
   else { for(int j=0;j<i;j++) del(C[S[j]].m); for(int j=r;j<K;j++) del(C[S[j]].m); memcpy(S,W,sizeof S); for(int j=0;j<K;j++) put(C[S[j]].m); } } }
 // phase 2: exact coverage. Ruin and recreate with 1..3 tickets; every refill takes the best compatible candidate by the exact count
 // (pair approximation is a lower bound of the exact gain; candidates below the current best by more than mg draws are skipped)
 cnt=calloc(ND,1); int*L=malloc(ND*sizeof(int)),*M=malloc(ND*sizeof(int)); memset(used,0,sizeof used); memset(R,0,sizeof R); memcpy(S,B,sizeof S); for(int j=0;j<K;j++){ put(C[S[j]].m); int q=hits(C[S[j]].m,L); for(int i=0;i<q;i++) cnt[L[i]]++; }
 double mg=lam*(getenv("MG")?atof(getenv("MG")):2500.),c0=lam*(P1c-P0c); long tried=0,moves=0; int j1=0,clean=0; t0=now(); long cov0=0; for(long i=0;i<ND;i++) cov0+=cnt[i]>0; double ex=lam*cov0; for(int j=0;j<K;j++) ex+=C[S[j]].v;
 while(now()-t0<T2){ int r=clean<K?1:2+(int)(rnd()%2); if(r>K) r=K; memcpy(W,S,sizeof S); if(r==1){ int x=S[0]; S[0]=S[j1]; S[j1]=x; j1=(j1+1)%K; } else for(int i=0;i<r;i++){ int j=i+rnd()%(K-i); int x=S[i]; S[i]=S[j]; S[j]=x; }
   int O[8]; double nv=ex; for(int i=0;i<r;i++){ O[i]=S[i]; int q=hits(C[S[i]].m,L); long g=0; for(int k2=0;k2<q;k2++) g+=--cnt[L[k2]]==0; nv-=C[S[i]].v+lam*g; del(C[S[i]].m); }
   for(int i=0;i<r;i++){ double cur=-1e18; int b=-1; double ns=r>1&&i<r-1?lam*300.:0; for(long z2=0;z2<n;z2++){ if(C[z2].v+lam*PT+ns*4<=cur) break; if(!ok(C[z2].m)) continue; double ap=C[z2].v+lam*(PT-P0c*(K-r+i))-c0*deg(C[z2].m); if(ap+mg<=cur) continue; tried++; int q2=hits(C[z2].m,M); double x=C[z2].v+lam*gain(M,q2); double y=x+(ns>0?ns*U()*4:0); if(y>cur){ cur=y; b=z2; } }
     if(b<0){ nv=-1e18; S[i]=O[i]; for(int k2=i;k2<r;k2++) S[k2]=-1; break; } S[i]=b; int q=hits(C[b].m,L); long g=0; for(int k2=0;k2<q;k2++) g+=cnt[L[k2]]++==0; nv+=C[b].v+lam*g; put(C[b].m); }
   moves++; if(nv>ex+1e-11){ ex=nv; clean=0; } else { clean++; if(nv<ex-1e-11||nv<-1e17){ for(int i=0;i<r;i++) if(S[i]>=0){ int q=hits(C[S[i]].m,L); for(int k2=0;k2<q;k2++) cnt[L[k2]]--; del(C[S[i]].m); } for(int i=0;i<r;i++){ S[i]=O[i]; int q=hits(C[O[i]].m,L); for(int k2=0;k2<q;k2++) cnt[L[k2]]++; put(C[O[i]].m); } } } }
 int imp=clean<K;
 long cov=0; for(long i=0;i<ND;i++) cov+=cnt[i]>0; double sv=0; long pr=0; for(int j=0;j<K;j++) sv+=C[S[j]].v; for(int a=0;a<NUM;a++) pr+=R[a]*(R[a]-1)/2; int nn=0; for(int a=0;a<NUM;a++) nn+=R[a]>0;
 printf("{\"seed\":%s,\"lam\":%g,\"sumV\":%.8f,\"covered\":%ld,\"pairs\":%ld,\"numbers\":%d,\"obj\":%.8f,\"iter\":%ld,\"tried\":%ld,\"moves\":%ld,\"polished\":%d,\"tickets\":[",v[5],lam,sv,cov,pr,nn,sv+lam*cov,it,tried,moves,!imp);
 for(int j=0;j<K;j++){ printf("%s[",j?",":""); u64 m=C[S[j]].m; int a=0; while(m){ printf("%s%d",a++?",":"",__builtin_ctzll(m)+1); m&=m-1; } printf("]"); } printf("]}\n"); return 0; }
