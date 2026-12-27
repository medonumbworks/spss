// Fast simulated annealing over K tickets with a full value table: moves = swap two numbers in ALL tickets (keeps the structure of a design), change one number of a ticket, exchange numbers between two tickets.
// Pairs of numbers used twice are allowed during the search at a price beta that grows; only sets with every pair used at most once are recorded.
// F = sum V - lam*3300*(ticket pairs with a common number).   usage: sa V.f32 K lam seed seconds restarts [start.txt]
// gcc -O3 -march=native -o sa src/sa.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#ifndef N
#define N 45        // numbers in the drum
#define PK 6        // numbers on a ticket
#define PC 3300.    // extra shared winning draws of two tickets with one common number
#endif
typedef uint64_t u64; static u64 s[4]; static u64 rotl(u64 x,int k){return x<<k|x>>(64-k);} static u64 rnd(void){u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;} static double U(void){return (rnd()>>11)*0x1p-53;}
static inline int ri(int n){ return (int)(((rnd()>>32)*(u64)n)>>32); }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static float*V; static int CB[N+1][PK+1],K; static double c0,val[64]; static u64 M[64]; static int R[N],mult[N][N]; static long viol,prs; 
static inline double tv(u64 m){ int r=0,j=1; while(m){ r+=CB[__builtin_ctzll(m)][j++]; m&=m-1; } return V[r]<-1e8?0:V[r]; }
static void init(void){ memset(R,0,sizeof R); memset(mult,0,sizeof mult); viol=prs=0; for(int t=0;t<K;t++){ val[t]=tv(M[t]); int x[PK],n=0; u64 m=M[t]; while(m){ x[n++]=__builtin_ctzll(m); m&=m-1; } for(int i=0;i<PK;i++){ prs+=R[x[i]]++; for(int j=0;j<i;j++){ if(mult[x[i]][x[j]]++) viol++; mult[x[j]][x[i]]++; } } } }
// take number a out of ticket t / put it in; returns nothing, updates R, mult, viol, prs
static inline void rem(int t,int a){ M[t]&=~(1ULL<<a); prs-=--R[a]; u64 m=M[t]; while(m){ int b=__builtin_ctzll(m); m&=m-1; if(--mult[a][b]) viol--; mult[b][a]--; } }
static inline void ins(int t,int a){ u64 m=M[t]; while(m){ int b=__builtin_ctzll(m); m&=m-1; if(mult[a][b]++) viol++; mult[b][a]++; } M[t]|=1ULL<<a; prs+=R[a]++; }
int main(int c,char**v){ for(int x=0;x<=N;x++) for(int k=0;k<=PK;k++){ double q=1; for(int i=0;i<k;i++) q=q*(x-i)/(i+1); CB[x][k]=(int)(q+.5); } long ND=CB[N][PK]; V=malloc(ND*4); FILE*f=fopen(v[1],"rb"); if(fread(V,4,ND,f)!=(size_t)ND) return 2; fclose(f); K=atoi(v[2]); c0=atof(v[3])*PC; u64 z=strtoull(v[4],0,10); for(int i=0;i<4;i++){ z+=0x9e3779b97f4a7c15ULL; u64 y=z; y=(y^y>>30)*0xbf58476d1ce4e5b9ULL; y=(y^y>>27)*0x94d049bb133111ebULL; s[i]=y^y>>31; } double T1=atof(v[5]); int nr=atoi(v[6]);
 double best=-1e18,RB[256]; u64 BM[64]; long it=0,bp=0; double bs=0; u64 ST[64]; int st=0; if(c>7){ f=fopen(v[7],"r"); int a[6]; while(st<K&&fscanf(f,"%d%d%d%d%d%d",a,a+1,a+2,a+3,a+4,a+5)==6){ ST[st]=0; for(int i=0;i<6;i++) ST[st]|=1ULL<<(a[i]-1); st++; } fclose(f); }
 for(int q=0;q<nr;q++){ if(st==K) memcpy(M,ST,sizeof M); else for(int t=0;t<K;t++){ M[t]=0; while(__builtin_popcountll(M[t])<PK) M[t]|=1ULL<<ri(N); } init(); double sv=0; for(int t=0;t<K;t++) sv+=val[t]; double Th=st==K?.003:.012,Tl=.00012,T=Th,be=.003,rb=-1e18,t0=now();
  double cur=sv-c0*prs-be*viol; for(long k=0;;k++){ if((k&1023)==0){ double fr=(now()-t0)/(T1/nr); if(fr>=1) break; T=Th*pow(Tl/Th,fr); be=.003*pow(20,fr); cur=sv-c0*prs-be*viol; } it++; int mv=ri(8);
   if(mv<3){ int a=ri(N),b=ri(N); if(a==b) continue; u64 ab=1ULL<<a|1ULL<<b; double d=0,nv[64]; int n=0,ix[64]; for(int t=0;t<K;t++){ u64 x=M[t]&ab; if(x&&x!=ab){ ix[n]=t; nv[n]=tv(M[t]^ab); d+=nv[n]-val[t]; n++; } } if(!n) continue;
     if(d>=0||U()<exp(d/T)){ for(int i=0;i<n;i++){ int t=ix[i]; M[t]^=ab; val[t]=nv[i]; } int x=R[a]; R[a]=R[b]; R[b]=x; int ab1=mult[a][b]; for(int j=0;j<N;j++){ int y=mult[a][j]; mult[a][j]=mult[b][j]; mult[b][j]=y; } for(int j=0;j<N;j++){ int y=mult[j][a]; mult[j][a]=mult[j][b]; mult[j][b]=y; } mult[a][a]=mult[b][b]=0; mult[a][b]=mult[b][a]=ab1; sv+=d; cur+=d; } }
   else if(mv<6){ int t=ri(K),b=ri(N); if(M[t]>>b&1) continue; int j=ri(PK); u64 m=M[t]; while(j--) m&=m-1; int a=__builtin_ctzll(m); rem(t,a); ins(t,b); double w=tv(M[t]),nc=sv+w-val[t]-c0*prs-be*viol; if(nc>=cur||U()<exp((nc-cur)/T)){ sv+=w-val[t]; val[t]=w; cur=nc; } else { rem(t,b); ins(t,a); } }
   else { int t=ri(K),w=ri(K); if(t==w) continue; int j=ri(PK); u64 m=M[t]; while(j--) m&=m-1; int a=__builtin_ctzll(m); j=ri(PK); m=M[w]; while(j--) m&=m-1; int b=__builtin_ctzll(m); if(a==b||M[t]>>b&1||M[w]>>a&1) continue; rem(t,a); rem(w,b); ins(t,b); ins(w,a); double x=tv(M[t]),y=tv(M[w]),nc=sv+x-val[t]+y-val[w]-c0*prs-be*viol; if(nc>=cur||U()<exp((nc-cur)/T)){ sv+=x-val[t]+y-val[w]; val[t]=x; val[w]=y; cur=nc; } else { rem(t,b); rem(w,a); ins(t,a); ins(w,b); } }
   if(viol==0&&cur>rb+1e-9){ rb=cur; if(cur>best+1e-9){ int g=1; for(int t=0;t<K;t++) if(val[t]<=0) g=0; if(g){ best=cur; memcpy(BM,M,sizeof M); } } } } if(q<256) RB[q]=rb; }
 memcpy(M,BM,sizeof M); init(); for(int t=0;t<K;t++) bs+=val[t]; bp=prs; if(viol||fabs(bs-c0*bp-best)>1e-6){ fprintf(stderr,"consistency error viol %ld %f %f\n",viol,bs-c0*bp,best); return 9; }
 int nn=0; for(int a=0;a<N;a++) nn+=R[a]>0; printf("{\"seed\":%s,\"lam\":%s,\"F\":%.8f,\"sumV\":%.8f,\"pairs\":%ld,\"numbers\":%d,\"iter\":%ld,\"restarts\":[",v[4],v[3],best,bs,bp,nn,it); for(int q=0;q<nr&&q<256;q++) printf("%s%.6f",q?",":"",RB[q]); printf("],\"tickets\":["); for(int j=0;j<K;j++){ printf("%s[",j?",":""); u64 m=M[j]; int a=0; while(m){ printf("%s%d",a++?",":"",__builtin_ctzll(m)+1); m&=m-1; } printf("]"); } printf("]}\n"); return 0; }
