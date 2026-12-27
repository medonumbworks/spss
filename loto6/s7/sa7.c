// Annealing for one full system (7 numbers = 7 tickets) + K simple tickets of Loto 6/45.
// F = value(system) + sum value(ticket) - lam * (extra draws in which two entries both win any prize); pairs may share at most L numbers.
// usage: sa7 V.f32 K sys(0/1) L lam seed seconds restarts        gcc -O3 -march=native -o sa7 s7/sa7.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#define N 45
typedef uint64_t u64; static u64 s[4]; static u64 rotl(u64 x,int k){return x<<k|x>>(64-k);} static u64 rnd(void){u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;} static double U(void){return (rnd()>>11)*0x1p-53;}
static inline int ri(int n){ return (int)(((rnd()>>32)*(u64)n)>>32); }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static float*V; static int CB[N+1][8]; static int K,L; static u64 M[64]; static double val[64],pen[8][8],vio[8]; // pen[sizeA==7 or sizeB==7][overlap]
static double C(int n,int k){ if(k<0||k>n||n<0) return 0; double r=1; for(int i=0;i<k;i++) r=r*(n-i)/(i+1); return floor(r+.5); }
static inline double t6(u64 m){ int r=0,j=1; while(m){ r+=CB[__builtin_ctzll(m)][j++]; m&=m-1; } return V[r]; }
static inline double tv(u64 m){ if(__builtin_popcountll(m)==6) return t6(m); double x=0; u64 q=m; while(q){ u64 b=q&-q; q^=b; x+=t6(m^b); } return x; }
static double both(int a,int b,int c){ double r=0; for(int i=0;i<=c;i++) for(int x=0;x<=a-c;x++) for(int y=0;y<=b-c;y++) if(i+x>=3&&i+y>=3&&i+x+y<=6) r+=C(c,i)*C(a-c,x)*C(b-c,y)*C(N-a-b+c,6-i-x-y); return r; }
static inline double pr(int t,int w,double be){ int o=__builtin_popcountll(M[t]&M[w]); int z=(t==0||w==0); return pen[z][o]+(o>L?be*(o-L):0); }
static inline double row(int t,double be){ double r=0; for(int w=0;w<=K;w++) if(w!=t&&M[w]) r+=pr(t,w,be); return r; }
int main(int c,char**v){ for(int x=0;x<=N;x++) for(int k=0;k<8;k++) CB[x][k]=(int)C(x,k); long ND=CB[N][6]; V=malloc(ND*4); FILE*f=fopen(v[1],"rb"); if(fread(V,4,ND,f)!=(size_t)ND) return 2; fclose(f);
 K=atoi(v[2]); int sys=atoi(v[3]); L=atoi(v[4]); double lam=atof(v[5]); u64 z=strtoull(v[6],0,10); for(int i=0;i<4;i++){ z+=0x9e3779b97f4a7c15ULL; u64 y=z; y=(y^y>>30)*0xbf58476d1ce4e5b9ULL; y=(y^y>>27)*0x94d049bb133111ebULL; s[i]=y^y>>31; } double T1=atof(v[7]); int nr=atoi(v[8]);
 for(int o=0;o<7;o++){ pen[0][o]=lam*(both(6,6,o)-both(6,6,0)); pen[1][o]=lam*(both(7,6,o)-both(7,6,0)); } int lo=sys?0:1; double best=-1e18,RB[256]; u64 BM[64]; long it=0;
 double mean=0; for(long i=0;i<ND;i+=97) mean+=V[i]>0?V[i]:0; mean/=(ND/97); double hs=mean*.115; // temperature scale: .012 for a table with mean .105
 for(int q=0;q<nr;q++){ for(int t=0;t<=K;t++){ M[t]=0; if(t<lo) continue; int n=t==0?7:6; while(__builtin_popcountll(M[t])<n) M[t]|=1ULL<<ri(N); } if(!sys) M[0]=0;
  double sv=0; for(int t=lo;t<=K;t++) sv+=val[t]=tv(M[t]); double T=hs,be=hs*.25,cur=0,rb=-1e18,t0=now();
  for(long k=0;;k++){ if((k&1023)==0){ double fr=(now()-t0)/(T1/nr); if(fr>=1) break; T=hs*pow(.01,fr); be=hs*.25*pow(20,fr); sv=0; for(int t=lo;t<=K;t++) sv+=val[t]; cur=sv; for(int t=lo;t<=K;t++) for(int w=lo;w<t;w++) cur-=pr(t,w,be); } it++; int mv=ri(8); int okm=0;
   if(mv<3){ int a=ri(N),b=ri(N); if(a==b) continue; u64 ab=1ULL<<a|1ULL<<b; double d=0,nv[64]; int n=0,ix[64]; for(int t=lo;t<=K;t++){ u64 x=M[t]&ab; if(x&&x!=ab){ ix[n]=t; nv[n]=tv(M[t]^ab); d+=nv[n]-val[t]; n++; } } if(!n) continue;
     if(d>=0||U()<exp(d/T)){ for(int i=0;i<n;i++){ M[ix[i]]^=ab; val[ix[i]]=nv[i]; } sv+=d; cur+=d; okm=1; } }
   else if(mv<6){ int t=lo+ri(K+1-lo),b=ri(N); if(M[t]>>b&1) continue; int j=ri(t?6:7); u64 m=M[t]; while(j--) m&=m-1; u64 a=m&-m,old=M[t]; double r0=row(t,be); M[t]=(old^a)|1ULL<<b; double w=tv(M[t]),d=w-val[t]-row(t,be)+r0; if(d>=0||U()<exp(d/T)){ sv+=w-val[t]; val[t]=w; cur+=d; okm=1; } else M[t]=old; }
   else { int t=lo+ri(K+1-lo),w=lo+ri(K+1-lo); if(t==w) continue; int j=ri(t?6:7); u64 m=M[t]; while(j--) m&=m-1; u64 a=m&-m; j=ri(w?6:7); m=M[w]; while(j--) m&=m-1; u64 b=m&-m; if(a==b||M[t]&b||M[w]&a) continue; u64 ot=M[t],ow=M[w]; double r0=row(t,be)+row(w,be)-pr(t,w,be); M[t]^=a|b; M[w]^=a|b; double x=tv(M[t]),y=tv(M[w]),d=x-val[t]+y-val[w]-(row(t,be)+row(w,be)-pr(t,w,be))+r0; if(d>=0||U()<exp(d/T)){ sv+=x-val[t]+y-val[w]; val[t]=x; val[w]=y; cur+=d; okm=1; } else { M[t]=ot; M[w]=ow; } }
   if(okm&&cur>rb+1e-9){ int g=1; for(int t=lo;t<=K&&g;t++) for(int w=lo;w<t;w++) if(__builtin_popcountll(M[t]&M[w])>L){ g=0; break; } if(g){ rb=cur; if(cur>best+1e-9){ best=cur; memcpy(BM,M,sizeof M); } } } } if(q<256) RB[q]=rb; }
 memcpy(M,BM,sizeof M); double bs=0,p=0; int mo=0; u64 un=0; for(int t=lo;t<=K;t++){ bs+=tv(M[t]); un|=M[t]; for(int w=lo;w<t;w++){ p+=pr(t,w,0); int o=__builtin_popcountll(M[t]&M[w]); if(o>mo) mo=o; } } if(fabs(bs-p-best)>1e-5*fabs(best)){ fprintf(stderr,"consistency error %f %f\n",bs-p,best); return 9; }
 printf("{\"seed\":%s,\"lam\":%s,\"K\":%d,\"sys\":%d,\"L\":%d,\"maxshare\":%d,\"F\":%.8f,\"sumV\":%.8f,\"vsys\":%.8f,\"numbers\":%d,\"iter\":%ld,\"restarts\":[",v[6],v[5],K,sys,L,mo,best,bs,sys?tv(M[0]):0,__builtin_popcountll(un),it); for(int q=0;q<nr&&q<256;q++) printf("%s%.6f",q?",":"",RB[q]); printf("],\"sets\":["); for(int j=lo;j<=K;j++){ printf("%s[",j>lo?",":""); u64 m=M[j]; int a=0; while(m){ printf("%s%d",a++?",":"",__builtin_ctzll(m)+1); m&=m-1; } printf("]"); } printf("]}\n"); return 0; }
