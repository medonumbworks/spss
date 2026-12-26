/* band4.c - every set of 4 new tickets whose mean net tier 3 amount is inside the band; exact counts for all of them next to the played tickets.
 * usage: band4 played.txt cand.txt lim F out.txt     cand.txt: "v n1..n7", sorted by v descending; F = lowest allowed sum of the four values
 * out: sum  draws with >=5 on any ticket  outcomes with any prize  largest overlap  tickets(4 candidate indices)                                    */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
typedef uint64_t u64; typedef long long i64;
static u64 rd(FILE*f,double*v,int first){ double a; if(fscanf(f,"%lf",&a)!=1)return 0; if(v)*v=a; u64 m=0; for(int i=0;i<7;i++){int x; if(fscanf(f,"%d",&x)!=1)exit(2); m|=1ULL<<(x-1);} return m; }
#define PC __builtin_popcountll
int main(int c,char**a){
  static u64 P[64],T[4096]; static double v[4096]; int np=0,n=0,lim=atoi(a[3]); double F=atof(a[4]); FILE*f=fopen(a[1],"r"); while((P[np]=rd(f,NULL,1)))np++; fclose(f); f=fopen(a[2],"r"); while(n<4096&&(T[n]=rd(f,v+n,1)))n++; fclose(f);
  /* 1. enumerate the sets */
  int(*S)[4]=NULL; i64 ns=0,cap=0; static char use[4096];
  for(int i=0;i<n&&4*v[i]>=F;i++)for(int j=i+1;j<n&&v[i]+3*v[j]>=F;j++){ if(PC(T[i]&T[j])>lim)continue; for(int k=j+1;k<n&&v[i]+v[j]+2*v[k]>=F;k++){ if(PC(T[i]&T[k])>lim||PC(T[j]&T[k])>lim)continue;
    for(int l=k+1;l<n&&v[i]+v[j]+v[k]+v[l]>=F;l++){ if(PC(T[i]&T[l])>lim||PC(T[j]&T[l])>lim||PC(T[k]&T[l])>lim)continue; if(ns==cap){cap=cap?2*cap:1<<16; S=realloc(S,cap*sizeof(*S));} S[ns][0]=i;S[ns][1]=j;S[ns][2]=k;S[ns][3]=l; ns++; use[i]=use[j]=use[k]=use[l]=1; } } }
  int nu=0; for(int i=0;i<n;i++)nu+=use[i]; fprintf(stderr,"played %d, candidates %d, sets in the band %lld, tickets used %d\n",np,n,ns,nu); if(nu>1500){fprintf(stderr,"too many tickets\n");return 3;}
  /* 2. all draws; outcomes without a prize so far */
  i64 NC=6724520,r=0; u64*D=malloc(NC*8),x=127; for(;r<NC;r++){D[r]=x; u64 lo=x&-x,q=x+lo; x=(((q^x)>>2)/lo)|q;} const u64 ALL=(1ULL<<35)-1;
  u64*U=malloc(NC*8); u64*b5=calloc(NC/64+1,8); i64 n5=0,un=0; i64*off=malloc((NC+1)*8);
  for(r=0;r<NC;r++){ u64 d=D[r],cov=d; int h5=0; for(int i=0;i<np;i++){int h=PC(P[i]&d); if(h>=5)h5=1; if(h>=4)cov=ALL; else if(h==3||h==0)cov|=P[i];} if(h5){b5[r>>6]|=1ULL<<(r&63); n5++;} U[r]=ALL&~cov; off[r]=un; un+=PC(U[r]); } off[NC]=un;
  fprintf(stderr,"draws with 5 or better now %lld; outcomes with a prize now %lld of 188286560\n",n5,NC*28-un);
  i64 W5=NC/64+1,WA=un/64+1; u64**c5=calloc(n,8),**ca=calloc(n,8);
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<n;t++)if(use[t]){ u64*q=c5[t]=calloc(W5,8),*w=ca[t]=calloc(WA,8),m=T[t]; for(i64 r=0;r<NC;r++){ int h=PC(m&D[r]); if(h>=5)q[r>>6]|=1ULL<<(r&63); u64 u=U[r]; if(!u||h==1||h==2)continue; i64 o=off[r]; u64 y=u; while(y){ u64 b=y&-y; if(h>=4||(b&m))w[o>>6]|=1ULL<<(o&63); o++; y^=b; } } }
  FILE*g=fopen(a[5],"w"); i64*R5=malloc(ns*8),*RA=malloc(ns*8);
  #pragma omp parallel for schedule(dynamic,64)
  for(i64 s=0;s<ns;s++){ int*q=S[s]; i64 z=0,y=0; u64*p0=c5[q[0]],*p1=c5[q[1]],*p2=c5[q[2]],*p3=c5[q[3]]; for(i64 i=0;i<W5;i++)z+=PC(b5[i]|p0[i]|p1[i]|p2[i]|p3[i]); p0=ca[q[0]];p1=ca[q[1]];p2=ca[q[2]];p3=ca[q[3]]; for(i64 i=0;i<WA;i++)y+=PC(p0[i]|p1[i]|p2[i]|p3[i]); R5[s]=z; RA[s]=NC*28-un+y; }
  for(i64 s=0;s<ns;s++){ int o=0; for(int i=0;i<4;i++){ for(int j=0;j<i;j++){int z=PC(T[S[s][i]]&T[S[s][j]]); if(z>o)o=z;} for(int j=0;j<np;j++){int z=PC(T[S[s][i]]&P[j]); if(z>o)o=z;} } double t=0; for(int i=0;i<4;i++)t+=v[S[s][i]]; fprintf(g,"%.3f %lld %lld %d %d %d %d %d\n",t,R5[s],RA[s],o,S[s][0],S[s][1],S[s][2],S[s][3]); }
  fclose(g); return 0; }
