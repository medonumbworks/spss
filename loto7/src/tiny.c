/* tiny.c - exhaustive optimum for a tiny lottery (7 of V, bonus from the rest, same prize tiers): tries EVERY set of N tickets.
 * usage: tiny V N maxov fixfirst [weights.f32]   objective = any + sum of weights (weights need fixfirst=0)
 *    (fixfirst=1: by symmetry the first ticket is 1..7; valid for the unweighted objective because S_V acts transitively on tickets) */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
typedef uint64_t u64;
int main(int c,char**a){ int V=atoi(a[1]),N=atoi(a[2]),mo=atoi(a[3]),fix=atoi(a[4]); static u64 T[20000]; int n=0; for(u64 m=0;m<(1ULL<<V);m++)if(__builtin_popcountll(m)==7)T[n++]=m; static float w[20000]; if(c>5){FILE*f=fopen(a[5],"rb"); if(!f||fread(w,4,n,f)!=(size_t)n)return 1; fclose(f);}
  int bits=n*V,W=(bits+63)/64; W=(W+7)/8*8; u64*Z=aligned_alloc(64,(size_t)n*W*8); memset(Z,0,(size_t)n*W*8);
  for(int t=0;t<n;t++)for(int d=0;d<n;d++){int k=__builtin_popcountll(T[t]&T[d]); for(int b=0;b<V;b++){ if(T[d]>>b&1)continue; int hb=T[t]>>b&1; if(k>=4||((k==3||k==0)&&hb)){long q=(long)d*V+b; Z[(long)t*W+q/64]|=1ULL<<(q%64);} } }
  double best=-1e300; long cnt=0; long total=0; int first=fix?1:n;
  #pragma omp parallel for schedule(dynamic,1) collapse(1) reduction(+:total)
  for(int i2=0;i2<n;i2++) for(int i1=0;i1<first;i1++){ if(i2<=i1)continue; if(__builtin_popcountll(T[i1]&T[i2])>mo)continue; u64 U2[6000],U3[6000]; for(int w=0;w<W;w++)U2[w]=Z[(long)i1*W+w]|Z[(long)i2*W+w];
    if(N==2){long s=0;for(int w=0;w<W;w++)s+=__builtin_popcountll(U2[w]); total++; 
      #pragma omp critical
      {double v=s+(double)w[i1]+w[i2]; if(v>best){best=v;cnt=1;}else if(v==best)cnt++;} continue;}
    double lb=-1e300; long lc=0; for(int i3=i2+1;i3<n;i3++){ if(__builtin_popcountll(T[i1]&T[i3])>mo||__builtin_popcountll(T[i2]&T[i3])>mo)continue; const u64*z3=Z+(long)i3*W; if(N==3){long s=0;for(int w=0;w<W;w++)s+=__builtin_popcountll(U2[w]|z3[w]); total++; {double v=s+(double)w[i1]+w[i2]+w[i3]; if(v>lb){lb=v;lc=1;}else if(v==lb)lc++;} continue;}
      for(int w=0;w<W;w++)U3[w]=U2[w]|z3[w]; for(int i4=i3+1;i4<n;i4++){ if(__builtin_popcountll(T[i1]&T[i4])>mo||__builtin_popcountll(T[i2]&T[i4])>mo||__builtin_popcountll(T[i3]&T[i4])>mo)continue; const u64*z4=Z+(long)i4*W; long s=0; for(int w=0;w<W;w++)s+=__builtin_popcountll(U3[w]|z4[w]); total++; {double v=s+(double)w[i1]+w[i2]+w[i3]+w[i4]; if(v>lb){lb=v;lc=1;}else if(v==lb)lc++;} } }
    #pragma omp critical
    {if(lb>best){best=lb;cnt=lc;}else if(lb==best)cnt+=lc;} }
  printf("{\"V\": %d, \"N\": %d, \"max_overlap\": %d, \"tickets\": %d, \"sets_tried\": %ld, \"best_objective\": %.4f, \"optimal_sets\": %ld, \"outcomes\": %ld}\n",V,N,mo,n,total,best,cnt,(long)n*(V-7)); return 0; }
