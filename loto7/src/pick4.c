/* pick4.c - choose 4 new tickets next to the played ones: sum of values >= F, fewest lost draws with 5 or better, then the largest exact chance of any prize.
 * Draws with 5+ hits on the played tickets are disjoint (overlap <= 2), so the loss of a new ticket is 36 per played ticket sharing 3 numbers and 279 per ticket sharing 4.
 * usage: pick4 played.txt cand.txt lim F slack seed starts     cand.txt: "value n1..n7"; slack = allowed extra loss (draws) above the smallest possible
 * prints the smallest loss, the number of sets inside the slack and the best sets by exact count of outcomes with any prize                                      */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
typedef uint64_t u64; typedef long long i64;
#define PC __builtin_popcountll
#define MX 20000
static u64 P[64],T[MX]; static double v[MX]; static int ls[MX]; static const int CC[8]={0,0,0,36,279,1<<20,1<<20,1<<20};
static u64 rd(FILE*f,double*x){ double a; if(fscanf(f,"%lf",&a)!=1)return 0; if(x)*x=a; u64 m=0; for(int i=0;i<7;i++){int y; if(fscanf(f,"%d",&y)!=1)exit(2); m|=1ULL<<(y-1);} return m; }
typedef struct{i64 any; int loss,id[4]; double val;} set_t; static int cmp(const void*a,const void*b){ i64 d=((set_t*)b)->any-((set_t*)a)->any; return d>0?1:d<0?-1:0; }
int main(int c,char**a){
  int np=0,n=0,lim=atoi(a[3]); double F=atof(a[4]); int slack=atoi(a[5]); FILE*f=fopen(a[1],"r"); while((P[np]=rd(f,NULL)))np++; fclose(f); f=fopen(a[2],"r"); while(n<MX&&(T[n]=rd(f,v+n)))n++; fclose(f);
  double vm=0; for(int i=0;i<n;i++){ if(v[i]>vm)vm=v[i]; for(int j=0;j<np;j++)ls[i]+=CC[PC(T[i]&P[j])]; }
  int*o=malloc(n*sizeof(int)); for(int i=0;i<n;i++)o[i]=i; for(int i=1;i<n;i++){int x=o[i],j=i-1; while(j>=0&&(ls[o[j]]>ls[x]||(ls[o[j]]==ls[x]&&v[o[j]]<v[x]))){o[j+1]=o[j];j--;} o[j+1]=x;}
  fprintf(stderr,"candidates %d; loss of single tickets: smallest %d, then",n,ls[o[0]]); for(int i=0,l=-1,k=0;i<n&&k<12;i++)if(ls[o[i]]!=l){l=ls[o[i]]; int m=0; double b=0; for(int j=0;j<n;j++)if(ls[j]==l){m++; if(v[j]>b)b=v[j];} fprintf(stderr," %d:%d(max %.0f)",l,m,b); k++;} fprintf(stderr,"\n");
  /* smallest total loss with sum >= F: depth first in order of loss */
  int best=1<<28; int bs[4]={0};
  for(int A=0;A<n&&4*ls[o[A]]<best;A++){ int i=o[A]; if(v[i]+3*vm<F)continue;
    for(int B=A+1;B<n&&ls[i]+3*ls[o[B]]<best;B++){ int j=o[B],p=PC(T[i]&T[j]); if(p>lim||v[i]+v[j]+2*vm<F)continue; int l2=ls[i]+ls[j]+CC[p];
      for(int C=B+1;C<n&&l2+2*ls[o[C]]<best;C++){ int k=o[C],p1=PC(T[i]&T[k]),p2=PC(T[j]&T[k]); if(p1>lim||p2>lim||v[i]+v[j]+v[k]+vm<F)continue; int l3=l2+ls[k]+CC[p1]+CC[p2]; if(l3+ls[k]>=best)continue;
        for(int D=C+1;D<n&&l3+ls[o[D]]<best;D++){ int m=o[D]; if(v[i]+v[j]+v[k]+v[m]<F)continue; int q1=PC(T[i]&T[m]),q2=PC(T[j]&T[m]),q3=PC(T[k]&T[m]); if(q1>lim||q2>lim||q3>lim)continue; int l=l3+ls[m]+CC[q1]+CC[q2]+CC[q3]; if(l<best){best=l;bs[0]=i;bs[1]=j;bs[2]=k;bs[3]=m;} } } } }
  fprintf(stderr,"smallest loss of a set with sum >= %.1f: %d draws (of 4 x 8135)\n",F,best); if(best>=1<<28)return 0; int LIM=best+slack;
  /* all sets inside the slack */
  i64 ns=0,cap=1<<20; int(*S)[4]=malloc(cap*sizeof(*S)); char*use=calloc(n,1);
  for(int A=0;A<n&&4*ls[o[A]]<=LIM;A++){ int i=o[A]; if(v[i]+3*vm<F)continue;
    for(int B=A+1;B<n&&ls[i]+3*ls[o[B]]<=LIM;B++){ int j=o[B],p=PC(T[i]&T[j]); if(p>lim||v[i]+v[j]+2*vm<F)continue; int l2=ls[i]+ls[j]+CC[p];
      for(int C=B+1;C<n&&l2+2*ls[o[C]]<=LIM;C++){ int k=o[C],p1=PC(T[i]&T[k]),p2=PC(T[j]&T[k]); if(p1>lim||p2>lim||v[i]+v[j]+v[k]+vm<F)continue; int l3=l2+ls[k]+CC[p1]+CC[p2];
        for(int D=C+1;D<n&&l3+ls[o[D]]<=LIM;D++){ int m=o[D]; if(v[i]+v[j]+v[k]+v[m]<F)continue; int q1=PC(T[i]&T[m]),q2=PC(T[j]&T[m]),q3=PC(T[k]&T[m]); if(q1>lim||q2>lim||q3>lim||l3+ls[m]+CC[q1]+CC[q2]+CC[q3]>LIM)continue;
          if(ns<40000000){ if(ns==cap){cap*=2; S=realloc(S,cap*sizeof(*S));} S[ns][0]=i;S[ns][1]=j;S[ns][2]=k;S[ns][3]=m; use[i]=use[j]=use[k]=use[m]=1;} ns++; } } } }
  int nu=0,*U=malloc(n*sizeof(int)),*pos=malloc(n*sizeof(int)); for(int i=0;i<n;i++)if(use[i]){pos[i]=nu;U[nu++]=i;} fprintf(stderr,"sets with loss <= %d: %lld%s, tickets used %d\n",LIM,ns,ns>40000000?" (only the first 40 million kept)":"",nu); if(ns>40000000)ns=40000000; if(nu>1600){fprintf(stderr,"too many tickets, use less slack\n");return 3;}
  i64 NC=6724520; u64 x=127; const u64 ALL=(1ULL<<35)-1; u64*Dm=malloc(NC*8),*Um=malloc(NC*8); i64*off=malloc(NC*8),nd=0,un=0,n5=0; for(i64 r=0;r<NC;r++){ u64 d=x,cov=d; int h5=0; for(int i=0;i<np;i++){int h=PC(P[i]&d); if(h>=5)h5=1; if(h>=4)cov=ALL; else if(h==3||h==0)cov|=P[i];} n5+=h5; u64 u=ALL&~cov; if(u){Dm[nd]=d;Um[nd]=u;off[nd++]=un; un+=PC(u);} u64 lo=x&-x,q=x+lo; x=(((q^x)>>2)/lo)|q; }
  i64 W=un/64+1; u64**b=malloc(nu*sizeof(*b)); i64*g=malloc(nu*8);
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<nu;t++){ u64*w=b[t]=calloc(W,8),m=T[U[t]]; for(i64 r=0;r<nd;r++){ int h=PC(m&Dm[r]); if(h==1||h==2)continue; u64 y=Um[r]; i64 q=off[r]; while(y){u64 e=y&-y; if(h>=4||(e&m))w[q>>6]|=1ULL<<(q&63); q++; y^=e;} } i64 s=0; for(i64 i=0;i<W;i++)s+=PC(w[i]); g[t]=s; }
  int*J=malloc((size_t)nu*nu*sizeof(int));
  #pragma omp parallel for schedule(dynamic,1)
  for(int i=0;i<nu;i++)for(int j=0;j<i;j++){ i64 s=0; u64*p=b[i],*q=b[j]; for(i64 k=0;k<W;k++)s+=PC(p[k]&q[k]); J[i*nu+j]=J[j*nu+i]=(int)s; }
  /* exact optimum by bound: union <= sum g - largest spanning tree of the pair intersections; >= sum g - all pairs */
  i64 low=0; 
  #pragma omp parallel for reduction(max:low)
  for(i64 s=0;s<ns;s++){ int p[4]; i64 z=0; for(int i=0;i<4;i++){p[i]=pos[S[s][i]]; z+=g[p[i]]; for(int j=0;j<i;j++)z-=J[p[i]*nu+p[j]];} if(z>low)low=z; }
  i64 nk=0; set_t*K=malloc((ns+1)*sizeof(set_t));
  for(i64 s=0;s<ns;s++){ int p[4]; i64 z=0; for(int i=0;i<4;i++){p[i]=pos[S[s][i]]; z+=g[p[i]];} int in[4]={1,0,0,0}; for(int e=0;e<3;e++){int bw=-1,bi=0; for(int i=0;i<4;i++)if(in[i])for(int j=0;j<4;j++)if(!in[j]&&J[p[i]*nu+p[j]]>bw){bw=J[p[i]*nu+p[j]];bi=j;} in[bi]=1; z-=bw;} if(z>=low){memcpy(K[nk].id,S[s],16); K[nk++].any=z;} }
  fprintf(stderr,"sets that need an exact union: %lld\n",nk); qsort(K,nk,sizeof(set_t),cmp); i64 cur=low; i64 done=0;
  #pragma omp parallel for schedule(dynamic,16)
  for(i64 s=0;s<nk;s++){ if(K[s].any<cur){K[s].any=0; continue;} int p[4]; for(int i=0;i<4;i++)p[i]=pos[K[s].id[i]]; i64 z=0; for(i64 k=0;k<W;k++)z+=PC(b[p[0]][k]|b[p[1]][k]|b[p[2]][k]|b[p[3]][k]); K[s].any=z; if(z>cur){
    #pragma omp critical
    if(z>cur)cur=z; }
    #pragma omp atomic
    done++; }
  qsort(K,nk,sizeof(set_t),cmp); fprintf(stderr,"exact unions computed %lld; draws with >=5 now %lld; outcomes without a prize now %lld\n",done,n5,un);
  for(i64 s=0;s<nk&&s<12;s++){ if(!K[s].any)break; double z=0; int l=0; for(int i=0;i<4;i++){z+=v[K[s].id[i]]; l+=ls[K[s].id[i]]; for(int j=0;j<i;j++)l+=CC[PC(T[K[s].id[i]]&T[K[s].id[j]])];} printf("%lld %d %.3f",NC*28-un+K[s].any,l,z); for(int i=0;i<4;i++){printf(" |"); for(int y=0;y<35;y++)if(T[K[s].id[i]]>>y&1)printf(" %d",y+1);} printf("\n"); }
  return 0; }
