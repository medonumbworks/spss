/* common.h - tables, tax, subset ranks, negative binomial helpers and the popularity table shared by value.c and econ.c */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>
typedef double dbl; typedef int64_t i64;
#define V 35
#define U 34
static i64 B[64][9]; static i64 NC;
/* Zakon o igrama na srecu, cl. 18 (NN 72/25): 10/15/20/30 % in bands above 100, 1500, 4000, 70000 EUR, per single prize */
static inline dbl tax(dbl g){ dbl t=0; if(g>100)t+=.10*((g<1500?g:1500)-100); if(g>1500)t+=.15*((g<4000?g:4000)-1500); if(g>4000)t+=.20*((g<70000?g:70000)-4000); if(g>70000)t+=.30*(g-70000); return g-t; }
/* subsets of a sorted 7-tuple: rank[s] = rank[s without its highest bit] + B[d[hi]][popcount(s)] (colex rank among subsets of that size) */
static int PC[128],HI[128],PV[128];
static inline void ranks(const int8_t*d,int n,i64*R){ R[0]=0; for(int s=1;s<(1<<n);s++)R[s]=R[PV[s]]+B[d[HI[s]]][PC[s]]; }
static void init_tables(void){
  for(int n=0;n<64;n++){B[n][0]=1;for(int k=1;k<9;k++)B[n][k]=n?B[n-1][k-1]+B[n-1][k]:0;} NC=B[V][7];
  for(int s=1;s<128;s++){PC[s]=__builtin_popcount(s); int h=0; for(int i=0;i<7;i++)if(s>>i&1)h=i; HI[s]=h; PV[s]=s^(1<<h);} }
/* number of other winners K: mean mu, variance mu+a*mu^2 */
static int nbpmf(dbl mu,dbl a,dbl*p,int maxk){ if(mu<1e-12)mu=1e-12; dbl r=1/a,q=mu/(r+mu); p[0]=exp(-r*log1p(mu/r)); dbl c=p[0]; int k=0; while(k<maxk-1&&(1-c>1e-9)){ p[k+1]=p[k]*q*(r+k)/(k+1); k++; c+=p[k]; } return k+1; }
/* E[1/(c+K)]: closed form for c=1, corrected by the second-order expansion for c>1 */
static inline dbl inv(dbl mu,dbl a,int c){ dbl r=1/a,lp=-log1p(mu*a),e=(r/mu)*(-expm1((r-1)*lp))/(r-1); if(c==1)return e; dbl v=mu+a*mu*mu,x=c+mu,y=1+mu; return e*((1+v/(x*x))/x)/((1+v/(y*y))/y); }
/* all k-subsets of 0..n-1 (k=7) in colex order */
static int8_t*all7(int n,i64 cnt){ int8_t*T=malloc(cnt*7); i64 r=0; int t[7]; for(int i=0;i<7;i++)t[i]=i; while(1){ for(int i=0;i<7;i++)T[r*7+i]=t[i]; r++; int i=0; while(i<6&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[6]>=n)break; } if(r!=cnt){fprintf(stderr,"enumeration error\n");exit(1);} return T; }
/* model file: M, then M lines "eps theta1..35 beta1..21", then 8 dispersions (6+1 6 5+1 5 4+1 4 3+1 0+1). Returns mean ticket probabilities. */
static dbl*load_model(const char*fn,const int8_t*TK,dbl*A_){
  FILE*f=fopen(fn,"r"); int M; if(!f||fscanf(f,"%d",&M)!=1){fprintf(stderr,"model file\n");exit(1);} dbl*P=calloc(NC,sizeof(dbl)),*LP=malloc(NC*sizeof(dbl));
  for(int m=0;m<M;m++){ dbl eps,th[V],be[V]={0}; int ok=fscanf(f,"%lf",&eps)==1; for(int i=0;i<V;i++)ok&=fscanf(f,"%lf",&th[i])==1; for(int d=1;d<=21;d++)ok&=fscanf(f,"%lf",&be[d])==1; if(!ok){fprintf(stderr,"model file\n");exit(1);}
    dbl Z=0;
    #pragma omp parallel for reduction(+:Z) schedule(static)
    for(i64 r=0;r<NC;r++){ const int8_t*t=TK+r*7; dbl l=0; for(int i=0;i<7;i++){l+=th[t[i]]; for(int j=i+1;j<7;j++)l+=be[t[j]-t[i]];} l=exp(l); LP[r]=l; Z+=l; }
    #pragma omp parallel for schedule(static)
    for(i64 r=0;r<NC;r++)P[r]+=(eps/NC+(1-eps)*LP[r]/Z)/M; }
  for(int i=1;i<=8;i++)if(fscanf(f,"%lf",&A_[i])!=1){fprintf(stderr,"model file\n");exit(1);} fclose(f); free(LP);
  dbl c=0,mx=0,mn=1; for(i64 r=0;r<NC;r++){c+=P[r]; if(P[r]>mx)mx=P[r]; if(P[r]<mn)mn=P[r];} fprintf(stderr,"model: sum P = %.12f, relative popularity max %.2f min %.4f\n",c,mx*NC,mn*NC); return P; }
/* MK[k][D] = probability mass of tickets with exactly k hits in D (k=4,5,6), all bonus numbers together */
static void masses(const dbl*P,const int8_t*TK,float**MK){
  for(int k=4;k<=6;k++)MK[k]=malloc(NC*sizeof(float)); dbl*T[7]; for(int j=4;j<=6;j++)T[j]=calloc(B[V][j],sizeof(dbl));
  #pragma omp parallel
  { dbl*L[7]; for(int j=4;j<=6;j++)L[j]=calloc(B[V][j],sizeof(dbl));
    #pragma omp for schedule(static)
    for(i64 r=0;r<NC;r++){i64 R[128]; ranks(TK+r*7,7,R); for(int s=0;s<127;s++)if(PC[s]>=4)L[PC[s]][R[s]]+=P[r];}
    #pragma omp critical
    for(int j=4;j<=6;j++){for(i64 q=0;q<B[V][j];q++)T[j][q]+=L[j][q]; free(L[j]);} }
  #pragma omp parallel for schedule(static)
  for(i64 r=0;r<NC;r++){i64 R[128]; ranks(TK+r*7,7,R); dbl F[8]={0}; F[7]=P[r]; for(int s=0;s<127;s++)if(PC[s]>=4)F[PC[s]]+=T[PC[s]][R[s]];
    MK[6][r]=F[6]-7*F[7]; MK[5][r]=F[5]-6*F[6]+21*F[7]; MK[4][r]=F[4]-5*F[5]+15*F[6]-35*F[7]; }
  for(int j=4;j<=6;j++)free(T[j]); }
#define FULL(x,b) ((x)+((x)>=(b)))          /* number in the 34-universe without b -> real number */
static inline void unrank6(i64 r,int8_t*y){ for(int k=6;k>=1;k--){int x=k-1; while(B[x+1][k]<=r)x++; y[k-1]=x; r-=B[x][k];} }
static inline i64 rank_with_b(const int8_t*y,int b){ i64 q=0; int z=0,done=0; for(int i=0;i<6;i++){int x=FULL(y[i],b); if(!done&&x>b){z++;q+=B[b][z];done=1;} z++;q+=B[x][z];} if(!done){z++;q+=B[b][z];} return q; }
/* superset sums over tickets that contain b, indexed by subsets of the other 34 numbers, sizes 0..6 */
static void tables_b(const dbl*P,int b,dbl**T){
  i64 NY=B[U][6]; for(int j=0;j<=6;j++)T[j]=calloc(B[U][j],sizeof(dbl));
  #pragma omp parallel
  { dbl*L[7]; for(int j=0;j<=6;j++)L[j]=calloc(B[U][j],sizeof(dbl));
    #pragma omp for schedule(static)
    for(i64 r=0;r<NY;r++){ int8_t y[6]; unrank6(r,y); dbl p=P[rank_with_b(y,b)]; i64 R[64]; ranks(y,6,R); for(int s=0;s<64;s++)L[PC[s]][R[s]]+=p; }
    #pragma omp critical
    for(int j=0;j<=6;j++){for(i64 q=0;q<B[U][j];q++)T[j][q]+=L[j][q]; free(L[j]);} } }
typedef struct {dbl l7,l61,l6,l51,l5,l41,l4,l31,w;} Lam;    /* expected other winners per tier, w = winning probability of one other combination */
static inline Lam lambdas(const int8_t*d,int b,dbl S,const dbl*P,float**MK,dbl**T,i64*Rout){
  dbl F[7]={0}; i64 R[128]; ranks(d,7,R); for(int s=0;s<127;s++)F[PC[s]]+=T[PC[s]][R[s]];
  dbl m6=F[6],m5=F[5]-6*F[6],m4=F[4]-5*F[5]+15*F[6],m3=F[3]-4*F[4]+10*F[5]-20*F[6],m0=F[0]-F[1]+F[2]-F[3]+F[4]-F[5]+F[6];
  i64 q=0; for(int i=0;i<7;i++)q+=B[FULL(d[i],b)][i+1]; if(Rout)*Rout=q; Lam l; dbl M6=MK[6][q],M5=MK[5][q],M4=MK[4][q]; dbl a6=M6-m6; if(a6<0)a6=0;
  l.l7=S*P[q]; l.l61=S*m6; l.l6=S*a6; l.l51=S*m5; l.l5=S*(M5-m5); l.l41=S*m4; l.l4=S*(M4-m4); l.l31=S*m3; l.w=P[q]+M6+M5+M4+m3+m0; return l; }
