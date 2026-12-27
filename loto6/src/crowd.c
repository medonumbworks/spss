// Exact crowd-model sums over all 8,145,060 tickets of 6/45 (no sampling).
// q(T) = prod w_i * prod E_ij * exp(run3*xr) * (all<=31 ? exp(x31) : 1)
// forward: Z and the containment sums F3,F4,F5 (sum of q over tickets that contain a given 3-, 4-, 5-subset)
// backward: given weights G3,G4,G5 (per subset), g(T)=sum over subsets; accumulates g(T)q(T) into gradients
// gcc -O3 -march=native -fopenmp -shared -fPIC -o libcrowd.so src/crowd.c -lm
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#define N 45
typedef long long ll;
static int C2[N+1],C3[N+1],C4[N+1],C5[N+1],C6[N+1];
static void init(void){ for(int n=0;n<=N;n++){ C2[n]=n*(n-1)/2; C3[n]=(ll)n*(n-1)*(n-2)/6; C4[n]=(ll)n*(n-1)*(n-2)*(n-3)/24; C5[n]=(ll)n*(n-1)*(n-2)*(n-3)*(n-4)/120; C6[n]=(ll)n*(n-1)*(n-2)*(n-3)/24*(n-4)*(n-5)/30; } }
#define I3(a,b,c) (a+C2[b]+C3[c])
#define I4(a,b,c,d) (a+C2[b]+C3[c]+C4[d])
#define I5(a,b,c,d,e) (a+C2[b]+C3[c]+C4[d]+C5[e])
#define I6(a,b,c,d,e,f) (a+C2[b]+C3[c]+C4[d]+C5[e]+C6[f])
#define N3 14190
#define N4 148995
#define N5 1221759
void ranks(const int*T,int n,int*out){ init(); for(int i=0;i<n;i++){ const int*t=T+6*i; out[i]=I6(t[0],t[1],t[2],t[3],t[4],t[5]); } }
#define LOOPS(BODY5,BODY6) \
 for(int e=4;e<N-1;e++) for(int d=3;d<e;d++) for(int c=2;c<d;c++) for(int b=1;b<c;b++) for(int a=0;a<b;a++){ BODY5; for(int f=e+1;f<N;f++){ BODY6; } }
void forward(const double*w,const double*E,double xr,double x31,double*F3,double*F4,double*F5,double*Zout,float*Q,int nth){ init(); double Z=0; double er=exp(xr),e31=exp(x31);
 memset(F3,0,N3*8); memset(F4,0,N4*8); memset(F5,0,N5*8); omp_set_num_threads(nth);
 #pragma omp parallel reduction(+:Z)
 { double*f3=nth>1?calloc(N3,8):F3,*f4=nth>1?calloc(N4,8):F4,*f5=nth>1?calloc(N5,8):F5;
 #pragma omp for schedule(dynamic,1) collapse(2)
 for(int e=4;e<N-1;e++) for(int d=3;d<N-1;d++){ if(d>=e) continue; for(int c=2;c<d;c++) for(int b=1;b<c;b++) for(int a=0;a<b;a++){
  double p5=w[a]*w[b]*w[c]*w[d]*w[e]*E[a*N+b]*E[a*N+c]*E[a*N+d]*E[a*N+e]*E[b*N+c]*E[b*N+d]*E[b*N+e]*E[c*N+d]*E[c*N+e]*E[d*N+e]; int r=(c==a+2)+(d==b+2)+(e==c+2); for(;r>0;r--) p5*=er;
  const double*Ea=E+a*N,*Eb=E+b*N,*Ec=E+c*N,*Ed=E+d*N,*Ee=E+e*N; double s=0; int i5=I5(a,b,c,d,e);
  for(int f=e+1;f<N;f++){ double q=p5*w[f]*Ea[f]*Eb[f]*Ec[f]*Ed[f]*Ee[f]; if(f==d+2) q*=er; if(f<31) q*=e31; s+=q; if(Q) Q[i5+C6[f]]=q;
   int f5_=C5[f],f4_=C4[f],f3_=C3[f];
   f5[I4(a,b,c,d)+f5_]+=q; f5[I4(a,b,c,e)+f5_]+=q; f5[I4(a,b,d,e)+f5_]+=q; f5[I4(a,c,d,e)+f5_]+=q; f5[I4(b,c,d,e)+f5_]+=q;
   f4[I3(a,b,c)+f4_]+=q; f4[I3(a,b,d)+f4_]+=q; f4[I3(a,b,e)+f4_]+=q; f4[I3(a,c,d)+f4_]+=q; f4[I3(a,c,e)+f4_]+=q; f4[I3(a,d,e)+f4_]+=q; f4[I3(b,c,d)+f4_]+=q; f4[I3(b,c,e)+f4_]+=q; f4[I3(b,d,e)+f4_]+=q; f4[I3(c,d,e)+f4_]+=q;
   f3[a+C2[b]+f3_]+=q; f3[a+C2[c]+f3_]+=q; f3[a+C2[d]+f3_]+=q; f3[a+C2[e]+f3_]+=q; f3[b+C2[c]+f3_]+=q; f3[b+C2[d]+f3_]+=q; f3[b+C2[e]+f3_]+=q; f3[c+C2[d]+f3_]+=q; f3[c+C2[e]+f3_]+=q; f3[d+C2[e]+f3_]+=q; }
  Z+=s; f5[i5]+=s; f4[I4(a,b,c,d)]+=s; f4[I4(a,b,c,e)]+=s; f4[I4(a,b,d,e)]+=s; f4[I4(a,c,d,e)]+=s; f4[I4(b,c,d,e)]+=s;
  f3[I3(a,b,c)]+=s; f3[I3(a,b,d)]+=s; f3[I3(a,b,e)]+=s; f3[I3(a,c,d)]+=s; f3[I3(a,c,e)]+=s; f3[I3(a,d,e)]+=s; f3[I3(b,c,d)]+=s; f3[I3(b,c,e)]+=s; f3[I3(b,d,e)]+=s; f3[I3(c,d,e)]+=s; } }
 if(nth>1){
 #pragma omp critical
 { for(int i=0;i<N3;i++) F3[i]+=f3[i]; for(int i=0;i<N4;i++) F4[i]+=f4[i]; for(int i=0;i<N5;i++) F5[i]+=f5[i]; } free(f3); free(f4); free(f5); } }
 *Zout=Z; }
// gradients of  sum_T g(T) q(T)  with g(T)=sum G3+G4+G5 over subsets of T (+const g0)
void backward(const double*w,const double*E,double xr,double x31,const double*G3,const double*G4,const double*G5,double g0,double*gt,double*gB,double*gr,double*g31,double*tot,int nth){ init(); double er=exp(xr),e31=exp(x31); double A=0,R=0,L=0; double GT[N]={0},GB[N*N]; memset(GB,0,sizeof GB); omp_set_num_threads(nth);
 #pragma omp parallel for schedule(dynamic,1) collapse(2) reduction(+:A,R,L,GT[:N],GB[:N*N])
 for(int e=4;e<N-1;e++) for(int d=3;d<N-1;d++){ if(d>=e) continue; for(int c=2;c<d;c++) for(int b=1;b<c;b++) for(int a=0;a<b;a++){
  double p5=w[a]*w[b]*w[c]*w[d]*w[e]*E[a*N+b]*E[a*N+c]*E[a*N+d]*E[a*N+e]*E[b*N+c]*E[b*N+d]*E[b*N+e]*E[c*N+d]*E[c*N+e]*E[d*N+e]; int r=(c==a+2)+(d==b+2)+(e==c+2); for(int k=r;k>0;k--) p5*=er;
  const double*Ea=E+a*N,*Eb=E+b*N,*Ec=E+c*N,*Ed=E+d*N,*Ee=E+e*N; double s=0;
  double g5=g0+G5[I5(a,b,c,d,e)]+G4[I4(a,b,c,d)]+G4[I4(a,b,c,e)]+G4[I4(a,b,d,e)]+G4[I4(a,c,d,e)]+G4[I4(b,c,d,e)]+G3[I3(a,b,c)]+G3[I3(a,b,d)]+G3[I3(a,b,e)]+G3[I3(a,c,d)]+G3[I3(a,c,e)]+G3[I3(a,d,e)]+G3[I3(b,c,d)]+G3[I3(b,c,e)]+G3[I3(b,d,e)]+G3[I3(c,d,e)];
  int j0=I4(a,b,c,d),j1=I4(a,b,c,e),j2=I4(a,b,d,e),j3=I4(a,c,d,e),j4=I4(b,c,d,e);
  int k0=I3(a,b,c),k1=I3(a,b,d),k2=I3(a,b,e),k3=I3(a,c,d),k4=I3(a,c,e),k5=I3(a,d,e),k6=I3(b,c,d),k7=I3(b,c,e),k8=I3(b,d,e),k9=I3(c,d,e);
  int l0=a+C2[b],l1=a+C2[c],l2=a+C2[d],l3=a+C2[e],l4=b+C2[c],l5=b+C2[d],l6=b+C2[e],l7=c+C2[d],l8=c+C2[e],l9=d+C2[e];
  for(int f=e+1;f<N;f++){ double q=p5*w[f]*Ea[f]*Eb[f]*Ec[f]*Ed[f]*Ee[f]; if(f==d+2) q*=er; if(f<31) q*=e31; const double*H5=G5+C5[f],*H4=G4+C4[f],*H3=G3+C3[f];
   double g=g5+H5[j0]+H5[j1]+H5[j2]+H5[j3]+H5[j4]+H4[k0]+H4[k1]+H4[k2]+H4[k3]+H4[k4]+H4[k5]+H4[k6]+H4[k7]+H4[k8]+H4[k9]+H3[l0]+H3[l1]+H3[l2]+H3[l3]+H3[l4]+H3[l5]+H3[l6]+H3[l7]+H3[l8]+H3[l9];
   double x=g*q; s+=x; GT[f]+=x; GB[a*N+f]+=x; GB[b*N+f]+=x; GB[c*N+f]+=x; GB[d*N+f]+=x; GB[e*N+f]+=x; if(f==d+2) R+=x; if(f<31) L+=x; }
  A+=s; R+=r*s; GT[a]+=s; GT[b]+=s; GT[c]+=s; GT[d]+=s; GT[e]+=s; GB[a*N+b]+=s; GB[a*N+c]+=s; GB[a*N+d]+=s; GB[a*N+e]+=s; GB[b*N+c]+=s; GB[b*N+d]+=s; GB[b*N+e]+=s; GB[c*N+d]+=s; GB[c*N+e]+=s; GB[d*N+e]+=s; } }
 *tot=A; *gr=R; *g31=L; memcpy(gt,GT,sizeof GT); memcpy(gB,GB,sizeof GB); }
// for every ticket/draw t (colex order): V[t] = sum over 3-,4-,5-subsets of G3,G4,G5 (used for tier sums of any function over all draws)
void gather(const double*G3,const double*G4,const double*G5,double*V,int nth){ init(); omp_set_num_threads(nth);
 #pragma omp parallel for schedule(dynamic,1) collapse(2)
 for(int f=5;f<N;f++) for(int e=4;e<N-1;e++){ if(e>=f) continue; for(int d=3;d<e;d++) for(int c=2;c<d;c++) for(int b=1;b<c;b++) for(int a=0;a<b;a++){ const double*H5=G5+C5[f],*H4=G4+C4[f],*H3=G3+C3[f];
  V[I6(a,b,c,d,e,f)]=G5[I5(a,b,c,d,e)]+H5[I4(a,b,c,d)]+H5[I4(a,b,c,e)]+H5[I4(a,b,d,e)]+H5[I4(a,c,d,e)]+H5[I4(b,c,d,e)]
   +G4[I4(a,b,c,d)]+G4[I4(a,b,c,e)]+G4[I4(a,b,d,e)]+G4[I4(a,c,d,e)]+G4[I4(b,c,d,e)]+H4[I3(a,b,c)]+H4[I3(a,b,d)]+H4[I3(a,b,e)]+H4[I3(a,c,d)]+H4[I3(a,c,e)]+H4[I3(a,d,e)]+H4[I3(b,c,d)]+H4[I3(b,c,e)]+H4[I3(b,d,e)]+H4[I3(c,d,e)]
   +G3[I3(a,b,c)]+G3[I3(a,b,d)]+G3[I3(a,b,e)]+G3[I3(a,c,d)]+G3[I3(a,c,e)]+G3[I3(a,d,e)]+G3[I3(b,c,d)]+G3[I3(b,c,e)]+G3[I3(b,d,e)]+G3[I3(c,d,e)]
   +H3[a+C2[b]]+H3[a+C2[c]]+H3[a+C2[d]]+H3[a+C2[e]]+H3[b+C2[c]]+H3[b+C2[d]]+H3[b+C2[e]]+H3[c+C2[d]]+H3[c+C2[e]]+H3[d+C2[e]]; } } }
// containment sums of an arbitrary table V over all 6-subsets (colex order)
void scatter(const double*V,double*F3,double*F4,double*F5,int nth){ init(); memset(F3,0,N3*8); memset(F4,0,N4*8); memset(F5,0,N5*8); omp_set_num_threads(nth);
 #pragma omp parallel
 { double*f3=calloc(N3,8),*f4=calloc(N4,8),*f5=calloc(N5,8);
 #pragma omp for schedule(dynamic,1) collapse(2)
 for(int f=5;f<N;f++) for(int e=4;e<N-1;e++){ if(e>=f) continue; for(int d=3;d<e;d++) for(int c=2;c<d;c++) for(int b=1;b<c;b++) for(int a=0;a<b;a++){ double q=V[I6(a,b,c,d,e,f)]; int x[6]={a,b,c,d,e,f};
  for(int i=0;i<6;i++){ int y[5],m=0; for(int j=0;j<6;j++) if(j!=i) y[m++]=x[j]; f5[I5(y[0],y[1],y[2],y[3],y[4])]+=q; for(int j=i;j<5;j++){ int z[4]; m=0; for(int k=0;k<5;k++) if(k!=j) z[m++]=y[k]; f4[I4(z[0],z[1],z[2],z[3])]+=q; for(int k=j;k<4;k++){ int u[3]; m=0; for(int l=0;l<4;l++) if(l!=k) u[m++]=z[l]; f3[I3(u[0],u[1],u[2])]+=q; } } } } }
 #pragma omp critical
 { for(int i=0;i<N3;i++) F3[i]+=f3[i]; for(int i=0;i<N4;i++) F4[i]+=f4[i]; for(int i=0;i<N5;i++) F5[i]+=f5[i]; } free(f3); free(f4); free(f5); } }
