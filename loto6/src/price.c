// Pricing over all 8,145,060 tickets: score(T) = V[T] - sum of 15 pair prices - sum of 6 number prices.
// top(): the K best scores (approximately sorted, heap); count/list of all tickets with score >= thr.
// gcc -O3 -march=native -fopenmp -shared -fPIC -o libprice.so src/price.c
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define N 45
static int C2[N+1],C3[N+1],C4[N+1],C5[N+1],C6[N+1];
static void init(void){ for(long n=0;n<=N;n++){ C2[n]=n*(n-1)/2; C3[n]=n*(n-1)*(n-2)/6; C4[n]=n*(n-1)*(n-2)*(n-3)/24; C5[n]=n*(n-1)*(n-2)*(n-3)*(n-4)/120; C6[n]=n*(n-1)*(n-2)*(n-3)/24*(n-4)*(n-5)/30; } }
// writes indices and scores of all tickets with score>=thr (V finite), returns the number found (may exceed cap; only cap are stored)
long list_ge(const float*V,const double*P,const double*M,double thr,int*idx,float*sc,long cap,double*best,int nth){ init(); long n=0; double B=-1e30; omp_set_num_threads(nth);
 #pragma omp parallel for schedule(dynamic,1) collapse(2) reduction(max:B)
 for(int f=5;f<N;f++) for(int e=4;e<N-1;e++){ if(e>=f) continue; const double*Pf=P+f*N,*Pe=P+e*N; double s2=M[f]+M[e]+Pf[e];
  for(int d=3;d<e;d++){ const double*Pd=P+d*N; double s3=s2+M[d]+Pf[d]+Pe[d]; for(int c=2;c<d;c++){ const double*Pc=P+c*N; double s4=s3+M[c]+Pf[c]+Pe[c]+Pd[c]; for(int b=1;b<c;b++){ const double*Pb=P+b*N; double s5=s4+M[b]+Pf[b]+Pe[b]+Pd[b]+Pc[b]; const float*v=V+C2[b]+C3[c]+C4[d]+C5[e]+C6[f];
   for(int a=0;a<b;a++){ double r=v[a]-(s5+M[a]+Pf[a]+Pe[a]+Pd[a]+Pc[a]+Pb[a]); if(r>B) B=r; if(r>=thr){ long k;
     #pragma omp atomic capture
     k=n++;
     if(k<cap){ idx[k]=a+C2[b]+C3[c]+C4[d]+C5[e]+C6[f]; sc[k]=r; } } } } } } }
 *best=B; return n; }
