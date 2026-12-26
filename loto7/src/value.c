/* value.c - expected value of EVERY one of the C(35,7)=6,724,520 tickets under a popularity model, by exact summation
 * over all C(35,7)*28 = 188,286,560 outcomes (draw D, bonus b).  No sampling.
 * Method: fixed b -> probability masses by hits through subset sums (inclusion-exclusion) -> payout g_t(D,b) to one extra ticket
 * -> adjoint subset sums give the total of every ticket at once.
 * Pool rules (verified on 300 draws): shares of u (=1% of the fund): 6 13u, 5+1 3u, 5 10u, 4+1 3u, 4 14u, 3+1 7u, 0+1 fixed 1 EUR; an empty tier 6
 * falls to 5+1; if a higher tier would pay less than the next lower one the two pools are merged (6 with 5+1, 4+1 with 4).
 * usage: value model.txt S J P61 u out.bin        out.bin: float32 [NQ+1][C(35,7)] in colex order; expected values per draw; last block = relative popularity
 */
#include "common.h"
enum {Q_P50=0,Q_N61,Q_N6,Q_N51,Q_N5,Q_N41,Q_N4,Q_N31,Q_N01,Q_N7,NQ};      /* P(payout>=50000 via 6+1), net EUR per tier */
static const int KH[9]={6,6,6,5,5,4,4,3,0}, WB[9]={1,1,0,1,0,1,0,1,1};      /* hits, bonus on ticket */
int main(int argc,char**argv){
  if(argc<7){fprintf(stderr,"usage: value model S J P61 u out.bin\n");return 1;}
  init_tables(); dbl S=atof(argv[2]),J=atof(argv[3]),P61=atof(argv[4]),u=atof(argv[5]),A_[9]; int8_t*TK=all7(V,NC); dbl*P=load_model(argv[1],TK,A_); float*MK[7]; masses(P,TK,MK);
  dbl*OUT[NQ]; for(int q=0;q<NQ;q++)OUT[q]=calloc(NC,sizeof(dbl)); i64 NU=B[U][7],NY=B[U][6]; dbl uni[NQ]={0}; int8_t*DU=all7(U,NU); float*g[8]; for(int q=0;q<8;q++)g[q]=malloc(NU*sizeof(float));
  for(int b=0;b<V;b++){ dbl*T[7]; tables_b(P,b,T);
    #pragma omp parallel for schedule(static)
    for(i64 r=0;r<NU;r++){ Lam l=lambdas(DU+r*7,b,S,P,MK,T,NULL); dbl p61[64],p6[128],p51[256]; int n61=nbpmf(l.l61,A_[1],p61,64),n6=nbpmf(l.l6,A_[2],p6,128),n51=nbpmf(l.l51,A_[3],p51,256);
      dbl e=0,e50=0; for(int k=0;k<n61;k++){dbl x=P61/(k+1); e+=p61[k]*tax(x); if(x>=50000)e50+=p61[k];} g[0][r]=e50; g[1][r]=e;
      /* we win tier 6, k others: merged with 5+1 only if 0 < m < 3(k+1)/13 */
      e=0; for(int k=0;k<n6;k++){ dbl c=0; for(int m=1;13*m<3*(k+1)&&m<n51;m++){c+=p51[m]; e+=p6[k]*p51[m]*tax(16*u/(k+1+m));} e+=p6[k]*(1-c)*tax(13*u/(k+1)); } g[2][r]=e;
      /* we win tier 5+1, m others, k winners of tier 6: none -> 16u; 13(m+1) < 3k -> merged */
      e=0; for(int m=0;m<n51;m++){ dbl c=p6[0],ex=p6[0]*tax(16*u/(m+1)); for(int k=13*(m+1)/3+1;k<n6;k++){c+=p6[k]; ex+=p6[k]*tax(16*u/(k+m+1));} ex+=(1-c)*tax(3*u/(m+1)); e+=p51[m]*ex; } g[3][r]=e;
      dbl i41=inv(l.l41,A_[5],1),i4=inv(l.l4,A_[6],1),x41=3*u*i41,x4=14*u*i4; if(x41<x4)x41=x4=17*u/(1/i41+1/i4);
      g[4][r]=tax(10*u*inv(l.l5,A_[4],1)); g[5][r]=tax(x41); g[6][r]=tax(x4); g[7][r]=tax(7*u*inv(l.l31,A_[7],1)); }
    for(int j=0;j<=6;j++)free(T[j]);
    static const dbl CNT[8]={7,7,189,567,7371,12285,102375,102375};           /* tickets per tier for a fixed outcome: mean over a uniformly random ticket */
    for(int q=0;q<8;q++){ dbl s=0; 
      #pragma omp parallel for reduction(+:s)
      for(i64 r=0;r<NU;r++)s+=g[q][r]; 
      uni[q]+=s*CNT[q]; }
    #pragma omp parallel for schedule(dynamic,1)
    for(int q=7;q>=0;q--){ int k=KH[q],top=WB[q]?6:7,list[128],nl=0; for(int s=0;s<128;s++)if(PC[s]>=k&&PC[s]<=top)list[nl++]=s;
      dbl*W[8]={0},co[8]; for(int j=k;j<=top;j++){W[j]=calloc(B[U][j],sizeof(dbl)); co[j]=((j-k)&1?-1.0:1.0)*B[j][k];}
      for(i64 r=0;r<NU;r++){i64 R[128]; ranks(DU+r*7,7,R); dbl x=g[q][r]; for(int j=0;j<nl;j++){int s=list[j]; W[PC[s]][R[s]]+=x;}}
      dbl*o=OUT[q];
      if(WB[q]) for(i64 r=0;r<NY;r++){ int8_t y[6]; unrank6(r,y); i64 R[64]; ranks(y,6,R); dbl s0=0; for(int s=0;s<64;s++)if(PC[s]>=k)s0+=co[PC[s]]*W[PC[s]][R[s]]; o[rank_with_b(y,b)]+=s0; }
      else for(i64 r=0;r<NU;r++){ const int8_t*d=DU+r*7; i64 R[128]; ranks(d,7,R); dbl s0=0; for(int j=0;j<nl;j++){int s=list[j]; s0+=co[PC[s]]*W[PC[s]][R[s]];} i64 z=0; for(int i=0;i<7;i++)z+=B[FULL(d[i],b)][i+1]; o[z]+=s0; }
      for(int j=k;j<=top;j++)free(W[j]); }
    fprintf(stderr,"bonus %d done\n",b+1); }
  const dbl TOT=(dbl)NC*28; dbl s7=0;
  #pragma omp parallel for schedule(static) reduction(+:s7)
  for(i64 r=0;r<NC;r++){ for(int q=0;q<8;q++)OUT[q][r]/=TOT; OUT[Q_N01][r]=296010.0/NC; dbl p7[256],e=0; int n=nbpmf(S*P[r],1e-6,p7,256); for(int k=0;k<n;k++)e+=p7[k]*tax(J/(k+1)); OUT[Q_N7][r]=e/NC; s7+=e/NC; }
  for(int q=0;q<8;q++)uni[q]/=TOT*NC; uni[Q_N01]=296010.0/NC; uni[Q_N7]=s7/NC;
  static const char*NM[NQ]={"P50_61","net61","net6","net51","net5","net41","net4","net31","net01","net7"};
  printf("{\"S\": %.1f, \"J\": %.2f, \"P61\": %.2f, \"u\": %.4f, \"uniform_ticket\": {",S,J,P61,u); dbl tot=0; for(int q=0;q<NQ;q++){printf("\"%s\": %.12g, ",NM[q],uni[q]); if(q)tot+=uni[q];} printf("\"net_total\": %.12g},\n \"mean_over_all_tickets\": {",tot);
  for(int q=0;q<NQ;q++){dbl s=0; for(i64 r=0;r<NC;r++)s+=OUT[q][r]; printf("\"%s\": %.12g%s",NM[q],s/NC,q<NQ-1?", ":"}}\n");}
  FILE*o=fopen(argv[6],"wb"); float*fb=malloc(NC*sizeof(float)); for(int q=0;q<=NQ;q++){ for(i64 r=0;r<NC;r++)fb[r]=q<NQ?OUT[q][r]:P[r]*NC; fwrite(fb,sizeof(float),NC,o); } fclose(o); return 0;
}
