/* econ.c - exact evaluation of ticket sets under a popularity model over ALL 6,724,520 x 28 outcomes.
 * For every outcome (D,b): own winners per tier, distribution of other winners (negative binomial), pool rules incl. merged pools and empty tier 6,
 * tax per prize, own sharing, number of own losing slips, and the second-chance draw (one losing slip of all, wheel 7/60 -> 100,000 EUR).
 * usage: econ model.txt S J P61 u NL WNET sets.txt     NL = expected losing slips of the other players, WNET = expected net value of being
 * picked in the second-chance draw; sets.txt lines: "set slip n1..n7".
 */
#include "common.h"
#include <immintrin.h>
typedef struct {uint64_t t[64] __attribute__((aligned(64))); int n,ns,id,sl[64];} Set;
typedef struct {dbl net[9],gross[9],p7,p61,p50_7,p50_61,ds,ds100,dsnet,p1,any,L,ge5,ge6;} Acc;
static Set X[64];
int main(int argc,char**argv){
  if(argc<9){fprintf(stderr,"usage: econ model S J P61 u NL WNET sets\n");return 1;}
  init_tables(); dbl S=atof(argv[2]),J=atof(argv[3]),P61=atof(argv[4]),u=atof(argv[5]),NL=atof(argv[6]),WNET=atof(argv[7]),A_[9];
  int ns=0,a[9]; FILE*g=fopen(argv[8],"r"); if(!g){perror("sets");return 1;}
  while(fscanf(g,"%d %d %d %d %d %d %d %d %d",&a[0],&a[1],&a[2],&a[3],&a[4],&a[5],&a[6],&a[7],&a[8])==9){
    int i; for(i=0;i<ns;i++)if(X[i].id==a[0])break; if(i==ns){if(ns==64)return 1; X[ns].id=a[0];X[ns].n=0;ns++;}
    uint64_t m=0; for(int k=2;k<9;k++){if(a[k]<1||a[k]>V)return 1; m|=1ULL<<(a[k]-1);} if(__builtin_popcountll(m)!=7||X[i].n==64){fprintf(stderr,"bad ticket\n");return 1;} X[i].t[X[i].n]=m; X[i].sl[X[i].n++]=a[1]; }
  fclose(g);
  for(int i=0;i<ns;i++){int lab[64],c=0; for(int k=0;k<X[i].n;k++){int j; for(j=0;j<c;j++)if(lab[j]==X[i].sl[k])break; if(j==c)lab[c++]=X[i].sl[k]; X[i].sl[k]=j;} X[i].ns=c;}
  int8_t*TK=all7(V,NC); dbl*P=load_model(argv[1],TK,A_); float*MK[7]; masses(P,TK,MK); i64 NU=B[U][7]; int8_t*DU=all7(U,NU);
  Acc*TT=calloc(ns,sizeof(Acc)); dbl wsum=0; const dbl wbar=521180.0/NC+1.0*0; const dbl neff=2.2;      /* neff: typical combinations on a losing slip */
  for(int b=0;b<V;b++){ dbl*T[7]; tables_b(P,b,T); const uint64_t bit=1ULL<<b;
    #pragma omp parallel
    { Acc*A=calloc(ns,sizeof(Acc)); dbl ws=0;
      #pragma omp for schedule(static)
      for(i64 r=0;r<NU;r++){ const int8_t*d=DU+r*7; Lam l=lambdas(d,b,S,P,MK,T,NULL); uint64_t Dm=0; for(int i=0;i<7;i++)Dm|=1ULL<<FULL(d[i],b);
        ws+=l.w; const dbl Nl=NL*exp(neff*(log1p(-l.w)-log1p(-wbar))); dbl p6[128],p51[256]; int n6=0,n51=0; const __m512i DD=_mm512_set1_epi64(Dm);
        for(int q=0;q<ns;q++){ const Set*Y=X+q; Acc*Z=A+q; int c[9]={0},k[64]; uint64_t lose=Y->ns>=64?~0ULL:((1ULL<<Y->ns)-1);
          for(int i=0;i<Y->n;i+=8)_mm256_storeu_si256((__m256i*)(k+i),_mm512_cvtepi64_epi32(_mm512_popcnt_epi64(_mm512_and_si512(_mm512_load_si512(Y->t+i),DD))));
          int nw=0; for(int i=0;i<Y->n;i++){ int hb=(Y->t[i]&bit)!=0,t=-1; switch(k[i]){case 7:t=0;break; case 6:t=hb?1:2;break; case 5:t=hb?3:4;break; case 4:t=hb?5:6;break; case 3:t=hb?7:-1;break; case 0:t=hb?8:-1;} if(t>=0){c[t]++;nw++;lose&=~(1ULL<<Y->sl[i]);} }
          const int Lo=__builtin_popcountll(lose); const dbl pds=Lo/(Nl+Lo); Z->ds+=pds; Z->dsnet+=pds*WNET; Z->ds100+=pds*7.0/60; Z->L+=Lo; dbl big=0;
          if(nw){ Z->any+=1; if(c[0]+c[1]+c[2]+c[3]+c[4])Z->ge5+=1; if(c[0]+c[1]+c[2])Z->ge6+=1;
            for(int t=0;t<2;t++)if(c[t]){ dbl pm[64],s50=0; int n=nbpmf(t?l.l61:l.l7,t?A_[1]:1e-6,pm,64); for(int m=0;m<n;m++){dbl x=(t?P61:J)/(m+c[t]); Z->net[t]+=pm[m]*c[t]*tax(x); Z->gross[t]+=pm[m]*c[t]*x; if(x>=50000)s50+=pm[m];} if(t){Z->p61+=1;Z->p50_61+=s50;}else{Z->p7+=1;Z->p50_7+=s50;} big=1-(1-big)*(1-s50); }
            if(c[2]||c[3]){ if(!n6){n6=nbpmf(l.l6,A_[2],p6,128); n51=nbpmf(l.l51,A_[3],p51,256);}
              for(int i=0;i<n6;i++)for(int m=0;m<n51;m++){ const dbl pr=p6[i]*p51[m]; const int W6=i+c[2],W51=m+c[3]; dbl x6=W6?13*u/W6:0,x5=W51?3*u/W51:0; if(!W6)x5=16*u/W51; else if(W51&&x5>x6)x6=x5=16*u/(W6+W51);
                if(c[2]){Z->net[2]+=pr*c[2]*tax(x6);Z->gross[2]+=pr*c[2]*x6;} if(c[3]){Z->net[3]+=pr*c[3]*tax(x5);Z->gross[3]+=pr*c[3]*x5;} } }
            if(c[4]){ dbl x=10*u*inv(l.l5,A_[4],c[4]); Z->net[4]+=c[4]*tax(x); Z->gross[4]+=c[4]*x; }
            if(c[5]||c[6]){ dbl i41=inv(l.l41,A_[5],c[5]?c[5]:1),i4=inv(l.l4,A_[6],c[6]?c[6]:1),x41=3*u*i41,x4=14*u*i4; if(x41<x4)x41=x4=17*u/(1/i41+1/i4); Z->net[5]+=c[5]*tax(x41); Z->gross[5]+=c[5]*x41; Z->net[6]+=c[6]*tax(x4); Z->gross[6]+=c[6]*x4; }
            if(c[7]){ dbl x=7*u*inv(l.l31,A_[7],c[7]); Z->net[7]+=c[7]*tax(x); Z->gross[7]+=c[7]*x; }
            Z->net[8]+=c[8]; Z->gross[8]+=c[8]; }
          Z->p1+=1-(1-big)*(1-pds*7.0/60); } }
      #pragma omp critical
      { wsum+=ws; for(int q=0;q<ns;q++){ dbl*o=(dbl*)&TT[q],*s=(dbl*)&A[q]; for(size_t z=0;z<sizeof(Acc)/sizeof(dbl);z++)o[z]+=s[z]; } }
      free(A); }
    for(int j=0;j<=6;j++)free(T[j]); fprintf(stderr,"bonus %d done\n",b+1); }
  const dbl TOT=(dbl)NC*28; static const char*NM[9]={"7","6+1","6","5+1","5","4+1","4","3+1","0+1"};
  printf("{\"S\":%.0f,\"J\":%.0f,\"P61\":%.0f,\"u\":%.2f,\"NL\":%.0f,\"WNET\":%.2f,\"mean_win_prob_other\":%.8f,\"fair_win_prob\":%.8f,\"sets\":[\n",S,J,P61,u,NL,WNET,wsum/TOT,wbar);
  for(int q=0;q<ns;q++){ Acc*Z=TT+q; dbl tn=0,tg=0; printf(" {\"set\":%d,\"tickets\":%d,\"slips\":%d,\"net\":{",X[q].id,X[q].n,X[q].ns); for(int t=0;t<9;t++){tn+=Z->net[t]/TOT; tg+=Z->gross[t]/TOT; printf("\"%s\":%.10g%s",NM[t],Z->net[t]/TOT,t<8?",":"},\"gross\":{");}
    for(int t=0;t<9;t++)printf("\"%s\":%.10g%s",NM[t],Z->gross[t]/TOT,t<8?",":"},");
    printf("\"net_tiers\":%.10g,\"gross_tiers\":%.10g,\"p7\":%.10g,\"p61\":%.10g,\"p50_7\":%.10g,\"p50_61\":%.10g,\"p_picked_second_chance\":%.10g,\"p_ds100k\":%.10g,\"ds_net\":%.10g,\"P1_ge50k\":%.10g,\"p_any\":%.12g,\"p_ge5\":%.12g,\"p_ge6\":%.12g,\"mean_losing_slips\":%.10g}%s\n",
      tn,tg,Z->p7/TOT,Z->p61/TOT,Z->p50_7/TOT,Z->p50_61/TOT,Z->ds/TOT,Z->ds100/TOT,Z->dsnet/TOT,Z->p1/TOT,Z->any/TOT,Z->ge5/TOT,Z->ge6/TOT,Z->L/TOT,q<ns-1?",":""); }
  printf("]}\n"); return 0;
}
