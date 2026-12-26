/* direct6.c - net amount of a tier 3 win (6 hits, no bonus) for given tickets under several crowd models at once, exact:
 * all 5,292 winning outcomes of a ticket, the 189 and 567 crowd tickets of tiers 6 and 5+1 summed one by one, others negative binomial, 6 and 5+1 merged by the rule.
 * mode "proxy": mean expected number of other winners for EVERY ticket = S*(5292 P(t) + 864 M6(t) + 104 M5(t))/5292, M_j = mass of tickets sharing exactly j numbers.
 * usage: direct6 proxy S raw.f64 out.f32   |   direct6 exact S u tickets.txt floor1,floor2,.. raw1.f64 raw2.f64 ...   (floor: lowest allowed crowd ratio, 0 = none)
 * exact prints for every model and floor: net EUR, expected other winners, P(only winner) */
#include "common.h"
static int32_t RL[1<<18],RH[1<<17][8];
static void mk(void){ for(int m=0;m<1<<18;m++){int k=0; i64 r=0; for(int x=0;x<18;x++)if(m>>x&1){k++; if(k<9)r+=B[x][k];} RL[m]=(int32_t)r;} for(int m=0;m<1<<17;m++)for(int s=0;s<8;s++){int k=s; i64 r=0; for(int x=0;x<17;x++)if(m>>x&1){k++; if(k<9)r+=B[x+18][k];} RH[m][s]=(int32_t)r;} }
static inline i64 rk(uint64_t m){ uint32_t lo=m&0x3FFFF,hi=m>>18; return (i64)RL[lo]+RH[hi][__builtin_popcount(lo)]; }
static float*raw(const char*fn,dbl*A_){ dbl*P=malloc(NC*sizeof(dbl)); FILE*f=fopen(fn,"rb"); if(!f||fread(P,8,NC,f)!=(size_t)NC||fread(A_+1,8,8,f)!=8){fprintf(stderr,"raw %s\n",fn);exit(1);} fclose(f); float*q=malloc(NC*sizeof(float)); for(i64 r=0;r<NC;r++)q[r]=P[r]*NC; free(P); return q; }
int main(int c,char**a){
  init_tables(); mk(); dbl S=atof(a[2]);
  if(!strcmp(a[1],"proxy")){ dbl A_[9]; float*q=raw(a[3],A_); dbl*P=malloc(NC*sizeof(dbl)); for(i64 r=0;r<NC;r++)P[r]=q[r]/NC; int8_t*TK=all7(V,NC); float*MK[7]; masses(P,TK,MK); float*o=malloc(NC*sizeof(float)); for(i64 r=0;r<NC;r++)o[r]=S*(5292*P[r]+864.*MK[6][r]+104.*MK[5][r])/5292.; FILE*f=fopen(a[4],"wb"); fwrite(o,4,NC,f); fclose(f); return 0; }
  dbl u=atof(a[3]),FL[4]; int nf=0; for(char*q=strtok(a[5],",");q&&nf<4;q=strtok(NULL,","))FL[nf++]=atof(q); int K=c-6; float*Q[16]; dbl A6[16],A51[16]; for(int k=0;k<K;k++){dbl A_[9]; Q[k]=raw(a[6+k],A_); A6[k]=A_[2]; A51[k]=A_[3];}
  static int T[200000][7]; int n=0; FILE*f=fopen(a[4],"r"); while(fscanf(f,"%d%d%d%d%d%d%d",T[n],T[n]+1,T[n]+2,T[n]+3,T[n]+4,T[n]+5,T[n]+6)==7)n++; fclose(f); dbl(*R)[16][4]=calloc(n,sizeof(*R)),(*L)[16][4]=calloc(n,sizeof(*L)),(*Z)[16][4]=calloc(n,sizeof(*Z)); dbl m0=S/NC;
  #pragma omp parallel for schedule(dynamic,4)
  for(int i=0;i<n;i++){ uint64_t t=0; for(int j=0;j<7;j++)t|=1ULL<<(T[i][j]-1);
    for(int mi=0;mi<7;mi++)for(int y=0;y<35;y++){ if(t>>y&1)continue; int miss=T[i][mi]-1; uint64_t D=(t&~(1ULL<<miss))|1ULL<<y; int d[7],o[28],nd=0,no=0; for(int x=0;x<35;x++)if(D>>x&1)d[nd++]=x; else o[no++]=x;
      dbl W[16]={0},Wb[16][28]={{0}},Y[16][28]={{0}};
      for(int p=0;p<7;p++)for(int z=0;z<28;z++){ i64 r=rk((D&~(1ULL<<d[p]))|1ULL<<o[z]); for(int k=0;k<K;k++){dbl x=Q[k][r]; W[k]+=x; Wb[k][z]+=x;} }
      for(int p=0;p<7;p++)for(int q=0;q<p;q++){ uint64_t e=D&~(1ULL<<d[p])&~(1ULL<<d[q]); for(int z=0;z<28;z++){uint64_t e1=e|1ULL<<o[z]; for(int w=0;w<z;w++){ i64 r=rk(e1|1ULL<<o[w]); for(int k=0;k<K;k++){dbl x=Q[k][r]; Y[k][z]+=x; Y[k][w]+=x;} } } }
      for(int z=0;z<28;z++){ if(o[z]==miss)continue; dbl R0[16],p0[16]; for(int k=0;k<K;k++){ dbl l60=m0*(W[k]-Wb[k][z]),l51=m0*Y[k][z],r5=1/A51[k],q5=l51/(r5+l51),P5[16]; P5[0]=pow(r5/(r5+l51),r5); for(int m=1;m<16;m++)P5[m]=P5[m-1]*q5*(m-1+r5)/m;
        for(int h=0;h<nf;h++){ dbl l6=l60<FL[h]*m0*189?FL[h]*m0*189:l60; if(h&&l6==l60){R[i][k][h]+=R0[k]; L[i][k][h]+=l60; Z[i][k][h]+=p0[k]; continue;}
          dbl r6=1/A6[k],q6=l6/(r6+l6),p=pow(r6/(r6+l6),r6),e=0; Z[i][k][h]+=p; if(!h)p0[k]=p; for(int j=0;j<60&&(j<6||p>1e-11);j++){ dbl s=0,x=0; for(int m=1;13*m<3*(j+1)&&m<16;m++){s+=P5[m]; x+=P5[m]*tax(16*u/(j+1+m));} e+=p*(x+(1-s)*tax(13*u/(j+1))); p*=q6*(j+r6)/(j+1); } R[i][k][h]+=e; L[i][k][h]+=l6; if(!h)R0[k]=e; } } } }
  }
  for(int i=0;i<n;i++){ for(int j=0;j<7;j++)printf("%d ",T[i][j]); for(int k=0;k<K;k++)for(int h=0;h<nf;h++)printf("%.3f %.4f %.4f ",R[i][k][h]/5292,L[i][k][h]/5292,Z[i][k][h]/5292); printf("\n"); }
  return 0; }
