/* ann3.c - fast annealing for 30-ticket packings with a pair+triple stand-in for the exact any-prize count.
 *   maximise  f(S2,S3) + K1*sum w1 + K3*sum w3 - P1*max(0,F1 - sum w1) - P3*max(0,F3 - sum w3)      (million outcomes)
 *   f = quadratic in x=(S2-450)/10, y=(S3-275)/20 fitted on exact counts (fitq.py), refitted after every round;  S2 / S3 = exact numbers of outcomes in which 2 / 3 given tickets win together, summed over pairs / triples (table from joint.c)
 *   subject to pairwise overlaps <= 2; tickets with weight < -900 are excluded.
 * usage: ann3 joint.txt w1.f32 w3.f32 c0,c1,c2,c3,c4,c5 rho K1 K3 F1 P1 F3 P3 iters T0 T1 runs seed outprefix [start.txt]     one OpenMP thread per run; every run writes its best set */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
#ifndef N
#define N 30
#endif
#ifndef V
#define V 35
#endif
#ifndef CX
#define CX 450
#define CY 275
#endif
typedef uint64_t u64; typedef int64_t i64; static i64 B[64][9]; static float Q2[8],Q3[3][3][3][3]; static float*w1,*w3; static double K1,K3,F1,P1,F3,P3;
static double CF[6]; static inline double fq(double s2,double s3){double x=(s2-CX)/10,y=(s3-CY)/20; return CF[0]+CF[1]*x+CF[2]*y+CF[3]*x*x+CF[4]*x*y+CF[5]*y*y;}
static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));} typedef struct{u64 s[4];}Rng; static inline u64 nx(Rng*g){u64*s=g->s;u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;} static inline double ru(Rng*g){return ((nx(g)>>11)+.5)*0x1.0p-53;}
static void sd(Rng*g,u64 s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;u64 z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;g->s[i]=z^(z>>31);}}
static inline i64 rk(u64 m){i64 r=0;int k=0;while(m){int x=__builtin_ctzll(m);m&=m-1;k++;r+=B[x][k];}return r;}
static float*rdw(const char*f){FILE*h=fopen(f,"rb"); float*w=malloc(B[V][7]*4); if(!h||fread(w,4,B[V][7],h)!=(size_t)B[V][7]){fprintf(stderr,"weights\n");exit(1);} fclose(h); return w;}
static inline double lin(double x,double y){return K1*x+K3*y-(x<F1?P1*(F1-x):0)-(y<F3?P3*(F3-y):0);}
typedef struct{u64 T[N],A[N][N]; int8_t o[N][N];}St;
static inline float s3of(const St*S,int s,u64 t,const int8_t*o){ float v=0; for(int i=0;i<N;i++){ if(i==s)continue; const float (*q)[3][3]=Q3[o[i]]; for(int j=0;j<i;j++){ if(j==s)continue; v+=q[o[j]][S->o[i][j]][__builtin_popcountll(S->A[i][j]&t)]; } } return v; }
int main(int c,char**a){ if(c<18){fprintf(stderr,"usage\n");return 1;} for(int n=0;n<64;n++){B[n][0]=1;for(int k=1;k<9;k++)B[n][k]=n?B[n-1][k-1]+B[n-1][k]:0;}
  if(sscanf(a[4],"%lf,%lf,%lf,%lf,%lf,%lf",CF,CF+1,CF+2,CF+3,CF+4,CF+5)!=6)return 1; const double RHO=atof(a[5]); const int ZC=!CF[1]&&!CF[2]&&!CF[3]&&!CF[4]&&!CF[5]; FILE*f=fopen(a[1],"r"); int k; while(fscanf(f,"%d",&k)==1){ if(k==2){int o;double v; if(fscanf(f,"%d %lf",&o,&v)!=2)return 1; Q2[o]=v/1e6;} else {int x,y,z,q;double v; if(fscanf(f,"%d %d %d %d %lf",&x,&y,&z,&q,&v)!=5)return 1; Q3[x][y][z][q]=v/1e6;} } fclose(f);
  w1=rdw(a[2]);w3=rdw(a[3]);K1=atof(a[6]);K3=atof(a[7]);F1=atof(a[8]);P1=atof(a[9]);F3=atof(a[10]);P3=atof(a[11]); const i64 it=(i64)atof(a[12]); const double T0=atof(a[13]),T1=atof(a[14]); const int runs=atoi(a[15]); const u64 seed=strtoull(a[16],0,10);
  u64 ST[N]; int ns=0; if(c>18){FILE*g=fopen(a[18],"r"); int z[8]; while(g&&ns<N&&fscanf(g,"%d %d %d %d %d %d %d %d",z,z+1,z+2,z+3,z+4,z+5,z+6,z+7)==8){u64 m=0; for(int i=1;i<8;i++)m|=1ULL<<(z[i]-1); ST[ns++]=m;} }
  #pragma omp parallel for schedule(dynamic,1)
  for(int run=0;run<runs;run++){ Rng g; sd(&g,seed*1000003+run); St*S=malloc(sizeof(St)); int n=0; long tr=0; if(ns==N){memcpy(S->T,ST,sizeof ST);n=N;} while(n<N){u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(nx(&g)%V); i64 r=rk(m); int ok=w1[r]>-900&&w3[r]>-900; for(int i=0;i<n&&ok;i++)if(__builtin_popcountll(S->T[i]&m)>2)ok=0; if(ok)S->T[n++]=m; else if(++tr>5000000){tr=0;n=0;}}
    for(int i=0;i<N;i++)for(int j=0;j<N;j++){S->A[i][j]=S->T[i]&S->T[j];S->o[i][j]=i==j?0:__builtin_popcountll(S->A[i][j]);}
    double W1[N],W3[N],x=0,y=0,s2=0,s3=0; float C3[N]; for(int i=0;i<N;i++){i64 r=rk(S->T[i]);W1[i]=w1[r];W3[i]=w3[r];x+=W1[i];y+=W3[i];for(int j=0;j<i;j++)s2+=Q2[S->o[i][j]];} for(int i=0;i<N;i++){C3[i]=ZC?0:s3of(S,i,S->T[i],S->o[i]);s3+=C3[i]/3;}
    double L=lin(x,y),cur=fq(s2,s3)+L,best=cur; u64 BT[N]; memcpy(BT,S->T,sizeof BT); double te=T0; long acc=0,full=0;
    for(i64 q=0;q<it;q++){ if((q&1023)==0)te=T0*pow(T1/T0,(double)q/it); int s=nx(&g)%N; u64 t=S->T[s]; double p=ru(&g); int ch=p<.7?1:p<.95?2:3; for(int z=0;z<ch;z++){int u,v; do u=nx(&g)%V; while(!(t>>u&1)); do v=nx(&g)%V; while(t>>v&1); t^=(1ULL<<u)|(1ULL<<v);} if(t==S->T[s])continue;
      int8_t o[N]; int ok=1; float d2=0; for(int i=0;i<N;i++){ if(i==s){o[i]=0;continue;} int v=__builtin_popcountll(S->T[i]&t); if(v>2){ok=0;break;} o[i]=v; d2+=Q2[v]-Q2[S->o[s][i]]; } if(!ok)continue;
      i64 r=rk(t); double a1=w1[r],a3=w3[r]; if(a1<-900||a3<-900)continue; double nx1=x-W1[s]+a1,ny=y-W3[s]+a3,dl=lin(nx1,ny)-L,thr=te*log(ru(&g)); if(dl+fq(s2+d2,s3+RHO*d2)-fq(s2,s3)+(ZC?0:0.3)<thr)continue; full++;
      float n3=ZC?0:s3of(S,s,t,o); double d=dl+fq(s2+d2,s3+n3-C3[s])-fq(s2,s3); if(d<thr)continue; s2+=d2; s3+=n3-C3[s];
      acc++; const u64 old=S->T[s]; (void)old; if(!ZC)for(int i=0;i<N;i++){ if(i==s)continue; float z=0; for(int j=0;j<N;j++){ if(j==i||j==s)continue; const u64 aij=S->A[i][j]; z+=Q3[o[i]][S->o[i][j]][o[j]][__builtin_popcountll(aij&t)]-Q3[S->o[s][i]][S->o[i][j]][S->o[s][j]][__builtin_popcountll(aij&S->T[s])]; } C3[i]+=z; }
      S->T[s]=t; for(int i=0;i<N;i++)if(i!=s){S->A[s][i]=S->A[i][s]=S->T[i]&t; S->o[s][i]=S->o[i][s]=o[i];} C3[s]=n3; x=nx1;y=ny;W1[s]=a1;W3[s]=a3;L=lin(x,y); cur+=d; if(cur>best+1e-9){best=cur;memcpy(BT,S->T,sizeof BT);} 
      if(!ZC&&(acc&4095)==0)for(int i=0;i<N;i++)C3[i]=s3of(S,i,S->T[i],S->o[i]); }
    char fn[600]; snprintf(fn,600,"%s_%d.txt",a[17],run); FILE*h=fopen(fn,"w"); for(int i=0;i<N;i++){fprintf(h,"%d",i+1); for(int j=0;j<V;j++)if(BT[i]>>j&1)fprintf(h," %d",j+1); fprintf(h,"\n");} fclose(h);
    #pragma omp critical
    {double u=0,v=0; for(int i=0;i<N;i++){i64 r=rk(BT[i]);u+=w1[r];v+=w3[r];} printf("run %d stand-in objective %.4f w1 %.4f w3 %.4f accepted %ld full evaluations %ld\n",run,best,u,v,acc,full); fflush(stdout);}
    free(S); }
  return 0; }
