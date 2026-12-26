/* sym.c - symmetry-based search: 30 tickets as orbits of a cyclic group acting on the 35 numbers (30/ord base tickets, each with ord images).
 *   maximise sum w - b2 * sum over pairs q[overlap]  under pairwise overlap <= 2 (same measure as anneal2).
 * usage: sym ord seed iters T0 T1 w.f32|- b2 out.txt     the group: numbers in cycles of length ord (randomly assigned), remaining numbers fixed */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
typedef uint64_t u64; typedef int64_t i64; static i64 B[64][9]; static u64 s_[4]; static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
static u64 nx(void){u64 r=rotl(s_[1]*5,7)*9,t=s_[1]<<17; s_[2]^=s_[0];s_[3]^=s_[1];s_[1]^=s_[2];s_[0]^=s_[3];s_[2]^=t;s_[3]=rotl(s_[3],45);return r;} static double ru(void){return (nx()>>11)*0x1.0p-53;}
static i64 rk(u64 m){i64 r=0;int k=0;while(m){int x=__builtin_ctzll(m);m&=m-1;k++;r+=B[x][k];}return r;}
static u64 image(u64 m,const int*p){ u64 o=0; while(m){int x=__builtin_ctzll(m); m&=m-1; o|=1ULL<<p[x];} return o; }
int main(int c,char**a){ int ord=atoi(a[1]); u64 sd=strtoull(a[2],0,10); double it=atof(a[3]),T0=atof(a[4]),T1=atof(a[5]),b2=atof(a[7]); for(int i=0;i<4;i++){sd+=0x9e3779b97f4a7c15ULL;u64 z=sd;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;s_[i]=z^(z>>31);}
  for(int n=0;n<64;n++){B[n][0]=1;for(int k=1;k<9;k++)B[n][k]=n?B[n-1][k-1]+B[n-1][k]:0;} i64 NC=B[35][7]; float*w=NULL; if(strcmp(a[6],"-")){w=malloc(NC*4);FILE*f=fopen(a[6],"rb"); if(!f||fread(w,4,NC,f)!=(size_t)NC)return 1; fclose(f);}
  const double q[8]={.725312*b2,.883256*b2,1.251426*b2,1e9,1e9,1e9,1e9,1e9}; int p[35],id[35]; for(int i=0;i<35;i++)id[i]=i; for(int i=34;i>0;i--){int j=nx()%(i+1),x=id[i];id[i]=id[j];id[j]=x;} for(int i=0;i<35;i++)p[i]=i; for(int k=0;k+ord<=35;k+=ord)for(int i=0;i<ord;i++)p[id[k+i]]=id[k+(i+1)%ord];
  int nb=30/ord; u64 T[30],BT[30]; 
  #define IMG(m) image(m,p)
  double best=-1e300,cur=-1e300; for(int i=0;i<nb;i++){ int ok=0; long tr=0; while(!ok&&tr++<3000000){ u64 m=0; while(__builtin_popcountll(m)<7)m|=1ULL<<(nx()%35); u64 z=m; for(int g=0;g<ord;g++){T[i*ord+g]=z;z=IMG(z);} ok=1; for(int g=0;g<ord&&ok;g++){ if(w&&w[rk(T[i*ord+g])]<-900)ok=0; for(int j=0;j<i*ord+g&&ok;j++)if(__builtin_popcountll(T[j]&T[i*ord+g])>2)ok=0; } } if(!ok){printf("order %d: no start\n",ord);return 0;} }
  #define VAL(X) ({double v=0; int bad=0; for(int i=0;i<30&&!bad;i++){ if(w){double y=w[rk(X[i])]; if(y<-900)bad=1; v+=y;} for(int j=0;j<i;j++){int o=__builtin_popcountll(X[i]&X[j]); if(o>2){bad=1;break;} v-=q[o];}} bad?-1e300:v;})
  cur=best=VAL(T); memcpy(BT,T,sizeof T);
  for(double k=0;k<it;k++){ double te=T0*pow(T1/T0,k/it); int s=nx()%nb; u64 m=T[s*ord]; int ch=ru()<.7?1:2; for(int z=0;z<ch;z++){int x,y; do x=nx()%35; while(!(m>>x&1)); do y=nx()%35; while(m>>y&1); m^=(1ULL<<x)|(1ULL<<y);} u64 N[30]; u64 z=m; for(int g=0;g<ord;g++){N[g]=z;z=IMG(z);} double d=0; int ok=1;
    for(int g=0;g<ord&&ok;g++){ if(w){double y=w[rk(N[g])]; if(y<-900){ok=0;break;} d+=y-w[rk(T[s*ord+g])];} for(int j=0;j<30&&ok;j++){ if(j/ord==s)continue; int o=__builtin_popcountll(N[g]&T[j]); if(o>2)ok=0; d-=q[o]; d+=q[__builtin_popcountll(T[s*ord+g]&T[j])]; } for(int h=0;h<g&&ok;h++){int o=__builtin_popcountll(N[g]&N[h]); if(o>2)ok=0; d-=q[o]; d+=q[__builtin_popcountll(T[s*ord+g]&T[s*ord+h])];} }
    if(!ok)continue; if(d>=0||ru()<exp(d/te)){memcpy(T+s*ord,N,ord*8); cur+=d; if(cur>best+1e-9){best=cur;memcpy(BT,T,sizeof T);} } }
  FILE*f=fopen(a[8],"w"); for(int i=0;i<30;i++){fprintf(f,"%d",i+1); for(int j=0;j<35;j++)if(BT[i]>>j&1)fprintf(f," %d",j+1); fprintf(f,"\n");} fclose(f); int mo=0; for(int i=0;i<30;i++)for(int j=0;j<i;j++){int o=__builtin_popcountll(BT[i]&BT[j]); if(o>mo)mo=o;} if(mo>2){fprintf(stderr,"overlap %d\n",mo);return 2;} return 0; }
