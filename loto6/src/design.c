// Algebraic designs: 20 blocks of a linear space with 6-point blocks, points mapped to numbers 1..45 by simulated annealing (swap numbers, swap blocks).
// kind 0: projective plane of order 5 (31 points, 31 lines); kind 1: transversal design TD(6,7) (42 points, 49 blocks).
// usage: design V.f32 kind lam seed seconds       V.f32: float32 value of every ticket in colex order (excluded = -1e9)
// gcc -O3 -march=native -o design src/design.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
typedef uint64_t u64; static u64 s[4]; static u64 rotl(u64 x,int k){return x<<k|x>>(64-k);} static u64 rnd(void){u64 r=rotl(s[1]*5,7)*9,t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;} static double U(void){return (rnd()>>11)*0x1p-53;}
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static float*V; static int CB[46][7]; static int B[64][6],nb,np,P[45],sel[64],R[45]; static double c0;
static double tv(int b){ int x[6]; for(int i=0;i<6;i++){ int y=P[B[b][i]],j=i; while(j>0&&x[j-1]>y){ x[j]=x[j-1]; j--; } x[j]=y; } int r=0; for(int i=0;i<6;i++) r+=CB[x[i]][i+1]; return V[r]; }
static double F(void){ double f=0; memset(R,0,sizeof R); for(int b=0;b<nb;b++) if(sel[b]){ f+=tv(b); for(int i=0;i<6;i++) R[B[b][i]]++; } for(int a=0;a<np;a++) f-=c0*(R[a]*(R[a]-1)/2); return f; }
int main(int c,char**v){ for(int x=0;x<=45;x++) for(int k=0;k<=6;k++){ double q=1; for(int i=0;i<k;i++) q=q*(x-i)/(i+1); CB[x][k]=(int)(q+.5); } V=malloc(8145060*4); FILE*f=fopen(v[1],"rb"); if(fread(V,4,8145060,f)!=8145060) return 2; fclose(f); int kind=atoi(v[2]); c0=atof(v[3])*3300; u64 z=strtoull(v[4],0,10); for(int i=0;i<4;i++){ z+=0x9e3779b97f4a7c15ULL; u64 y=z; y=(y^y>>30)*0xbf58476d1ce4e5b9ULL; y=(y^y>>27)*0x94d049bb133111ebULL; s[i]=y^y>>31; } double T1=atof(v[5]);
 if(kind==0){ int p[31][3],n=0; for(int a=0;a<5;a++) for(int b=0;b<5;b++){ p[n][0]=1;p[n][1]=a;p[n++][2]=b; } for(int b=0;b<5;b++){ p[n][0]=0;p[n][1]=1;p[n++][2]=b; } p[n][0]=0;p[n][1]=0;p[n++][2]=1; np=31; nb=31; for(int l=0;l<31;l++){ int k=0; for(int q=0;q<31;q++) if((p[l][0]*p[q][0]+p[l][1]*p[q][1]+p[l][2]*p[q][2])%5==0) B[l][k++]=q; if(k!=6) return 3; } }
 else { np=42; nb=0; for(int a=0;a<7;a++) for(int b=0;b<7;b++){ for(int g=0;g<6;g++) B[nb][g]=7*g+(a*g+b)%7; nb++; } }
 double bf=-1e18; int bP[45],bs[64]; long it=0; int nr=4; for(int q=0;q<nr;q++){ for(int i=0;i<45;i++) P[i]=i; for(int i=44;i>0;i--){ int j=rnd()%(i+1),x=P[i]; P[i]=P[j]; P[j]=x; } memset(sel,0,sizeof sel); for(int k=0;k<20;){ int b=rnd()%nb; if(!sel[b]){ sel[b]=1; k++; } } double cv=F(),t0=now(),T=.02; for(;;){ if((it&255)==0){ double fr=(now()-t0)/(T1/nr); if(fr>=1) break; T=.02*pow(.0001/.02,fr); } it++;
   int i,j; int kd=rnd()%3; if(kd){ i=rnd()%np; j=rnd()%45; if(i==j) continue; int x=P[i]; P[i]=P[j]; P[j]=x; } else { do i=rnd()%nb; while(!sel[i]); do j=rnd()%nb; while(sel[j]); sel[i]=0; sel[j]=1; }
   double nv=F(); if(nv>=cv||U()<exp((nv-cv)/T)){ cv=nv; if(cv>bf){ bf=cv; memcpy(bP,P,sizeof P); memcpy(bs,sel,sizeof sel); } } else if(kd){ int x=P[i]; P[i]=P[j]; P[j]=x; } else { sel[i]=1; sel[j]=0; } } }
 memcpy(P,bP,sizeof P); memcpy(sel,bs,sizeof sel); F(); long pr=0; for(int a=0;a<np;a++) pr+=R[a]*(R[a]-1)/2; printf("{\"kind\":%d,\"lam\":%s,\"seed\":%s,\"F\":%.8f,\"sumV\":%.8f,\"pairs\":%ld,\"iter\":%ld,\"tickets\":[",kind,v[3],v[4],bf,bf+c0*pr,pr,it); int k=0; for(int b=0;b<nb;b++) if(sel[b]){ int x[6]; for(int i=0;i<6;i++){ int y=P[B[b][i]]+1,j=i; while(j>0&&x[j-1]>y){ x[j]=x[j-1]; j--; } x[j]=y; } printf("%s[%d,%d,%d,%d,%d,%d]",k++?",":"",x[0],x[1],x[2],x[3],x[4],x[5]); } printf("]}\n"); return 0; }
