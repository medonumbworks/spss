// brute force for a tiny lottery: every set of 4 tickets with pairwise at most one common number, exact sum V + lam*covered
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef uint64_t u64; typedef struct{u64 m; double v;} cand; static cand C[1000]; static u64 H[1000][12]; static uint8_t ok[1000][1000],pr[1000][1000];   // lam<0: price per pair of tickets with a common number
int main(int c,char**v){ int n=atoi(v[2]),win=atoi(v[3]); double lam=atof(v[4]),b=-1e18; FILE*f=fopen(v[1],"rb"); if(fread(C,sizeof(cand),n,f)!=n) return 1; int w=(n+63)/64; long sets=0;
 for(int i=0;i<n;i++) for(int j=0;j<n;j++){ int h=__builtin_popcountll(C[i].m&C[j].m); ok[i][j]=h<=1; pr[i][j]=h; if(h>=win) H[i][j>>6]|=1ULL<<(j&63); }
 for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(ok[i][j]){ u64 A[12]; for(int x=0;x<w;x++) A[x]=H[i][x]|H[j][x]; for(int k=j+1;k<n;k++) if(ok[i][k]&&ok[j][k]){ u64 B[12]; for(int x=0;x<w;x++) B[x]=A[x]|H[k][x]; for(int l=k+1;l<n;l++) if(ok[i][l]&&ok[j][l]&&ok[k][l]){ int cv=0; for(int x=0;x<w;x++) cv+=__builtin_popcountll(B[x]|H[l][x]); sets++; double s=C[i].v+C[j].v+C[k].v+C[l].v; if(lam>=0) s+=lam*cv; else s+=lam*(pr[i][j]+pr[i][k]+pr[i][l]+pr[j][k]+pr[j][l]+pr[k][l]); if(s>b) b=s; } } }
 printf("%.8f %ld\n",b,sets); }
