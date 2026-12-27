// Exact evaluator for a set of Loto 6/45 tickets: every draw (8,145,060) x every bonus number (39), no sampling.
// usage: eval tickets.txt   (6 numbers per line)   output: whole-number counts in units of (draw, bonus) outcomes, total 317,657,340
// gcc -O3 -march=native -fopenmp -o eval src/eval.c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t u64; typedef long long ll;
int main(int c,char**v){ static u64 T[4096]; int n=0; FILE*f=fopen(v[1],"r"); int a[6];
  while(fscanf(f,"%d%d%d%d%d%d",a,a+1,a+2,a+3,a+4,a+5)==6){ u64 m=0; for(int i=0;i<6;i++){ if(a[i]<1||a[i]>45) return 2; m|=1ULL<<(a[i]-1);} if(__builtin_popcountll(m)!=6) return 3; T[n++]=m; } fclose(f);
  ll pairs[5]={0},any[5]={0},cum[5]={0},hits[7]={0},nw[4097]={0},n3h[4097]={0}; ll outcomes=0;       // tiers: 0=6, 1=5+1, 2=5, 3=4, 4=3
  #pragma omp parallel for schedule(dynamic) reduction(+:pairs,any,cum,hits,nw,n3h,outcomes) collapse(2)
  for(int p=0;p<45;p++) for(int q=0;q<45;q++){ if(q<=p) continue;
   for(int r=q+1;r<45;r++) for(int s=r+1;s<45;s++) for(int t=s+1;t<45;t++) for(int w=t+1;w<45;w++){
    u64 D=1ULL<<p|1ULL<<q|1ULL<<r|1ULL<<s|1ULL<<t|1ULL<<w; int h[7]={0}; u64 five=0; int bc[45]; int nf=0; u64 F[64];
    for(int i=0;i<n;i++){ int k=__builtin_popcountll(T[i]&D); h[k]++; if(k==5){ if(nf<64) F[nf]=T[i]&~D; nf++; } }
    if(nf>64) exit(4);
    for(int k=0;k<7;k++) hits[k]+=h[k];
    pairs[0]+=39LL*h[6]; pairs[3]+=39LL*h[4]; pairs[4]+=39LL*h[3]; int wt=h[3]+h[4]+h[5]+h[6]; nw[wt]+=39; n3h[h[3]]+=39; outcomes+=39;
    if(h[6]) any[0]+=39; if(h[4]) any[3]+=39; if(h[3]) any[4]+=39;
    // 5+1 and 5: the missing number of the ticket equals the bonus number or not
    if(nf){ memset(bc,0,sizeof bc); for(int i=0;i<nf;i++) bc[__builtin_ctzll(F[i])]++;
      for(int b=0;b<45;b++) if(!(D>>b&1)){ int x=bc[b]; pairs[1]+=x; pairs[2]+=nf-x; any[1]+=x>0; any[2]+=nf-x>0; cum[1]+=(h[6]||x>0); cum[2]+=1; } }
    else if(h[6]) { cum[1]+=39; cum[2]+=39; }
    if(h[6]) cum[0]+=39; if(h[4]||nf||h[6]) cum[3]+=39; if(wt) cum[4]+=39; } }
  const char*N[5]={"6","5+1","5","4","3"}; printf("{\"n\":%d,\"outcomes\":%lld,\"hits\":[",n,outcomes); for(int k=0;k<7;k++) printf("%lld%s",hits[k],k<6?",":"],");
  for(int j=0;j<3;j++){ ll*A=j==0?pairs:j==1?any:cum; printf("\"%s\":{",j==0?"pairs":j==1?"any":"cum"); for(int i=0;i<5;i++) printf("\"%s\":%lld%s",N[i],A[i],i<4?",":"},"); }
  printf("\"nwin\":["); int mx=n; while(mx>0&&!nw[mx]) mx--; for(int i=0;i<=mx;i++) printf("%lld%s",nw[i],i<mx?",":"],"); 
  printf("\"n3\":["); mx=n; while(mx>0&&!n3h[mx]) mx--; for(int i=0;i<=mx;i++) printf("%lld%s",n3h[i],i<mx?",":"]}\n"); return 0; }
