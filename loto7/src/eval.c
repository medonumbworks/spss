/* eval.c - exact evaluator for a Loto 7 ticket set.
 * Goes through EVERY draw (C(V,7) main sets) and EVERY bonus number (V-7 values), no sampling, no shortcuts.
 * Input file: one ticket per line: "slip n1 n2 n3 n4 n5 n6 n7" (slip = integer label of the payment slip).
 * Usage: eval file [V] ; default V = 35. All printed counts are integers over C(V,7)*(V-7) equally likely outcomes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
typedef uint64_t u64; typedef long long ll;
#define MAXT 512
enum {T7,T61,T6,T51,T5,T41,T4,T31,T01,NOPRIZE};
static const char *NAME[9]={"7","6+1","6","5+1","5","4+1","4","3+1","0+1"};
static inline int tier(int k,int b){
  switch(k){
    case 7: return T7;
    case 6: return b?T61:T6;
    case 5: return b?T51:T5;
    case 4: return b?T41:T4;
    case 3: return b?T31:NOPRIZE;
    case 0: return b?T01:NOPRIZE;
    default: return NOPRIZE;
  }
}
int main(int argc,char**argv){
  if(argc<2){fprintf(stderr,"usage: eval tickets.txt [V]\n");return 1;}
  int V=argc>2?atoi(argv[2]):35;
  FILE*f=fopen(argv[1],"r"); if(!f){perror("open");return 1;}
  static u64 tk[MAXT]; static int slip[MAXT]; int n=0; int a[8];
  while(fscanf(f,"%d %d %d %d %d %d %d %d",&a[0],&a[1],&a[2],&a[3],&a[4],&a[5],&a[6],&a[7])==8){
    u64 m=0; for(int i=1;i<=7;i++){ if(a[i]<1||a[i]>V){fprintf(stderr,"number out of range\n");return 1;} m|=1ULL<<(a[i]-1);}
    if(__builtin_popcountll(m)!=7){fprintf(stderr,"repeated number in ticket\n");return 1;}
    slip[n]=a[0]; tk[n++]=m; if(n==MAXT)break;
  }
  fclose(f);
  /* relabel slips 0..ns-1 */
  int lab[MAXT],ns=0,sl[MAXT];
  for(int i=0;i<n;i++){int j;for(j=0;j<ns;j++)if(lab[j]==slip[i])break; if(j==ns)lab[ns++]=slip[i]; sl[i]=j;}
  ll pair[10]={0}, hits[8]={0};
  ll ev7=0,ev61=0,evge6=0,evge5=0,evany=0,evbig=0,total=0,ndraw=0;
  static ll multi[9][MAXT+1]; static ll loseslips[MAXT+1]; static ll tierany[9]; static ll nwin[MAXT+1];
  #pragma omp parallel
  {
    ll p[10]={0},h[8]={0},e7=0,e61=0,eg6=0,eg5=0,ea=0,eb=0,tt=0,nd=0; ll (*mu)[MAXT+1]=calloc(9,sizeof *mu); ll *ls=calloc(MAXT+1,sizeof(ll)); ll ta[9]={0}; ll*nw=calloc(MAXT+1,sizeof(ll));
    #pragma omp for schedule(dynamic,1) collapse(2)
    for(int d1=1;d1<=V;d1++) for(int d2=1;d2<=V;d2++){
      if(d2<=d1) continue;
      for(int d3=d2+1;d3<=V;d3++) for(int d4=d3+1;d4<=V;d4++) for(int d5=d4+1;d5<=V;d5++) for(int d6=d5+1;d6<=V;d6++) for(int d7=d6+1;d7<=V;d7++){
        u64 D=(1ULL<<(d1-1))|(1ULL<<(d2-1))|(1ULL<<(d3-1))|(1ULL<<(d4-1))|(1ULL<<(d5-1))|(1ULL<<(d6-1))|(1ULL<<(d7-1));
        int k[MAXT]; nd++;
        for(int i=0;i<n;i++){k[i]=__builtin_popcountll(tk[i]&D); h[k[i]]++;}
        for(int b=1;b<=V;b++){
          u64 B=1ULL<<(b-1); if(D&B) continue;
          int c[10]={0}; unsigned char won[MAXT]; memset(won,0,ns);
          for(int i=0;i<n;i++){int t=tier(k[i],(tk[i]&B)!=0); c[t]++; if(t!=NOPRIZE) won[sl[i]]=1;}
          tt++;
          int w=0; for(int t=0;t<9;t++){p[t]+=c[t]; mu[t][c[t]]++; if(c[t])ta[t]++; w+=c[t];}
          p[9]+=c[9]; nw[w]++;
          e7+=c[T7]>0; e61+=c[T61]>0; eb+=(c[T7]+c[T61])>0; eg6+=(c[T7]+c[T61]+c[T6])>0; eg5+=(c[T7]+c[T61]+c[T6]+c[T51]+c[T5])>0; ea+=w>0;
          int lose=0; for(int s=0;s<ns;s++) lose+=!won[s]; ls[lose]++;
        }
      }
    }
    #pragma omp critical
    { for(int i=0;i<10;i++)pair[i]+=p[i]; for(int i=0;i<8;i++)hits[i]+=h[i];
      ev7+=e7;ev61+=e61;evge6+=eg6;evge5+=eg5;evany+=ea;evbig+=eb;total+=tt;ndraw+=nd;
      for(int t=0;t<9;t++){tierany[t]+=ta[t]; for(int m=0;m<=n;m++)multi[t][m]+=mu[t][m];}
      for(int s=0;s<=ns;s++)loseslips[s]+=ls[s]; for(int m=0;m<=n;m++)nwin[m]+=nw[m]; free(mu);free(ls);free(nw);}
  }
  printf("{\n \"V\": %d, \"tickets\": %d, \"slips\": %d, \"draws\": %lld, \"outcomes\": %lld,\n",V,n,ns,ndraw,total);
  printf(" \"hits_pairs\": ["); for(int i=0;i<8;i++)printf("%lld%s",hits[i],i<7?", ":"],\n");
  printf(" \"tier_pairs\": {"); for(int t=0;t<9;t++)printf("\"%s\": %lld%s",NAME[t],pair[t],t<8?", ":"},\n");
  printf(" \"tier_any\": {"); for(int t=0;t<9;t++)printf("\"%s\": %lld%s",NAME[t],tierany[t],t<8?", ":"},\n");
  printf(" \"ev_7\": %lld, \"ev_6p1\": %lld, \"ev_7_or_6p1\": %lld, \"ev_ge6\": %lld, \"ev_ge5\": %lld, \"ev_any\": %lld,\n",ev7,ev61,evbig,evge6,evge5,evany);
  printf(" \"multi\": {"); for(int t=0;t<9;t++){printf("\"%s\": [",NAME[t]); int mx=0; for(int m=0;m<=n;m++)if(multi[t][m])mx=m; for(int m=0;m<=mx;m++)printf("%lld%s",multi[t][m],m<mx?", ":""); printf("]%s",t<8?", ":"},\n");}
  { int mx=0; for(int m=0;m<=n;m++)if(nwin[m])mx=m; printf(" \"winning_tickets_hist\": ["); for(int m=0;m<=mx;m++)printf("%lld%s",nwin[m],m<mx?", ":"],\n"); }
  printf(" \"losing_slips_hist\": ["); for(int s=0;s<=ns;s++)printf("%lld%s",loseslips[s],s<ns?", ":"]\n"); printf("}\n");
  return 0;
}
