/* joint.c - exact numbers of outcomes (of C(35,7)*28) in which 2 or 3 tickets win at the same time, for every overlap pattern with pairwise overlaps <= 2.
 * output lines: "2 o count" and "3 oAB oAC oBC oABC count" */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
#include <immintrin.h>
typedef uint64_t u64;
int main(void){ long n=0; u64*D=aligned_alloc(64,(6724520+8)*8); int t[7]; for(int i=0;i<7;i++)t[i]=i; while(1){u64 m=0; for(int i=0;i<7;i++)m|=1ULL<<t[i]; D[n++]=m; int i=0; while(i<6&&t[i]+1==t[i+1]){t[i]=i;i++;} t[i]++; if(t[6]>=35)break;} for(int i=0;i<8;i++)D[n+i]=0; const u64 ALL=(1ULL<<35)-1;
  for(int two=1;two>=0;two--)for(int ab=0;ab<3;ab++)for(int ac=0;ac<(two?1:3);ac++)for(int bc=0;bc<(two?1:3);bc++)for(int abc=0;abc<(two?1:3);abc++){ u64 T[3]; int nt=two?2:3;
    if(two){ u64 A=127,B=0; int x=7; for(int i=0;i<ab;i++)B|=1ULL<<i; while(__builtin_popcountll(B)<7)B|=1ULL<<x++; T[0]=A;T[1]=B; }
    else { if(abc>ab||abc>ac||abc>bc)continue; if(ab+ac-abc>7||ab+bc-abc>7||ac+bc-abc>7)continue; int x=0; u64 A=0,B=0,C=0; for(int i=0;i<abc;i++){A|=1ULL<<x;B|=1ULL<<x;C|=1ULL<<x;x++;} for(int i=0;i<ab-abc;i++){A|=1ULL<<x;B|=1ULL<<x;x++;} for(int i=0;i<ac-abc;i++){A|=1ULL<<x;C|=1ULL<<x;x++;} for(int i=0;i<bc-abc;i++){B|=1ULL<<x;C|=1ULL<<x;x++;}
      while(__builtin_popcountll(A)<7)A|=1ULL<<x++; while(__builtin_popcountll(B)<7)B|=1ULL<<x++; while(__builtin_popcountll(C)<7)C|=1ULL<<x++; if(x>35)continue; T[0]=A;T[1]=B;T[2]=C; }
    long s=0;
    #pragma omp parallel for reduction(+:s)
    for(long r=0;r<n;r+=8){ __m512i d=_mm512_load_si512(D+r),w=_mm512_andnot_si512(d,_mm512_set1_epi64(ALL)); for(int i=0;i<nt;i++){ __m512i tk=_mm512_set1_epi64(T[i]),k=_mm512_popcnt_epi64(_mm512_and_si512(tk,d)); __mmask8 f=_mm512_cmpge_epu64_mask(k,_mm512_set1_epi64(4)),m=_mm512_cmpeq_epi64_mask(k,_mm512_set1_epi64(3))|_mm512_testn_epi64_mask(k,k); __m512i win=_mm512_maskz_mov_epi64(m,tk); win=_mm512_mask_mov_epi64(win,f,_mm512_set1_epi64(-1)); w=_mm512_and_si512(w,win); } __mmask8 v=n-r>=8?0xff:(__mmask8)((1u<<(n-r))-1); s+=_mm512_mask_reduce_add_epi64(v,_mm512_popcnt_epi64(w)); }
    if(two)printf("2 %d %ld\n",ab,s); else printf("3 %d %d %d %d %ld\n",ab,ac,bc,abc,s); }
  return 0; }
