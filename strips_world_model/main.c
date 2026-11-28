// C twin of main.bend: learn a propositional STRIPS action model from random
// action traces (pre = AND of pre-states, add = OR of s'&~s, del = OR of s&~s'),
// then verify it EXACTLY against the true model on all 2^25 states x 32 actions
// (4-block Blocksworld, 25 fluents, 32 ground actions).
// Build: cc -O2 -fopenmp main.c -o wm_c ; run: ./wm_c DT STEPS DV SB
//   2^DT traces of STEPS steps; states 0 .. 2^SB-1 (SB=25: all states) are
//   split in 2^DV blocks. State j is visited as (j*2654435761) mod 2^25, a
//   bijection, so SB<25 checks a scattered sample and SB=25 checks every state.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef uint32_t u32;
#define HE (1u << 24)
static u32 hsh(u32 x) {
  x ^= x >> 16; x *= 2146121005u; x ^= x >> 15; x *= 2221713035u; x ^= x >> 16;
  return x;
}
static u32 C_(u32 x) { return 1u << (16 + x); }
static u32 T_(u32 x) { return 1u << (12 + x); }
static u32 H_(u32 x) { return 1u << (20 + x); }
static u32 sx(u32 k) { return k / 3; }
static u32 sy(u32 k) { u32 j = k % 3; return j + (j >= k / 3 ? 1u : 0u); }
// true model (del == pre for every action of this encoding)
static u32 tpre(u32 a) {
  if (a < 4) return C_(a) | T_(a) | HE;                       // pickup(a)
  if (a < 8) return H_(a - 4);                                // putdown(a-4)
  if (a < 20) { u32 k = a - 8; return H_(sx(k)) | C_(sy(k)); }  // stack(x,y)
  u32 k = a - 20; return (1u << k) | C_(sx(k)) | HE;           // unstack(x,y)
}
static u32 tadd(u32 a) {
  if (a < 4) return H_(a);
  if (a < 8) return C_(a - 4) | T_(a - 4) | HE;
  if (a < 20) { u32 k = a - 8; return (1u << k) | C_(sx(k)) | HE; }
  u32 k = a - 20; return H_(sx(k)) | C_(sy(k));
}
static u32 kth(u32 m, u32 k) { while (k--) m &= m - 1; return (u32)__builtin_ctz(m); }
typedef struct { u32 pre, add, del; } E;
int main(int argc, char **argv) {
  u32 DT = argc > 1 ? atoi(argv[1]) : 8, L = argc > 2 ? atoi(argv[2]) : 40;
  u32 DV = argc > 3 ? atoi(argv[3]) : 14;
  u32 SB = argc > 4 ? atoi(argv[4]) : 25;
  E m[32];
  for (int a = 0; a < 32; a++) { m[a].pre = 0xFFFFFFFFu; m[a].add = 0; m[a].del = 0; }
  u32 init = (15u << 12) | (15u << 16) | HE;
  for (u32 w = 0; w < (1u << DT); w++) {
    u32 s = init, seed = hsh(w + 1);
    for (u32 t = 0; t < L; t++) {
      u32 r = hsh(seed), app = 0;
      for (u32 a = 0; a < 32; a++) { u32 p = tpre(a); if ((s & p) == p) app |= 1u << a; }
      u32 a = kth(app, r % (u32)__builtin_popcount(app));
      u32 s2 = (s & ~tpre(a)) | tadd(a);
      m[a].pre &= s; m[a].add |= s2 & ~s; m[a].del |= s & ~s2;
      s = s2; seed = r;
    }
  }
  u32 seen = 0, exact = 0;
  for (u32 a = 0; a < 32; a++) {
    seen += m[a].pre != 0xFFFFFFFFu;
    exact += m[a].pre == tpre(a) && m[a].add == tadd(a) && m[a].del == tpre(a);
  }
  u32 NB = 1u << DV, B = (1u << SB) >> DV;
  u32 am = 0, em = 0, ta = 0;
  #pragma omp parallel for schedule(static) reduction(+:am,em,ta)
  for (u32 i = 0; i < NB; i++) {
    for (u32 j = i * B; j < (i + 1) * B; j++) {
      u32 s = (j * 2654435761u) & 33554431u;  // odd multiplier: a bijection on 2^25
      for (u32 a = 0; a < 32; a++) {
        u32 tp = tpre(a), tad = tadd(a);
        u32 t = (s & tp) == tp, l = (s & m[a].pre) == m[a].pre;
        u32 nt = (s & ~tp) | tad, nl = (s & ~m[a].del) | m[a].add;
        am += t ^ l; em += (t & l) & (nt != nl); ta += t;
      }
    }
  }
  printf("traces=%u steps=%u seen=%u exact=%u app_mismatch=%u eff_mismatch=%u true_app=%u\n",
         1u << DT, L, seen, exact, am, em, ta);
  return 0;
}
