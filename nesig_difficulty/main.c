// C twin of main.bend: NeSIG-style difficulty evaluation of a batch of
// procedurally generated Blocksworld problems with IDA* (node counts = the
// "planner effort" difficulty signal NeSIG uses as reward).
// Build: cc -O2 -fopenmp main.c -o nesig_c ; run: ./nesig_c D N K1 K2
// Must print exactly the same line as the Bend program for the same args.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef uint32_t u32;

static u32 N;      // number of blocks (2..7); field value 7 = on the table
static u32 FULL;   // (1<<N)-1
static u32 M3;     // bit 3i set for i<N

static u32 hsh(u32 x) {
  x ^= x >> 16; x *= 2146121005u; x ^= x >> 15; x *= 2221713035u; x ^= x >> 16;
  return x;
}
static u32 on(u32 s, u32 i) { return (s >> (3 * i)) & 7; }
static u32 put(u32 s, u32 x, u32 y) { return (s & ~(7u << (3 * x))) | (y << (3 * x)); }
static u32 clr(u32 s) {
  u32 m = 0;
  for (u32 i = 0; i < N; i++) m |= 1u << on(s, i);
  return FULL & ~m;
}
static u32 heur(u32 s, u32 g) {
  u32 x = s ^ g;
  return (u32)__builtin_popcount((x | (x >> 1) | (x >> 2)) & M3);
}
static u32 dests(u32 s, u32 c, u32 x) {
  u32 t = (on(s, x) != 7) ? 128u : 0u;
  return (c & ~(1u << x)) | t;
}
static u32 kth(u32 m, u32 k) {  // index of the k-th (0-based) set bit
  for (;;) { u32 b = m & (0u - m); if (k == 0) return (u32)__builtin_ctz(b); k--; m -= b; }
}
static u32 walk(u32 k, u32 s, u32 seed) {
  for (; k > 0; k--) {
    u32 r = hsh(seed);
    u32 c = clr(s);
    u32 x = kth(c, r % (u32)__builtin_popcount(c));
    u32 d = dests(s, c, x);
    u32 y = kth(d, (r >> 8) % (u32)__builtin_popcount(d));
    s = put(s, x, y);
    seed = r;
  }
  return s;
}
// one IDA* iteration: counts nodes and goal hits with f = g + h <= bound
static void dfs(u32 s, u32 g, u32 rem, u32 last, u32 *sols, u32 *nodes) {
  *nodes += 1;
  u32 h = heur(s, g);
  if (h == 0) { *sols += 1; return; }
  if (h > rem) return;
  u32 c = clr(s);
  u32 xs = c & ~(1u << last);
  while (xs) {
    u32 bx = xs & (0u - xs); xs -= bx;
    u32 x = (u32)__builtin_ctz(bx);
    u32 ds = dests(s, c, x);
    while (ds) {
      u32 by = ds & (0u - ds); ds -= by;
      u32 y = (u32)__builtin_ctz(by);
      dfs(put(s, x, y), g, rem - 1, x, sols, nodes);
    }
  }
}
typedef struct { u32 len, nodes; } Res;
static Res solve(u32 pid, u32 K1, u32 K2) {
  u32 table = 0;
  for (u32 i = 0; i < N; i++) table |= 7u << (3 * i);
  u32 s0 = walk(K1, table, hsh(pid * 2 + 1));
  u32 g = walk(K2, s0, hsh(pid * 2 + 2));
  u32 total = 0;
  for (u32 b = heur(s0, g); ; b++) {
    u32 sols = 0, nodes = 0;
    dfs(s0, g, b, 8, &sols, &nodes);
    total += nodes;
    if (sols > 0 || b >= K2) { Res r = {b, total}; return r; }
  }
}
int main(int argc, char **argv) {
  u32 D = argc > 1 ? atoi(argv[1]) : 12, n = argc > 2 ? atoi(argv[2]) : 6;
  u32 K1 = argc > 3 ? atoi(argv[3]) : 20, K2 = argc > 4 ? atoi(argv[4]) : 8;
  N = n; FULL = (1u << N) - 1; M3 = 0;
  for (u32 i = 0; i < N; i++) M3 |= 1u << (3 * i);
  u32 P = 1u << D;
  u32 sum_len = 0, sum_nodes = 0, max_nodes = 0, chk = 0;
  #pragma omp parallel for schedule(dynamic, 16) reduction(+:sum_len,sum_nodes,chk) reduction(max:max_nodes)
  for (u32 p = 0; p < P; p++) {
    Res r = solve(p, K1, K2);
    sum_len += r.len; sum_nodes += r.nodes;
    if (r.nodes > max_nodes) max_nodes = r.nodes;
    chk += hsh(r.len * 65599u + r.nodes);
  }
  printf("problems=%u sum_len=%u sum_nodes=%u max_nodes=%u chk=%u\n", P, sum_len, sum_nodes, max_nodes, chk);
  return 0;
}
