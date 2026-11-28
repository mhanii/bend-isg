import Base
# NeSIG difficulty evaluation on the GPU/CPU with Bend 2.
#
# Paper: Núñez-Molina, Mesejo, Fernández-Olivares, "Automated planning
# instance generation with neuro-symbolic AI", Artificial Intelligence (2026),
# doi 10.1016/j.artint.2025.104471 (journal version of NeSIG, arXiv 2301.10280).
# NeSIG trains a generator policy whose reward is the DIFFICULTY of each
# generated problem, measured as the search effort of a planner. Scoring a
# batch of generated problems (run a planner on every one) is the inner loop
# of training. Here: 2^D Blocksworld problems (N blocks, each problem made by a
# random walk of K1 moves from all-on-table, its goal by K2 more moves), each
# solved optimally by IDA* with the admissible "misplaced blocks" heuristic.
# Per problem: optimal plan length (= h*, the label used by Núñez-Molina et al.
# "On Using Admissible Bounds for Learning Forward Search Heuristics") and
# total IDA* node count (= difficulty). The last iteration is explored in full
# (no early exit), so the counts are deterministic.
#
# State: one U32, 3 bits per block i holding what block i sits on (7 = table).
# A move takes a clear block x onto a clear block y != x, or onto the table if
# x is not already there. The same block is never moved twice in a row.
#
# Output must equal `python3 ref.py D N K1 K2` and `./main.c` builds.
# Config below: D=16 N=7 K1=30 K2=14 ->
#   problems=65536 sum_len=286585 sum_nodes=98674466 max_nodes=1094532 chk=3752752350
# Small config D=8 N=7 K1=30 K2=10 (set depth to 8n, k2n to 10n, k2 to 10) ->
#   problems=256 sum_len=963 sum_nodes=186663 max_nodes=54550 chk=2611061392
# The search defs are `?` (unsafe: free recursion), so a check says SOME PROOFS
# FAIL for them; that is expected, `bend` still compiles and runs them.

# ---- configuration (N = 7 blocks) -------------------------------------------
def depth() -> Nat:
  16n

def nblkn() -> Nat:
  7n

# (1 << N) - 1
def fullm() -> U32:
  127

# bit 3i for i < N
def m3() -> U32:
  299593

# every block on the table: field value 7 for i < N
def tablem() -> U32:
  2097151

def k1n() -> Nat:
  30n

def k2n() -> Nat:
  14n

def k2() -> U32:
  14

# ---- helpers ----------------------------------------------------------------
type Acc is Data:
  Acc{a: U32, b: U32}

type Agg is Data:
  Agg{sl: U32, sn: U32, mx: U32, ck: U32}

def hsh(+x: U32) -> U32:
  +a = U32.mul(U32.xor(x, U32.shrn(x, 16n)), 2146121005)
  +b = U32.mul(U32.xor(a, U32.shrn(a, 15n)), 2221713035)
  U32.xor(b, U32.shrn(b, 16n))

# what block x sits on
def on(+s: U32, +x: U32) -> U32:
  U32.and(U32.shrn(s, U32.to_nat(U32.mul(3, x))), 7)

# block x now sits on y
def put(+s: U32, +x: U32, +y: U32) -> U32:
  +sh = U32.to_nat(U32.mul(3, x))
  U32.or(U32.and(s, U32.not(U32.shln(7, sh))), U32.shln(y, sh))

def clr.go(k: Nat, +s: U32, +m: U32) -> U32:
  match k:
    case 0n:
      m
    case 1n+p:
      clr.go(p, U32.shrn(s, 3n), U32.or(m, U32.shln(1, U32.to_nat(U32.and(s, 7)))))

# clear blocks: no block sits on them
def clr(+s: U32) -> U32:
  U32.and(fullm(), U32.not(clr.go(nblkn(), s, 0)))

# misplaced blocks (admissible: a move fixes at most one block)
def heur(+s: U32, +g: U32) -> U32:
  +x = U32.xor(s, g)
  U32.from_nat(U32.popcount(U32.and(U32.or(x, U32.or(U32.shr(x), U32.shrn(x, 2n))), m3())))

# destinations of clear block x: other clear blocks, bit 7 = the table
def dests(+s: U32, +c: U32, +x: U32) -> U32:
  U32.or(U32.and(c, U32.not(U32.shln(1, U32.to_nat(x)))),
    U32.shln(Bool.to_u32(U32.is_ne(on(s, x), 7)), 7n))

# clear the k lowest set bits
def drop(k: Nat, +m: U32) -> U32:
  match k:
    case 0n:
      m
    case 1n+p:
      drop(p, U32.and(m, U32.sub(m, 1)))

# index of the k-th (0-based) set bit of m
def kth(+m: U32, +k: U32) -> U32:
  U32.from_nat(U32.ctz(drop(U32.to_nat(k), m)))

# random walk of k moves (the problem generator)
def walk(k: Nat, +s: U32, +seed: U32) -> U32:
  match k:
    case 0n:
      s
    case 1n+p:
      +r = hsh(seed)
      +c = clr(s)
      +x = kth(c, U32.mod(r, U32.from_nat(U32.popcount(c))))
      +d = dests(s, c, x)
      walk(p, put(s, x, kth(d, U32.mod(U32.shrn(r, 8n), U32.from_nat(U32.popcount(d))))), r)

# ---- IDA* iteration: Acc{solutions, nodes} with f = g + h <= bound ------------
# rem = bound - g
def dfs?(+s: U32, +g: U32, +rem: U32, +last: U32, acc: Acc) -> Acc:
  +h = heur(s, g)
  dfs.goal(U32.is_zero(h), U32.is_gt(h, rem), s, g, rem, last, acc)

def dfs.goal?(z: Bool, gt: Bool, +s: U32, +g: U32, +rem: U32, +last: U32,
              acc: Acc) -> Acc:
  match z:
    case True{}:
      dfs.hit(acc)
    case False{}:
      dfs.prune(gt, s, g, rem, last, acc)

def dfs.hit(acc: Acc) -> Acc:
  match acc:
    case Acc{so, no}:
      Acc{U32.inc(so), U32.inc(no)}

def dfs.prune?(gt: Bool, +s: U32, +g: U32, +rem: U32, +last: U32,
               acc: Acc) -> Acc:
  match gt:
    case True{}:
      dfs.node(acc)
    case False{}:
      +c = clr(s)
      loopx(U32.and(c, U32.not(U32.shln(1, U32.to_nat(last)))), c, s, g,
        U32.sub(rem, 1), dfs.node(acc))

def dfs.node(acc: Acc) -> Acc:
  match acc:
    case Acc{so, no}:
      Acc{so, U32.inc(no)}

# every clear block x (ascending), except the one moved last
def loopx?(+xs: U32, +c: U32, +s: U32, +g: U32, +rem: U32, acc: Acc) -> Acc:
  loopx.go(U32.is_zero(xs), xs, c, s, g, rem, acc)

def loopx.go?(z: Bool, +xs: U32, +c: U32, +s: U32, +g: U32, +rem: U32,
              acc: Acc) -> Acc:
  match z:
    case True{}:
      acc
    case False{}:
      +bx = U32.and(xs, U32.sub(0, xs))
      +x = U32.from_nat(U32.ctz(bx))
      loopx(U32.sub(xs, bx), c, s, g, rem, loopy(dests(s, c, x), x, s, g, rem, acc))

# every destination y of x (ascending, the table last)
def loopy?(+ds: U32, +x: U32, +s: U32, +g: U32, +rem: U32, acc: Acc) -> Acc:
  loopy.go(U32.is_zero(ds), ds, x, s, g, rem, acc)

def loopy.go?(z: Bool, +ds: U32, +x: U32, +s: U32, +g: U32, +rem: U32,
              acc: Acc) -> Acc:
  match z:
    case True{}:
      acc
    case False{}:
      +by = U32.and(ds, U32.sub(0, ds))
      loopy(U32.sub(ds, by), x, s, g, rem,
        dfs(put(s, x, U32.from_nat(U32.ctz(by))), g, rem, x, acc))

# ---- IDA* driver: Acc{optimal length, total nodes} ---------------------------
def ida?(+s0: U32, +g: U32, +b: U32, +total: U32) -> Acc:
  ida.next(dfs(s0, g, b, 8, Acc{0, 0}), s0, g, b, total)

def ida.next?(it: Acc, +s0: U32, +g: U32, +b: U32, +total: U32) -> Acc:
  match it:
    case Acc{+so, no}:
      ida.stop(Bool.or(U32.is_ne(so, 0), U32.is_ge(b, k2())), s0, g, b,
        U32.add(total, no))

def ida.stop?(stop: Bool, +s0: U32, +g: U32, +b: U32, +total: U32) -> Acc:
  match stop:
    case True{}:
      Acc{b, total}
    case False{}:
      ida(s0, g, U32.inc(b), total)

# ---- one generated problem, and the batch ------------------------------------
def score(r: Acc) -> Agg:
  match r:
    case Acc{+len, +nodes}:
      Agg{len, nodes, nodes, hsh(U32.add(U32.mul(len, 65599), nodes))}

def solve(+pid: U32) -> Agg:
  +s0 = walk(k1n(), tablem(), hsh(U32.add(U32.mul(pid, 2), 1)))
  +g = walk(k2n(), s0, hsh(U32.add(U32.mul(pid, 2), 2)))
  score(ida(s0, g, heur(s0, g), 0))

def amerge(a: Agg, b: Agg) -> Agg:
  match a b:
    case Agg{l1, n1, m1, c1} Agg{l2, n2, m2, c2}:
      Agg{U32.add(l1, l2), U32.add(n1, n2), U32.max(m1, m2), U32.add(c1, c2)}

# problems i .. i + 2^d - 1, forked as a balanced tree (one leaf per problem)
def batch(+d: Nat, +i: U32) -> Agg:
  match d:
    case 0n:
      solve(i)
    case 1n+p:
      a b = batch(p, i) batch(p, U32.add(i, U32.shln(1, p)))
      amerge(a, b)

def show(a: Agg) -> String:
  match a:
    case Agg{sl, sn, mx, ck}:
      p = "problems=" ++ U32.show(U32.shln(1, depth()))
      q = " sum_len=" ++ U32.show(sl) ++ " sum_nodes=" ++ U32.show(sn)
      p ++ q ++ " max_nodes=" ++ U32.show(mx) ++ " chk=" ++ U32.show(ck)

def run() -> Agg:
  batch!(depth(), 0)

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(show(run()))
