import Base
# Learning + EXACT verification of a STRIPS world model, in Bend 2.
#
# Paper: Núñez-Molina, Gómez, Geffner, "From Next Token Prediction to (STRIPS)
# World Models" (arXiv 2509.13389, v7 May 2026). STRIPS action models are
# learned from action traces alone, and "correctness can be evaluated exactly":
# the learned model must agree with the true one over exponentially many
# states. That exhaustive check is the compute-heavy, embarrassingly parallel
# part, and it is pure bit arithmetic: the GPU's best case.
#
# Pipeline (all three stages are fork trees):
#   1. 2^DT random-walk traces in the TRUE model (4-block Blocksworld, 25
#      propositional fluents in one U32, 32 ground actions),
#   2. symbolic learner, merged up the tree: pre(a) = AND of the states where a
#      was applied, add(a) = OR of s' & ~s, del(a) = OR of s & ~s'
#      (an unseen action keeps pre = all ones: never applicable),
#   3. exact check on all 2^25 states x 32 actions: applicability mismatches,
#      effect mismatches where both apply, and the true applicable pairs.
#
# Fluents: on(x,y) bit 3x+j (y = j, plus 1 if j >= x), ontable(x) 12+x,
# clear(x) 16+x, holding(x) 20+x, handempty 24.
# Actions: 0-3 pickup(x), 4-7 putdown(x), 8-19 stack(x,y), 20-31 unstack(x,y).
# In this encoding del(a) == pre(a) for every action.
#
# Output must equal `./main.c` (and `python3 ref.py`, which is fine at SB=16):
#   DT=8 STEPS=40 (below) ->
#   traces=256 steps=40 seen=32 exact=32 app_mismatch=0 eff_mismatch=0 true_app=234881024
#   DT=4 STEPS=20 (dtn 4n, stepsn 20n) ->
#   traces=16 steps=20 seen=30 exact=17 app_mismatch=66060288 eff_mismatch=0 true_app=234881024

# ---- configuration ----------------------------------------------------------
def dtn() -> Nat:
  8n

def stepsn() -> Nat:
  40n

# 2^DV verification leaves (4^7 = 16384 = one per GPU lane in a bang)
def dvn() -> Nat:
  14n

# states per leaf = 2^25 / 2^DV
def blkn() -> Nat:
  2048n

def blk() -> U32:
  2048

def he() -> U32:
  16777216

def ones() -> U32:
  4294967295

# ---- the true model ---------------------------------------------------------
def hsh(+x: U32) -> U32:
  +a = U32.mul(U32.xor(x, U32.shrn(x, 16n)), 2146121005)
  +b = U32.mul(U32.xor(a, U32.shrn(a, 15n)), 2221713035)
  U32.xor(b, U32.shrn(b, 16n))

def fc(x: U32) -> U32:
  U32.shln(1, U32.to_nat(U32.add(16, x)))

def ft(x: U32) -> U32:
  U32.shln(1, U32.to_nat(U32.add(12, x)))

def fh(x: U32) -> U32:
  U32.shln(1, U32.to_nat(U32.add(20, x)))

def fo(k: U32) -> U32:
  U32.shln(1, U32.to_nat(k))

def sx(k: U32) -> U32:
  U32.div(k, 3)

def sy(+k: U32) -> U32:
  +j = U32.mod(k, 3)
  U32.add(j, Bool.to_u32(U32.is_ge(j, U32.div(k, 3))))

def tpre.c(r: Bool, +a: U32) -> U32:
  match r:
    case True{}:
      +k = U32.sub(a, 8)
      U32.or(fh(sx(k)), fc(sy(k)))
    case False{}:
      +k = U32.sub(a, 20)
      U32.or(U32.or(fo(k), fc(sx(k))), he())

def tpre.b(q: Bool, r: Bool, +a: U32) -> U32:
  match q:
    case True{}:
      fh(U32.sub(a, 4))
    case False{}:
      tpre.c(r, a)

def tpre.a(p: Bool, q: Bool, r: Bool, +a: U32) -> U32:
  match p:
    case True{}:
      U32.or(U32.or(fc(a), ft(a)), he())
    case False{}:
      tpre.b(q, r, a)

# precondition (and delete list) of action a
def tpre(+a: U32) -> U32:
  tpre.a(U32.is_lt(a, 4), U32.is_lt(a, 8), U32.is_lt(a, 20), a)

def tadd.c(r: Bool, +a: U32) -> U32:
  match r:
    case True{}:
      +k = U32.sub(a, 8)
      U32.or(U32.or(fo(k), fc(sx(k))), he())
    case False{}:
      +k = U32.sub(a, 20)
      U32.or(fh(sx(k)), fc(sy(k)))

def tadd.b(q: Bool, r: Bool, +a: U32) -> U32:
  match q:
    case True{}:
      +x = U32.sub(a, 4)
      U32.or(U32.or(fc(x), ft(x)), he())
    case False{}:
      tadd.c(r, a)

def tadd.a(p: Bool, q: Bool, r: Bool, +a: U32) -> U32:
  match p:
    case True{}:
      fh(a)
    case False{}:
      tadd.b(q, r, a)

# add list of action a
def tadd(+a: U32) -> U32:
  tadd.a(U32.is_lt(a, 4), U32.is_lt(a, 8), U32.is_lt(a, 20), a)

# ---- traces and the learner -------------------------------------------------
type Ml is Data:
  MNil{}
  MCon{pre: U32, add: U32, del: U32, rest: Ml}

# applicable actions of s as a 32-bit mask (k counts the actions down)
def appm(+k: Nat, +s: U32, +m: U32) -> U32:
  match k:
    case 0n:
      m
    case 1n+p:
      +tp = tpre(U32.from_nat(p))
      appm(p, s, U32.or(m, U32.shln(Bool.to_u32(U32.is_eq(U32.and(s, tp), tp)), p)))

def drop(k: Nat, +m: U32) -> U32:
  match k:
    case 0n:
      m
    case 1n+p:
      drop(p, U32.and(m, U32.sub(m, 1)))

def mnew(k: Nat) -> Ml:
  match k:
    case 0n:
      MNil{}
    case 1n+p:
      MCon{ones(), 0, 0, mnew(p)}

# learner update of entry k with the transition s -> s2
def upd(+k: Nat, ml: Ml, +s: U32, +s2: U32) -> Ml:
  match k ml:
    case 0n MCon{pr, ad, de, rest}:
      +np = U32.and(pr, s)
      +na = U32.or(ad, U32.and(s2, U32.not(s)))
      +nd = U32.or(de, U32.and(s, U32.not(s2)))
      MCon{np, na, nd, rest}
    case 1n+p MCon{pr, ad, de, rest}:
      MCon{pr, ad, de, upd(p, rest, s, s2)}
    case _ MNil{}:
      MNil{}

# one random walk of k steps in the true model, learned into ml
def twalk(k: Nat, +s: U32, +seed: U32, ml: Ml) -> Ml:
  match k:
    case 0n:
      ml
    case 1n+p:
      +r = hsh(seed)
      +m = appm(32n, s, 0)
      +a = U32.from_nat(U32.ctz(drop(U32.to_nat(U32.mod(r, U32.from_nat(U32.popcount(m)))), m)))
      +s2 = U32.or(U32.and(s, U32.not(tpre(a))), tadd(a))
      twalk(p, s2, r, upd(U32.to_nat(a), ml, s, s2))

def mmerge(a: Ml, b: Ml) -> Ml:
  match a b:
    case MCon{p1, a1, d1, r1} MCon{p2, a2, d2, r2}:
      MCon{U32.and(p1, p2), U32.or(a1, a2), U32.or(d1, d2), mmerge(r1, r2)}
    case _ _:
      MNil{}

def init() -> U32:
  U32.or(U32.or(U32.shln(15, 12n), U32.shln(15, 16n)), he())

# traces i .. i + 2^d - 1, learned and merged up the fork tree
def learn(+d: Nat, +i: U32) -> Ml:
  match d:
    case 0n:
      twalk(stepsn(), init(), hsh(U32.add(i, 1)), mnew(32n))
    case 1n+p:
      a b = learn(p, i) learn(p, U32.add(i, U32.shln(1, p)))
      mmerge(a, b)

# ---- exact verification -----------------------------------------------------
type V is Data:
  V{am: U32, em: U32, ta: U32}

def vstep(+lp: U32, la: U32, +ld: U32, +tp: U32, tad: U32, +s: U32,
          acc: V) -> V:
  match acc:
    case V{am, em, ta}:
      +t = Bool.to_u32(U32.is_eq(U32.and(s, tp), tp))
      +l = Bool.to_u32(U32.is_eq(U32.and(s, lp), lp))
      +nt = U32.or(U32.and(s, U32.not(tp)), tad)
      +nl = U32.or(U32.and(s, U32.not(ld)), la)
      +x = U32.add(am, U32.xor(t, l))
      +y = U32.add(em, U32.and(U32.and(t, l), Bool.to_u32(U32.is_ne(nt, nl))))
      V{x, y, U32.add(ta, t)}

# one state against every learned entry (entry a = action a)
def vact(ml: Ml, +a: U32, +s: U32, acc: V) -> V:
  match ml:
    case MNil{}:
      acc
    case MCon{pr, ad, de, rest}:
      vact(rest, U32.inc(a), s, vstep(pr, ad, de, tpre(a), tadd(a), s, acc))

# k consecutive state indices from j; index j is state (j * odd) mod 2^25
def vst(+k: Nat, +j: U32, +ml: Ml, acc: V) -> V:
  match k:
    case 0n:
      acc
    case 1n+p:
      +s = U32.and(U32.mul(j, 2654435761), 33554431)
      vst(p, U32.inc(j), ml, vact(ml, 0, s, acc))

def vmerge(a: V, b: V) -> V:
  match a b:
    case V{a1, e1, t1} V{a2, e2, t2}:
      V{U32.add(a1, a2), U32.add(e1, e2), U32.add(t1, t2)}

# leaves i .. i + 2^d - 1, each checking blk() states
def ver(+d: Nat, +i: U32, +ml: Ml) -> V:
  match d:
    case 0n:
      vst(blkn(), U32.mul(i, blk()), ml, V{0, 0, 0})
    case 1n+p:
      a b = ver(p, i, ml) ver(p, U32.add(i, U32.shln(1, p)), ml)
      vmerge(a, b)

# ---- model statistics and main ----------------------------------------------
def mstat(ml: Ml, +a: U32, +seen: U32, +exact: U32) -> U32 & U32:
  match ml:
    case MNil{}:
      (seen, exact)
    case MCon{+pr, +ad, +de, rest}:
      +tp = tpre(a)
      ok = Bool.and(U32.is_eq(pr, tp), Bool.and(U32.is_eq(ad, tadd(a)), U32.is_eq(de, tp)))
      mstat(rest, U32.inc(a),
        U32.add(seen, Bool.to_u32(U32.is_ne(pr, ones()))),
        U32.add(exact, Bool.to_u32(ok)))

def report.go(seen: U32, exact: U32, v: V) -> String:
  match v:
    case V{am, em, ta}:
      p = "traces=" ++ U32.show(U32.shln(1, dtn())) ++ " steps=" ++ U32.show(U32.from_nat(stepsn()))
      q = " seen=" ++ U32.show(seen) ++ " exact=" ++ U32.show(exact)
      r = " app_mismatch=" ++ U32.show(am) ++ " eff_mismatch=" ++ U32.show(em)
      p ++ q ++ r ++ " true_app=" ++ U32.show(ta)

def report(st: U32 & U32, v: V) -> String:
  (seen, exact) = st
  report.go(seen, exact, v)

# learn on the CPU pool (2^DT walks), verify with one bang (2^DV GPU leaves)
def run(+ml: Ml) -> String:
  report(mstat(ml, 0, 0, 0), ver!(dvn(), 0, ml))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(run(learn(dtn(), 0)))
