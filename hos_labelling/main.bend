import Base
# Fleet-scale Hours-of-Service recognition of tachograph logs, in Bend 2.
#
# Papers: Fernández-Olivares & Pérez, "Driver Activity Recognition by Means of
# Temporal HTN Planning" (ICAPS 2020); Vellido-Expósito et al. (2022);
# Vellido, Fdez-Olivares & Pérez, "Discovering and Explaining Driver Behaviour
# under HoS Regulations" (arXiv 2301.05082). Their system parses each driver's
# event log against the "HoS tree" of EU regulation 561/2006 (an attribute
# grammar compiled into a temporal HTN domain) to label every activity and find
# infractions. Here the same grammar is recognised by a left-to-right
# automaton: one driver per leaf of a balanced fork tree, one flat tail loop
# per driver. Logs are synthesised by a seeded behaviour model (real logs are
# proprietary). The SPEC is ref.py; main.c is its C twin.
#
# Events: t = 0 driving, 1 other work, 2 break/rest; dur in minutes.
# Per driver: days, normal (<= 9 h) and extended (<= 10 h) driving days, split
# breaks (15 + 30 min), infractions (sequence > 4.5 h without a qualifying
# break, day > 10 h, > 2 extended days a week, > 3 reduced rests a week, week
# > 56 h), weeks, and a checksum over every activity's label.
#
# Output must equal `python3 ref.py D E` and `./main.c` builds.
#   D=18 E=400 (below) ->
#   drivers=262144 days=8398235 ndd=7783781 edd=86137 splits=186720 iseq=2130391 iday=528317 iedd=1530 irest=224354 iweek=0 weeks=1579546 chk=2497499241
#   D=10 E=400 (depth 10n) ->
#   drivers=1024 days=32760 ndd=30371 edd=322 splits=691 iseq=8339 iday=2067 iedd=8 irest=901 iweek=0 weeks=6167 chk=1328949460

# ---- configuration ----------------------------------------------------------
def depth() -> Nat:
  18n

def events() -> Nat:
  400n

# ---- helpers ----------------------------------------------------------------
def hsh(+x: U32) -> U32:
  +a = U32.mul(U32.xor(x, U32.shrn(x, 16n)), 2146121005)
  +b = U32.mul(U32.xor(a, U32.shrn(a, 15n)), 2221713035)
  U32.xor(b, U32.shrn(b, 16n))

def bu(c: Bool) -> U32:
  Bool.to_u32(c)

# 1 - x for a 0/1 word
def neg(x: U32) -> U32:
  U32.xor(x, 1)

# ---- the behaviour model (event generator) ----------------------------------
type G is Data:
  G{gseq: U32, gday: U32, gdays: U32, seed: U32}

type Ev is Data:
  Ev{t: U32, dur: U32, g: G}

def gen.day(wk: Bool, +gdays: U32, +r: U32, +v: U32) -> Ev:
  match wk:
    case True{}:
      Ev{2, U32.add(2700, U32.mod(v, 720)), G{0, 0, 0, r}}
    case False{}:
      Ev{2, U32.add(520, U32.mod(v, 260)), G{0, 0, U32.inc(gdays), r}}

def gen.brk2(q: Bool, +gseq: U32, +gday: U32, +gdays: U32, +r: U32,
             +v: U32) -> Ev:
  match q:
    case True{}:
      Ev{2, U32.add(15, U32.mod(v, 30)), G{U32.div(gseq, 2), gday, gdays, r}}
    case False{}:
      Ev{2, U32.add(3, U32.mod(v, 10)), G{0, gday, gdays, r}}

def gen.brk(p: Bool, q: Bool, +gseq: U32, +gday: U32, +gdays: U32, +r: U32,
            +v: U32) -> Ev:
  match p:
    case True{}:
      Ev{2, U32.add(45, U32.mod(v, 30)), G{0, gday, gdays, r}}
    case False{}:
      gen.brk2(q, gseq, gday, gdays, r, v)

def gen.drv(o: Bool, +gseq: U32, +gday: U32, +gdays: U32, +r: U32,
            +v: U32) -> Ev:
  match o:
    case True{}:
      Ev{1, U32.add(5, U32.mod(v, 40)), G{gseq, gday, gdays, r}}
    case False{}:
      +dd = U32.add(15, U32.mod(v, 90))
      Ev{0, dd, G{U32.add(gseq, dd), U32.add(gday, dd), gdays, r}}

def gen.b(nb: Bool, +gseq: U32, +gday: U32, +gdays: U32, +r: U32, +ch: U32,
          +v: U32) -> Ev:
  match nb:
    case True{}:
      gen.brk(U32.is_lt(ch, 12), U32.is_lt(ch, 15), gseq, gday, gdays, r, v)
    case False{}:
      gen.drv(U32.is_lt(ch, 3), gseq, gday, gdays, r, v)

def gen.a(ed: Bool, nb: Bool, +gseq: U32, +gday: U32, +gdays: U32, +r: U32,
          +ch: U32, +v: U32) -> Ev:
  match ed:
    case True{}:
      gen.day(U32.is_ge(gdays, 5), gdays, r, v)
    case False{}:
      gen.b(nb, gseq, gday, gdays, r, ch, v)

# next event: end the day (rest), take a break, or keep working
def gen(g: G) -> Ev:
  match g:
    case G{+gseq, +gday, +gdays, seed}:
      +r = hsh(seed)
      +r4 = U32.shrn(r, 4n)
      +ed = U32.is_gt(U32.add(gday, 105), U32.add(450, U32.mod(r4, 150)))
      nb = Bool.and(Bool.not(ed), U32.is_gt(U32.add(gseq, 105), U32.add(230, U32.mod(r4, 60))))
      gen.a(ed, nb, gseq, gday, gdays, r, U32.and(r, 15), U32.shrn(r, 12n))

# ---- the HoS recogniser -----------------------------------------------------
# sequence/day/week state
type R is Data:
  R{seqd: U32, dayd: U32, weekd: U32, split1: U32, flag: U32, seqidx: U32, eddw: U32, redw: U32}

# counters
type Cn is Data:
  Cn{days: U32, ndd: U32, edd: U32, splits: U32, iseq: U32, iday: U32, iedd: U32, irest: U32, iweek: U32, weeks: U32, chk: U32}

type St is Data:
  St{r: R, c: Cn}

type GS is Data:
  GS{g: G, s: St}

# one event: every decision is a 0/1 word, every select a multiplication, so
# the loop body has no data-dependent branch
def rec.go(+t: U32, +dur: U32, r: R, c: Cn) -> St:
  match r c:
    case R{seqd, dayd, weekd, +split1, +flag, +seqidx, eddw, redw} Cn{days, ndd, edd, splits, iseq, iday, iedd, irest, iweek, weeks, chk}:
      +isb = bu(U32.is_eq(t, 2))
      +isd = bu(U32.is_eq(t, 0))
      +wk = U32.and(isb, bu(U32.is_ge(dur, 2700)))
      +dr = U32.and(U32.and(isb, bu(U32.is_ge(dur, 540))), bu(U32.is_lt(dur, 2700)))
      +full = U32.and(U32.and(isb, bu(U32.is_ge(dur, 45))), bu(U32.is_lt(dur, 540)))
      +mid = U32.and(U32.and(isb, bu(U32.is_ge(dur, 30))), bu(U32.is_lt(dur, 45)))
      +sp2 = U32.and(mid, split1)
      +sp1 = U32.and(U32.and(U32.and(isb, bu(U32.is_ge(dur, 15))), bu(U32.is_lt(dur, 45))), neg(sp2))
      +bt = U32.add(U32.add(U32.add(U32.mul(wk, 5), U32.mul(dr, 4)), U32.add(U32.mul(full, 3), U32.mul(sp2, 2))), sp1)
      +lab = U32.add(U32.add(t, U32.mul(4, U32.min(seqidx, 7))), U32.mul(32, bt))
      +dd = U32.mul(isd, dur)
      +seqd1 = U32.add(seqd, dd)
      +dayd1 = U32.add(dayd, dd)
      +weekd1 = U32.add(weekd, dd)
      +ns = U32.and(U32.and(isd, bu(U32.is_gt(seqd1, 270))), neg(flag))
      +flag1 = U32.or(flag, ns)
      +cd = U32.or(wk, dr)
      +hd = U32.and(cd, bu(U32.is_gt(dayd1, 0)))
      +ex = U32.and(hd, bu(U32.is_gt(dayd1, 540)))
      +eddw1 = U32.add(eddw, ex)
      +rd = U32.and(dr, bu(U32.is_lt(dur, 660)))
      +redw1 = U32.add(redw, rd)
      +nwk = neg(wk)
      +rs = U32.or(U32.or(full, sp2), cd)
      +nrs = neg(rs)
      +ncd = neg(cd)
      n0 = U32.mul(seqd1, nrs)
      n1 = U32.mul(dayd1, ncd)
      n2 = U32.mul(weekd1, nwk)
      n3 = U32.mul(nrs, U32.or(sp1, split1))
      n4 = U32.mul(flag1, nrs)
      n5 = U32.add(U32.mul(nrs, seqidx), U32.mul(U32.mul(rs, ncd), U32.inc(seqidx)))
      n6 = U32.mul(eddw1, nwk)
      n7 = U32.mul(redw1, nwk)
      c0 = U32.add(days, hd)
      c1 = U32.add(ndd, U32.and(hd, bu(U32.is_le(dayd1, 540))))
      c2 = U32.add(edd, U32.and(ex, bu(U32.is_le(dayd1, 600))))
      c3 = U32.add(splits, sp2)
      c4 = U32.add(iseq, ns)
      c5 = U32.add(iday, U32.and(hd, bu(U32.is_gt(dayd1, 600))))
      c6 = U32.add(iedd, U32.and(ex, bu(U32.is_gt(eddw1, 2))))
      c7 = U32.add(irest, U32.and(rd, bu(U32.is_gt(redw1, 3))))
      c8 = U32.add(iweek, U32.and(wk, bu(U32.is_gt(weekd1, 3360))))
      c9 = U32.add(weeks, wk)
      c10 = hsh(U32.xor(chk, lab))
      St{R{n0, n1, n2, n3, n4, n5, n6, n7}, Cn{c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10}}

def rec(+t: U32, +dur: U32, s: St) -> St:
  match s:
    case St{r, c}:
      rec.go(t, dur, r, c)

def step(ev: Ev, s: St) -> GS:
  match ev:
    case Ev{+t, +dur, g}:
      GS{g, rec(t, dur, s)}

def adv(gs: GS) -> GS:
  match gs:
    case GS{g, s}:
      step(gen(g), s)

def fin.c(s: St) -> Cn:
  match s:
    case St{r, c}:
      c

# the terminal weekly rest closes the log
def fin(gs: GS) -> Cn:
  match gs:
    case GS{g, s}:
      fin.c(rec(2, 2700, s))

# one driver: a flat loop over k generated events
def drive(k: Nat, gs: GS) -> Cn:
  match k:
    case 0n:
      fin(gs)
    case 1n+p:
      drive(p, adv(gs))

def driver(+d: U32) -> Cn:
  +z = {0 : U32}
  st = {St{R{z, z, z, z, z, z, z, z}, Cn{z, z, z, z, z, z, z, z, z, z, z}} : St}
  drive(events(), GS{G{z, z, z, hsh(U32.inc(d))}, st})

def cmerge(a: Cn, b: Cn) -> Cn:
  match a b:
    case Cn{a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10} Cn{b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10}:
      Cn{U32.add(a0, b0), U32.add(a1, b1), U32.add(a2, b2), U32.add(a3, b3), U32.add(a4, b4), U32.add(a5, b5), U32.add(a6, b6), U32.add(a7, b7), U32.add(a8, b8), U32.add(a9, b9), U32.add(a10, b10)}

# drivers i .. i + 2^d - 1
def fleet(+d: Nat, +i: U32) -> Cn:
  match d:
    case 0n:
      driver(i)
    case 1n+p:
      a b = fleet(p, i) fleet(p, U32.add(i, U32.shln(1, p)))
      cmerge(a, b)

def kv(k: String, v: U32) -> String:
  " " ++ k ++ "=" ++ U32.show(v)

def show(c: Cn) -> String:
  match c:
    case Cn{days, ndd, edd, splits, iseq, iday, iedd, irest, iweek, weeks, chk}:
      p = "drivers=" ++ U32.show(U32.shln(1, depth())) ++ kv("days", days) ++ kv("ndd", ndd)
      q = kv("edd", edd) ++ kv("splits", splits) ++ kv("iseq", iseq) ++ kv("iday", iday)
      r = kv("iedd", iedd) ++ kv("irest", irest) ++ kv("iweek", iweek) ++ kv("weeks", weeks)
      p ++ q ++ r ++ kv("chk", chk)

def run() -> Cn:
  fleet!(depth(), 0)

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(show(run()))
