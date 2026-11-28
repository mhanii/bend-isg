#!/usr/bin/env python3
"""Pure-Python reference of main.bend / main.c (same algorithm, same output).
Usage: python3 ref.py DT STEPS DV SB   (keep SB small, e.g. 16: Python is slow)
"""
import sys

MASK = 0xFFFFFFFF
HE = 1 << 24


def hsh(x):
    x &= MASK
    x ^= x >> 16
    x = (x * 2146121005) & MASK
    x ^= x >> 15
    x = (x * 2221713035) & MASK
    x ^= x >> 16
    return x


def C(x): return 1 << (16 + x)
def T(x): return 1 << (12 + x)
def H(x): return 1 << (20 + x)
def sx(k): return k // 3
def sy(k): return k % 3 + (1 if k % 3 >= k // 3 else 0)


def tpre(a):
    if a < 4: return C(a) | T(a) | HE
    if a < 8: return H(a - 4)
    if a < 20: k = a - 8; return H(sx(k)) | C(sy(k))
    k = a - 20; return (1 << k) | C(sx(k)) | HE


def tadd(a):
    if a < 4: return H(a)
    if a < 8: return C(a - 4) | T(a - 4) | HE
    if a < 20: k = a - 8; return (1 << k) | C(sx(k)) | HE
    k = a - 20; return H(sx(k)) | C(sy(k))


def main(DT, L, DV, SB):
    pre = [MASK] * 32; add = [0] * 32; dele = [0] * 32
    TP = [tpre(a) for a in range(32)]; TA = [tadd(a) for a in range(32)]
    init = (15 << 12) | (15 << 16) | HE
    for w in range(1 << DT):
        s, seed = init, hsh(w + 1)
        for _ in range(L):
            r = hsh(seed)
            app = [a for a in range(32) if s & TP[a] == TP[a]]
            a = app[r % len(app)]
            s2 = (s & ~TP[a]) | TA[a]
            pre[a] &= s; add[a] |= s2 & ~s; dele[a] |= s & ~s2
            s, seed = s2, r
    seen = sum(p != MASK for p in pre)
    exact = sum(pre[a] == TP[a] and add[a] == TA[a] and dele[a] == TP[a] for a in range(32))
    am = em = ta = 0
    for j in range(1 << SB):
        s = (j * 2654435761) & 33554431
        for a in range(32):
            t = s & TP[a] == TP[a]; l = s & pre[a] == pre[a]
            am += t != l; ta += t
            if t and l and ((s & ~TP[a]) | TA[a]) != ((s & ~dele[a]) | add[a]):
                em += 1
    print(f"traces={1 << DT} steps={L} seen={seen} exact={exact} app_mismatch={am} "
          f"eff_mismatch={em} true_app={ta}")


if __name__ == "__main__":
    a = [int(v) for v in sys.argv[1:5]]
    main(*(a + [8, 40, 14, 25][len(a):]))
