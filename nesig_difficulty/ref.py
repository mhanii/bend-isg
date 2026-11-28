#!/usr/bin/env python3
"""Pure-Python reference of main.bend / main.c (same algorithm, same output).

Used (1) to check the Bend output bit-for-bit on small sizes and (2) as the
"typical research-code" baseline: NeSIG-style pipelines call a planner from
Python for every generated problem.
Usage: python3 ref.py D N K1 K2
"""
import sys

MASK = 0xFFFFFFFF


def hsh(x):
    x &= MASK
    x ^= x >> 16
    x = (x * 2146121005) & MASK
    x ^= x >> 15
    x = (x * 2221713035) & MASK
    x ^= x >> 16
    return x


def main(D, N, K1, K2):
    FULL = (1 << N) - 1
    M3 = sum(1 << (3 * i) for i in range(N))

    def on(s, i):
        return (s >> (3 * i)) & 7

    def put(s, x, y):
        return (s & ~(7 << (3 * x)) & MASK) | (y << (3 * x))

    def clr(s):
        m = 0
        for i in range(N):
            m |= 1 << on(s, i)
        return FULL & ~m

    def heur(s, g):
        x = s ^ g
        return bin((x | (x >> 1) | (x >> 2)) & M3).count("1")

    def dests(s, c, x):
        return (c & ~(1 << x)) | (128 if on(s, x) != 7 else 0)

    def bits(m):
        out = []
        while m:
            b = m & -m
            out.append(b.bit_length() - 1)
            m -= b
        return out

    def walk(k, s, seed):
        for _ in range(k):
            r = hsh(seed)
            c = clr(s)
            cb = bits(c)
            x = cb[r % len(cb)]
            db = bits(dests(s, c, x))
            y = db[(r >> 8) % len(db)]
            s = put(s, x, y)
            seed = r
        return s

    def dfs(s, g, rem, last, acc):
        acc[1] += 1
        h = heur(s, g)
        if h == 0:
            acc[0] += 1
            return
        if h > rem:
            return
        c = clr(s)
        for x in bits(c & ~(1 << last)):
            for y in bits(dests(s, c, x)):
                dfs(put(s, x, y), g, rem - 1, x, acc)

    table = sum(7 << (3 * i) for i in range(N))
    P = 1 << D
    sum_len = sum_nodes = max_nodes = chk = 0
    for p in range(P):
        s0 = walk(K1, table, hsh(p * 2 + 1))
        g = walk(K2, s0, hsh(p * 2 + 2))
        total = 0
        b = heur(s0, g)
        while True:
            acc = [0, 0]
            dfs(s0, g, b, 8, acc)
            total += acc[1]
            if acc[0] > 0 or b >= K2:
                break
            b += 1
        sum_len += b
        sum_nodes += total
        max_nodes = max(max_nodes, total)
        chk = (chk + hsh(b * 65599 + total)) & MASK
    print(f"problems={P} sum_len={sum_len & MASK} sum_nodes={sum_nodes & MASK} "
          f"max_nodes={max_nodes} chk={chk}")


if __name__ == "__main__":
    a = [int(v) for v in sys.argv[1:5]]
    main(*(a + [12, 6, 20, 8][len(a):]))
