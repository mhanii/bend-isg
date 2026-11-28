#!/usr/bin/env python3
"""Pure-Python reference (the SPEC) of main.c / main.bend.

Fleet-scale Hours-of-Service (EU 561/2006) recognition and labelling of
tachograph logs, after Fernández-Olivares & Pérez (ICAPS 2020), Vellido-Expósito
et al. (2022) and Vellido, Fdez-Olivares & Pérez (arXiv 2301.05082, 2023).
Their system parses each driver's log against the "HoS tree" (an attribute
grammar compiled to a temporal HTN domain and solved by an HTN planner). Here
the same grammar is recognised by a deterministic left-to-right automaton,
one driver per parallel leaf. Real logs are proprietary, so each driver's log
is synthesised by a seeded behaviour model (some drivers break the rules).

Usage: python3 ref.py D E      (2^D drivers, E generated events each)
"""
import sys

MASK = 0xFFFFFFFF
DRV, OTH, BRK = 0, 1, 2


def hsh(x):
    x &= MASK
    x ^= x >> 16
    x = (x * 2146121005) & MASK
    x ^= x >> 15
    x = (x * 2221713035) & MASK
    x ^= x >> 16
    return x


def driver(d, E):
    # generator state
    gseq = gday = gdays = 0
    seed = hsh(d + 1)
    # recogniser state
    seqd = dayd = weekd = 0
    split1 = flag = seqidx = eddw = redw = 0
    c = dict(days=0, ndd=0, edd=0, splits=0, iseq=0, iday=0, iedd=0, irest=0,
             iweek=0, weeks=0)
    chk = 0
    for k in range(E + 1):
        if k < E:  # ---- behaviour model: next event ----
            r = hsh(seed)
            seed = r
            ch = r & 15
            v = r >> 12
            endday = gday + 105 > 450 + (r >> 4) % 150
            needbrk = (not endday) and gseq + 105 > 230 + (r >> 4) % 60
            if endday:
                t = BRK
                if gdays >= 5:
                    dur = 2700 + v % 720
                    gdays = 0
                else:
                    dur = 520 + v % 260
                    gdays += 1
                gseq = gday = 0
            elif needbrk:
                t = BRK
                if ch < 12:
                    dur = 45 + v % 30; gseq = 0
                elif ch < 15:
                    dur = 15 + v % 30; gseq //= 2
                else:
                    dur = 3 + v % 10; gseq = 0
            elif ch < 3:
                t, dur = OTH, 5 + v % 40
            else:
                t, dur = DRV, 15 + v % 90
                gseq += dur
                gday += dur
        else:      # terminal weekly rest closes the log
            t, dur = BRK, 2700
        # ---- recogniser: classify the event, update the HoS tree state ----
        isb = t == BRK
        wk = isb and dur >= 2700
        dr = isb and 540 <= dur < 2700
        full = isb and 45 <= dur < 540
        sp2 = isb and 30 <= dur < 45 and split1 == 1
        sp1 = isb and 15 <= dur < 45 and not sp2
        btype = 5 if wk else 4 if dr else 3 if full else 2 if sp2 else 1 if sp1 else 0
        chk = hsh(chk ^ (t + 4 * min(seqidx, 7) + 32 * btype))
        if t == DRV:
            seqd += dur; dayd += dur; weekd += dur
            if seqd > 270 and flag == 0:
                c["iseq"] += 1; flag = 1
        closeday = wk or dr
        if closeday:
            if dayd > 0:
                c["days"] += 1
                if dayd <= 540: c["ndd"] += 1
                elif dayd <= 600: c["edd"] += 1
                else: c["iday"] += 1
                if dayd > 540:
                    eddw += 1
                    if eddw > 2: c["iedd"] += 1
            dayd = 0
        if dr and dur < 660:
            redw += 1
            if redw > 3: c["irest"] += 1
        if wk:
            c["weeks"] += 1
            if weekd > 3360: c["iweek"] += 1
            weekd = eddw = redw = 0
        if full or sp2 or closeday:
            seqd = split1 = flag = 0
            seqidx = 0 if closeday else seqidx + 1
        elif sp1:
            split1 = 1
        if sp2: c["splits"] += 1
    return c, chk


KEYS = ["days", "ndd", "edd", "splits", "iseq", "iday", "iedd", "irest", "iweek", "weeks"]


def main(D, E):
    tot = dict.fromkeys(KEYS, 0)
    chk = 0
    for d in range(1 << D):
        c, h = driver(d, E)
        for k in KEYS: tot[k] += c[k]
        chk = (chk + h) & MASK
    print(f"drivers={1 << D} " + " ".join(f"{k}={tot[k] & MASK}" for k in KEYS) + f" chk={chk}")


if __name__ == "__main__":
    a = [int(v) for v in sys.argv[1:3]]
    main(*(a + [10, 400][len(a):]))
