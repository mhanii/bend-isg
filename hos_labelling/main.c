// C twin of main.bend / ref.py: fleet-scale Hours-of-Service recognition and
// labelling of synthetic tachograph logs (one driver per parallel task).
// Build: cc -O2 -fopenmp main.c -o hos_c ; run: ./hos_c D E
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef uint32_t u32;
enum { DRV = 0, OTH = 1, BRK = 2 };
static u32 hsh(u32 x) {
  x ^= x >> 16; x *= 2146121005u; x ^= x >> 15; x *= 2221713035u; x ^= x >> 16;
  return x;
}
typedef struct { u32 v[11]; } Cnt;  // days ndd edd splits iseq iday iedd irest iweek weeks chk
enum { DAYS, NDD, EDD, SPLITS, ISEQ, IDAY, IEDD, IREST, IWEEK, WEEKS, CHK };

static Cnt driver(u32 d, u32 E) {
  Cnt c = {{0}};
  u32 gseq = 0, gday = 0, gdays = 0, seed = hsh(d + 1);
  u32 seqd = 0, dayd = 0, weekd = 0, split1 = 0, flag = 0, seqidx = 0, eddw = 0, redw = 0;
  for (u32 k = 0; k <= E; k++) {
    u32 t, dur;
    if (k < E) {
      u32 r = hsh(seed); seed = r;
      u32 ch = r & 15, v = r >> 12;
      int endday = gday + 105 > 450 + (r >> 4) % 150;
      int needbrk = !endday && gseq + 105 > 230 + (r >> 4) % 60;
      if (endday) {
        t = BRK;
        if (gdays >= 5) { dur = 2700 + v % 720; gdays = 0; }
        else { dur = 520 + v % 260; gdays++; }
        gseq = gday = 0;
      } else if (needbrk) {
        t = BRK;
        if (ch < 12) { dur = 45 + v % 30; gseq = 0; }
        else if (ch < 15) { dur = 15 + v % 30; gseq /= 2; }
        else { dur = 3 + v % 10; gseq = 0; }
      } else if (ch < 3) { t = OTH; dur = 5 + v % 40; }
      else { t = DRV; dur = 15 + v % 90; gseq += dur; gday += dur; }
    } else { t = BRK; dur = 2700; }
    int isb = t == BRK;
    int wk = isb && dur >= 2700, dr = isb && dur >= 540 && dur < 2700;
    int full = isb && dur >= 45 && dur < 540;
    int sp2 = isb && dur >= 30 && dur < 45 && split1;
    int sp1 = isb && dur >= 15 && dur < 45 && !sp2;
    u32 bt = wk ? 5 : dr ? 4 : full ? 3 : sp2 ? 2 : sp1 ? 1 : 0;
    c.v[CHK] = hsh(c.v[CHK] ^ (t + 4 * (seqidx < 7 ? seqidx : 7) + 32 * bt));
    if (t == DRV) {
      seqd += dur; dayd += dur; weekd += dur;
      if (seqd > 270 && !flag) { c.v[ISEQ]++; flag = 1; }
    }
    int closeday = wk || dr;
    if (closeday) {
      if (dayd > 0) {
        c.v[DAYS]++;
        if (dayd <= 540) c.v[NDD]++; else if (dayd <= 600) c.v[EDD]++; else c.v[IDAY]++;
        if (dayd > 540) { eddw++; if (eddw > 2) c.v[IEDD]++; }
      }
      dayd = 0;
    }
    if (dr && dur < 660) { redw++; if (redw > 3) c.v[IREST]++; }
    if (wk) { c.v[WEEKS]++; if (weekd > 3360) c.v[IWEEK]++; weekd = eddw = redw = 0; }
    if (full || sp2 || closeday) { seqd = split1 = flag = 0; seqidx = closeday ? 0 : seqidx + 1; }
    else if (sp1) split1 = 1;
    if (sp2) c.v[SPLITS]++;
  }
  return c;
}
int main(int argc, char **argv) {
  u32 D = argc > 1 ? atoi(argv[1]) : 10, E = argc > 2 ? atoi(argv[2]) : 400;
  u32 tot[11] = {0};
  #pragma omp parallel for schedule(static) reduction(+:tot[:11])
  for (u32 d = 0; d < (1u << D); d++) {
    Cnt c = driver(d, E);
    for (int i = 0; i < 11; i++) tot[i] += c.v[i];
  }
  printf("drivers=%u days=%u ndd=%u edd=%u splits=%u iseq=%u iday=%u iedd=%u irest=%u iweek=%u weeks=%u chk=%u\n",
         1u << D, tot[0], tot[1], tot[2], tot[3], tot[4], tot[5], tot[6], tot[7], tot[8], tot[9], tot[10]);
  return 0;
}
