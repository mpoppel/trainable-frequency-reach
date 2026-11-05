"""Rigorous interval-arithmetic certificate (Arb via python-flint) for the sign condition of the real-line
best-response field WITH a best-response constant term (Prop. 3(a), constant included), on pi <= Omega <= 8 pi (analytic bound beyond 8 pi, margin 0.010).

Even part of the best response:  E(u) = s0^2 + R^2 / D,
  R = (a + b)/2 - s0*s1,   D = (1 + c)/2 - s1^2   (D = variance of cos(nu x) on the window, > 0),
  a = sinc(u), b = sinc(2 Omega - u), c = sinc(2 Omega - 2u), s1 = sinc(Omega - u), s0 = sinc(Omega).
E'(u) = R * Nd(u) / D^2 with Nd = 2 R' D - R D'.  R > 0 on |u| <= pi/2 (analytic), so sign E' = sign Nd.
Certified here:
  (i)  Nd'(u, Omega) < 0                for |u| <= pi/8,
  (ii) Nd(u, Omega) < 0                 for  pi/8 <= u <= pi/2,
  (iii) Nd(u, Omega) > 0                for -pi/2 <= u <= -pi/8.
With Nd(0, Omega) = 0 (E has its maximum at u = 0) this gives sign(u) Nd < 0 on 0 < |u| <= pi/2.
The odd part (N-) is unchanged from the constant-free proof (certify_signcond.py)."""
import sys
from flint import arb, ctx
ctx.prec = 80
PI = arb.pi()
def iv(lo, hi): return arb((lo + hi) / 2, (hi - lo) / 2)
def fact(n):
    r = arb(1)
    for k in range(2, n + 1): r *= k
    return r
K = 14
def series(u, which):
    tot = arb(0)
    for k in range(K):
        if which == 0:   c, p = arb(1), 2 * k
        elif which == 1:
            if k == 0: continue
            c, p = arb(2 * k), 2 * k - 1
        else:
            if k == 0: continue
            c, p = arb(2 * k * (2 * k - 1)), 2 * k - 2
        tot += (-1) ** k * c * u ** p / fact(2 * k + 1)
    tail = arb(2) ** (2 * K + 2) * arb(2 * K + 2) ** 2 / fact(2 * K + 1)
    return tot + arb(0, tail.upper())
def s_far(z):  return z.sin() / z
def ds_far(z): return (z * z.cos() - z.sin()) / (z * z)
def dds_far(z): return -s_far(z) - 2 * ds_far(z) / z
def pieces(u, O):
    a, a1, a2 = series(u, 0), series(u, 1), series(u, 2)
    z1, z2, z3 = O - u, 2 * O - u, 2 * O - 2 * u
    s1, S1, S2 = s_far(z1), ds_far(z1), dds_far(z1)
    b, B1, B2 = s_far(z2), ds_far(z2), dds_far(z2)
    c, C1, C2 = s_far(z3), ds_far(z3), dds_far(z3)
    s0 = O.sin() / O
    R = (a + b) / 2 - s0 * s1
    R1 = (a1 - B1) / 2 + s0 * S1          # b' = -B1, s1' = -S1
    R2 = (a2 + B2) / 2 - s0 * S2          # b'' = B2, s1'' = S2
    D = (1 + c) / 2 - s1 * s1
    D1 = -C1 + 2 * s1 * S1                # c' = -2 C1, (s1^2)' = -2 s1 S1
    D2 = 2 * C2 - 2 * (S1 * S1 + s1 * S2) # c'' = 4 C2
    return R, R1, R2, D, D1, D2
def Nd(u, O):
    R, R1, R2, D, D1, D2 = pieces(u, O); return 2 * R1 * D - R * D1
def dNd(u, O):
    R, R1, R2, D, D1, D2 = pieces(u, O); return 2 * R2 * D + R1 * D1 - R * D2
def certify(fun, sign, ulo, uhi, Olo, Ohi, depth, st):
    v = sign * fun(iv(ulo, uhi), iv(Olo, Ohi)); st['evals'] += 1
    if v < 0: st['boxes'] += 1; return True
    if depth > 40: return False
    if (uhi - ulo) > (Ohi - Olo) / 8:
        m = (ulo + uhi) / 2
        return certify(fun, sign, ulo, m, Olo, Ohi, depth + 1, st) and certify(fun, sign, m, uhi, Olo, Ohi, depth + 1, st)
    m = (Olo + Ohi) / 2
    return certify(fun, sign, ulo, uhi, Olo, m, depth + 1, st) and certify(fun, sign, ulo, uhi, m, Ohi, depth + 1, st)
if __name__ == "__main__":
    Olo, Ohi = PI, 8 * PI
    jobs = [("Nd' < 0, |u| <= pi/8", dNd, 1, -PI / 8, PI / 8),
            ("Nd < 0, u in [pi/8, pi/2]", Nd, 1, PI / 8, PI / 2),
            ("Nd > 0, u in [-pi/2, -pi/8]", Nd, -1, -PI / 2, -PI / 8)]
    allok = True
    for name, f, sg, a, b in jobs:
        st = dict(evals=0, boxes=0); ok = True; n = 280
        for i in range(n):
            o0 = Olo + (Ohi - Olo) * i / n; o1 = Olo + (Ohi - Olo) * (i + 1) / n
            for j in range(16):
                u0 = a + (b - a) * j / 16; u1 = a + (b - a) * (j + 1) / 16
                ok = ok and certify(f, sg, u0, u1, o0, o1, 0, st)
        print(f"{name:30s} certified={ok}  boxes={st['boxes']} evals={st['evals']}", flush=True); allok &= ok
    print("ALL CERTIFIED" if allok else "FAILED")
