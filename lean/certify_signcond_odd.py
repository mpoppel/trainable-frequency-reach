"""Rigorous interval-arithmetic certificate (Arb via python-flint) for the sign condition of the real-line best-response
field on pi <= Omega <= 6 pi:
  (i)  N+'(u,Omega) < 0 and N-'(u,Omega) < 0 for |u| <= 0.2 pi,
  (ii) sign(u) N+(u,Omega) < 0 and sign(u) N-(u,Omega) < 0 for 0.2 pi <= |u| <= pi/2.
Together with N+-(0,Omega)=0 this gives sign(u) N+- < 0 on 0 < |u| <= pi/2 (mean value theorem)."""
import flint, sys
from flint import arb, ctx
ctx.prec = 80
PI = arb.pi()
def iv(lo, hi): return arb((lo+hi)/2, (hi-lo)/2)   # lo, hi arb -> ball containing [lo,hi]
def fact(n):
    r = arb(1)
    for k in range(2, n+1): r *= k
    return r
K = 14
def series(u, which):
    # s, s', s'' via Taylor series with rigorous tail (|u| <= 2): term_k for s = (-1)^k u^{2k}/(2k+1)!
    tot = arb(0)
    for k in range(K):
        if which == 0:   c, p = arb(1), 2*k
        elif which == 1:
            if k == 0: continue
            c, p = arb(2*k), 2*k-1
        else:
            if k == 0: continue
            c, p = arb(2*k*(2*k-1)), 2*k-2
        tot += (-1)**k * c * u**p / fact(2*k+1)
    tail = arb(2)**(2*K+2) * arb(2*K+2)**2 / fact(2*K+1)       # crude bound on the omitted terms for |u|<=2
    return tot + arb(0, tail.upper())
def s_far(z):  return z.sin()/z
def ds_far(z): return (z*z.cos()-z.sin())/(z*z)
def dds_far(z): return -s_far(z) - 2*ds_far(z)/z
def parts(u, O):
    a, da, dda = series(u, 0), series(u, 1), series(u, 2)
    z1, z2 = 2*O - u, 2*O - 2*u
    return a, da, dda, s_far(z1), ds_far(z1), dds_far(z1), s_far(z2), ds_far(z2), dds_far(z2)
def Np(u, O):
    a, da, dda, b, db, ddb, c, dc, ddc = parts(u, O)
    return 2*(da - db)*(1 + c) + 2*(a + b)*dc
def Nm(u, O):
    a, da, dda, b, db, ddb, c, dc, ddc = parts(u, O)
    return 2*(da + db)*(1 - c) - 2*(a - b)*dc
def dNp(u, O):
    a, da, dda, b, db, ddb, c, dc, ddc = parts(u, O)
    return 2*(dda + ddb)*(1 + c) - 2*(da - db)*dc - 4*(a + b)*ddc
def dNm(u, O):
    a, da, dda, b, db, ddb, c, dc, ddc = parts(u, O)
    return 2*(dda - ddb)*(1 - c) + 2*(da + db)*dc + 4*(a - b)*ddc
def certify(fun, sign, ulo, uhi, Olo, Ohi, depth=0, stats=None):
    """certify sign*fun < 0 on the box; split until done."""
    v = sign * fun(iv(ulo, uhi), iv(Olo, Ohi))
    stats['evals'] += 1
    if v < 0: stats['boxes'] += 1; return True
    if depth > 40: return False
    if (uhi - ulo) > (Ohi - Olo) / 8:            # split the relatively wider side
        m = (ulo + uhi)/2
        return certify(fun, sign, ulo, m, Olo, Ohi, depth+1, stats) and certify(fun, sign, m, uhi, Olo, Ohi, depth+1, stats)
    m = (Olo + Ohi)/2
    return certify(fun, sign, ulo, uhi, Olo, m, depth+1, stats) and certify(fun, sign, ulo, uhi, m, Ohi, depth+1, stats)
if __name__ == "__main__":
    Olo, Ohi = PI, 6*PI
    jobs = [("N+' < 0, |u|<=0.2pi", dNp, 1, -PI/5, PI/5), ("N-' < 0, |u|<=0.2pi", dNm, 1, -PI/5, PI/5),
            ("N+ < 0, u in [0.2pi, pi/2]", Np, 1, PI/5, PI/2), ("N- < 0, u in [0.2pi, pi/2]", Nm, 1, PI/5, PI/2),
            ("N+ > 0, u in [-pi/2, -0.2pi]", Np, -1, -PI/2, -PI/5), ("N- > 0, u in [-pi/2, -0.2pi]", Nm, -1, -PI/2, -PI/5)]
    allok = True
    for name, f, sg, a, b in jobs:
        st = dict(evals=0, boxes=0)
        # pre-split Omega into unit pieces to keep boxes small
        n = 200; ok = True
        for i in range(n):
            o0 = Olo + (Ohi - Olo)*i/n; o1 = Olo + (Ohi - Olo)*(i+1)/n
            for j in range(16):
                u0 = a + (b - a)*j/16; u1 = a + (b - a)*(j+1)/16
                ok = ok and certify(f, sg, u0, u1, o0, o1, 0, st)
        print(f"{name:32s} certified={ok}  boxes={st['boxes']} evals={st['evals']}", flush=True); allok &= ok
    print("ALL CERTIFIED" if allok else "FAILED")
