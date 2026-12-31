"""Checks the finite-distance camera of kerr_video.py with separate code:
1) shadow edge on the camera sky vs the analytic critical photon orbits,
2) disk hits (r, phi) vs a direct Hamiltonian integration built from the Kerr metric."""
import numpy as np
from scipy.integrate import solve_ivp
src = open('kerr_video.py').read().split("if __name__ == '__main__':")[0]
old = "                for c in range(3): out[c] += T*em*lut[i, c]\n"
assert old in src
ns = {'__name__': 'probe'}; exec(src.replace(old, "                out[0] = r; out[1] = pc; out[2] = -1.; return\n"), ns)
ray, A, RIN, ROUT, H = ns['ray'], ns['A'], ns['RIN'], ns['ROUT'], ns['H']
tex, lut = np.ones((4, 8)), np.ones((8, 3)); D = np.pi/180
def ginv(r, th):
    s2 = np.sin(th)**2; S = r*r + A*A*np.cos(th)**2; De = r*r - 2*r + A*A; AA = (r*r + A*A)**2 - De*A*A*s2
    return -AA/(S*De), -2*A*r/(S*De), (De - A*A*s2)/(S*De*s2), De/S, 1/S      # tt, tp, pp, rr, thth
def setup(r0, inc):
    s0, c0 = np.sin(inc), np.cos(inc); Sg = r0**2 + A*A*c0*c0; De = r0**2 - 2*r0 + A*A; AA = (r0**2 + A*A)**2 - De*A*A*s0*s0
    return (s0, c0, Sg, np.sqrt(Sg*De/AA), 2*A*r0/AA, np.sqrt(AA/Sg)*s0, 1/(1 + np.sqrt(1 - A*A))), De
def shoot(d, r0, st, h=H):
    out = np.zeros(3); s0, c0, Sg, lp, om, vp, wh = st
    ray(*d, A, r0, s0, c0, Sg, lp, om, vp, wh, h, 0., 0., tex, lut, np.ones((4, 8, 3))*5, out); return out
for r0, i in ((78, 68), (62, 77), (46, 86.5)):
    r0 = float(r0); inc = i*D; st, De = setup(r0, inc); s0, c0, Sg, lp, om, vp, wh = st
    # 1) shadow: directions of critical photons
    errs = []
    rp = np.linspace(1.05, 4, 4001); Dp = rp*rp - 2*rp + A*A
    lam = A + rp/A*(rp - 2*Dp/(rp - 1)); eta = rp**3/A**2*(4*Dp/(rp - 1)**2 - rp)
    pt2 = eta + A*A*c0*c0 - (lam*c0/s0)**2; k = pt2 > .5
    for l, q in list(zip(lam[k], pt2[k]))[::60]:
        E = lp/(1 - om*l); nph = E*l/vp; nth = E*np.sqrt(q)/np.sqrt(Sg); n = np.array([-np.sqrt(1 - nph**2 - nth**2), nth, -nph])
        cen = np.array([-1., 0, 0]); ax = n - cen*(n@cen); ang = np.arctan2(np.linalg.norm(ax), n@cen); ax /= np.linalg.norm(ax)
        lo, hi = .3*ang, 2.5*ang
        def dark(t):                       # disk made transparent by moving to the sky test only
            o = np.zeros(3); d = np.cos(t)*cen + np.sin(t)*ax
            NS['ray'](*d, A, r0, s0, c0, Sg, lp, om, vp, wh, H, 0., 0., tex, lut, np.ones((4, 8, 3)), o); return o[0] == 0
        if 'NS' not in globals():
            NS = {'__name__': 'p2'}; exec(src.replace('A, RIN, ROUT, H = 0.6, 6.2, 17.0', 'A, RIN, ROUT, H = 0.6, 9e9, 9.1e9'), NS)
        for _ in range(40):
            m = .5*(lo + hi); lo, hi = (m, hi) if dark(m) else (lo, m)
        errs.append(abs(lo/ang - 1))
    # 2) disk hits
    rng = np.random.default_rng(3); dr = []; dp = []; miss = 0
    for _ in range(60):
        X, Y = rng.uniform(-.38, .38), rng.uniform(-.12, .16); n = 1/np.sqrt(1 + X*X + Y*Y); d = np.array([-n, -Y*n, X*n])
        o = shoot(d, r0, st)
        # covariant momentum of the photon arriving at the camera, then integrate backwards
        L = -d[2]*vp; E = lp + om*L; y0 = [r0, inc, 0., -d[0]*np.sqrt(Sg/De), -d[1]*np.sqrt(Sg)]
        def rhs(t, y):
            r, th, _, pr, pth = y; g = ginv(r, th)
            Hm = lambda r, th: .5*sum(a*b for a, b in zip(ginv(r, th), (E*E, -2*E*L, L*L, pr*pr, pth*pth)))
            e = 1e-5; return [-g[3]*pr, -g[4]*pth, -(-g[1]*E + g[2]*L), (Hm(r+e, th) - Hm(r-e, th))/(2*e), (Hm(r, th+e) - Hm(r, th-e))/(2*e)]
        eq = lambda t, y: np.cos(y[1])
        hz = lambda t, y: y[0] - 1.02/wh
        far = lambda t, y: y[0] - 1.5*r0
        hz.terminal = far.terminal = True
        s = solve_ivp(rhs, (0, 1e3), y0, rtol=1e-10, atol=1e-11, events=(eq, hz, far), method='DOP853')
        hit = next(((v[0], v[2]) for v in s.y_events[0] if RIN < v[0] < ROUT), None)
        if (hit is None) != (o[2] >= 0): miss += 1; continue
        if hit: dr.append(abs(o[0]/hit[0] - 1)); dp.append(abs(np.angle(np.exp(1j*(o[1] - hit[1])))))
    print(f'camera r={r0:.0f} M, i={i}: shadow edge max rel err {max(errs):.1e} ({len(errs)} pts); disk hits {len(dr)}, mismatches {miss}, max dr/r {max(dr):.1e}, max dphi {max(dp):.1e} rad')
