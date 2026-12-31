"""Checks the ray tracer against known results. Run: python validate.py
The last check needs kgeo (optional): pip install git+https://github.com/achael/kgeo"""
import contextlib, io
import numpy as np
from kerr_pilot import critical_curve, edge_radius, polar_theory, trace_many, g_kepler, isco

DEG = np.pi / 180
phi = np.linspace(0, np.pi, 62)[1:-1]


def edge_error(a, inc, h):
    al, _ = critical_curve(a, inc * DEG)
    x0 = .5 * (al.min() + al.max())
    return edge_radius(phi, x0, a, inc * DEG, h) / polar_theory(phi, x0, a, inc * DEG) - 1


worst = max(np.abs(edge_error(a, i, .01)).max() for a in (0., .5, .9, .99) for i in (17, 45, 85))
print(f"Shadow edge vs Bardeen curve, 12 cases, max relative error: {worst:.1e}")

e = [np.sqrt(np.mean(edge_error(.9, 60, h) ** 2)) for h in (.1, .05, .025)]
print(f"Convergence order (theory: 4): {np.log2(e[0] / e[1]):.2f}, {np.log2(e[1] / e[2]):.2f}")

try:
    with contextlib.redirect_stdout(io.StringIO()):
        from kgeo.equatorial_lensing import r_equatorial
        from kgeo.velocities import u_kep
except ImportError:
    print("kgeo is not installed, so the radius and redshift comparison was skipped.")
else:
    rng, dr, dg = np.random.default_rng(1), 0., 0.
    for a in (.5, .9, .99):
        for i in (17, 45, 80):
            A, B = rng.uniform(-18, 18, (2, 4000))
            _, rs = trace_many(A, B, a, i * DEG, .01)
            for m in (0, 1):
                rk = r_equatorial(a, 1e8, i * DEG, m, A, B)[0]
                n = rs[:, m]
                ok = np.isfinite(n) & (n > isco(a)) & (n < 50) & (rk > isco(a))
                lam = -A[ok] * np.sin(i * DEG)
                u0, _, _, u3 = u_kep(a, rk[ok])
                dr = max(dr, np.abs(n[ok] / rk[ok] - 1).max())
                dg = max(dg, np.abs(g_kepler(n[ok], lam, a) * (u0 - lam * u3) - 1).max())
    print(f"Emission radius vs kgeo, max relative difference: {dr:.1e}")
    print(f"Redshift factor vs kgeo, max relative difference: {dg:.1e}")
