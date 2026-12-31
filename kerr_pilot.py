"""Kerr ray tracer used as an independent numerical check (G = c = M = 1).

Method: null geodesics are integrated backwards from an observer at infinity in
Mino time, with w = 1/r and u = cos(theta):

    (dw/dtau)^2 = W(w) = (1 + (a^2 - a*lam) w^2)^2 - K w^2 (1 - 2w + a^2 w^2)
    (du/dtau)^2 = U(u) = eta + (a^2 - eta - lam^2) u^2 - a^2 u^4
    K = eta + (lam - a)^2

Differentiating gives w'' = W'/2 and u'' = U'/2. These are polynomial, so the
integration has no trouble at turning points, at the pole or at infinity.

Screen convention (Gralla & Lupsasca 2020): lam = -alpha*sin(i),
eta = (alpha^2 - a^2) cos^2(i) + beta^2.
"""
import numpy as np
from numba import njit, prange


@njit(fastmath=False)
def _acc(w, u, a, lam, eta):
    A = a * a - a * lam
    K = eta + (lam - a) ** 2
    dW = 4 * A * w * (1 + A * w * w) - K * (2 * w - 6 * w * w + 4 * a * a * w ** 3)
    dU = 2 * (a * a - eta - lam * lam) * u - 4 * a * a * u ** 3
    return 0.5 * dW, 0.5 * dU


@njit
def _rk4(w, dw, u, du, h, a, lam, eta):
    k1w, k1u = _acc(w, u, a, lam, eta)
    w2, d2 = w + .5 * h * dw, dw + .5 * h * k1w
    u2, e2 = u + .5 * h * du, du + .5 * h * k1u
    k2w, k2u = _acc(w2, u2, a, lam, eta)
    w3, d3 = w + .5 * h * d2, dw + .5 * h * k2w
    u3, e3 = u + .5 * h * e2, du + .5 * h * k2u
    k3w, k3u = _acc(w3, u3, a, lam, eta)
    w4, d4 = w + h * d3, dw + h * k3w
    u4, e4 = u + h * e3, du + h * k3u
    k4w, k4u = _acc(w4, u4, a, lam, eta)
    return (w + h / 6 * (dw + 2 * d2 + 2 * d3 + d4),
            dw + h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w),
            u + h / 6 * (du + 2 * e2 + 2 * e3 + e4),
            du + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u))


@njit
def trace(alpha, beta, a, inc, h, rs):
    """Trace one ray. Returns 1 if captured, 0 if it escapes, -1 if unresolved.
    rs[m] receives the radius of the m-th equatorial crossing (nan if none).
    The step is h / sqrt(K), so h is the step in units of the orbital phase."""
    si, ci = np.sin(inc), np.cos(inc)
    lam = -alpha * si
    eta = (alpha ** 2 - a ** 2) * ci ** 2 + beta ** 2
    rs[:] = np.nan
    wh = 1 / (1 + np.sqrt(1 - a * a))
    w, dw, u = 0.0, 1.0, ci
    # going backwards from the screen, beta > 0 means theta decreases first
    U = eta + (a * a - eta - lam * lam) * u * u - a * a * u ** 4
    du = np.sign(beta) * np.sqrt(max(U, 0.0))
    step = h / np.sqrt(max(eta + lam * lam + a * a, 1e-3))
    m = 0
    for _ in range(int(80 / h)):
        w1, dw1, u1, du1 = _rk4(w, dw, u, du, step, a, lam, eta)
        if u * u1 < 0 and m < len(rs):
            # refine the crossing: Newton on the partial step length
            s = step * u / (u - u1)
            for _k in range(6):
                wc, _d, uc, duc = _rk4(w, dw, u, du, s, a, lam, eta)
                s -= uc / duc
            wc, _d, uc, duc = _rk4(w, dw, u, du, s, a, lam, eta)
            if 0 < wc < wh:
                rs[m] = 1 / wc
                m += 1
        if w1 >= wh:
            return 1
        if w1 <= 0:
            return 0
        w, dw, u, du = w1, dw1, u1, du1
    return -1


@njit(parallel=True)
def trace_many(al, be, a, inc, h, nm=2):
    n = len(al)
    cap = np.empty(n, np.int64)
    rs = np.empty((n, nm))
    for i in prange(n):
        cap[i] = trace(al[i], be[i], a, inc, h, rs[i])
    return cap, rs


@njit(parallel=True)
def edge_radius(phi, x0, a, inc, h, nbis=48):
    """Shadow edge along screen angle phi, measured from (x0, 0), by bisection."""
    out = np.empty(len(phi))
    for i in prange(len(phi)):
        rs = np.empty(1)
        lo, hi = 0.05, 12.0
        for _ in range(nbis):
            mid = .5 * (lo + hi)
            c = trace(x0 + mid * np.cos(phi[i]), mid * np.sin(phi[i]), a, inc, h, rs)
            if c == 0:
                hi = mid
            else:
                lo = mid
        out[i] = .5 * (lo + hi)
    return out


# ---------- theory ----------
def critical_curve(a, inc, n=4001):
    """Bardeen critical curve: upper half (alpha, beta >= 0), ordered in alpha."""
    from scipy.optimize import brentq
    if a < 1e-9:
        t = np.linspace(np.pi, 0, n)
        return np.sqrt(27) * np.cos(t), np.sqrt(27) * np.sin(t)
    si, ci = np.sin(inc), np.cos(inc)

    def le(r):
        D = r * r - 2 * r + a * a
        return (a + r / a * (r - 2 * D / (r - 1)),
                r ** 3 / a ** 2 * (4 * D / (r - 1) ** 2 - r))

    def b2(r):
        l, e = le(r)
        return e + a * a * ci ** 2 - l * l * (ci / si) ** 2
    rm = 2 * (1 + np.cos(2 / 3 * np.arccos(a)))
    rp = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    grid = np.linspace(rm, rp, 20001)[1:-1]
    v = b2(grid)
    j = np.where(v > 0)[0]
    lo = brentq(b2, grid[j[0] - 1], grid[j[0]], xtol=1e-15) if j[0] > 0 else rm
    hi = brentq(b2, grid[j[-1]], grid[j[-1] + 1], xtol=1e-15) if j[-1] < len(grid) - 1 else rp
    t = np.linspace(0, np.pi, n)
    r = .5 * (lo + hi) - .5 * (hi - lo) * np.cos(t)
    l, _ = le(r)
    al, be = -l / si, np.sqrt(np.clip(b2(r), 0, None))
    o = np.argsort(al)
    return al[o], be[o]


def polar_theory(phi, x0, a, inc):
    """Critical-curve radius from (x0, 0) at angles phi in (0, pi)."""
    from scipy.interpolate import CubicSpline
    al, be = critical_curve(a, inc)
    p = np.arctan2(be, al - x0)
    q = np.hypot(al - x0, be)
    o = np.argsort(p)
    p, q = p[o], q[o]
    k = np.concatenate([[True], np.diff(p) > 1e-12])
    return CubicSpline(p[k], q[k])(phi)


def isco(a):
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def g_kepler(r, lam, a):
    """Redshift factor nu_obs/nu_em for a prograde circular equatorial emitter."""
    ut = (1 + a * r ** -1.5) / np.sqrt(1 - 3 / r + 2 * a * r ** -1.5)
    return 1 / (ut * (1 - lam / (r ** 1.5 + a)))
