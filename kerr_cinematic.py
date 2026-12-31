"""Cinematic Kerr black hole render: finite camera, thin textured disk, lensed stars.
Usage: python kerr_cinematic.py WIDTH HEIGHT SUPERSAMPLE     (G = c = M = 1)
Writes kerr_cinematic.png (colour and brightness shifts switched off) and
kerr_cinematic_physical.png (same scene, Doppler and gravitational shifts on)."""
import sys, numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image
from kerr_pilot import _acc, g_kepler

A, R0, INC, HFOV, ROLL = 0.6, 60.0, 84.5, 42.0, 5.0      # spin, camera distance, view angle, field of view, tilt
RIN, ROUT, H = 6.2, 17.0, 0.05                         # disk edges, integration step

@njit
def _f(y, a, lam, eta):
    w, dw, u, du, p = y
    aw, au = _acc(w, u, a, lam, eta)
    D = 1 - 2 * w + a * a * w * w
    dph = a * (1 + (a * a - a * lam) * w * w) / D - a + lam / max(1 - u * u, 1e-9)
    return np.array([dw, aw, du, au, -dph])              # minus sign: we go backwards along the photon

@njit
def _ray(dr, dt, dp, a, r0, s0, c0, wh, Sg, lapse, om, vp, h, rin, rout, R, P, sky):
    L = -dp * vp; E = lapse + om * L; lam = L / E          # photon travels opposite to the view ray
    pth = np.sqrt(Sg) * dt / E
    eta = pth**2 + c0*c0*(lam**2 / (s0*s0) - a*a)
    K = eta + (lam - a)**2; w = 1 / r0
    W = (1 + (a*a - a*lam)*w*w)**2 - K*w*w*(1 - 2*w + a*a*w*w)
    U = eta + (a*a - eta - lam*lam)*c0*c0 - a*a*c0**4
    y = np.array([w, -np.sign(dr) * np.sqrt(max(W, 0.)), c0, -np.sign(dt) * np.sqrt(max(U, 0.)), 0.])
    b = np.sqrt(max(eta + lam*lam + a*a, 1.)); m = 0
    for _ in range(4000):
        s = h / b * min(1., max(.04, 2.5 * (1 - y[2]**2)))
        k1 = _f(y, a, lam, eta); k2 = _f(y + .5*s*k1, a, lam, eta); k3 = _f(y + .5*s*k2, a, lam, eta); k4 = _f(y + s*k3, a, lam, eta)
        z = y + s/6*(k1 + 2*k2 + 2*k3 + k4)
        if y[2]*z[2] < 0 and m < len(R):
            t = y[2] / (y[2] - z[2]); wc = y[0] + t*(z[0] - y[0])
            if wc > 0 and rin < 1/wc < rout:
                R[m] = 1/wc; P[m] = y[4] + t*(z[4] - y[4]); m += 1
        if z[0] >= .999*wh: break
        if z[0] <= 0:
            t = y[0]/(y[0] - z[0]); sky[0] = np.arccos(min(1., max(-1., y[2] + t*(z[2] - y[2])))); sky[1] = y[4] + t*(z[4] - y[4]); break
        y = z
    return lam

@njit(parallel=True)
def render(dr, dt, dp, a, r0, inc, h, rin, rout):
    n = len(dr); NM = 3
    R = np.full((n, NM), np.nan); P = np.zeros((n, NM)); LAM = np.zeros(n); sky = np.full((n, 2), np.nan)
    s0, c0 = np.sin(inc), np.cos(inc); wh = 1 / (1 + np.sqrt(1 - a * a))
    Sg = r0**2 + a*a*c0*c0; De = r0**2 - 2*r0 + a*a; AA = (r0**2 + a*a)**2 - De*a*a*s0*s0
    lapse = np.sqrt(Sg * De / AA); om = 2 * a * r0 / AA; vp = np.sqrt(AA / Sg) * s0
    for i in prange(n):
        LAM[i] = _ray(dr[i], dt[i], dp[i], a, r0, s0, c0, wh, Sg, lapse, om, vp, h, rin, rout, R[i], P[i], sky[i])
    return R, P, LAM, sky

def blackbody(T):
    """Approximate linear RGB of a blackbody, normalised to max 1."""
    t = np.clip(T, 1000, 30000)/100
    r = np.where(t <= 66, 255, 329.7*np.clip(t-60, 1e-3, None)**-.1332)
    g = np.where(t <= 66, 99.47*np.log(t) - 161.12, 288.12*np.clip(t-60, 1e-3, None)**-.0755)
    b = np.where(t >= 66, 255, np.where(t <= 19, 0, 138.52*np.log(np.clip(t-10, 1e-3, None)) - 305.04))
    return (np.clip(np.stack([r, g, b], -1), 0, 255)/255)**2.2

def make_texture(rng, nr=1400, nph=4096):
    t = np.zeros((nr, nph))
    for sr, sp, amp in ((60, 500, .6), (18, 330, .8), (6, 200, .8), (2.2, 110, .6), (1.1, 45, .3)):
        x = gaussian_filter(rng.standard_normal((nr, nph)), (sr, sp), mode=('nearest', 'wrap')); t += amp*x/x.std()
    return np.exp(.42*t)

def make_sky(rng, h=5000):
    m = np.zeros((h, 2*h, 3), np.float32); n = 26000
    th = np.arccos(rng.uniform(-1, 1, n)); ph = rng.uniform(0, 2*np.pi, n)
    f = np.minimum(.25*rng.pareto(1.5, n) + .08, 14); c = blackbody(rng.uniform(3500, 11000, n))
    np.add.at(m, ((th/np.pi*h).astype(int) % h, (ph/np.pi*h).astype(int) % (2*h)), (f[:, None]*c))
    return np.stack([gaussian_filter(m[..., k], .6, mode="wrap")*2.6 for k in range(3)], -1)

def shade(R, P, LAM, sky, tex, smap, physical):
    n = len(LAM); C = np.zeros((n, 3)); T = np.ones(n)
    for m in range(R.shape[1]):
        k = np.isfinite(R[:, m]); r = R[k, m]; x = (r - RIN)/(ROUT - RIN)
        ph = (P[k, m] + 9*r**-.5*2) % (2*np.pi)
        tx = map_coordinates(tex, [x*(tex.shape[0]-1), ph/(2*np.pi)*tex.shape[1]], order=1, mode='grid-wrap')
        edge = np.clip(x/.05, 0, 1)**1.2*np.clip((1 - x)/.55, 0, 1)**1.5
        g = g_kepler(r, LAM[k], A) if physical else np.ones_like(r)
        em = 1.7*(RIN/r)**2.2*tx*edge*g**4
        op = 1 - np.exp(-5*edge*tx)
        col = blackbody(5200*(RIN/r)**.55*g)*[1, .93, .82]
        C[k] += (T[k]*em)[:, None]*col; T[k] *= 1 - op
    k = np.isfinite(sky[:, 0]); h = smap.shape[0]
    co = [sky[k, 0]/np.pi*h, (sky[k, 1] % (2*np.pi))/np.pi*h]
    for c in range(3): C[k, c] += T[k]*map_coordinates(smap[..., c], co, order=1, mode='grid-wrap')
    return C

def finish(C, W, Hh, ss, name):
    im = C.reshape(Hh, ss, W, ss, 3) if ss > 1 else C.reshape(Hh, 1, W, 1, 3)
    im = np.minimum(im, 30).mean((1, 3)); s = W/1920
    glow = sum(q*np.stack([gaussian_filter(im[..., c], sg*s) for c in range(3)], -1) for sg, q in ((3, .14), (14, .07), (50, .03), (150, .012)))
    im = 1.05*(im*.85 + glow*[1.05, .95, .85]); im = im*(2.51*im + .03)/(im*(2.43*im + .59) + .14)
    Image.fromarray((np.clip(im, 0, 1)**(1/2.2)*255 + .5).astype(np.uint8)).save(name)

if __name__ == '__main__':
    W, Hh, ss = map(int, sys.argv[1:4]); w, hh = W*ss, Hh*ss
    f = np.tan(np.radians(HFOV/2)); x = (np.arange(w) + .5)/w*2 - 1; y = (1 - (np.arange(hh) + .5)/hh*2)*hh/w
    X, Y = np.meshgrid(x*f, y*f); c, s = np.cos(np.radians(ROLL)), np.sin(np.radians(ROLL)); X, Y = c*X + s*Y, -s*X + c*Y
    N = np.sqrt(1 + X*X + Y*Y); rng = np.random.default_rng(11)
    out = render((-1/N).ravel(), (-Y/N).ravel(), (X/N).ravel(), A, R0, np.radians(INC), H, RIN, ROUT)
    tex, smap = make_texture(rng), make_sky(rng)
    finish(shade(*out, tex, smap, False), W, Hh, ss, 'kerr_cinematic.png')
    finish(shade(*out, tex, smap, True), W, Hh, ss, 'kerr_cinematic_physical.png')
