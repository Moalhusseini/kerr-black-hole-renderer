"""Moving-camera Kerr black hole video. Every frame is ray traced again (G = c = M = 1).
Usage: python kerr_video.py WIDTH HEIGHT SUPERSAMPLE OUTDIR     (needs ffmpeg)
       python kerr_video.py WIDTH HEIGHT SUPERSAMPLE OUTDIR 0 140 287   (still frames only)
One file per second of video is kept in OUTDIR, so an interrupted run continues where it stopped."""
import os, shutil, subprocess, sys
import numpy as np
from numba import njit, prange
from PIL import Image
from scipy.ndimage import gaussian_filter
from kerr_cinematic import blackbody, make_sky

A, RIN, ROUT, H = 0.6, 6.2, 17.0, 0.09
FPS, SECONDS, SPEED = 30, 12, 16.0            # SPEED: units of M that pass per second of video
HFOV = 46.0


def camera(t):
    """Distance, inclination [deg], azimuth [rad], roll [deg] at t in [0, 1]."""
    e = t*t*(3 - 2*t)
    return 78 - 32*e, 68 + 18.5*e, 1.5*t, 9 - 13*e


@njit(inline='always')
def sin2(u, du, a, lam, B):
    """sin^2(theta). Near the rotation axis 1 - u^2 loses all its digits, so there it
    comes from the equation of motion: du^2 = -lam^2 + v (2a^2 - B) - a^2 v^2."""
    v = 1 - u*u
    if v < .1:
        v = (du*du + lam*lam)/(2*a*a - B - a*a*max(v, 0.))
    return max(v, 1e-12)


@njit(inline='always')
def deriv(w, dw, u, du, a, lam, K, B, G):
    aw = 2*G*w*(1 + G*w*w) - K*w*(1 - 3*w + 2*a*a*w*w)
    au = B*u - 2*a*a*u*u*u
    dph = a*(1 + G*w*w)/(1 - 2*w + a*a*w*w) - a + lam/sin2(u, du, a, lam, B)
    return dw, aw, du, au, -dph


@njit(inline='always')
def tex_at(tex, x, ph):
    nr, nph = tex.shape
    fx = x*(nr - 1); fy = (ph/(2*np.pi)) % 1.0*nph
    i = min(int(fx), nr - 2); j = int(fy) % nph; k = (j + 1) % nph; p = fx - i; q = fy - int(fy)
    return (1-p)*((1-q)*tex[i, j] + q*tex[i, k]) + p*((1-q)*tex[i+1, j] + q*tex[i+1, k])


@njit
def ray(dr, dt, dp, a, r0, s0, c0, Sg, lapse, om, vp, wh, h, az, time, tex, lut, sky, out):
    L = -dp*vp; E = lapse + om*L; lam = L/E
    pth = np.sqrt(Sg)*dt/E
    eta = pth*pth + c0*c0*(lam*lam/(s0*s0) - a*a)
    K = eta + (lam - a)**2; G = a*a - a*lam; B = a*a - eta - lam*lam
    w = 1/r0; u = c0; ph = az
    dw = -np.sign(dr)*np.sqrt(max((1 + G*w*w)**2 - K*w*w*(1 - 2*w + a*a*w*w), 0.))
    du = -np.sign(dt)*np.sqrt(max(eta + B*u*u - a*a*u**4, 0.))
    b = np.sqrt(max(eta + lam*lam + a*a, 1.)); T = 1.0
    for _ in range(3000):
        s = h/b*min(1., max(.002, 2*np.sqrt(sin2(u, du, a, lam, B))))
        a1, a2, a3, a4, a5 = deriv(w, dw, u, du, a, lam, K, B, G)
        b1, b2, b3, b4, b5 = deriv(w + .5*s*a1, dw + .5*s*a2, u + .5*s*a3, du + .5*s*a4, a, lam, K, B, G)
        c1, c2, c3, c4, c5 = deriv(w + .5*s*b1, dw + .5*s*b2, u + .5*s*b3, du + .5*s*b4, a, lam, K, B, G)
        d1, d2, d3, d4, d5 = deriv(w + s*c1, dw + s*c2, u + s*c3, du + s*c4, a, lam, K, B, G)
        w1 = w + s/6*(a1 + 2*b1 + 2*c1 + d1); dw1 = dw + s/6*(a2 + 2*b2 + 2*c2 + d2)
        u1 = u + s/6*(a3 + 2*b3 + 2*c3 + d3); du1 = du + s/6*(a4 + 2*b4 + 2*c4 + d4)
        p1 = ph + s/6*(a5 + 2*b5 + 2*c5 + d5)
        if u*u1 < 0:
            # cubic Hermite interpolation of 1/r at the disk crossing
            f = u/(u - u1)
            for _k in range(3):
                q = (1+2*f)*(1-f)**2*u + f*(1-f)**2*s*du + f*f*(3-2*f)*u1 + f*f*(f-1)*s*du1
                f -= q/(s*(du + f*(du1 - du)))
            wc = (1+2*f)*(1-f)**2*w + f*(1-f)**2*s*dw + f*f*(3-2*f)*w1 + f*f*(f-1)*s*dw1
            if wc > 0 and RIN < 1/wc < ROUT:
                r = 1/wc; x = (r - RIN)/(ROUT - RIN); pc = ph + f*(p1 - ph)
                tx = tex_at(tex, x, pc - time/(r**1.5 + a))
                edge = min(1., x/.05)**1.2*min(1., (1 - x)/.55)**1.5
                em = 1.7*(RIN/r)**2.2*tx*edge
                i = int(x*(lut.shape[0] - 1))
                for c in range(3): out[c] += T*em*lut[i, c]
                T *= np.exp(-5*edge*tx)
        if w1 >= .995*wh or T < .003: return
        if w1 <= 0:
            f = w/(w - w1); th = np.arccos(min(1., max(-1., u + f*(u1 - u)))); p = ph + f*(p1 - ph)
            n = sky.shape[0]; y = min(th/np.pi*n, n - 1.001); z = (p/(2*np.pi)) % 1.0*2*n
            i = int(y); j = int(z) % (2*n); k = (j+1) % (2*n); fy = y - i; fz = z - int(z)
            for c in range(3):
                out[c] += T*((1-fy)*((1-fz)*sky[i, j, c] + fz*sky[i, k, c]) + fy*((1-fz)*sky[i+1, j, c] + fz*sky[i+1, k, c]))
            return
        w, dw, u, du, ph = w1, dw1, u1, du1, p1


@njit(parallel=True)
def frame(W, Hh, ss, a, r0, inc, az, roll, fov, time, h, tex, lut, sky):
    img = np.zeros((Hh, W, 3)); s0, c0 = np.sin(inc), np.cos(inc)
    Sg = r0**2 + a*a*c0*c0; De = r0**2 - 2*r0 + a*a; AA = (r0**2 + a*a)**2 - De*a*a*s0*s0
    lapse = np.sqrt(Sg*De/AA); om = 2*a*r0/AA; vp = np.sqrt(AA/Sg)*s0; wh = 1/(1 + np.sqrt(1 - a*a))
    cr, sr = np.cos(roll), np.sin(roll); f = np.tan(fov/2)
    for y in prange(Hh):
        o = np.zeros(3)
        for x in range(W):
            for q in range(ss*ss):
                X = (2*(x + (q % ss + .5)/ss)/W - 1)*f; Y = (1 - 2*(y + (q//ss + .5)/ss)/Hh)*f*Hh/W
                Xr = cr*X + sr*Y; Yr = -sr*X + cr*Y; n = 1/np.sqrt(1 + X*X + Y*Y)
                o[:] = 0
                ray(-n, -Yr*n, Xr*n, a, r0, s0, c0, Sg, lapse, om, vp, wh, h, az, time, tex, lut, sky, o)
                for c in range(3): img[y, x, c] += min(o[c], 12.)/(ss*ss)
    return img


def texture(rng, nr=900, nph=4096):
    t = np.zeros((nr, nph))
    for sr, sp, amp in ((60, 300, .6), (18, 170, .9), (7, 90, 1.), (3, 45, .7)):
        x = gaussian_filter(rng.standard_normal((nr, nph)), (sr, sp), mode=('nearest', 'wrap')); t += amp*x/x.std()
    return np.exp(.42*t)


def tonemap(im, W):
    s = W/1920
    glow = sum(q*np.stack([gaussian_filter(im[..., c], g*s, truncate=3) for c in range(3)], -1)
               for g, q in ((3, .14), (14, .07), (50, .03), (150, .012)))
    im = 1.05*(im*.85 + glow*[1.05, .95, .85]); im = im*(2.51*im + .03)/(im*(2.43*im + .59) + .14)
    return (np.clip(im, 0, 1)**(1/2.2)*255 + .5).astype(np.uint8)


if __name__ == '__main__':
    W, Hh, ss = map(int, sys.argv[1:4]); out = sys.argv[4]; N = FPS*SECONDS
    os.makedirs(out, exist_ok=True)
    ff = shutil.which('ffmpeg')
    if ff is None:
        import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
    rng = np.random.default_rng(11); tex = texture(rng); sky = make_sky(rng, 3000).astype(np.float64)
    r = np.linspace(RIN, ROUT, 512); lut = blackbody(5200*(RIN/r)**.55)*[1, .93, .82]

    def draw(n):
        r0, inc, az, roll = camera(n/(N - 1))
        return tonemap(frame(W, Hh, ss, A, r0, np.radians(inc), az, np.radians(roll), np.radians(HFOV), SPEED*n/FPS, H, tex, lut, sky), W)

    if len(sys.argv) > 5:
        for n in map(int, sys.argv[5:]): Image.fromarray(draw(n)).save(f'{out}/still_{n:04d}.png')
        sys.exit()
    parts = []
    for k in range(SECONDS):
        name = f'{out}/part_{k:02d}.mp4'; parts.append(f"file 'part_{k:02d}.mp4'")
        if os.path.exists(name): continue
        p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{Hh}', '-r', str(FPS), '-i', '-',
                              '-c:v', 'libx264', '-crf', '16', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', f'{out}/tmp.mp4'], stdin=subprocess.PIPE)
        for n in range(k*FPS, (k + 1)*FPS): p.stdin.write(draw(n).tobytes())
        p.stdin.close()
        if p.wait(): sys.exit('ffmpeg failed')
        os.replace(f'{out}/tmp.mp4', name); print(f'{k + 1}/{SECONDS} s done', flush=True)
    open(f'{out}/list.txt', 'w').write('\n'.join(parts))
    subprocess.run([ff, '-y', '-loglevel', 'error', '-f', 'concat', '-i', f'{out}/list.txt', '-c', 'copy', '-movflags', '+faststart', f'{out}/kerr_flyby.mp4'], check=True)
