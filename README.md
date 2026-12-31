# Kerr Black Hole Renderer

A Python ray tracer that shows what a rotating (Kerr) black hole and its accretion disk would look like. It follows light rays backwards from the camera through curved spacetime.

![Flight around the black hole](kerr_flyby.gif)

A still image at higher resolution:

![Cinematic render](kerr_cinematic.png)

The same scene with Doppler and gravitational shifts switched on. The side of the disk moving towards the camera is brighter, and the side moving away is dimmer and redder.

![Physical render](kerr_cinematic_physical.png)

## Run it

```bash
pip install -r requirements.txt
python kerr_cinematic.py 1280 720 1     # quick preview
python kerr_cinematic.py 2560 1440 2    # full quality, about 4 minutes on 2 CPU cores
python kerr_video.py 1280 720 2 out     # 12 s video, about 25 minutes on 2 CPU cores
```

The arguments are width, height and supersampling. `kerr_cinematic.py` writes both versions of the image. `kerr_video.py` also takes an output folder and saves the video there as `kerr_flyby.mp4`. Spin, viewing angle, camera and disk size are set at the top of each script.

## Accuracy

`python validate.py` reproduces the first four rows and `python check_camera.py` the last two.

| Check | Result |
|---|---|
| Shadow edge against the analytic Bardeen curve (spin 0 to 0.99, inclination 17° to 85°) | relative error below 1e-10 |
| Convergence of the integrator | 4th order, as expected for RK4 |
| Disk emission radius against [kgeo](https://github.com/achael/kgeo) | relative difference below 1e-6 |
| Redshift factor against kgeo | relative difference below 1e-6 |
| Video camera: shadow edge against the analytic critical photon orbits | relative error below 1e-6 |
| Video camera: where rays hit the disk, against a separate Hamiltonian integrator | radius within 1e-5 (relative), angle within 1e-4 rad |

The kgeo rows need kgeo installed. `validate.py` covers the ray tracer in `kerr_pilot.py`, which places the observer at infinity. `check_camera.py` covers the camera in `kerr_video.py` at three distances. The still images use the same camera equations, but their code has not been tested separately.

## What is physical and what is artistic

Computed from the Kerr metric: the light paths, the shadow, the thin photon ring, the lensed disk and the distorted stars.

Chosen for looks: the disk texture, colours and edges (6.2 M to 17 M), the star field and the glow. The disk is not a full accretion model, so the images should not be used for measurements.

The video leaves out Doppler and gravitational shifts. Each frame is computed for a camera at rest, so the effect of the camera's own speed is not included.

## Method

Photon paths are integrated in Mino time with a 4th-order Runge-Kutta scheme, using 1/r and cos θ as variables. In this form the r and θ equations are polynomial and stay smooth at turning points. The camera is held by a zero-angular-momentum observer.

## Files

| File | Purpose |
|---|---|
| `kerr_pilot.py` | Ray tracer and analytic formulas |
| `kerr_cinematic.py` | Image renderer |
| `kerr_video.py` | Video renderer with a moving camera |
| `validate.py` | Accuracy checks for the ray tracer |
| `check_camera.py` | Accuracy checks for the video camera |

## References

- S. E. Gralla and A. Lupsasca, *Null geodesics of the Kerr exterior*, [arXiv:1910.12881](https://arxiv.org/abs/1910.12881)
- O. James, E. von Tunzelmann, P. Franklin and K. S. Thorne, *Gravitational lensing by spinning black holes in astrophysics, and in the movie Interstellar*, [arXiv:1502.03808](https://arxiv.org/abs/1502.03808)

## Author

Mohammed Alhusseini
