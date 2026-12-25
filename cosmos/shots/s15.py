"""Nébuleuse bleue et rochers flottants (images 472-494)"""
from base import *
N_FRAMES = 23; cam = Cam((375, 240), (367, 283), 1.0, ease=1.2, n=23)
RK = [(348, 43, 32, 3), (273, 163, 26, 2.5), (423, 187, 19, 2), (217, 187, 8, 2), (391, 428, 16, 2.5), (91, 462, 31, 4.5), (133, 394, 11, 3), (221, 550, 17, 3.5), (271, 570, 13, 3.5), (411, 556, 34, 4.5), (92, 607, 25, 5), (68, 135, 24, 2), (200, 820, 30, 6), (347, 792, 11, 5), (448, 642, 10, 4)]
def build():
    import bl
    s = bl.reset(cam, 23, 12, True); c, d, n = nebula(474, 6, [(a, b, r*1.35) for a, b, r, z in RK]+[(377, 538, 14)], warp=16, k=.7, scale=120, seed=21, local=.4, dz=4)
    x, y = grid(); r = np.hypot(x-375, y-240); a = np.arctan2(y-240, x-375); q = N.fbm(x/60, y/60, 0, o=6, seed=4)
    fib = N.ridged(a*5+q*1.2, r/160+q, 0, o=8, gain=.6, seed=6); c = c*(1+.9*(N.sstep(.45, .9, fib)-.3)*np.exp(-r/260))[..., None]
    fl = N.ridged((x*.55+y*.83)/190+q*.6, (x*.83-y*.55)/26+q, 1, o=8, gain=.6, seed=16); lo = N.sstep(-20, 60, y-(480+x*.62)); c = c*(1+lo*1.6*(fl-fl.mean()))[..., None].clip(0)
    c = c*1.05; bl.card('nebuleuse', c, d, height=fl*lo+n*.05, L=(.5, .7, .5), relief=.35, bump=.5, ref=.55)
    m = bl.rockmat('roche', (.05, .06, .09), .6, 3.2, .7)
    for i, (a, b, r, z) in enumerate(RK): bl.rock(f'r{i}', a, b, r*1.0, z, 200+i, sub=6 if r > 15 else 5, amp=.45, facet=.8, mat=m, rot=(i*.9, i*1.7, i*.4), stretch=(1.12, .92, .9), spin=(5, 8*(-1)**i, 6), nf=23, drift=(0, 0, .3))
    R = np.random.default_rng(3)
    for i in range(26): bl.rock(f't{i}', R.uniform(0, 490), R.uniform(100, 860), R.uniform(1, 3.2), R.uniform(1, 7), 300+i % 7, sub=3, amp=.5, mat=m, rot=(i, i*2, 0), nf=23)
    bl.point(375, 240, 0, (.2, .65, 1), 1500, .6); bl.sun((.3, .6, .55), (.55, .5, .8), .3); bl.sun((-.4, -.3, .4), (.35, .4, .9), .25); return s
st = fx.stars(700, 18, zr=(-40, 5), lum=(.03, 1.), tint=((.7, .85, 1), (1, .6, .7), (1, 1, 1)), size=(.2, .7))
FL = [dict(x=375, y=240, color=lin([.05, .72, 1]), core=15, glow=95, gain=2.4, glowg=.7, vs=.45, vlen=280, rays=.9, seed=4)]
def comp(f, a):
    fl = FL+[dict(x=374-f*.3, y=433-f*1., color=lin([0, .5, 1]), core=3, glow=12, gain=.4, glowg=.3), dict(x=377, y=538-f*4.4, color=lin([1, .15, .1]), core=6, glow=9, gain=.7*(1 if f > 0 else 1), glowg=.2)]
    return compose(cam, f, a, [st], [], fl, sat=1.1, gain=1.12, streak=(1.2, .03, 260, 5, (.2, .6, 1)))
