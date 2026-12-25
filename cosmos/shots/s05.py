"""Planète blanche et rouge dans les nuages (images 254-275) ; la calotte s'illumine"""
from base import *
N_FRAMES = 22; cam = Cam((247, 432), s0=.93, s1=1., a0=(242, 422), b=(247, 432)); C = (247, 432, 186)
def build():
    import bl
    s = bl.reset(cam, 22, 12, True); c, d, n = nebula(262, 9, [(*C[:2], 205), (478, 100, 40), (455, 190, 34), (482, 365, 44), (463, 430, 34)], warp=30, k=.3, scale=150, seed=2, dz=2, sharp=0)
    x, y = grid(); R = np.random.default_rng(9); H, m, light = cumulus(x, y, [(R.normal(70, 55), R.uniform(590, 860), R.uniform(-20, 0), R.uniform(24, 46)) for k in range(26)]+[(R.uniform(-10, 60), R.uniform(150, 480), -30, R.uniform(25, 50)) for k in range(14)], 8, 7, 3, .6, .5); m = cv2.GaussianBlur(m, (0, 0), 9*TS)*.75
    base = cv2.GaussianBlur(c, (0, 0), 20*TS); c = c*(1-m[..., None])+(base*1.3+lin([.10, .20, .27])*.55)*(m*light(.7, -.6, .5, .22, 5.5)*1.5)[..., None]; cl = N.sstep(330, 170, np.hypot((x-150)*1.2, (y-760)*.8)); b = 1-N.billow(x/70+n*.03, y/90, 2, o=7, seed=6)
    bl.card('nuages', blank(c, C), d-1, height=cv2.GaussianBlur(b, (0, 0), 5*TS), L=(.5, .5, .5), relief=.25, bump=.6, ref=.7)
    x, y, X, Y, Z = bl.sph_tex(*C, 2048); g = guide(275, 4, ()); q = N.fbm(X*4, Y*4, Z*4, o=6, seed=1); col = look(g, x+q*9, y+N.fbm(X*4, Y*4, Z*4+5, o=6, seed=2)*9)
    r = N.ridged(X*11+q, Y*8, Z*11, o=8, gain=.64, seed=5); w1, w2 = N.worley(X*16+q*3, Y*16, Z*16, 4); cr = N.sstep(.16, .02, w2-w1)
    col = col*np.exp((r-r.mean())*2.0)[..., None]; red = N.sstep(.02, .3, N.fbm(X*2.4+.6, Y*2.4, Z*2.4, o=6, seed=12))*N.sstep(.5, -.1, Y)*N.sstep(-1, -.75, Y+.2)
    col += lin([1, .03, .10])*((red*N.sstep(.5, .9, r)*1.0+red*cr*.2))[..., None]*.8
    col *= (1-.9*N.sstep(.1, -.35, Y+q*.25+np.maximum(X, 0)*-.1)*N.sstep(.45, .0, X+q*.3))[..., None]
    cap = N.sstep(.42, .72, Y+q*.28+X*X*.22); col = col*(1-cap[..., None])+np.float32([.95, .97, 1.05])*(cap*1.5*(.93+.14*r))[..., None]
    bl.planet('planete', *C, col, (r-cr*.4)*(1-.8*cap), (.1, .85, .5), relief=.7, bump=.03, spec=.3, spin=(0, 3, 0), pw=1.1)
    bl.halo('atmo', *C, lin([.55, .85, 1]), (.12, 1), .05, gain=1.2, power=1.6, wrap=.35, inner=2); return s
st = fx.stars(700, 7, lum=(.02, 1.), tint=((1, 1, 1), (1, .8, .75)))
R0 = np.array([(478, 90, 34), (452, 172, 26), (482, 345, 40), (462, 408, 24)], float)
def comp(f, a):
    e = (f/21)**.7; w = a.shape[1]
    def pre(o):
        o = o*(1-(1-e)*.8*N.sstep(.12, .6, lum(o))[..., None]*np.float32([1, .72, .5]))                                   # la lumière monte pendant le plan
        k = np.stack(P(R0[:, 0], R0[:, 1]+f*3.1, 0), 1); X, Y, Z, _ = cam.at(f); k += [X, Y, 0]; j = k+[0, R0[0, 2]*.018*0, 0]; j[:, 1] += R0[:, 2]*.0184*.8
        return o+fx.splat(cam, f, k, 2.6, lin([1, .06, .16])*2.4, pos0=j)*2.2
    return compose(cam, f, a, [st], pre=pre, streak=None, sat=1.2)
