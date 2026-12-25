"""Planète océan, nuages de feu et champ d'étoiles (images 516-537)"""
from base import *
N_FRAMES = 22; cam = Cam((265, 290), (270, 245), 1.06); C = circle([(60, 185), (262, 192), (490, 135)]); C = circle([(70, 180), (290, 193), (490, 140)])
g0 = guide(518, 5, [(257, 68, 46), (261, 190, 21), (267, 237, 6)])
def build():
    import bl
    s = bl.reset(cam, 22, 12); c, d, n = nebula(518, 5, warp=11, k=1.0, scale=48, seed=31, local=.5, g=g0, dz=4); x, y = grid(); hor = N.sstep(-3, 4, y-(C[1]+np.sqrt(np.maximum(C[2]**2-(x-C[0])**2, 0))))
    fire = np.clip(c[..., 0]-c[..., 2], 0, 1); b = 1-N.billow(x/24, y/24, 0, o=8, gain=.56, seed=5); bl.card('nebuleuse', c*hor[..., None], d-.5, height=b, L=(.6, .5, .5), relief=.45, bump=.45, ref=.55)
    x, y, X, Y, Z = bl.sph_tex(*C, 3000); q = N.fbm(X*7, Y*7, Z*7, o=7, seed=3); col = look(guide(518, 9, [(257, 68, 46), (261, 190, 21), (120, 130, 60), (372, 185, 36), (60, 60, 40)]), x+q*8, np.minimum(y, 186)+q*5); cl = N.ridged(X*26+q*2, Y*50+q*3, Z*50, o=8, gain=.64, seed=7)
    col = col*np.exp((cl-cl.mean())*1.3)[..., None]; tt = N.sstep(158, 192, y+.0012*(x-290)**2)[..., None]; dk = (lin([.05, .30, .40])*(.35+1.2*N.sstep(.35, .9, cl))[..., None]+lin([.75, .50, .36])*(N.sstep(.22, .5, N.fbm(X*30, Y*60, Z*60, o=6, seed=21)))[..., None]*.35)*(.25+.75*N.sstep(20, 120, y))[..., None]; col = dk*(1-tt)+col*tt
    bl.planet('ocean', *C, col, cl, (0, -.5, .7), relief=.5, bump=.004, z=-17, gain=.72); bl.halo('atmo', *C, lin([.1, .75, .95]), (0, -1), .010, gain=.8, wrap=.6, z=-17, inner=.9)
    # colonne de fumée brune au premier plan
    x, y = grid(); R = np.random.default_rng(6); path = np.array(smooth([(15, 125), (75, 175), (130, 205), (150, 270), (138, 340), (150, 400)], 200)); cen = []
    for k in range(75):
        t = R.random(); p = path[int(t*199)]; w = 30*(1-t)+9; cen.append((p[0]+R.normal(0, w), p[1]+R.normal(0, w*.6), R.uniform(-14, 14), R.uniform(8, 19)*(1.05-.45*t)))
    H, m, light = cumulus(x, y, cen, 4, fine=.6, warp=7); m = cv2.GaussianBlur(m, (0, 0), 2.2*TS); al = m*np.clip(.72+1.3*N.fbm(x/30, y/30, 3, o=5, seed=9), .25, .97); sh = light(265-x, 292-y, .3, .08, 1.); lt = N.sstep(-50, 70, x-105)[..., None]
    fc = (lin([.95, .55, .30])*lt+lin([.24, .15, .10])*(1-lt))*(1.15*sh**1.3)[..., None]; bl.card('fumee', fc, m*(H-H.min())*.014, z=1.5, alpha=al)
    H, m, light = cumulus(x, y, [(372+R.normal(0, 13), 183+R.normal(0, 13), R.uniform(-6, 6), R.uniform(5, 10)) for k in range(12)], 5, fine=.5, warp=5); bl.card('fumee2', lin([.20, .34, .36])*(light(-1, .8, .3, .15)**1.3)[..., None], m*.6, z=2, alpha=m*.92)
    for i, (px, py, r, z) in enumerate([(257, 68, 40, 6), (261, 190, 17.5, 11), (267, 237, 4.2, 13)]):
        X = bl.sph_tex(px, py, r, 800); h = N.ridged(X[2]*4, X[3]*4, X[4]*4, o=8, seed=i+4); rr = np.hypot(X[2], X[3]); e = (N.sstep(.3, 1.02, rr)**2*N.sstep(.5, -.9, X[3]-X[2]*.2))[..., None]
        bl.planet(f'lune{i}', px, py, r, lin([.55, .80, .85])*e*(.35+h[..., None])*.8+lin([.02, .045, .055])*(.5+h[..., None]), h, (.1, -.6, .5), relief=.5, bump=.05, z=z, spin=(0, 5, 0))
    return s
def _p():
    x, y = grid(); g = look(g0, x, y); b = np.clip(g[..., 2]-g[..., 0]*.3, 0, None)*N.sstep(330, 520, y)*N.sstep(-.05, .4, N.fbm(x/36, y/36, 0, o=6, seed=50)); p, X, Y = fx.scatter(b, 9000, 5, (-2, 3)); r = np.random.default_rng(2); q = r.random(len(p))**8; return p, .14+q*.55, lin([.6, .82, 1])*(.04+q*.8)[:, None]
pt = _p(); st = fx.stars(4200, 20, zr=(-30, 4), lum=(.04, 1.1), size=(.13, .5), tint=((1, 1, 1), (.75, .9, 1), (1, .8, .65)))
FL = [dict(x=265, y=292, color=lin([.80, .78, 1]), core=20, glow=58, gain=2., glowg=.5, rays=.4, seed=2), dict(x=86, y=369, color=lin([.15, .65, 1]), core=3, glow=15, gain=1, glowg=.6, vs=.45, vlen=110), dict(x=255, y=607, color=lin([.05, .6, 1]), core=3, glow=14, gain=.8, glowg=.6, vs=.55, vlen=120), dict(x=255, y=685, color=lin([.4, .75, 1]), core=3, glow=16, gain=.6, glowg=.4)]
def comp(f, a):
    def pre(o):
        h, w = o.shape[:2]; u, v, k = cam.project(f, np.array([P(260, 292, 0)])); Y, X = np.mgrid[0:h, 0:w].astype(np.float32); s = w/PW; X = (X-u[0]*w)/s; Y = (Y-v[0]*h)/s
        b = np.exp(-(X/17)**2)*N.sstep(0, 60, Y)*np.exp(-Y/420)*.26; return o+b[..., None]*lin([.12, .40, 1.])
    lim = [s for s in (st, pt)]; return compose(cam, f, a, lim, [], FL, pre=pre, streak=None, sat=1.2, gamma=1.06, hide=1., bloom=(.08, .06, .035, .02))
