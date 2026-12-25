"""Galaxie spirale : disque de particules 3D en rotation (images 429-450)"""
from base import *
N_FRAMES = 22; C = (297, 455); cam = Cam(C, (313, 538), 1.40, roll=(0, -7), ease=1.05)
def build():
    import bl
    s = bl.reset(cam, 22, 8); g = guide(431, 5); x, y = grid(); dx, dy = (x-C[0])/1.0, (y-C[1])/1.45; r = np.hypot(dx, dy)+1e-3; a = np.arctan2(dy, dx)
    ph = a+np.log(r/10)*2.3; u, v = np.cos(ph)*np.log(r+4)*2.2, np.sin(ph)*np.log(r+4)*2.2        # repère spiral logarithmique
    q = N.fbm(u*1.3, v*1.3, np.log(r+4)*1.5, o=7, seed=3); c = look(g, x+q*14, y+q*14); d1 = N.ridged(x/34+q*1.6, y/42+q, ph*.0, o=8, gain=.6, seed=7)*.55+N.ridged(u*.8+q, v*.8, np.log(r+4)*1.2+x/60, o=6, gain=.55, seed=8)*.45; d2 = N.fbm(x/9, y/9, 0, o=5, seed=5)
    arm = N.sstep(.1, .8, np.cos(ph*2+q*1.6)*.5+.5); disk = N.sstep(190, 60, r)
    c = c*np.exp((d1-d1.mean())*1.6*disk+d2*.6*disk)[..., None]*(1-disk*.45*(1-arm)*N.sstep(8, 40, r))[..., None]*.92*(1-.72*np.exp(-r/42))[..., None]
    lane = N.sstep(.72, .92, d1)*np.exp(-((r-50)/40)**2)*(1-arm*.25)*1.0; c = c*(1-lane[..., None]*np.float32([.45, .75, .8]))+lin([.5, .22, .14])*lane[..., None]*.16
    bl.card('galaxie', c, np.exp(-r/22)*1.2); return s
def _d():
    r = np.random.default_rng(3); n = 90000; k = r.gamma(2.2, 38, n); sp = r.integers(0, 2, n)*np.pi+r.normal(0, .55, n); a = sp-np.log(k/10+.01)*2.3; X = C[0]+k*np.cos(a); Y = C[1]+k*np.sin(a)*1.45
    g = guide(431, 7); L = lum(look(g, X[None], Y[None])[0]); ok = r.random(n) < np.clip(L*9+.01, 0, 1); cl = N.fbm(X/11, Y/11, 0, o=4, seed=6); ok &= (cl > -.02) & (r.random(n) < np.clip(k/70, .06, 1)); k = k[ok]; X = X[ok]; Y = Y[ok]; m = len(X)
    q = r.random(m)**9; c = look(g, X[None], Y[None])[0]; c = c/(c.max(1, keepdims=True)+.01)*.55+lin([.55, .65, 1])*.5
    red = r.random(m) < .02; c[red] = lin([1, .3, .3]); return np.stack(P(X, Y, r.normal(0, .25, m)+.2), 1), .13+q*.7, c*((.012+q*1.3)*np.clip(k/60, .2, 1))[:, None]
pt = _d(); st = fx.stars(1100, 8, zr=(-20, 14), lum=(.02, .6), size=(.12, .42), tint=((1, 1, 1), (.8, .85, 1), (1, .7, .5)))
FL = [dict(x=C[0], y=C[1], color=lin([1, .72, .68]), core=7, glow=22, gain=.8, glowg=.16)]
def comp(f, a): return compose(cam, f, a, [], [pt, st], FL, sat=1.2, streak=(1, .01), bloom=(.10, .09, .07, .05))
