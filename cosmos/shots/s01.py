"""Introduction : traversée d'un amas d'étoiles et de fragments lumineux (images 0-166)"""
from base import *
from scipy.interpolate import PchipInterpolator as PI
N_FRAMES = 167; FL_ = 470.                          # focale en px de vignette
K = [0, 15, 30, 50, 80, 100, 130, 150, 167]
vx = PI(K, [232, 235, 250, 300, 360, 430, 440, 370, 300]); vy = PI(K, [430, 430, 420, 400, 330, 230, 60, 110, 185])
speed = PI([0, 60, 100, 130, 167], [1., 1., .95, .7, .42]); _s = np.concatenate([[0], np.cumsum(speed(np.arange(-2, 170)))])
pos = lambda t: np.interp(t, np.arange(-3, 170), _s)-3.
def proj(p, t):
    z = p[:, 2]-pos(t); k = np.where(z > .12, FL_/np.maximum(z, .12), 0); return vx(t)+p[:, 0]*k, vy(t)-p[:, 1]*k, k, z
def unproj(t, x, y, d): return np.stack([(x-vx(t))*d/FL_, -(y-vy(t))*d/FL_, pos(t)+d*np.ones(np.shape(x))], -1)
def draw(buf, p, size, col, f, shutter=.6, near=.5, far=400, energy=1., rmax=26):
    h, w = buf.shape[:2]; s = w/PW; x1, y1, k1, z = proj(p, f+.0); x0, y0, k0, z0 = proj(p, f-shutter); ok = (z > near) & (z0 > near) & (z < far)
    r = np.clip(size*k1, 0, rmax)*s; g = np.minimum(r/.6, 1)**1.9*np.clip((z-near)/1.2, 0, 1); r = np.maximum(r, .6); b = np.zeros((4, h, w, 3), np.float32)
    ok &= (np.maximum(x0, x1) > -80) & (np.minimum(x0, x1) < PW+80) & (np.maximum(y0, y1) > -80) & (np.minimum(y0, y1) < PH+80)
    fx._splat(b, *[np.asarray(v[ok], np.float32) for v in (x0*s, y0*s, x1*s, y1*s, r)], (col*g[:, None]*energy)[ok].astype(np.float32)); buf += b.sum(0)
R = np.random.default_rng(11)
def cluster(n=5200, cz=62., x=238, rs=6., zs=.8, tr=15, gain=1.):
    v = R.normal(0, 1, (n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; r = R.random(n)**.55*rs; p = v*r[:, None]*[.95, 1.25, zs]; a = np.arctan2(p[:, 1], p[:, 0])
    p[:, 0] = p[:, 0]*np.where(p[:, 0] > 0, .6, 1.3)-.22*np.abs(p[:, 1])+.1; c = np.array([(x-vx(tr))*(cz-pos(tr))/FL_, 0, cz]); q = R.random(n)**6
    return p+c, .0026+q*.0045, np.float32([.78, .9, 1])*((.5+q*3.2)*gain)[:, None]
def field(n, rad, z0, z1, lo=.25):
    a = R.uniform(0, 2*np.pi, n); r = np.sqrt(R.uniform(.004, 1, n))*rad; q = R.random(n)**7
    c = np.array([[.85, .95, 1], [1, .9, .8], [.8, .85, 1]], np.float32)[R.integers(0, 3, n)]; return np.stack([r*np.cos(a), r*np.sin(a), R.uniform(z0, z1, n)], 1), .0034+q*.009, c*(lo*1.7+q*2.6)[:, None]
OR, WH, TE, RD, BL, PK = [lin(c) for c in ([1, .55, .25], [1, .88, .78], [.35, .75, .78], [1, .32, .2], [.35, .6, 1], [1, .62, .62])]
def blob(t, x, y, d, rpx, cols, n=500, el=(1, 1), ang=0., lum_=1., wisps=.5):
    """fragment nébuleux : grappe de grumeaux fractals, donc vraie parallaxe interne"""
    c = unproj(t, np.array(float(x)), np.array(float(y)), d); r = rpx*d/FL_; m = max(5, n//60); cen = R.normal(0, .55, (m, 3)); w = R.integers(0, m, n); p = cen[w]*(1-wisps*.3)+R.normal(0, 1, (n, 3))*R.uniform(.10, .38, m)[w][:, None]
    p[:, 1] += .35*N.fbm(p[:, 0]*2+x, p[:, 1]*2, p[:, 2], o=4, seed=int(x) % 97); p[:, 0] *= el[0]; p[:, 1] *= el[1]; p[:, 2] *= .8; k, s = np.cos(ang), np.sin(ang)
    p = np.stack([p[:, 0]*k-p[:, 1]*s, p[:, 0]*s+p[:, 1]*k, p[:, 2]], 1)*r; ci = np.array(cols, np.float32)[R.integers(0, len(cols), m)][w]; q = R.random(n)**3; fin = np.clip(500/n, .35, 1)**.5
    return p+c, r*(.05+.17*(1-q))*fin, ci*(lum_*(.10+q*1.0))[:, None]
def arc(t, cx, cy, rad, a0, a1, d, wpx, cols, n=900, lum_=1.):
    a = np.radians(R.uniform(a0, a1, n)); st = R.integers(0, 14, n); rr = rad+(st/14-.5)*wpx*2+R.normal(0, .6, n); f = .5+.5*N.fbm(a*9, st*.9, 0, o=4, seed=5)*2; p = unproj(t, cx+rr*np.cos(a), cy-rr*np.sin(a), d)
    ci = np.array(cols, np.float32)[st % len(cols)]; e = np.sin(np.clip((a-np.radians(a0))/np.radians(a1-a0), 0, 1)*np.pi)**.8; return p, .9*d/FL_*R.uniform(.6, 1.6, n), ci*(lum_*np.clip(f, 0, 1.4)**2*e)[:, None]
P0 = [cluster(), cluster(5200, 80., 215, 9., .9, 62, .8), cluster(5200, 98., 130, 11., .9, 80, .8), field(11000, 30, 52, 190), field(2600, 60, 100, 330, .35), field(500, 7, 2, 60, .3)]
B = [blob(15, 112, 480, 7, 52, [OR, PK, WH, lin([.95, .45, .3])], 2400, (.75, 1.35), -.3, .30, 1.), blob(15, 402, 250, 60, 5, [OR], 90, lum_=.9), blob(15, 304, 322, 38, 13, [WH, PK, TE], 220, (.35, 1.5), 0, .8), blob(15, 302, 472, 40, 9, [OR, PK], 160, (.6, 1.3), 0, .7),
     blob(15, 478, 262, 45, 14, [TE], 200, lum_=.45), blob(15, 452, 550, 60, 5, [PK], 60, lum_=.8), blob(15, 478, 188, 40, 8, [lin([.75, .5, .9])], 90, (1.5, .5), 0, .5), blob(15, 200, 285, 28, 12, [TE], 140, (.5, 1.4), 0, .22),
     blob(30, 233, 218, 14, 22, [WH, WH, OR], 420, (.38, 1.5), 0, 1.), blob(30, 206, 602, 11, 17, [WH, WH, PK], 380, (.6, 1.2), 0, 1.1), blob(30, 222, 622, 11, 16, [TE, BL], 220, (.45, 1.5), 0, .6), blob(30, 187, 424, 18, 10, [OR, WH], 200, (.6, 1.4), 0, .9),
     blob(30, 132, 495, 16, 8, [TE], 120, lum_=.6), blob(30, 50, 325, 14, 13, [lin([.2, .8, .65])], 160, (1.4, .3), -.45, .6), blob(30, 5, 75, 11, 13, [RD, OR], 200, (.5, 1.3), .6, .8), blob(30, 88, 258, 20, 16, [TE], 160, lum_=.18),
     blob(50, 485, 128, 30, 22, [TE, TE, WH], 320, (.6, 1.3), 0, .55), blob(50, 370, 100, 45, 6, [OR], 90, lum_=1.1), blob(50, 242, 520, 24, 13, [OR, PK, BL], 220, (.6, 1.4), .3, .8), blob(50, 292, 338, 34, 7, [WH, TE], 120, (.6, 1.3), 0, .4),
     blob(50, 82, 412, 14, 5, [RD], 80, lum_=.7), blob(50, 358, 668, 26, 8, [PK, OR], 140, (.6, 1.3), 0, .8), blob(50, 395, 613, 32, 6, [TE], 90, lum_=.7), blob(50, 65, 668, 12, 14, [OR, WH], 200, (.35, 1.3), -.5, .35), blob(50, 158, 775, 13, 9, [RD, OR], 130, (.35, 1.4), -.2, .6),
     blob(80, 395, 494, 26, 9, [WH, OR, OR], 220, (.6, 1.2), 0, 1.1), blob(80, 456, 455, 26, 5, [WH, BL], 100, (.6, 1.3), 0, 1.), blob(80, 426, 448, 30, 3, [OR], 50, lum_=1.), blob(80, 330, 110, 30, 7, [RD, PK], 100, (1.2, .5), .1, .7), blob(80, 407, 42, 22, 8, [OR, WH], 150, (.6, 1.3), 0, 1.), blob(80, 484, 770, 16, 20, [OR, RD], 260, (.5, 1.4), .3, .6),
     blob(100, 172, 832, 13, 20, [RD, OR, WH], 380, (.55, 1.3), 0, 1.1), blob(100, 230, 659, 24, 7, [OR, WH], 160, (.7, 1.2), 0, 1.1), blob(100, 290, 650, 24, 8, [WH, PK], 170, (.7, 1.1), 0, 1.1), blob(100, 303, 670, 24, 11, [TE, BL], 160, (.4, 1.4), .3, .5), blob(100, 174, 53, 30, 4, [TE], 60, lum_=.6),
     blob(100, 466, 505, 26, 36, [TE, OR, TE, lin([.5, .6, .45])], 2600, (.55, 1.4), .1, .045, 1.), blob(100, 458, 680, 26, 28, [TE, OR, RD, TE], 2200, (.8, 1.2), -.2, .05, 1.), blob(100, 430, 585, 26, 12, [OR, PK], 200, lum_=.3),
     blob(150, 125, 180, 40, 21, [OR, RD, BL, WH, lin([.35, .3, .3]), OR], 3000, (.85, 1.35), .25, .13, 1.), blob(150, 118, 235, 40, 14, [lin([.3, .4, .25])], 300, (1, 1), 0, .22), blob(150, 126, 174, 40, 5, [BL, WH], 130, lum_=1.), blob(150, 209, 148, 46, 5, [OR, WH], 110, (1, .7), -.4, 1.), blob(150, 247, 171, 46, 5.5, [WH, BL], 130, (1.3, .7), .5, 1.), blob(150, 240, 176, 46, 4, [PK], 70, lum_=.8), blob(150, 150, 154, 44, 4, [TE], 60, lum_=.6), blob(150, 215, 273, 50, 1.6, [WH], 30, lum_=1.2), blob(166, 328, 540, 30, 4, [TE, WH], 60, (.5, 1.4), .5, .5)]
A = [arc(30, 440, 420, 330, 92, 142, 26, 9, [OR, WH, OR, lin([.5, .35, .3])], 2600, .5), arc(15, 430, 400, 260, 72, 118, 34, 8, [TE, TE, OR], 1200, .28), arc(15, 470, 420, 262, 212, 256, 22, 11, [TE, WH, OR], 1500, .38), arc(15, 460, 600, 70, 230, 300, 18, 12, [OR, WH], 700, .4), arc(15, 420, 430, 215, 150, 205, 32, 3, [TE, WH], 700, .32), arc(50, 470, 420, 455, 112, 140, 30, 5, [OR, OR, WH], 1200, .45)]
BEAM = [(8, 40, 50, 268, 150, 45, .0, BL), (28, 72, 50, 205, 190, 16, .05, RD), (62, 95, 80, 407, 42, 10, .05, RD), (90, 118, 100, 174, 830, 15, .13, RD), (52, 70, 58, 175, 760, 9, .10, OR)]
def comp(f, a=None):
    w = RES; h = w*16//9; o = np.zeros((h, w, 3), np.float32); on = np.clip((f-5)/9., 0, 1)
    for i, p in enumerate(P0): draw(o, *p, f, energy=(1.0, .9, .9, .9, .9, .5)[i], rmax=.85)
    g = np.zeros_like(o)
    for p in B: draw(g, *p, f, .7, .8)
    for p in A: draw(g, *p, f, .7, .8, energy=.5)
    g = np.maximum(g-.0, 0); o += (1-np.exp(-g*.20))*1.25
    s = w/PW; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); X /= s; Y /= s
    for f0, f1, t, x, y, wd, k, c in BEAM:          # reflets anamorphiques verticaux
        if k and f0 < f < f1:
            e = np.sin((f-f0)/(f1-f0)*np.pi); p = unproj(t, np.array([float(x)]), np.array([float(y)]), 20.); u, v, _, _ = proj(p, f); d = np.abs(Y-np.clip(v[0], -200, 1100)); o += (np.exp(-np.abs((X-u[0])/wd)**3)*np.exp(-d/150)*k*e*N.sstep(30, -30, (Y-v[0])*(1 if y > 400 or y < 60 else 1)))[..., None]*lin([.85, .33, .2])
    if f < 34:                                       # deux astres bleus flous
        for x, y, r, k in ((268, 150, 5, .5), (222, 668, 6, 1.)):
            u, v = vx(f)+(x-235)*(1+(f-15)*.02), vy(f)+(y-430)*(1+(f-15)*.02); q = np.hypot(X-u, Y-v); e = k*np.clip((34-f)/12, 0, 1)*np.clip((f-7)/6, 0, 1); o += e*(np.exp(-(q/r)**4)[..., None]*lin([.1, .6, .9])*(1-.9*np.exp(-(((X-u-1.5)**2+(Y-v-2)**2)/5)))[..., None]+np.exp(-(q/38)**2)[..., None]*lin([.0, .03, .11]))
    o += (np.exp(-(((X-vx(f)-140)/190)**2+((Y-vy(f)-40)/330)**2))*.0022)[..., None]*np.float32([.25, 1, .3])
    o = fx.vstreak(fx.bloom(o*on, (.12, .08, .05, .02)), .6, .022, 200, 4, (1, .55, .4)); return fx.finish(o, sat=1.1)
