"""Anneau de feu puis colonne incandescente (images 167-209)"""
from base import *
from scipy.interpolate import PchipInterpolator as PI
N_FRAMES = 43; R = np.random.default_rng(21)
T = np.array([167, 169, 173, 177, 179, 181, 183, 185, 187, 190])-167.
rad = PI(T, [50, 62, 90, 108, 142, 205, 285, 400, 560, 900]); cx = PI(T, [173, 180, 176, 180, 205, 235, 242, 238, 235, 230]); cy = PI(T, [478, 487, 498, 505, 497, 480, 440, 405, 390, 370]); rot = lambda t: np.radians(-6)*(1-np.clip(t/14., 0, 1))
def fire(q): q = np.clip(q, 0, 1)[:, None]; return np.float32([1, 1, 1])*(.45+.9*q)          # chaleur scalaire
def heat(b): h = b[..., :1]; return np.concatenate([1-np.exp(-h*2.3), 1-np.exp(-(h*.86)**1.55*.55), 1-np.exp(-(h*.52)**2.1*.20)], -1)*1.25   # corps noir : rouge -> or -> blanc
def flow(pts, wid, n, lo=0, hi=1, dens=None, turb=.03, strands=26, seed=0):
    """courant de particules le long d'une courbe : filaments, turbulence, vitesse tangentielle"""
    c = np.array(smooth(pts, 400)); u = R.uniform(lo, hi, n) if dens is None else np.interp(R.random(n), np.cumsum(dens(np.linspace(0, 1, 200)))/np.sum(dens(np.linspace(0, 1, 200))), np.linspace(0, 1, 200))
    p = np.stack([np.interp(u, np.linspace(0, 1, 400), c[:, i]) for i in (0, 1)], 1); d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; tg = np.stack([np.interp(u, np.linspace(0, 1, 400), d[:, i]) for i in (0, 1)], 1); nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    st = R.integers(0, strands, n); o = (st+.5)/strands*2-1; b = N.fbm(u*7, st*.7, seed, o=4, seed=seed); o = o*wid(u)+(b*1.1+R.normal(0, .25, n))*wid(u)*.35+N.fbm(u*3, o*.5, seed+3., o=3, seed=seed)*turb
    br = np.clip(.42+1.9*N.fbm(u*6, st*1.7, 5., o=5, seed=seed+7), 0.01, 1.4)**1.7; return p+nr*o[:, None], tg, br, u
def ph(p): return (np.array(p, float)-[235, 480])/205.
Cn = lambda a0, a1, r=1., k=0.: [(np.cos(np.radians(a))*(r+k*(a-a0)/(a1-a0)), -np.sin(np.radians(a))*(r+k*(a-a0)/(a1-a0))) for a in np.linspace(a0, a1, 24)]
SETS = []      # (pos unité, tangente, taille, couleur, longueur de traînée)
for r, k, n, w, e in ((1.0, .10, 26000, .035, 1.), (.93, .05, 15000, .012, .8), (1.08, .14, 9000, .02, .35)):
    p, t, b, u = flow(Cn(76, -178, r, k), lambda u: w*(.4+3.8*np.clip((u-.55)/.4, 0, 1)*np.clip((1.06-u)/.3, 0, 1)), n, seed=int(r*100)); hot = np.clip((u-.5)/.3, 0, 1)*np.clip((1.02-u)/.25, 0, 1); SETS.append((p, t, .0045+.006*b, fire(.25+hot*.75+b*.15)*(e*(.05+.95*hot)*b)[:, None], .10))
p, t, b, u = flow([ph(q) for q in ((205, 412), (150, 408), (105, 430), (98, 475), (118, 520), (165, 525), (215, 528), (255, 512))], lambda u: .012+.16*np.exp(-((u-.62)/.17)**2), 34000, seed=3); hot = np.exp(-((u-.6)/.2)**2); SETS.append((p, t, .005+.006*b, fire(.2+hot)*((.035+.6*hot)*b)[:, None], .06))
n = 9000; k = R.random(n); g = R.normal(0, 1, (n, 2)); c0 = np.stack([np.interp(k, [0, .35, .7, 1], [-.17, -.05, .10, .27]), np.interp(k, [0, .35, .7, 1], [-.16, -.42, -.62, -.82])], 1); w = np.interp(k, [0, .4, .8, 1], [.05, .11, .12, .06])[:, None]; pl = c0+g*w
cl = np.clip(.4+1.8*N.fbm(pl[:, 0]*7, pl[:, 1]*7, 0, o=4, seed=8), 0, 1.4); q = R.random(n)**5; SETS.append((pl, np.tile([[-.45, -.9]], (n, 1)), .004+.012*q, fire(.15+cl*.35+q*.5)*(cl*(.09+q*.9))[:, None], .018))
n = 300; a = R.uniform(0, 2*np.pi, n); r = R.normal(.78, .09, n); SETS.append((np.stack([np.cos(a)*r, np.sin(a)*r], 1)*[.95, 1]-[.05, .1], np.stack([-np.sin(a), np.cos(a)], 1), np.full(n, .005), lin([.75, .8, 1])*R.uniform(.1, 1.2, n)[:, None], .02))
def splat2(o, x0, y0, x1, y1, r, c):
    h, w = o.shape[:2]; s = w/PW; r = r*s; g = np.minimum(r/.6, 1)**2; b = np.zeros((4, h, w, 3), np.float32); fx._splat(b, *[np.asarray(v, np.float32) for v in (x0*s, y0*s, x1*s, y1*s, np.clip(r, .6, 40*s))], (c*g[:, None]).astype(np.float32)); o += b.sum(0)
# --- particules bleues (profondeur réelle, dépassées pendant la plongée)
def blues():
    P_ = []; 
    for (x, y, sx, sy, n, sz) in ((335, 640, 38, 45, 420, 2.), (400, 735, 42, 38, 380, 2.3), (445, 540, 45, 28, 380, 1.8), (60, 570, 55, 40, 330, 1.5), (160, 620, 18, 26, 130, 1.6), (270, 60, 60, 60, 26, 1.6), (240, 450, 260, 240, 260, 1.2), (110, 1050, 60, 60, 260, 1.8), (330, 1000, 160, 90, 200, 1.4)):
        q = R.random(n)**3; P_.append(np.column_stack([R.normal(x, sx, n), R.normal(y, sy, n), R.uniform(.7, 1.35, n), sz*(.35+q*1.3), .12+q*1.0]))
    P_.append([[317, 185, 1., 6, 1.4], [222, 310, .9, 3.2, 1.2], [58, 425, 1.15, 5, 1.]]); return np.concatenate(P_)
BLU = blues(); BC = lin([.02, .20, 1])*(1-(BLU[:, 4:]/1.2).clip(0, 1)*.6)+lin([.05, .62, 1])*(BLU[:, 4:]/1.2).clip(0, 1)*.6
def bpos(t): z = (rad(min(t, 21))/62.)**(.62*BLU[:, 2]); a = -.05*t*.3; dx, dy = BLU[:, 0]-180, BLU[:, 1]-487; return cx(min(t, 21))+(dx*np.cos(a)-dy*np.sin(a))*z, cy(min(t, 21))+(dx*np.sin(a)+dy*np.cos(a))*z
# --- phase B : colonne
TB = [184-167, 188-167, 198-167, 209-167]
def key(*v): v = np.array(v, float); return lambda t: PI(TB, v, axis=0, extrapolate=True)(np.clip(t, 15, 44))
top = key([(95, 425), (115, 470), (155, 500), (205, 512), (255, 512), (300, 492)], [(132, 440), (160, 470), (195, 500), (235, 514), (285, 510), (338, 497)], [(135, 465), (160, 495), (200, 530), (250, 560), (330, 577), (412, 572)], [(150, 590), (165, 620), (205, 625), (260, 645), (340, 685), (480, 715)])
low = key([(120, 540), (150, 590), (180, 620), (200, 630), (215, 635), (235, 640)], [(100, 660), (115, 880), (160, 900), (210, 900), (290, 900), (300, 740)], [(120, 660), (140, 880), (180, 900), (230, 900), (310, 900), (345, 740)], [(150, 770), (150, 880), (200, 900), (250, 900), (330, 900), (380, 780)])
wis = key([(200, 380), (140, 385), (98, 420), (95, 460), (110, 500)], [(205, 345), (150, 365), (115, 410), (118, 455), (140, 500)], [(180, 335), (140, 370), (128, 420), (130, 460), (145, 500)], [(130, 500), (135, 530), (145, 565), (155, 600), (170, 640)])
plu = key([(235, 425), (215, 380), (235, 310), (265, 260), (278, 220)], [(262, 398), (300, 350), (255, 290), (285, 235), (302, 170)], [(300, 390), (362, 350), (290, 280), (300, 235), (320, 180)], [(355, 385), (415, 345), (355, 275), (310, 240), (328, 205)])
cld = key([(225, 30)], [(250, 40)], [(265, 45)], [(282, 88)])
nB = 90000; bu, bv = R.random(nB), R.random(nB)**1.5; bw = R.normal(0, 1, (nB, 2)); bq = R.random(nB); bn = N.fbm(bu*5, bv*6, 0, o=5, seed=2)
def lerp(c, u): return np.stack([np.interp(u, np.linspace(0, 1, len(c)), c[:, i]) for i in (0, 1)], 1)
nw = 7000; wu, ws, wb = R.random(nw), R.normal(0, 1, nw), R.random(nw)**3
np_ = 9000; pu, pg, pb = R.random(np_), R.normal(0, 1, (np_, 2)), R.random(np_)**5; pn = np.clip(.45+1.7*N.fbm(pu*7, pg[:, 0]*1.2, 1., o=4, seed=4), 0, 1.4)
nc = 5200; cg = R.normal(0, 1, (nc, 2))*[34, 27]; cn = np.clip(.15+2.1*N.fbm(cg[:, 0]/16, cg[:, 1]/16, 1., o=5, seed=14), 0, 1.5)**2; cq = R.random(nc)**4
ns = 10000; su = R.random(ns); sd = np.abs(R.normal(0, 1, ns)); ss = R.integers(0, 2, ns)*2-1; sq = R.random(ns)**6
cen = lambda t: (top(t).mean(0)+low(t).mean(0))/2
def phaseB(o, t, k):
    def both(fn): return fn(t-.9), fn(t)
    def body(t): A_, B_ = lerp(top(t), bu), lerp(low(t), bu); m = (1-bv)[:, None]*A_+bv[:, None]*B_; ed = np.minimum(bu, 1-bu); return m+bw*np.array([3.2, 3.2])*(.3+bv[:, None]*1.4)+np.stack([bn*78*(ed < .2)*(bv > .04)*1.7, bn*0], 1)
    a, b = both(body); splat2(o, a[:, 0], a[:, 1], b[:, 0], b[:, 1], 1.0+bq*3.4*(.35+bv), fire(.45+.55*bq)*((.17+.26*np.exp(-bv*30)+.12*bv)*k)[:, None]*.62)
    def rim(t): p = lerp(top(t), wu*1.); return p+np.stack([ws*2, np.abs(ws)*2.4+0], 1)
    a, b = both(rim); d = np.gradient(top(t), axis=0); L = lerp(d/np.linalg.norm(d, axis=1)[:, None], wu)*13; splat2(o, b[:, 0]-L[:, 0], b[:, 1]-L[:, 1], b[:, 0]+L[:, 0], b[:, 1]+L[:, 1], .5+wb*.8, fire(.5+wb)*(.10*k*(.3+wb))[:, None])
    def wsp(t): return lerp(wis(t), wu)+np.stack([ws*(4+9*wu), ws*3], 1)
    a, b = both(wsp); d = np.gradient(wis(t), axis=0); L = lerp(d/np.linalg.norm(d, axis=1)[:, None], wu)*(8+8*wb)[:, None]; splat2(o, b[:, 0]-L[:, 0], b[:, 1]-L[:, 1], b[:, 0], b[:, 1], .45+wb*.6, fire(.1+wb*.6)*((.05+.4*wb)*k*(.25+wu))[:, None])
    def plm(t): return lerp(plu(t), pu)+pg*np.interp(pu, [0, .25, .5, .75, 1], [6, 9, 22, 12, 7])[:, None]*[1, .7]
    a, b = both(plm); d = np.gradient(plu(t), axis=0); L = lerp(d/np.linalg.norm(d, axis=1)[:, None], pu)*(9*np.exp(-((pu-.18)/.16)**2)+.6)[:, None]; splat2(o, b[:, 0]-L[:, 0], b[:, 1]-L[:, 1], b[:, 0]+L[:, 0], b[:, 1]+L[:, 1], .6+pb*1.9+(pu > .75)*.4, fire(.12+pn*.35+pb*.6)*(pn*(.085+pb*.8)*k*np.interp(pu, [0, .6, 1], [1, .9, .45]))[:, None])
    c = cld(t)[0]; p = c+cg; splat2(o, p[:, 0], p[:, 1], p[:, 0], p[:, 1]+.5, .8+(1-cq)*1.9, fire(.12+cq*.5)*(cn*(.26+cq*2.0)*k)[:, None])
    A_, B_ = top(t), low(t); e0, e1 = lerp(np.stack([A_[0], B_[0], B_[1]]), su), lerp(np.stack([A_[-1], B_[-1], B_[-2]]), su); e = np.where((ss < 0)[:, None], e0, e1); p = e+np.stack([ss*sd*(10+20*su)-ss*4, R.normal(0, 0, ns)+np.sin(su*90)*4], 1)
    splat2(o, p[:, 0], p[:, 1], p[:, 0]+ss*.6, p[:, 1]+1.2, .7+sq*3.3, fire(.25+sq*.7)*((.5+sq*1.6)*k*np.exp(-sd*.35))[:, None])
st = np.column_stack([R.uniform(-60, 550, 330), R.uniform(-60, 930, 330), R.random(330)**7, R.uniform(.6, 1.4, 330)]); sc = np.array([lin([.8, .85, 1]), lin([.35, .5, 1]), lin([1, .9, .8])])[R.integers(0, 3, 330)]
def comp(f, a=None):
    w = RES; h = w*16//9; o = np.zeros((h, w, 3), np.float32); t = float(f); s = w/PW; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); X /= s; Y /= s
    fr = np.zeros_like(o); kb = float(np.clip((t-15.5)/3.5, 0, 1)); ka = float(np.clip((21.5-t)/2.5, 0, 1)); inn = float(np.clip((18.6-t)/2.2, 0, 1))
    if ka > 0:
        for i, (p, tg, r, c, L) in enumerate(SETS):
            k = ka if i < 3 else inn
            if k <= 0: continue
            def at(t, q): g = rot(t)*4; m = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]]); q = q@m.T; return cx(t)+q[:, 0]*rad(t), cy(t)+q[:, 1]*rad(t)
            x0, y0 = at(max(t-.12, 0), p-tg*L*.5); x1, y1 = at(t, p+tg*L*.5); R_ = rad(t); dn = (62/R_)**.35 if i != 3 else (62/R_)**.2; splat2(fr if i < 5 else o, x0, y0, x1, y1, r*R_*(1+max(t-15, 0)*.12)*(.62, .6, .6, .6, .55, 1)[i], c*k*dn*(3.6, 2.7, 2.1, 1.9, 1.5, .13)[i])
        x1, y1 = bpos(t); x0, y0 = bpos(max(t-.75, 0)-(.0 if t > .75 else 0)); dx, dy = x1-x0, y1-y0; m = np.hypot(dx, dy)+1e-3; mn = np.maximum(7./m, 1) if t < 12 else np.ones_like(m)
        z = np.clip((rad(t)/62)**.3, 1, 2.2); splat2(o, x1-dx*mn, y1-dy*mn, x1, y1, BLU[:, 3]*z*.55, BC*(BLU[:, 4]*2.4*ka*(np.arange(len(BLU)) % 5 > 1))[:, None])
        for x, y, k in ((317, 185, .045), (110, 1050, .09)):
            z = (rad(t)/62)**.62; u, v = cx(t)+(x-180)*z, cy(t)+(y-487)*z; o += (np.exp(-np.abs((X-u)/(9*z**.5))**3)*np.exp(-np.abs(Y-v)/260)*k*ka)[..., None]*lin([.1, .5, .75])
        r_ = np.hypot(X-cx(t), Y-cy(t)-.3*rad(t))/rad(t); o += (np.exp(-r_*2.1)*.04*ka)[..., None]*lin([1, .30, .04])
    if kb > 0:
        c = top(t); c1 = c[3]; dx, dy = X-c1[0]-25, Y-c1[1]-90; r_ = np.hypot(dx/215, dy/290); o += (np.exp(-r_*1.35)*1.0*kb*N.sstep(-420, 60, dy))[..., None]*lin([1, .30, .06])
        cl_ = cld(t)[0]; o += (np.exp(-np.abs((X-cl_[0])/62)**4)*np.exp(-np.abs(Y-cl_[1])/170)*.055*kb)[..., None]*lin([.95, .55, .15])
        phaseB(fr, t, kb)
        q = np.exp(-(((X-c1[0]+10)/200)**2+((Y-c1[1]+60)/75)**2)); o *= 1-.0*q[..., None]
    ink = N.fbm(X/14, Y/22+t*.02, t*.05, o=6, gain=.6, seed=9)[..., None]; o += heat(fr*np.clip(1+1.5*ink, .15, 3))
    zs = 1+.012*(t-20); u, v = 245+(st[:, 0]-245)*(1+(zs-1)*st[:, 3]), 440+(st[:, 1]-440)*(1+(zs-1)*st[:, 3]); splat2(o, u-.6*max(t-34, 0)*.8, v, u, v+.4*max(t-34, 0)*.4, .35+st[:, 2]*2., sc*((.12+st[:, 2]*2.6)*(.05+.95*kb))[:, None])
    o = fx.bloom(o, (.14, .11, .08, .045)); return fx.finish(o, sat=1.12)
