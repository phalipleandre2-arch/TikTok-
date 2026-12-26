"""python film.py <dossier> [images 0,10,20 | debut-fin | all]   (GALAXIE_W=1080 par défaut)
792 images, 30 i/s, 100 bpm : une mesure = 72 images, un temps = 18 images."""
import os, sys, time, numpy as np, cv2
from scipy.interpolate import PchipInterpolator, CubicSpline
from moteur import *
W = int(os.environ.get('GALAXIE_W', '1080')); H = W*16//9; N = 792; A, B = volumes()
def cle(t, *kv, lisse=True): a = np.array([k for k, _ in kv], float); v = np.array([x for _, x in kv], float); return (CubicSpline(a, v, bc_type='clamped') if lisse and len(kv) > 2 else PchipInterpolator(a, v))(np.clip(t, a[0], a[-1]))
def s(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def pouls(f, dec=9., div=36):       # battement calé sur la musique
    return np.exp(-(f % div)/dec)
CH = champ(9000, 1); _m = {}
def memo(k, fn):
    if k not in _m: _m[k] = fn()
    return _m[k]
IG = 144       # allumage
GW = int(W*float(os.environ.get('GALAXIE_GAZ', '.5')))//2*2; GH = GW*16//9      # le gaz, très doux, se calcule plus petit ; étoiles, astres et trou noir restent natifs
def gaz(fn, *a, **k): im = fn(*a, **k); return im if GW == W else cv2.resize(cv2.GaussianBlur(im, (0, 0), .8), (W, H), interpolation=cv2.INTER_CUBIC).clip(0)
def fond(cam, cam2, T, gain=1.): return points(cam, cam2, CH[0], CH[1], W, H, .68, gain)*T[..., None]

# 1. le nuage primordial (0-168)
def cam_neb(f):
    a = .27+.0021*(f-144); r = cle(f, (0, 4.1), (90, 3.6), (175, 3.0), lisse=False); return Cam((np.sin(a)*r, .55-.004*f, np.cos(a)*r), (0, .05*np.sin(f*.02), 0), 58, .22-.0014*f)
def neb(f):
    c = cam_neb(f); T = memo('T1', lambda: cache('ombre_neb', lambda: ombre_neb(A, B, 256, .42, 5.)))
    p = s(0, 34, f)*(.75+.30*f/144)*(1+1.5*pouls(f, 8, 36)*s(20, 60, f)); fl = 6.*np.exp(-max(f-IG, 0)/11.) if f >= IG else 0; lum = p*(1+1.4*s(108, 143, f))+fl+(.55 if f >= IG else 0)
    im = gaz(nebuleuse, A, B, T, c.o, c.R, c.t, GW, GH, .42, lum, 5., f); o = im[..., :3]+fond(c, cam_neb(f+.5), im[..., 3], .8)
    x, y, _ = c.proj(np.zeros((1, 3)), W, H); k = .02+lum*.9; return eclat(o, x[0], y[0], (1, .80, .56), 2.2+5*min(k, 1.5)**.5, min(k*1.2, 9), min(k*.4, 2.5), .15)

# 2. l'étoile et son disque (150-345)
def cam_dis(f):
    t = f-150; a = 2.3-.0062*t; r = cle(f, (150, 2.5), (215, 4.4), (290, 5.2), (345, 9.5), lisse=False); e = cle(f, (150, .95), (215, .30), (275, .14), (345, .5))
    return Cam((np.cos(a)*np.cos(e)*r, np.sin(e)*r, np.sin(a)*np.cos(e)*r), (0, .06, 0), 50, cle(f, (150, .5), (240, .30), (345, -.1)))
def dis(f):
    c = cam_dis(f); ph = f/30.*.55; T = ombre_dis(A, B, 200, 720, ph, 3.4); a = 2.3-.0062*(f-150)+.0078*(f-252); pl = np.array([np.cos(a)*3.35, .20, np.sin(a)*3.35, .215]); pl[1] = c.o[1]*3.35/np.hypot(c.o[0], c.o[2]); lum = .62*(1+.22*pouls(f, 7, 18)*s(180, 220, f))+2.5*np.exp(-max(f-IG, 0)/14.)
    im = gaz(disque, A, B, T, c.o, c.R, c.t, GW, GH, ph, lum, 5.5, f, np.array([0, -50., 0, .01])); o = im[..., :3]+fond(c, cam_dis(f+.5), im[..., 3])
    px, py, pk = c.proj(pl[None, :3], W, H); rp = pl[3]*pk[0] if np.isfinite(pk[0]) else 1; q0 = c.proj(np.zeros((1, 3)), W, H); vis = s(.93*rp, 1.07*rp, np.hypot(q0[0][0]-px[0], q0[1][0]-py[0])) if np.isfinite(pk[0]) else 1.
    X, Y, k = c.proj(np.array([[0, 0, 0], [0, 1., 0], [0, -1., 0.]]), W, H)        # jets bipolaires
    ys, xs = np.mgrid[0:H, 0:W].astype(F); d = np.array([X[1]-X[2], Y[1]-Y[2]])/2; L = np.hypot(*d)+1e-3; u = ((xs-X[0])*d[0]+(ys-Y[0])*d[1])/L/L; v = (-(xs-X[0])*d[1]+(ys-Y[0])*d[0])/L/L
    au = np.abs(u); wd = .012+.055*au; kn = .80+.22*np.sin(au*8-f*.42+np.sin(au*5)*1.5)+.10*np.sin(au*21-f*.8+v*7); j = np.exp(-(v/wd)**2)*np.exp(-au*1.05)*kn.clip(0)*s(.03, .2, au)*.8+np.exp(-(v/(wd*3.2))**2)*np.exp(-au*.9)*.10; o += (j*s(165, 215, f)*np.where(u > 0, 1, im[..., 3])*(s(.985, 1.015, np.hypot(xs-px[0], ys-py[0])/rp) if np.isfinite(pk[0]) else 1))[..., None]*np.float32([.30, .55, 1.])
    if np.isfinite(pk[0]) and -1.3*rp < px[0] < W+1.3*rp:       # géante gazeuse à contre-jour : corps opaque et anneau d'atmosphère, bord lissé
        gx, gy = xs+.5-px[0], ys+.5-py[0]; d = np.hypot(gx, gy); rho = d/rp; m = np.clip(rp-d+.5, 0, 1)[..., None]; ex, ey = q0[0][0]-px[0], q0[1][0]-py[0]; el = np.hypot(ex, ey)+1e-3
        cote = .55+.45*(gx*ex+gy*ey)/(d*el+1e-3)*min(el/rp, 1.); g = (np.exp(-(1-rho).clip(0)/.020)+.07*np.exp(-(1-rho).clip(0)/.10))*cote; av = np.exp(-(rho-1).clip(0)/.018)*cote
        o = o*(1-m)+m*(g[..., None]*np.float32([1.30, .56, .30])+np.float32([.004, .003, .005]))*(.75+.25*lum)+(1-m)*av[..., None]*np.float32([.62, .40, .34])*.8
    sc = min(4.6/np.linalg.norm(c.o), 1.6); return eclat(o, X[0], Y[0], (1, .84, .62), 11*sc*(.35+.65*vis), 6*sc*vis+1e-6, 1.6*vis*(1+1.2*vis*(1-vis)*4), .15) if vis > .004 else o

# 3. la galaxie (318-590)
E0 = np.array([4.6, .0, 2.6])       # position de « notre » étoile
def cam_gal(f):
    d = np.exp(cle(f, (318, np.log(.35)), (380, np.log(4.5)), (440, np.log(22)), (505, np.log(25.5)), (560, np.log(8)), (590, np.log(.9)), lisse=False)); m = s(335, 440, f); c = E0*(1-m); a = cle(f, (318, .5), (440, 1.25), (505, 1.62), (590, 2.5)); e = cle(f, (318, .35), (380, .55), (445, .92), (505, .66), (560, .30), (590, .16))
    p = c+d*np.array([np.cos(a)*np.cos(e), np.sin(e), np.sin(a)*np.cos(e)]); return Cam(p, c, 48, cle(f, (318, .1), (440, -.32), (520, -.42), (590, .35)))
def gal(f):
    M = memo('M', lambda: cache('carte', carte_galaxie)); P = memo('P', lambda: etoiles_galaxie(M)); c, c2 = cam_gal(f), cam_gal(f+.55); im = gaz(galaxie, A, B, M, c.o, c.R, c.t, GW, GH, f, .27*(1+.16*pouls(f, 8, 36))); d = np.linalg.norm(c.o)
    o = im[..., :3]+fond(c, c2, im[..., 3], .7)+points(c, c2, P[0], P[1], W, H, .58, .30, .0045)*(.35+.65*im[..., 3:]); x, y, _ = c.proj(E0[None], W, H); k = s(470, 400, f)
    if k > 0 and np.isfinite(x[0]): o = eclat(o, x[0], y[0], (1, .86, .66), 3+6*s(345, 318, f), 2.2*k, .8*k, .15)
    return o*(1+5*s(566, 584, f))

# 4. le trou noir (572-792)
def cam_tn(f):
    r = cle(f, (572, 42), (612, 29), (690, 23), (740, 14.), (792, 2.0), lisse=False); a = 1.1+.0052*(f-572)+.004*max(f-700, 0); e = cle(f, (572, .42), (625, .16), (690, .085), (740, .20), (792, .33), lisse=False); return Cam((np.cos(a)*np.cos(e)*r, np.sin(e)*r, np.sin(a)*np.cos(e)*r), (0, 0, 0), cle(f, (572, 58), (640, 50), (740, 54), (792, 74), lisse=False), cle(f, (572, -.5), (640, -.30), (720, -.22), (792, .25), lisse=False))
def tn(f, ss=2):
    S = memo('S', lambda: cache('ciel', ciel)); c = cam_tn(f); im = trou_noir(B, S, c.o, c.R, c.t, W, H, f/30., 0.42*(1+.30*pouls(f, 7, 18)*s(576, 580, f)), ss); return im*(1+6*np.exp(-max(f-576, 0)/7.))*s(790, 768, f)

def image(f):
    if f < 150: o = neb(f)
    elif f < 176: k = s(150, 176, f); o = neb(f)*(1-k)+dis(f)*k
    elif f < 322: o = dis(f)
    elif f < 346: k = s(322, 346, f); o = dis(f)*(1-k)+gal(f)*k
    elif f < 574: o = gal(f)
    elif f < 579: k = s(573, 579, f); o = gal(f)*(1-k)+tn(f)*k
    else: o = tn(f)
    if 562 <= f < 615:       # éblouissement : culmine sur le temps fort (576) puis se dissipe
        v = 5.*np.exp(-(576-f)/1.9)*s(562, 575, f) if f < 576 else 5.*np.exp(-(f-576)/5.5)*s(615, 595, f); y, x = np.mgrid[-1:1:H*1j, -1:1:W*1j].astype(F); o = o+(v*np.exp(-(x*x*.32+y*y)*1.1))[..., None]*np.float32([1, .84, .62])
    if f >= 774: k = s(774, 786, f); o = eclat(o, W/2, H/2, (1, .80, .56), 2.2, .5*k, .25*k, .15)       # l'étincelle revient : la boucle recommence
    return finition(o, 1.25, f=f)
if __name__ == '__main__':
    d = sys.argv[1]; os.makedirs(d, exist_ok=True); q = sys.argv[2] if len(sys.argv) > 2 else 'all'
    fr = range(N) if q == 'all' else (range(*map(int, q.split('-'))) if '-' in q else [int(v) for v in q.split(',')])
    for f in fr:
        p = f'{d}/{f:04d}.png'
        if '--reprise' in sys.argv and os.path.exists(p): continue
        t = time.time(); im = image(f); cv2.imwrite(p+'.tmp.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 2]); os.replace(p+'.tmp.png', p); print(f, round(time.time()-t, 2), flush=True)
