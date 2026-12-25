"""Repère commun. Toutes les positions sont données en pixels d'une vignette 490x871
(mesurées sur la référence) puis converties en unités 3D : le plan z=0 fait 9x16."""
import os, numpy as np, cv2
W, H, D = 9., 16., 30.
PW, PH = 490., 871.
SP = os.environ.get('COSMOS_WORK', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), 'cosmos_travail'))     # dossier de travail : images de référence et rendus
OUT = os.environ.get('COSMOS_OUT', SP+'/out')
RES = int(os.environ.get('COSMOS_W', '1080'))
U = W/PW                       # 1 px de vignette en unités 3D

def P(x, y, z=0.):
    """pixel -> monde, à la profondeur z, pour la caméra de base"""
    k = (D-z)/D
    return ((x/PW-.5)*W*k, (.5-y/PH)*H*k, z+0*x)

class Cam:
    """a : point repère au début, b : le même à la fin, s0/s1 : échelle, roll en degrés"""
    def __init__(s, a=(245, 435), b=(245, 435), s1=1., s0=1., roll=(0, 0), ease=1.6, n=22, a0=None):
        s.a, s.b, s.a0, s.s0, s.s1, s.roll, s.ease, s.n = a, b, a0 or a, s0, s1, roll, ease, n
    def at(s, f):
        t = np.clip(f/(s.n-1), -.3, 1.3)
        e = 1-(1-t)**s.ease if t < 1 else 1+(t-1)*.2
        k = s.s0*(s.s1/s.s0)**e
        px = [s.a0[i]+(s.b[i]-s.a0[i])*e for i in (0, 1)]
        A, B = P(*s.a), P(*px)
        return A[0]-B[0]/k, A[1]-B[1]/k, D/k, np.radians(s.roll[0]+(s.roll[1]-s.roll[0])*e)
    def project(s, f, p):
        """monde -> coordonnées image 0..1 + échelle"""
        X, Y, Z, r = s.at(f)
        x, y, d = p[:, 0]-X, p[:, 1]-Y, Z-p[:, 2]
        c, q = np.cos(r), np.sin(r); x, y = x*c+y*q, -x*q+y*c
        k = np.where(d > .3, D/np.maximum(d, .3), 0)
        return x*k/W+.5, .5-y*k/H, k

def lin(c): c = np.asarray(c, np.float32); return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
def srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c*12.92, 1.055*c**(1/2.4)-.055)

# --- cartes : toile de 1.5x le cadre
M = 1.5; TS = 1 if RES <= 1080 else 2; TW = 1536*TS; TH = int(TW*16/9)
def grid():
    """coordonnées vignette (px) de chaque texel de la toile"""
    x = ((np.arange(TW)+.5)/TW-.5)*M*PW+PW/2; y = ((np.arange(TH)+.5)/TH-.5)*M*PH+PH/2
    return np.meshgrid(x.astype(np.float32), y.astype(np.float32))

def guide(frame, sigma=8, holes=()):
    """palette spatiale basse fréquence mesurée sur la référence (couleur/lumière uniquement ;
    tout le détail est ensuite synthétisé). holes : (x,y,r) objets à effacer."""
    im = cv2.imread(f'{SP}/rf/{frame+1:04d}.png'); h, w = im.shape[:2]; k = w/PW
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (int(395*k), int(652*k)), (w, int(740*k)), 255, -1)
    for x, y, r in holes: cv2.circle(m, (int(x*k), int(y*k)), int(r*k), 255, -1)
    im = cv2.inpaint(im, m, 4, cv2.INPAINT_TELEA)
    a = lin(im[..., ::-1]/255.).astype(np.float32); p = 400
    a = cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_REFLECT)
    a = cv2.GaussianBlur(a, (0, 0), sigma*k)
    return a, p, k
def look(g, x, y):
    a, p, k = g[:3]
    if x.shape[0] == 1 and x.shape[1] > 30000:      # listes de particules
        n = x.shape[1]; m = -(-n//4096)*4096; q = lambda v: np.resize(v, (m//4096, 4096))
        return look(g, q(x), q(y)).reshape(-1, 3)[:n][None]
    if len(g) > 3: x, y = x+g[3], y+g[4]            # guide pris dans une image où la caméra a bougé
    return cv2.remap(a, (x*k+p-.5).astype(np.float32), (y*k+p-.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0)

def exr_write(p, a):
    import OpenEXR
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB': np.ascontiguousarray(a, np.float16)}).write(p)
def exr_read(p):
    import OpenEXR
    with OpenEXR.File(p) as f:
        c = f.channels(); k = 'RGBA' if 'RGBA' in c else next(iter(c)); return np.array(c[k].pixels, np.float32)

def lum(c): return c @ np.float32([.3, .5, .2])
def circle(p):
    """cercle passant par 3 points"""
    A = np.array([[2*x, 2*y, 1] for x, y in p], float); a, b, c = np.linalg.solve(A, [x*x+y*y for x, y in p]); return a, b, np.sqrt(c+a*a+b*b)
def path_dist(x, y, pts):
    """distance à une polyligne et abscisse 0..1"""
    d = np.full(x.shape, 1e9, np.float32); t = np.zeros(x.shape, np.float32); n = len(pts)-1
    for i in range(n):
        (ax, ay), (bx, by) = pts[i], pts[i+1]; dx, dy = bx-ax, by-ay
        u = np.clip(((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy), 0, 1); q = np.hypot(x-ax-u*dx, y-ay-u*dy); m = q < d; d = np.where(m, q, d); t = np.where(m, (i+u)/n, t)
    return d.astype(np.float32), t.astype(np.float32)
def smooth(pts, n=60):
    from scipy.interpolate import splprep, splev
    k, _ = splprep(np.array(pts, float).T, s=0, k=min(3, len(pts)-1)); return list(zip(*splev(np.linspace(0, 1, n), k)))
