"""Supernova dorée, débris et planète éclipsée (images 495-515)"""
from base import *
N_FRAMES = 21; C = (241, 455); cam = Cam(C, s0=1.13, s1=1., a0=(236, 455), b=C, n=21)
def build():
    import bl
    s = bl.reset(cam, 21, 12, True); H_ = [(150, 163, 52), (67, 210, 14), (187, 713, 12), (320, 258, 10)]
    c, d, n = nebula(514, 7.5, H_, warp=14, k=.28, scale=62, seed=14, local=.45, dz=3, sharp=.3); x, y = grid(); r = np.hypot(x-C[0], y-C[1]); q = N.fbm(x/60, y/60, 0, o=7, seed=3)
    R = np.random.default_rng(12); cen = []
    for k in range(120):          # couronne de cumulus : lobes serrés près du soleil, plus rares au loin
        a = R.uniform(0, 2*np.pi); e = R.random()**.8; ra = 62+e*(112+26*np.sin(a*3+1)+22*np.sin(a*7)); cen.append((C[0]+np.cos(a)*ra, C[1]+np.sin(a)*ra*1.06-6, -e*70+R.uniform(-8, 8), R.uniform(12, 24)*(1.05-.2*e)))
    H, m, light = cumulus(x, y, cen, 3); sh = light(C[0]-x, C[1]-y, .55, .16, 1.7); far = N.sstep(95, 215, r); hz = cv2.GaussianBlur(c, (0, 0), 12/float(x[0, 1]-x[0, 0]))
    col = hz*(3.*sh)[..., None]*(1-.25*far)[..., None]+lin([1, .62, .2])*(np.exp(-r/52)*sh*1.1)[..., None]; k = (m*(1-.42*far))[..., None]; c = c*(1-k)+col*k
    bq = N.fbm(x/55, y/55, 5, o=6, seed=13); c += lin([.95, .5, .10])*(m*N.sstep(.08, .32, bq)*np.exp(-r/110)*sh)[..., None]*.55
    bl.card('nuages', c, d*.5+m*(H-H.min())*.012)
    X = bl.sph_tex(150, 163, 45, 1024); q = N.ridged(X[2]*4, X[3]*4, X[4]*4, o=8, seed=4); w1, w2 = N.worley(X[2]*7, X[3]*7, X[4]*7, 4); cr = np.exp(-((w1-.32)/.06)**2)
    e = N.sstep(-.1, 1, -X[3]*.8+X[2]*.35)[..., None]; col = lin([1, .72, .36])*e**2*(.25+1.1*q[..., None]+cr[..., None]*.5)*.9+lin([.10, .07, .05])*q[..., None]*.3+lin([1, .4, .1])*(np.maximum(N.sstep(.52, .6, N.fbm(X[2]*14, X[3]*14, 2, o=3, seed=9)), 0))[..., None]*.6
    bl.planet('eclipse', 150, 163, 45, col, q+cr*.4, (.35, -.8, .5), relief=.6, bump=.05, z=6, spin=(0, 6, 0)); bl.halo('ecl', 150, 163, 45, lin([1, .5, .12]), (.35, -1), .10, gain=.95, z=6, power=1.6, wrap=.45, inner=4)
    bl.planet('lune', 161, 183, 6, np.full((8, 8, 3), .003), z=8); bl.planet('transit', 240, 490, 4.6, np.full((8, 8, 3), .002), z=2)
    md = bl.rockmat('debris', (.03, .06, .16), .6); R = np.random.default_rng(5)
    for i in range(230):
        a = R.normal(0, 1, 2); Y = C[1]-20+a[1]*(78 if i < 200 else 150); Xx = C[0]+a[0]*(32 if i < 200 else 90); z = R.uniform(1, 8); b = (Xx-C[0])*.004, -(Y-C[1])*.004
        bl.rock(f'd{i}', Xx, Y, R.uniform(.7, 2.6)*(1 if i % 9 else 1.8), z, 400+i % 12, sub=3, amp=.45, mat=md, rot=(i, i*2, 0), drift=(b[0], b[1], .5), spin=(20, 30, 10), nf=21)
    bl.point(C[0], C[1], -1, (1, .8, .4), 900, 1); bl.sun((-.3, .5, .6), (.4, .6, 1), 1.2); return s
st = fx.stars(1300, 19, zr=(-30, 5), lum=(.03, 1.3), tint=((1, 1, 1), (1, .95, .8), (.8, .9, 1)), size=(.25, .9))
bl_ = lin([.35, .65, 1])
FL = [dict(x=C[0], y=C[1], color=lin([1, .74, .22]), core=36, glow=70, gain=1.6, glowg=.5, rays=1., seed=7)]+[dict(x=a, y=b, color=bl_, core=k, glow=k*3.2, gain=1.4, glowg=.35, vs=.35, vlen=v) for a, b, k, v in ((67, 210, 5, 90), (187, 713, 4.5, 60), (320, 258, 3.2, 45))]+[dict(x=176, y=249, color=lin([1, .6, .1]), core=3, glow=8, gain=.9, glowg=.4)]
def comp(f, a):
    A = a[..., 3:].copy()
    def pre(o):      # le soleil est derrière les débris ; disque jaune au centre
        u, v, k = cam.project(f, np.array([P(C[0], C[1]-12, 0)])); h, w = o.shape[:2]; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); s = w/PW*k[0]; X = (X-u[0]*w)/s; Y = (Y-v[0]*h)/s; r = np.hypot(X, Y)
        q = fx.flare(np.zeros_like(o), cam, f, **FL[0]); yd = N.sstep(38, 30, r)*N.sstep(30, 5, Y); q = q*(1-yd[..., None]*np.float32([.25, .42, .88]))
        beam = np.exp(-(X/2.6)**2)*np.exp(-(np.abs(Y)/330)**5)*(.45+.55*(np.sin(Y*.13+1)*np.sin(Y*.041) > 0)); o = o+q*(1-A*.97)
        return o*(1-beam[..., None]*.45)+beam[..., None]*lin([.08, .55, 1])*.55
    return compose(cam, f, a, [st], [], FL[1:], pre=pre, streak=None, sat=1.12, bloom=(.07, .05, .025, .012))
