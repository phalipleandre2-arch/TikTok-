"""Falaise cosmique bleue : travelling latéral amorti, éclair cyan initial (images 407-428)"""
from base import *
N_FRAMES = 22; cam = Cam((228, 460), (108, 478), 1.02, ease=4.)
SIL = [(130, 150), (150, 235), (215, 330), (238, 440), (240, 520), (250, 640), (268, 760), (275, 1000), (275, 1200)]
def build():
    import bl
    s = bl.reset(cam, 22, 14, True); x, y = grid()
    g = (*guide(428, 5, [(215, 45, 120), (330, 60, 60), (205, 170, 78), (290, 160, 30), (140, 260, 45), (175, 285, 38), (110, 600, 30), (100, 740, 60), (230, 733, 18)]), -120, 18)
    c, d, n = nebula(0, warp=9, k=.32, scale=60, seed=5, local=.2, sharp=.5, g=g, dz=1.5); q = N.fbm(x/36, y/36, 1, o=8, seed=8)
    R = np.random.default_rng(2); Hc, m, light = cumulus(x, y, [(np.interp(t, [0, .3, .65, 1], [268, 262, 268, 292])+R.normal(0, 13), 300+t*290, R.uniform(-15, 5), R.uniform(16, 30)*(1-.55*t**4)) for t in R.random(34)], 7, fine=.5, warp=6); m = cv2.GaussianBlur(m, (0, 0), 2.5*TS); sh = light(.7, -.5, .8, .42, 1.4)
    c = c*(1-m[..., None]*.8)+(lin([.80, .66, .95])*(1-N.sstep(330, 430, y))[..., None]+lin([1, .97, 1])*N.sstep(330, 430, y)[..., None]*1.5)*(m*.8*sh)[..., None]*1.15
    r = np.hypot(x-300, (y-470)*.8); c += (lin([0, .40, .95])*np.exp(-(r/150)**2)[..., None])*.35+lin([0, .02, .06])*.5
    bl.card('ciel', c, d+m*.6-6)
    nx, ny = 700, 1200; u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); py = -160+v*1250
    sx = np.interp(py, [p[1] for p in SIL], [p[0] for p in SIL]); z = 15-19*u**.8; a, bb = py/95, u*4.2; w = N.fbm(a, bb, 0, o=5, seed=3)
    h = 1.5*N.ridged(a*.5+w*.5, bb*1.5+w*.6, 0, o=10, gain=.58, seed=6)+.8*N.fbm(a*1.2, bb*2, 5, o=8, gain=.55, seed=7); st_ = N.ridged(a*.7+w, bb*6, 2, o=9, gain=.62, seed=8)
    px = -260+(sx+260)*u; k = (D-z)/D; V = np.stack([(px/PW-.5)*W*k+(h-1.2)*.55*(.4+.6*u), (.5-py/PH)*H*k, z+(h-1.1)*1.5+st_*.8], -1)
    ma = bl.rockmat('falaise', (.13, .16, .27), .38, 7, .8, .9); bl.mesh('falaise', V.reshape(-1, 3), bl.gridfaces(nx, ny), None, ma)
    md = bl.rockmat('strates', (.0015, .004, .010), .55, 3, .35, .22)
    def slab(i, x0, y0, w_, h_, z_, tilt=.0):      # bloc feuilleté à cassures en gradins
        n1, n2 = 260, 120; a, b_ = np.meshgrid(np.linspace(0, 2*np.pi, n1), np.linspace(-1, 1, n2)); p = .22
        f = lambda c_: np.sign(c_)*np.abs(c_)**p; cx_, cz_ = f(np.cos(a)), f(np.sin(a)); r_ = np.clip(1-np.abs(b_)**20, 0, 1)**.5
        lay = np.floor((b_+.12*N.fbm(cx_*1.5+i, i, cz_, o=3, seed=i))*3.2+.5); hh = np.array([((v*12.9898+i*7.1) % 1) for v in np.arange(-9, 10)*.618]); step = hh[(lay+9).astype(int)]
        q_ = N.fbm(cx_*2.2+i, b_*2.5, cz_*2, o=7, seed=i); br = np.floor(N.fbm(b_*2, i, cx_*.4, o=3, seed=i+3)*7)/7; e = .74+.32*step+.16*q_+.35*br*np.abs(cx_)
        k_ = (D-z_)/D; V_ = np.stack([cx_*r_*e*w_*U*k_, (b_+.13*q_+cx_*.05*np.sin(i))*h_*U*k_, cz_*r_*e*1.6], -1).reshape(-1, 3); o = bl.mesh(f'strate{i}', V_, bl.gridfaces(n1, n2), None, md); o.location = P(x0, y0, z_); o.rotation_euler = (.12, .2, tilt)
    for i, t in enumerate([(300, 35, 145, 62, 4, .12), (170, 20, 90, 90, 7, .1), (305, 178, 82, 52, 1, -.05), (190, 185, 80, 60, 3, .02), (262, 283, 42, 20, 0, -.03), (195, 265, 48, 48, 2, 0), (430, -20, 110, 50, 2, .1)]): slab(i, *t)
    for i, (a, b_, c_, sy) in enumerate([(262, 575, 22, .28), (268, 602, 30, .22), (264, 632, 26, .3), (268, 700, 30, .8), (285, 775, 48, .22), (300, 815, 50, .3)]): bl.rock(f'saillie{i}', a, b_, c_, 1, 60+i, sub=6, amp=.5, stretch=(1.25, sy, .9), mat=md, rot=(.1, 0, .06*(i % 3-1)))
    X = bl.sph_tex(359, 715, 24, 512); bl.planet('croissant', 372, 712, 24, lin([.35, .7, .95])*(N.sstep(.35, 1, -X[2]*.95+X[3]*.15)**1.5)[..., None]*1.1+lin([0, .05, .13])*.5, z=-9)
    bl.sun((.92, .12, .06), (.68, .76, 1), 17, .03); bl.sun((.35, -.85, -.35), (.7, .85, 1), 4); bl.sun((.1, .8, .4), (.25, .4, 1), .25); return s
st = fx.stars(200, 14, zr=(-60, -12), lum=(.04, .7), tint=((.8, .9, 1),)); du = fx.stars(110, 15, (2, 16), size=(.1, .3), lum=(.02, .25), tint=((.6, .8, 1),))
def comp(f, a):
    e = np.exp(-f/5.)
    def pre(o): h = o.shape[0]; w = o.shape[1]; X = np.linspace(0, 1, w)[None, :, None]; return o*(1+.5*e)+lin([.05, .75, 1])*e*.55*N.sstep(.35, .95, X)*(1-.5*a[..., 3:])
    return compose(cam, f, a, [st], [du], pre=pre, sat=1.12, streak=(1.0, .035, 260, 9, (.6, .75, 1)), bloom=(.08, .08, .07, .05))
