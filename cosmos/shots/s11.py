"""Planète rose et cyan (images 385-406)"""
from base import *
N_FRAMES = 22; C = (245, 434, 185); cam = Cam((245, 434), (245, 433), 1.32)
def build():
    import bl
    s = bl.reset(cam, 22, 12); x, y, X, Y, Z = bl.sph_tex(*C, 2200); g = guide(387, 3.8); q = N.fbm(X*4, Y*4, Z*4, o=7, seed=1); q2 = N.fbm(X*4+4, Y*4, Z*4, o=7, seed=2)
    col = look(g, x+q*10, y+q2*10); cy = N.sstep(.0, .22, col[..., 1]-col[..., 0]*.98+q*.06); r = N.ridged(X*8+q*2, Y*8+q2*2, Z*8, o=9, gain=.62, seed=3); w1, w2 = N.worley(X*30, Y*30, Z*30, 4); f = N.ridged(X*3.2+q, Y*3.2+q2, Z*3.2, o=6, seed=9)
    col = col*np.exp((r-r.mean())*1.1)[..., None]; crk = N.sstep(.80, .95, f); col = col*(1-crk[..., None]*np.float32([.15, .7, .6]))
    col = col*(1-cy[..., None]*.35)+cy[..., None]*lin([.35, .85, .95])*.35*N.sstep(-.7, .3, X)[..., None]; col[..., 0] *= 1.08; col[..., 1] *= 1-.25*(1-cy); wh = N.sstep(.45, .8, N.sstep(70, 10, np.hypot(x-318+q*95, (y-420+q2*60)*1.5)))[..., None]; col = col*(1-wh)+wh*np.float32([1.1, .95, 1.05])*1.1
    bl.planet('planete', *C, col, r*.5-crk*.6-cy*.12+cy*(1-w1)*.35, (.85, .15, .5), relief=.72, bump=.032, spec=.15, spin=(0, 5, 0), pw=1.1)
    bl.halo('atmo', *C, lin([1, .18, .6]), (1, .25), .025, gain=1.6, power=1.5, wrap=.6, inner=.5); bl.halo('atmo2', *C, lin([.75, .2, .6]), (1, .35), .11, gain=.22, power=1.6, inner=20); return s
st = fx.stars(650, 13, lum=(.04, 1.2), size=(.25, .9), tint=((1, 1, 1), (.9, .9, 1)))
def comp(f, a): return compose(cam, f, a, [st], streak=None, sat=1.12, bloom=(.07, .05, .03, .02))
