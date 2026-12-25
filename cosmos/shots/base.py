from core import *; import noise as N, fx
from neb import nebula, blank, puff, shade, cumulus
def compose(cam, f, a, back=(), front=(), flares=(), bloom=(.10, .08, .06, .05), streak=(.8, .05, 260, 5, (1, 1, 1)), pre=None, occ=True, hide=0., **fin):
    A = a[..., 3:]; o = a[..., :3].copy()
    for s in back: o += fx.splat(cam, f, *s)*(1-A)
    for s in front: o += fx.splat(cam, f, *s)
    if pre: o = pre(o)
    n0 = o; o = o.copy()
    for k in flares: o = fx.flare(o, cam, f, **k)
    if hide: o = n0+(o-n0)*(1-A*hide)
    o = fx.bloom(o, bloom, solid=A if occ else None)
    if streak: o = fx.vstreak(o, *streak)
    return fx.finish(o, **fin)
