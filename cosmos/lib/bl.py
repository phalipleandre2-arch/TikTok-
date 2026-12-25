"""Construction des scènes Blender (Cycles)."""
import bpy, os, numpy as np, math
from mathutils import Vector
from core import *
import noise as N
import sys
TEX = OUT+'/tex/'+sys.argv[1]; os.makedirs(TEX, exist_ok=True)

def reset(cam, n, spp=12, lights=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene; s.render.engine = 'CYCLES'; c = s.cycles
    c.samples = spp; c.use_denoising = lights; c.max_bounces = 2; c.diffuse_bounces = 1; c.transparent_max_bounces = 24
    c.use_adaptive_sampling = lights; c.adaptive_threshold = .03
    if TS > 1 or os.environ.get('COSMOS_RAPIDE'):          # 4K : 4 fois plus de pixels, donc moins d'échantillons par pixel
        c.samples = max(4, spp//2); c.adaptive_threshold = .06; c.denoising_prefilter = 'FAST'; c.denoising_quality = 'FAST'
    c.pixel_filter_type = 'BLACKMAN_HARRIS'
    s.render.resolution_x = RES; s.render.resolution_y = RES*16//9; s.render.fps = 30; s.frame_start = 0; s.frame_end = n-1
    s.render.film_transparent = True; s.render.use_persistent_data = True
    s.view_settings.view_transform = 'Raw'
    s.render.image_settings.file_format = 'OPEN_EXR'; s.render.image_settings.color_mode = 'RGBA'; s.render.image_settings.color_depth = '16'
    w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[1].default_value = 0
    cd = bpy.data.cameras.new('Camera'); co = bpy.data.objects.new('Camera', cd); s.collection.objects.link(co); s.camera = co
    cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 24; cd.lens = 24*D/H; cd.clip_end = 1000
    for f in range(-1, n+1):
        X, Y, Z, r = cam.at(f); co.location = (X, Y, Z); co.rotation_euler = (0, 0, r)
        co.keyframe_insert('location', frame=f); co.keyframe_insert('rotation_euler', frame=f)
    return s

def img(name, a, data=False):
    a = np.asarray(a, np.float32)
    if a.ndim == 2: a = np.repeat(a[..., None], 3, 2)
    h, w = a.shape[:2]; p = f'{TEX}/{name}.exr'
    exr_write(p, a)
    i = bpy.data.images.load(p, check_existing=False); i.colorspace_settings.name = 'Non-Color'; return i

class Mat:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear()
        s.out = s.n('OutputMaterial')
    def n(s, k, *ins, **kw):
        q = s.t.nodes.new('ShaderNode'+k)
        for a, b in kw.items(): setattr(q, a, b)
        for i, v in enumerate(ins):
            if v is None: continue
            s.set(q.inputs[i], v)
        return q
    def set(s, i, v):
        if hasattr(v, 'outputs'): v = v.outputs[0]
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, i)
        else: i.default_value = v
    def math(s, op, *a): return s.n('Math', *a, operation=op)
    def dot(s, a, b): return s.n('VectorMath', a, b, operation='DOT_PRODUCT').outputs['Value']
    def mul(s, c, k):
        q = s.n('VectorMath', c, operation='SCALE'); s.set(q.inputs['Scale'], k); return q.outputs[0]
    def tex(s, im, uv=None, ext='EXTEND'):
        q = s.n('TexImage'); q.image = im; q.extension = ext; q.interpolation = 'Cubic' if False else 'Linear'
        if uv is not None: s.set(q.inputs[0], uv)
        return q.outputs[0]
    def emit(s, c, k=1.): 
        e = s.n('Emission'); s.set(e.inputs[0], c); s.set(e.inputs[1], k); return e
    def surf(s, sh): s.set(s.out.inputs[0], sh); return s.m
    def add(s, sh): return s.surf(s.n('AddShader', sh, s.n('BsdfTransparent')))

def mesh(name, v, f, uv=None, mat=None, smooth=True):
    me = bpy.data.meshes.new(name); v = np.asarray(v, np.float32); f = np.asarray(f, np.int32)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel())
    k = f.shape[1]; me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(len(f), dtype=np.int32)*k)
    if uv is not None:
        l = me.uv_layers.new(); l.data.foreach_set('uv', np.asarray(uv, np.float32)[f.ravel()].ravel())
    me.update(calc_edges=True)
    if smooth: me.polygons.foreach_set('use_smooth', np.ones(len(f), bool))
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o

def gridfaces(nx, ny):
    i = np.arange((ny-1)*nx).reshape(ny-1, nx)[:, :-1].ravel(); return np.stack([i, i+nx, i+nx+1, i+1], 1)

def card(name, col, depth=None, z=0., gain=1., alpha=None, n=220, height=None, L=(1, .2, .5), relief=.7, bump=.4, pw=1., ref=.4):
    """toile lumineuse déplacée en relief par une carte de profondeur (unités 3D).
    alpha : si donné, la toile est un objet opaque découpé"""
    ny = int(n*16/9); u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, ny))
    zz = np.full(u.shape, z, np.float32)
    if depth is not None:
        zz = zz+cv2.remap(depth.astype(np.float32), (u*(depth.shape[1]-1)).astype(np.float32), ((1-v)*(depth.shape[0]-1)).astype(np.float32), 1)
    k = (D-zz)/D
    V = np.stack([(u-.5)*W*M*k, (v-.5)*H*M*k, zz], -1).reshape(-1, 3)
    m = Mat(name); c = m.tex(img(name, col))
    if height is not None:
        L = np.array(L, float); L /= np.linalg.norm(L)
        bp = m.n('Bump'); bp.inputs['Strength'].default_value = 1; bp.inputs['Distance'].default_value = bump; m.set(bp.inputs['Height'], m.tex(img(name+'_h', height)))
        q = m.math('DIVIDE', m.math('MAXIMUM', m.dot(bp.outputs[0], tuple(L)), 0.), ref)
        q = m.math('POWER', m.math('MINIMUM', q, 3.5), pw); c = m.mul(c, m.math('ADD', m.math('MULTIPLY', q, relief), 1-relief))
    e = m.emit(c, gain)
    if alpha is None: m.add(e)
    else: m.surf(m.n('MixShader', m.tex(img(name+'_a', alpha)), m.n('BsdfTransparent'), e))
    return mesh(name, V, gridfaces(n, ny), np.stack([u, v], -1).reshape(-1, 2), m.m)

def sph_tex(cx, cy, r, n=1536, over=1.0):
    """points de l'hémisphère visible : renvoie x,y vignette et normales"""
    n = int(n*(1 if TS == 1 else 1.6)); g = (np.arange(n)+.5)/n*2-1; x, y = np.meshgrid(g, -g); q = x*x+y*y
    s = np.sqrt(np.maximum(q, 1e-9)); lim = .999; k = np.where(s > lim, lim/s, 1.); X, Y = x*k, y*k
    return cx+X*r, cy-Y*r, X.astype(np.float32), Y.astype(np.float32), np.sqrt(1-X*X-Y*Y).astype(np.float32)

def planet(name, cx, cy, r, col, height=None, L=(1, .3, .4), relief=1., bump=.05, spec=0., gain=1., z=0., turn=(0, 0), nf=22, spin=(0, 0, 0), squash=1., pw=1.):
    """sphère réelle ; couleur + relief éclairé en direct dans le shader par la direction L"""
    k = (D-z)/D; R = r*U*k; cxw, cyw, _ = P(cx, cy, z)
    nu, nv = 256, 128; a, b = np.meshgrid(np.linspace(0, 2*np.pi, nu), np.linspace(0, np.pi, nv))
    S = np.stack([np.sin(b)*np.cos(a), np.sin(b)*np.sin(a), np.cos(b)], -1).reshape(-1, 3)
    m = Mat(name); c = m.tex(img(name+'_c', col)); L = np.array(L, float); L /= np.linalg.norm(L)
    if height is not None:
        h = m.tex(img(name+'_h', height)); geo = m.n('NewGeometry')
        bp = m.n('Bump'); bp.inputs['Strength'].default_value = 1; bp.inputs['Distance'].default_value = bump*R; m.set(bp.inputs['Height'], h)
        nb = bp.outputs[0]; ns = geo.outputs['Normal']
        lit = m.math('MAXIMUM', m.dot(nb, tuple(L)), 0.); ref = m.math('MAXIMUM', m.dot(ns, tuple(L)), .22)
        q = m.math('MINIMUM', m.math('DIVIDE', lit, ref), 3.2)
        q = m.math('POWER', q, pw); f = m.math('ADD', m.math('MULTIPLY', q, relief), 1-relief)
        o = m.mul(c, f)
        if spec:
            hv = Vector(L)+Vector((0, 0, 1)); hv.normalize()
            sp = m.math('POWER', m.math('MAXIMUM', m.dot(nb, tuple(hv)), 0.), 40.)
            o = m.n('VectorMath', o, m.mul(c, m.math('MULTIPLY', sp, spec)), operation='ADD').outputs[0]
    else: o = c
    m.surf(m.emit(o, gain))
    ob = mesh(name, S*R*np.array([1, squash, 1]), gridfaces(nu, nv), S[:, :2]*.5+.5, m.m); ob.location = (cxw, cyw, z)
    if any(spin):
        for f, s in ((0, -.5), (nf-1, .5)):
            ob.rotation_euler = [math.radians(v*s) for v in spin]; ob.keyframe_insert('rotation_euler', frame=f)
    return ob

def halo(name, cx, cy, r, color, L=None, width=.12, power=3., gain=1., z=0., wrap=.3, inner=2.5):
    """atmosphère : disque additif au profil exponentiel, plus fort côté lumière"""
    k = (D-z)/D; R = r*U*k; m = Mat(name); X = 1+width*5
    uv = m.n('TexCoord').outputs['Object']; s = m.n('SeparateXYZ', uv)
    ln = m.n('VectorMath', uv, operation='LENGTH').outputs['Value']; d = m.math('SUBTRACT', ln, 1.)
    o = m.math('EXPONENT', m.math('MULTIPLY', m.math('MAXIMUM', d, 0.), -1/width))
    i = m.math('EXPONENT', m.math('MULTIPLY', m.math('MINIMUM', d, 0.), inner/width))
    p = m.math('POWER', m.math('MULTIPLY', o, i), 1.)
    fade = m.math('SUBTRACT', 1., m.math('DIVIDE', ln, X)); p = m.math('MULTIPLY', p, m.math('MINIMUM', m.math('MAXIMUM', m.math('MULTIPLY', fade, 4.), 0.), 1.))
    if L is not None:
        l = np.array(L[:2], float); l /= np.linalg.norm(l)
        dt = m.math('DIVIDE', m.dot(uv, (l[0], l[1], 0)), m.math('MAXIMUM', ln, .001))
        w = m.math('POWER', m.math('MAXIMUM', m.math('DIVIDE', m.math('ADD', dt, wrap), 1+wrap), 0.), power); p = m.math('MULTIPLY', p, w)
    m.add(m.emit((*color, 1), m.math('MULTIPLY', p, gain)))
    v = np.array([[-X, -X, 0], [X, -X, 0], [X, X, 0], [-X, X, 0]]); ob = mesh(name, v, [[0, 1, 2, 3]], None, m.m)
    ob.location = P(cx, cy, z); ob.location.z = z+R*.15; ob.scale = (R, R, R); return ob

_ico = {}
def rock(name, x, y, r, z=0., seed=0, sub=5, amp=.35, stretch=(1, 1, 1), mat=None, rot=(0, 0, 0), drift=(0, 0, 0), spin=(0, 0, 0), nf=22, freq=1.1, facet=.6, rough=.5):
    """astéroïde : icosphère déplacée (masses + facettes cellulaires + crêtes + grain)"""
    if sub not in _ico:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub+1, radius=1); o = bpy.context.object; me = o.data
        v = np.empty(len(me.vertices)*3, np.float32); me.vertices.foreach_get('co', v); f = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', f)
        _ico[sub] = (v.reshape(-1, 3), f.reshape(-1, 3)); bpy.data.objects.remove(o)
    v, f = _ico[sub]; s = seed*7.7; a = v*freq+s
    f1, f2 = N.worley(*(v*freq*1.7+s).T, seed=seed); g1, g2 = N.worley(*(v*freq*4.5+s).T, seed=seed+1)
    d = 1+amp*(1.3*N.fbm(*a.T, o=3, seed=seed) + facet*(.55-f1) + .22*facet*(.5-g1) + rough*.30*(N.ridged(*(a*2.3).T, o=7, seed=seed+5)-.45) + rough*.14*N.fbm(*(a*9).T, o=5, gain=.6, seed=seed+9))
    k = (D-z)/D; o = mesh(name, v*d[:, None]*np.array(stretch), f, None, mat)
    p = np.array(P(x, y, z)); R = r*U*k; o.scale = (R, R, R)
    for t, q in ((0, 0.), (nf-1, 1.)):
        o.location = p+np.array(drift)*q; o.rotation_euler = [rot[i]+math.radians(spin[i])*q for i in range(3)]
        o.keyframe_insert('location', frame=t); o.keyframe_insert('rotation_euler', frame=t)
    return o

def rockmat(name, base=(.12, .14, .16), rough=.75, scale=6., bump=.35, spec=.5):
    m = Mat(name); tc = m.n('TexCoord').outputs['Object']
    n1 = m.n('TexNoise'); m.set(n1.inputs['Vector'], tc); n1.inputs['Scale'].default_value = scale; n1.inputs['Detail'].default_value = 9; n1.inputs['Roughness'].default_value = .68
    b = m.n('Bump'); b.inputs['Strength'].default_value = bump; b.inputs['Distance'].default_value = .12; m.set(b.inputs['Height'], n1.outputs[0])
    p = m.n('BsdfPrincipled'); r = m.n('ValToRGB'); r.color_ramp.elements[0].position = .32; r.color_ramp.elements[1].position = .7
    r.color_ramp.elements[0].color = (*[c*.35 for c in base], 1); r.color_ramp.elements[1].color = (*[c*1.7 for c in base], 1); m.set(r.inputs[0], n1.outputs[0])
    m.set(p.inputs['Base Color'], r.outputs[0]); m.set(p.inputs['Normal'], b.outputs[0]); p.inputs['Roughness'].default_value = rough; p.inputs['Specular IOR Level'].default_value = spec
    return m.surf(p)

def sun(direction, color, e, angle=.05):
    """direction : d'où vient la lumière"""
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = e; l.color = color; l.angle = angle
    o = bpy.data.objects.new('Sun', l); bpy.context.scene.collection.objects.link(o); o.rotation_euler = Vector(direction).to_track_quat('Z', 'Y').to_euler(); return o
def point(x, y, z, color, e, size=1.):
    l = bpy.data.lights.new('Point', 'POINT'); l.energy = e; l.color = color; l.shadow_soft_size = size
    o = bpy.data.objects.new('Point', l); bpy.context.scene.collection.objects.link(o); o.location = P(x, y, z); return o
