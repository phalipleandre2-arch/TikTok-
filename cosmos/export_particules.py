"""python export_particules.py : scènes Blender de l'intro (S01) et de l'anneau de feu (S02, phase A).
Nuages de points + caméra animée. Le rendu final de ces deux plans vient du moteur de particules Python (lib/fx.py)."""
import os, sys
B = os.path.dirname(os.path.realpath(__file__)); sys.path[:0] = [B+'/lib', B+'/shots']
import numpy as np, bpy, core
def pts(name, p, size, col):
    me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(p, float).tolist(), [], []); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    a = me.attributes.new('rayon', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(size, np.float32)); c = me.attributes.new('teinte', 'FLOAT_COLOR', 'POINT'); c.data.foreach_set('color', np.column_stack([col, np.ones(len(col))]).astype(np.float32).ravel())
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); at = t.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'teinte'; e = t.nodes.new('ShaderNodeEmission'); e.inputs[1].default_value = 3; u = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(at.outputs[0], e.inputs[0]); t.links.new(e.outputs[0], u.inputs[0])
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    i, n, r, s, k = [g.nodes.new(x) for x in ('NodeGroupInput', 'GeometryNodeMeshToPoints', 'GeometryNodeInputNamedAttribute', 'GeometryNodeSetMaterial', 'NodeGroupOutput')]; r.data_type = 'FLOAT'; r.inputs[0].default_value = 'rayon'; s.inputs['Material'].default_value = m
    g.links.new(i.outputs[0], n.inputs['Mesh']); g.links.new(r.outputs[0], n.inputs['Radius']); g.links.new(n.outputs[0], s.inputs[0]); g.links.new(s.outputs[0], k.inputs[0]); o.modifiers.new('points', 'NODES').node_group = g; return o
def scene(n):
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.samples = 32; s.render.resolution_x, s.render.resolution_y = 1080, 1920; s.render.fps = 30; s.frame_start, s.frame_end = 0, n-1; s.render.use_motion_blur = True
    w = bpy.data.worlds.new('noir'); s.world = w; w.color = (0, 0, 0); c = bpy.data.cameras.new('camera'); o = bpy.data.objects.new('camera', c); s.collection.objects.link(o); s.camera = o; c.sensor_fit = 'HORIZONTAL'; return s, o
os.makedirs(core.OUT+'/blend', exist_ok=True)
import s01, s02
s, cam = scene(s01.N_FRAMES); c = cam.data; c.sensor_width = 36; c.lens = 36*s01.FL_/core.PW      # focale exacte du plan
f = lambda p: np.column_stack([p[:, 0], p[:, 1], -p[:, 2]])                                         # la caméra avance vers -Z
for n, L in (('etoiles', s01.P0), ('fragments', s01.B), ('arcs', s01.A)):
    for i, (p, r, q) in enumerate(L): pts(f'{n}_{i}', f(p), r, q)
for t in range(s01.N_FRAMES):
    cam.location = (0, 0, -s01.pos(t)); cam.keyframe_insert('location', frame=t); c.shift_x = float(.5-s01.vx(t)/core.PW); c.shift_y = float((s01.vy(t)-core.PH/2)/core.PW); c.keyframe_insert('shift_x', frame=t); c.keyframe_insert('shift_y', frame=t)
bpy.ops.wm.save_as_mainfile(filepath=core.OUT+'/blend/S01.blend', compress=True)
s, cam = scene(s02.N_FRAMES); c = cam.data; c.type = 'ORTHO'; c.ortho_scale = core.PW; cam.location = (0, 0, 2000); c.clip_end = 5000
e = bpy.data.objects.new('anneau', None); s.collection.objects.link(e); names = ('anneau_a', 'anneau_b', 'anneau_c', 'croissant', 'panache', 'poussiere')
for n, (p, tg, r, q, L) in zip(names, s02.SETS):
    col = s02.heat(np.asarray(q)[None]*9)[0] if n != 'poussiere' else q; o = pts(n, np.column_stack([p[:, 0], -p[:, 1], np.random.default_rng(1).normal(0, .03, len(p))]), r*.6, col); o.parent = e
for t in range(22):
    R = float(s02.rad(t)); e.scale = (R,)*3; e.location = (float(s02.cx(t))-core.PW/2, core.PH/2-float(s02.cy(t)), 0); e.rotation_euler[2] = -4*float(s02.rot(t)); [e.keyframe_insert(k, frame=t) for k in ('scale', 'location', 'rotation_euler')]
bpy.ops.wm.save_as_mainfile(filepath=core.OUT+'/blend/S02.blend', compress=True); print('S01.blend et S02.blend écrits')
