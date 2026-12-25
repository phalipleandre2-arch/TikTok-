"""python render.py S03 [images 0,21 | all] : construit, rend (Cycles) puis compose un plan."""
import os, sys, time, importlib
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
B = os.path.dirname(os.path.realpath(__file__)); sys.path[:0] = [B+'/lib', B+'/shots']
import core, numpy as np, cv2
name = sys.argv[1]; S = importlib.import_module(name.lower()); n = S.N_FRAMES
fr = range(n) if len(sys.argv) < 3 or sys.argv[2] == 'all' else [int(v) for v in sys.argv[2].split(',')]
d = f'{core.OUT}/{core.RES}/{name}'; os.makedirs(d, exist_ok=True); t0 = time.time()
fr = [f for f in fr if '--reprise' not in sys.argv or not os.path.exists(f'{d}/{f:03d}.png')]      # --reprise : garde les images déjà faites
B3 = hasattr(S, 'build')
def compose_image(f):
    a = None; e = f'{d}/r{f:03d}.exr'
    if B3: import fx; a = fx.exr(e)
    cv2.imwrite(f'{d}/tmp{f:03d}.png', S.comp(f, a)); os.replace(f'{d}/tmp{f:03d}.png', f'{d}/{f:03d}.png')
    if B3: os.remove(e)
if B3 and (fr or '--save' in sys.argv):
    import bpy, bl
    s = S.build()
    if '--save' in sys.argv: bpy.ops.file.pack_all(); os.makedirs(core.OUT+'/blend', exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=f'{core.OUT}/blend/{name}.blend', compress=True)
    print(name, 'construction', round(time.time()-t0, 1), flush=True)
for f in fr:
    t = time.time(); e = f'{d}/r{f:03d}.exr'
    if B3 and not ('--reprise' in sys.argv and os.path.exists(e)):
        s.frame_set(f); s.render.filepath = e; bpy.ops.render.render(write_still=True)
    compose_image(f); print(name, f, round(time.time()-t, 1), flush=True)
print(name, 'fini', round(time.time()-t0, 1))
