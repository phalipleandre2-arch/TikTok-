"""python render.py S03 [images 0,21 | all] : construit, rend (Cycles) puis compose un plan."""
import os, sys, time, importlib
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
B = os.path.dirname(os.path.realpath(__file__)); sys.path[:0] = [B+'/lib', B+'/shots']
import core, numpy as np, cv2
name = sys.argv[1]; S = importlib.import_module(name.lower()); n = S.N_FRAMES
fr = range(n) if len(sys.argv) < 3 or sys.argv[2] == 'all' else [int(v) for v in sys.argv[2].split(',')]
d = f'{core.OUT}/{core.RES}/{name}'; os.makedirs(d, exist_ok=True); t0 = time.time()
if hasattr(S, 'build'):
    import bpy, bl
    s = S.build(); 
    if '--save' in sys.argv: bpy.ops.file.pack_all(); os.makedirs(core.OUT+'/blend', exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=f'{core.OUT}/blend/{name}.blend', compress=True)
    print(name, 'construction', round(time.time()-t0, 1), flush=True)
    for f in fr:
        t = time.time(); s.frame_set(f); s.render.filepath = f'{d}/r{f:03d}.exr'; bpy.ops.render.render(write_still=True); print(name, f, round(time.time()-t, 1), flush=True)
for f in fr:
    a = core and None
    if hasattr(S, 'build'):
        import fx; a = fx.exr(f'{d}/r{f:03d}.exr')
    cv2.imwrite(f'{d}/{f:03d}.png', S.comp(f, a)); 
    if hasattr(S, 'build'): os.remove(f'{d}/r{f:03d}.exr')
print(name, 'fini', round(time.time()-t0, 1))
