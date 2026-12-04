"""Form review renders of .npz meshes (v, f[, label]) with Blender's Workbench (studio light + cavity), several views
side by side in one PNG.
  blender -b --factory-startup --python tools/dev/render_npz.py -- <out.png> <mesh.npz> [<mesh.npz> ...]
      [--views front,threequarter,side,top] [--size 900] [--yup]   (--yup: meshes in y-up space, face along +z)"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out = os.path.abspath(argv[0])
paths, opts, i = [], {}, 1
while i < len(argv):
    if argv[i].startswith("--"):
        if argv[i] in ("--yup", "--nif"):
            opts[argv[i]] = True
            i += 1
        else:
            opts[argv[i]] = argv[i + 1]
            i += 2
    else:
        paths.append(argv[i])
        i += 1
views = opts.get("--views", "front,threequarter,side,back").split(",")
size = int(opts.get("--size", 900))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "STUDIO"
sh.color_type = "VERTEX" if True else "MATERIAL"
sh.show_cavity = True
sh.cavity_type = "BOTH"
sh.show_specular_highlight = True
scene.render.resolution_x = size
scene.render.resolution_y = size
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("w")
sh.background_type = "VIEWPORT" if hasattr(sh, "background_type") else sh.background_type

PALETTE = [(0.8, 0.58, 0.2), (0.88, 0.84, 0.72), (0.96, 0.94, 0.86), (0.7, 0.12, 0.04), (0.22, 0.22, 0.24),
           (0.42, 0.22, 0.1), (0.85, 0.05, 0.1), (0.45, 0.07, 0.02), (0.42, 0.42, 0.44), (0.55, 0.57, 0.6),
           (1.0, 0.45, 0.1), (0.35, 0.2, 0.1)]
objs = []
for path in paths:
    d = np.load(path, allow_pickle=True)
    v, f = d["v"].astype(np.float64), d["f"].astype(np.int64)
    if opts.get("--yup"):
        v = v[:, [0, 2, 1]] * np.array([1, -1, 1])     # y-up/face +z -> blender z-up/face -y
    elif opts.get("--nif"):
        v = v[:, [0, 2, 1]]                            # y-up/face -z (NIF shields) -> blender z-up/face -y
    me = bpy.data.meshes.new(os.path.basename(path))
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(len(f) * 3)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, len(f) * 3, 3))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3))
    me.update()
    me.validate()
    labels = d["label"] if "label" in d.files else np.zeros(len(v), int)
    col = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    cols = np.array([PALETTE[int(l) % len(PALETTE)] + (1.0,) for l in labels], np.float32)
    col.data.foreach_set("color", cols.ravel())
    me.shade_smooth()
    ob = bpy.data.objects.new(me.name, me)
    scene.collection.objects.link(ob)
    objs.append(ob)

pts = np.vstack([np.array([ob.matrix_world @ vv.co for vv in ob.data.vertices]) for ob in objs])
lo, hi = pts.min(0), pts.max(0)
center = Vector(((lo + hi) / 2).tolist())
radius = float(np.linalg.norm(hi - lo)) / 2
cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = radius * 2.1
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
ANGLES = {"front": (90, 0, 0), "threequarter": (80, 0, 35), "side": (90, 0, 90), "back": (90, 0, 180),
          "top": (0, 0, 0), "below": (180, 0, 0), "left34": (80, 0, -35), "low34": (105, 0, 30)}
tiles = []
for k, name in enumerate(views):
    rx, ry, rz = (math.radians(a) for a in ANGLES[name])
    e = Euler((rx, ry, rz), "XYZ")
    direction = Vector((0, 0, 1))
    direction.rotate(e)
    cam.location = center + direction * radius * 4
    cam.rotation_euler = e
    path = out + ".%d.png" % k
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    tiles.append(path)

imgs = [bpy.data.images.load(p) for p in tiles]
W = size * len(imgs)
canvas = np.zeros((size, W, 4), np.float32)
for k, im in enumerate(imgs):
    px = np.array(im.pixels[:], np.float32).reshape(size, size, 4)
    canvas[:, k * size:(k + 1) * size] = px
res = bpy.data.images.new("grid", W, size, alpha=True)
res.pixels.foreach_set(canvas.ravel())
res.filepath_raw = out
res.file_format = "PNG"
res.save()
for p in tiles:
    os.remove(p)
print("RENDERED", out)

