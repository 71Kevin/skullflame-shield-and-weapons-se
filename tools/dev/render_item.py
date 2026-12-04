"""Textured look-development renders of an item's game mesh (Cycles, GPU): diffuse, normal (DirectX -> flipped green),
metalness from the environment mask, emission from the glow map. One image per variant, several views side by side.
  blender -b --factory-startup --python tools/dev/render_item.py -- <game.npz> <tex dir> <item> <out.png>
      [--variants crimson,emerald,azure] [--views front,threequarter] [--size 700] [--res 2048] [--nif-face -z|+z]"""
import math
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
game, texdir, item, out = argv[:4]
texdir = os.path.abspath(texdir)
opts = dict(zip(argv[4::2], argv[5::2]))
variants = opts.get("--variants", "crimson,emerald,azure").split(",")
views = opts.get("--views", "front,threequarter").split(",")
size = int(opts.get("--size", 700))
res = int(opts.get("--res", 2048))
out = os.path.abspath(out)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "HIP"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "HIP" and "7800" in d.name
scene.cycles.device = "GPU"
scene.cycles.samples = 96
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = size
scene.view_settings.view_transform = "AgX"

world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
wn = world.node_tree
bg = wn.nodes["Background"]
sky = wn.nodes.new("ShaderNodeTexSky") if hasattr(bpy.types, "ShaderNodeTexSky") else None
grad = wn.nodes.new("ShaderNodeTexGradient")
mapping = wn.nodes.new("ShaderNodeMapping")
coord = wn.nodes.new("ShaderNodeTexCoord")
ramp = wn.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.35, 0.36, 0.38, 1)
ramp.color_ramp.elements[1].color = (0.85, 0.9, 1.0, 1)
mapping.inputs["Rotation"].default_value = (0, math.radians(90), 0)
wn.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
wn.links.new(mapping.outputs["Vector"], grad.inputs["Vector"])
wn.links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
wn.links.new(ramp.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 0.8
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.2
sun.data.angle = math.radians(8)
sun.rotation_euler = Euler((math.radians(55), math.radians(-15), math.radians(-35)))
scene.collection.objects.link(sun)
fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))
fill.data.energy = 0.9
fill.data.color = (0.75, 0.85, 1.0)
fill.rotation_euler = Euler((math.radians(70), 0, math.radians(140)))
scene.collection.objects.link(fill)

d = np.load(game)
v, n, uv, t = d["v"], d["n"], d["uv"], d["t"]
vb = v[:, [0, 2, 1]] * np.array([-1.0, 1.0, 1.0])   # proper rotation: NIF y-up -> blender z-up, face -z_nif -> -y_blender
me = bpy.data.meshes.new(item)
me.vertices.add(len(vb))
me.vertices.foreach_set("co", vb.ravel())
me.loops.add(len(t) * 3)
me.loops.foreach_set("vertex_index", t.ravel().astype(np.int32))
me.polygons.add(len(t))
me.polygons.foreach_set("loop_start", np.arange(0, len(t) * 3, 3, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(len(t), 3, np.int32))
me.update()
uvl = me.uv_layers.new(name="UV")
uvs = uv[t.ravel()].copy()
uvs[:, 1] = 1.0 - uvs[:, 1]
uvl.data.foreach_set("uv", uvs.ravel())
me.shade_smooth()
nb = n[:, [0, 2, 1]] * np.array([-1.0, 1.0, 1.0])
me.normals_split_custom_set_from_vertices([tuple(x) for x in nb])
ob = bpy.data.objects.new(item, me)
scene.collection.objects.link(ob)


def load_png(path, colorspace="sRGB", rgb_only=False):
    import tempfile
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = colorspace
    if res and img.size[0] > res:
        img.scale(res, res)
    return img


def dds_to_image(path, name):
    raw = np.fromfile(path, np.uint8)
    h, w = struct.unpack_from("<II", raw, 12)
    px = raw[128:128 + h * w * 4].reshape(h, w, 4)[..., [2, 1, 0, 3]].astype(np.float32) / 255
    step = max(1, w // res)
    px = px[::step, ::step]
    px[..., 1] = 1.0 - px[..., 1]          # DirectX -> OpenGL green
    px[..., 3] = 1.0
    hh, ww = px.shape[:2]
    img = bpy.data.images.new(name, ww, hh, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.flipud(px).ravel())
    return img


nimg = dds_to_image(os.path.join(texdir, item + "_n.dds"), "normal")


def material(var):
    m = bpy.data.materials.new(var)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    dif = nt.nodes.new("ShaderNodeTexImage")
    dif.image = load_png(os.path.join(texdir, "%s_%s_d.png" % (item, var)))
    env = nt.nodes.new("ShaderNodeTexImage")
    env.image = load_png(os.path.join(texdir, "%s_%s_m.png" % (item, var)), "Non-Color")
    glw = nt.nodes.new("ShaderNodeTexImage")
    glw.image = load_png(os.path.join(texdir, "%s_%s_g.png" % (item, var)))
    nrm = nt.nodes.new("ShaderNodeTexImage")
    nrm.image = nimg
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(dif.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(env.outputs["Color"], bsdf.inputs["Metallic"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "MULTIPLY_ADD"
    inv.inputs[1].default_value = -0.45
    inv.inputs[2].default_value = 0.62
    nt.links.new(env.outputs["Color"], inv.inputs[0])
    nt.links.new(inv.outputs[0], bsdf.inputs["Roughness"])
    nt.links.new(glw.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 3.0
    return m


lo = np.array([ob.matrix_world @ x.co for x in me.vertices]).min(0)
hi = np.array([ob.matrix_world @ x.co for x in me.vertices]).max(0)
centre = Vector(((lo + hi) / 2).tolist())
radius = float(np.linalg.norm(hi - lo)) / 2
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = radius * 2.05
scene.collection.objects.link(cam)
scene.camera = cam
ANGLES = {"front": (90, 0, 0), "threequarter": (82, 0, 32), "side": (90, 0, 90), "back": (90, 0, 180),
          "low34": (100, 0, -28), "flat": (0, 0, 0)}
tiles = []
for var in variants:
    me.materials.clear()
    me.materials.append(material(var))
    for k, name in enumerate(views):
        e = Euler(tuple(math.radians(a) for a in ANGLES[name]), "XYZ")
        dvec = Vector((0, 0, 1))
        dvec.rotate(e)
        cam.location = centre + dvec * radius * 4
        cam.rotation_euler = e
        path = out + ".%s.%d.png" % (var, k)
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        tiles.append(path)
rows = len(variants)
cols = len(views)
canvas = np.zeros((size * rows, size * cols, 4), np.float32)
for i, p in enumerate(tiles):
    im = bpy.data.images.load(p)
    px = np.array(im.pixels[:], np.float32).reshape(size, size, 4)
    r, c = divmod(i, cols)
    canvas[(rows - 1 - r) * size:(rows - r) * size, c * size:(c + 1) * size] = px
res_img = bpy.data.images.new("grid", size * cols, size * rows, alpha=True)
res_img.pixels.foreach_set(canvas.ravel())
res_img.filepath_raw = out
res_img.file_format = "PNG"
res_img.save()
for p in tiles:
    os.remove(p)
print("RENDERED", out)



