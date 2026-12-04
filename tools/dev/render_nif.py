"""Renders a built NIF as the game would assemble it (Cycles): every shape read back from the file with PyNifly; the
lighting shapes with the painted textures (PNG sources: diffuse, glow, environment mask as metalness), the effect
shapes additive with the flame texture through the variant's palette, their vertex alpha and emissive multiple (one
frame of the animation). Validates the effect geometry, UVs, vertex colours and texture paths offline.
  blender -b --factory-startup --python tools/dev/render_nif.py -- <nif> <tex work dir> <fx dir> <out.png>
      [--views front,threequarter] [--size 900] [--res 2048] [--bg dark|light] [--focus x,y,z --span s]
--focus/--span: close-up on a point (NIF coordinates) showing s units across."""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
nif_path, texdir, fxdir, out = (os.path.abspath(x) for x in argv[:4])
opts = dict(zip(argv[4::2], argv[5::2]))
views = opts.get("--views", "front,threequarter").split(",")
size = int(opts.get("--size", 900))
res = int(opts.get("--res", 2048))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="io_scene_nifly")
from io_scene_nifly.pyn.pynifly import NifFile  # noqa: E402

scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "HIP"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "HIP" and "7800" in d.name
scene.cycles.device = "GPU"
scene.cycles.samples = 128
scene.cycles.use_denoising = True
scene.cycles.transparent_max_bounces = 64
scene.render.resolution_x = scene.render.resolution_y = size
scene.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
dark = opts.get("--bg", "dark") == "dark"
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.03, 0.03, 0.035, 1) if dark else (0.4, 0.42, 0.45, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
for name, energy, rot, col in (("key", 2.6, (55, -15, -35), (1, 0.97, 0.92)), ("fill", 0.8, (70, 0, 140), (0.75, 0.85, 1.0)),
                               ("rim", 1.6, (110, 0, 180), (1, 1, 1))):
    l = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
    l.data.energy = energy
    l.data.color = col
    l.rotation_euler = Euler(tuple(math.radians(a) for a in rot))
    scene.collection.objects.link(l)

ROT = np.array([-1.0, 1.0, 1.0])   # NIF (x, y, z) -> blender (-x, z, y): a proper rotation, y up -> z up


def to_bl(a):
    a = np.asarray(a, float)
    return a[:, [0, 2, 1]] * ROT


images = {}


def image(path, colorspace="sRGB"):
    if path not in images:
        img = bpy.data.images.load(path)
        img.colorspace_settings.name = colorspace
        if res and img.size[0] > res:
            img.scale(res, res)
        images[path] = img
    return images[path]


def src_png(tex_path, suffix=""):
    """textures\\Tinesh\\Skullflame\\shield_crimson.dds -> <texdir>/shield/shield_crimson_d.png (painter sources)."""
    stem = os.path.splitext(os.path.basename(tex_path))[0]
    item = stem.split("_")[0]
    return os.path.join(texdir, item, stem + suffix + ".png")


def lighting_material(shape, props, tex):
    m = bpy.data.materials.new(shape.name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    stem = os.path.splitext(os.path.basename(tex["Diffuse"]))[0]
    item = stem.split("_")[0]
    dif = nt.nodes.new("ShaderNodeTexImage")
    dif.image = image(os.path.join(texdir, item, stem + "_d.png"))
    nt.links.new(dif.outputs["Color"], bsdf.inputs["Base Color"])
    if "EnvMask" in tex:
        env = nt.nodes.new("ShaderNodeTexImage")
        env.image = image(os.path.join(texdir, item, stem + "_m.png"), "Non-Color")
        nt.links.new(env.outputs["Color"], bsdf.inputs["Metallic"])
        bsdf.inputs["Roughness"].default_value = 0.35
    if "Glow" in tex:
        g = nt.nodes.new("ShaderNodeTexImage")
        g.image = image(os.path.join(texdir, item, stem + "_g.png"))
        nt.links.new(g.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = float(props.Emissive_Mult) * 2.0
    return m


def effect_material(shape, props, tex):
    """Additive: emission = palette(flame grey) * emissive multiple * alpha (texture alpha * vertex alpha)."""
    m = bpy.data.materials.new(shape.name)
    m.use_nodes = True
    m.blend_method = "BLEND" if hasattr(m, "blend_method") else None
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    outn = nt.nodes["Material Output"]
    src = nt.nodes.new("ShaderNodeTexImage")
    name = os.path.splitext(os.path.basename(tex["Diffuse"]))[0]
    src.image = image(os.path.join(fxdir, name + ".png"), "Non-Color")
    src.extension = "REPEAT"
    pal = nt.nodes.new("ShaderNodeTexImage")
    pal.image = image(os.path.join(fxdir, os.path.splitext(os.path.basename(tex["Greyscale"]))[0] + ".png"))
    pal.extension = "EXTEND"
    combine = nt.nodes.new("ShaderNodeCombineXYZ")
    combine.inputs["Y"].default_value = 0.5
    nt.links.new(src.outputs["Color"], combine.inputs["X"])
    nt.links.new(combine.outputs["Vector"], pal.inputs["Vector"])
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    alpha = nt.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    nt.links.new(src.outputs["Alpha"], alpha.inputs[0])
    nt.links.new(vcol.outputs["Alpha"], alpha.inputs[1])
    emis = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(pal.outputs["Color"], emis.inputs["Color"])
    strength = nt.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    strength.inputs[1].default_value = float(props.Emissive_Mult) * 1.5
    nt.links.new(alpha.outputs[0], strength.inputs[0])
    nt.links.new(strength.outputs[0], emis.inputs["Strength"])
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(transp.outputs[0], add.inputs[0])
    nt.links.new(emis.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], outn.inputs["Surface"])
    return m


nif = NifFile(nif_path)
objs = []
for s in nif.shapes:
    v = to_bl(s.verts)
    t = np.array(s.tris, np.int32)
    me = bpy.data.meshes.new(s.name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(len(t) * 3)
    me.loops.foreach_set("vertex_index", t.ravel())
    me.polygons.add(len(t))
    me.polygons.foreach_set("loop_start", np.arange(0, len(t) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(t), 3, np.int32))
    me.update()
    uv = np.array(s.uvs, float)[t.ravel()]
    uv[:, 1] = 1 - uv[:, 1]
    me.uv_layers.new(name="UV").data.foreach_set("uv", uv.ravel())
    if s.normals:
        me.normals_split_custom_set_from_vertices([tuple(x) for x in to_bl(s.normals)])
    me.shade_smooth()
    tex = {k: x for k, x in s.textures.items() if x}
    props = s.shader.properties
    if s.shader.blockname == "BSEffectShaderProperty":
        cols = np.array(s.colors, np.float32) if s.colors else np.ones((len(v), 4), np.float32)
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", cols.ravel())
        mat = effect_material(s, props, tex)
    else:
        mat = lighting_material(s, props, tex)
    me.materials.append(mat)
    ob = bpy.data.objects.new(s.name, me)
    scene.collection.objects.link(ob)
    objs.append(ob)

pts = np.vstack([np.array([v.co for v in ob.data.vertices]) for ob in objs])
lo, hi = pts.min(0), pts.max(0)
centre = Vector(((lo + hi) / 2).tolist())
radius = float(np.linalg.norm(hi - lo)) / 2
span = radius * 1.95
if "--focus" in opts:
    centre = Vector(to_bl([[float(x) for x in opts["--focus"].split(",")]])[0].tolist())
    span = float(opts.get("--span", 20))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.ortho_scale = span
cam.data.clip_end = radius * 10
scene.collection.objects.link(cam)
scene.camera = cam
ANGLES = {"front": (90, 0, 0), "threequarter": (82, 0, 32), "side": (90, 0, 90), "back": (90, 0, 180),
          "low34": (100, 0, -28)}
tiles = []
for k, name in enumerate(views):
    e = Euler(tuple(math.radians(a) for a in ANGLES[name]), "XYZ")
    dvec = Vector((0, 0, 1))
    dvec.rotate(e)
    cam.location = centre + dvec * radius * 4
    cam.rotation_euler = e
    path = out + ".%d.png" % k
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    tiles.append(path)
canvas = np.zeros((size, size * len(tiles), 4), np.float32)
for k, p in enumerate(tiles):
    im = bpy.data.images.load(p)
    canvas[:, k * size:(k + 1) * size] = np.array(im.pixels[:], np.float32).reshape(size, size, 4)
grid = bpy.data.images.new("grid", size * len(tiles), size, alpha=True)
grid.pixels.foreach_set(canvas.ravel())
grid.filepath_raw = out
grid.file_format = "PNG"
grid.save()
for p in tiles:
    os.remove(p)
print("RENDERED", out)
