"""Renders a built NIF as the game would assemble it (Cycles): every shape read back from the file with PyNifly; the
lighting shapes with the painted textures (PNG sources: diffuse, glow; the normal map with its specular mask in alpha;
the environment mask times the shader's environment scale as metalness; the shader's glossiness and specular strength),
the effect shapes additive with the flame texture through the variant's palette, their vertex alpha and emissive
multiple (one frame of the animation). Validates the effect geometry, UVs, vertex colours and texture paths offline.
(The effect shader records of the enchantments are the game's own and are not drawn.)
  blender -b --factory-startup --python tools/dev/render_nif.py -- <nif> <tex work dir> <fx dir> <out.png>
      [--views front,threequarter] [--size 900] [--res 2048] [--bg dark|light] [--light studio|outdoor]
      [--focus x,y,z --span s]
--light outdoor: midday sun and a bright sky over brown ground (how the game's exteriors light an item);
--focus/--span: close-up on a point (NIF coordinates) showing s units across."""
import math
import os
import struct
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
outdoor = opts.get("--light", "studio") == "outdoor"
wn = world.node_tree
if outdoor:
    # sky above, brown ground below (seen by the reflections), the camera sees a flat backdrop
    coord = wn.nodes.new("ShaderNodeTexCoord")
    sep = wn.nodes.new("ShaderNodeSeparateXYZ")
    ramp = wn.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[0].color = (0.32, 0.27, 0.21, 1)
    ramp.color_ramp.elements[1].position = 0.6
    ramp.color_ramp.elements[1].color = (0.62, 0.72, 0.88, 1)
    mapr = wn.nodes.new("ShaderNodeMapRange")
    mapr.inputs["From Min"].default_value = -1.0
    wn.links.new(coord.outputs["Generated"], sep.inputs[0])
    wn.links.new(sep.outputs["Z"], mapr.inputs["Value"])
    wn.links.new(mapr.outputs["Result"], ramp.inputs["Fac"])
    lp = wn.nodes.new("ShaderNodeLightPath")
    mix = wn.nodes.new("ShaderNodeMixRGB")
    mix.inputs["Color2"].default_value = (0.42, 0.44, 0.46, 1) if not dark else (0.05, 0.05, 0.055, 1)
    wn.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    wn.links.new(ramp.outputs["Color"], mix.inputs["Color1"])
    wn.links.new(mix.outputs["Color"], wn.nodes["Background"].inputs["Color"])
    wn.nodes["Background"].inputs["Strength"].default_value = 1.1
    lights = (("sun", 5.5, (40, -10, -30), (1, 0.96, 0.88)),)
else:
    wn.nodes["Background"].inputs["Color"].default_value = (0.03, 0.03, 0.035, 1) if dark else (0.4, 0.42, 0.45, 1)
    wn.nodes["Background"].inputs["Strength"].default_value = 1.0
    lights = (("key", 2.6, (55, -15, -35), (1, 0.97, 0.92)), ("fill", 0.8, (70, 0, 140), (0.75, 0.85, 1.0)),
              ("rim", 1.6, (110, 0, 180), (1, 1, 1)))
for name, energy, rot, col in lights:
    l = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
    l.data.energy = energy
    l.data.color = col
    l.data.angle = math.radians(2)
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


normal_images = {}


def normal_and_spec(path):
    """The painter's normal map (BGRA DDS, DirectX) -> (OpenGL normal image, specular mask image)."""
    if path not in normal_images:
        raw = np.fromfile(path, np.uint8)
        h, w = struct.unpack_from("<II", raw, 12)
        px = raw[128:128 + h * w * 4].reshape(h, w, 4)[..., [2, 1, 0, 3]].astype(np.float32) / 255
        step = max(1, w // res) if res else 1
        px = np.flipud(px[::step, ::step])
        nrm = px.copy()
        nrm[..., 1] = 1.0 - nrm[..., 1]                 # DirectX -> OpenGL green
        nrm[..., 3] = 1.0
        spec = np.dstack([px[..., 3]] * 3 + [np.ones(px.shape[:2], np.float32)])
        out = []
        for name, arr in (("n", nrm), ("s", spec)):
            img = bpy.data.images.new(os.path.basename(path) + name, arr.shape[1], arr.shape[0], alpha=True)
            img.colorspace_settings.name = "Non-Color"
            img.pixels.foreach_set(arr.ravel())
            out.append(img)
        normal_images[path] = out
    return normal_images[path]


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
    # Blinn-Phong glossiness -> GGX roughness; specular strength x the mask in the normal map's alpha
    gloss = float(getattr(props, "Glossiness", 50.0))
    bsdf.inputs["Roughness"].default_value = (2.0 / (gloss + 2.0)) ** 0.25
    spec_level = nt.nodes.new("ShaderNodeMath")
    spec_level.operation = "MULTIPLY"
    spec_level.inputs[1].default_value = float(getattr(props, "Spec_Str", 1.0))
    npath = os.path.join(texdir, item, os.path.splitext(os.path.basename(tex.get("Normal", "")))[0] + ".dds")
    if "Normal" in tex and os.path.isfile(npath):
        nimg, simg = normal_and_spec(npath)
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = nimg
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        stex = nt.nodes.new("ShaderNodeTexImage")
        stex.image = simg
        nt.links.new(stex.outputs["Color"], spec_level.inputs[0])
    else:
        spec_level.inputs[0].default_value = 0.5
    nt.links.new(spec_level.outputs[0], bsdf.inputs["Specular IOR Level"])
    if "EnvMask" in tex:
        env = nt.nodes.new("ShaderNodeTexImage")
        env.image = image(os.path.join(texdir, item, stem + "_m.png"), "Non-Color")
        envs = nt.nodes.new("ShaderNodeMath")
        envs.operation = "MULTIPLY"
        envs.inputs[1].default_value = float(getattr(props, "Env_Map_Scale", 1.0))
        nt.links.new(env.outputs["Color"], envs.inputs[0])
        nt.links.new(envs.outputs[0], bsdf.inputs["Metallic"])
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
