"""High -> game mesh and texture bakes for one item (runs inside Blender, Cycles on the GPU).

  blender -b --factory-startup --python tools/bake_item.py -- <config.json>

config: {"hi": <model npz>, "out": <dir>, "target_tris": int, "symmetry": "X"|null, "size": 8192, "small": 4096,
         "ao_distance": float, "cage": float, "boost": {label name: island scale}, "samples_ao": 128,
         "keep_labels": [label names whose outlines the decimation keeps],
         "round_parts": [label names of small round parts rebuilt as clean spheres instead of decimated]}

1. The high mesh (marching cubes, with a material label per vertex) is decimated to the game mesh; the vertices where
   glowing and non-glowing materials meet are kept (vertex group), so the two game shapes follow the label borders.
2. Smart UV projection, islands at one texel density (the skull's islands larger, "boost"), packed.
3. Bakes into numpy files in <out> (rows top-down, as DDS/NIF texture space):
     normal.npy   tangent-space normal map from the high mesh (DirectX: green = -V), float16, size
     label.npy    material label per texel (uint8, 255 = empty), size
     ao.npy       ambient occlusion of the game mesh, float16, small
     pos.npy      object-space position, float16 (3), small
     onrm.npy     object-space normal of the high mesh, float16 (3), small
     curv.npy     pointiness (convex > 0.5 > concave) of the high mesh, float16, small
4. The game mesh as <out>/game.npz: v, n (smooth normals per corner-split vertex), uv (NIF convention, v down), t,
   label per triangle, glow per triangle."""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import kdtree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels import GLOW, LABEL, NAMES  # noqa: E402

CFG_PATH = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
cfg = json.load(open(CFG_PATH, encoding="utf-8-sig"))
ROOT = os.path.dirname(os.path.dirname(CFG_PATH))      # config\ lives in the project root: relative paths start there


def rel(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


for _k in ("hi", "out", "lo_source"):
    if cfg.get(_k):
        cfg[_k] = rel(cfg[_k])
cfg["lo_extra"] = [rel(x) for x in cfg.get("lo_extra", [])]
OUT = cfg["out"]
os.makedirs(OUT, exist_ok=True)
SIZE = int(cfg.get("size", 8192))
SMALL = int(cfg.get("small", 4096))
T0 = time.time()


def log(*a):
    print("BAKE %6.1fs" % (time.time() - T0), *a, flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ------------------------------------------------------------------ high mesh
d = np.load(cfg["hi"])
V, Fc, LAB = d["v"].astype(np.float32), d["f"].astype(np.int32), d["label"].astype(np.int32)
# faces must wind outward (positive signed volume); older model files were written inside out
_vol = float(np.einsum("ij,ij->i", V[Fc[:, 0]].astype(np.float64),
                       np.cross(V[Fc[:, 1]].astype(np.float64), V[Fc[:, 2]].astype(np.float64))).sum() / 6)
if _vol < 0:
    Fc = Fc[:, ::-1].copy()
print("BAKE winding: signed volume %.1f%s" % (abs(_vol), " (flipped)" if _vol < 0 else ""))


def make_mesh(name, v, f):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(len(f) * 3)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, len(f) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3, np.int32))
    me.update()
    me.validate()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


hi = make_mesh("HIGH", V, Fc)
col = hi.data.color_attributes.new("lab", "FLOAT_COLOR", "POINT")
c = np.zeros((len(V), 4), np.float32)
c[:, 0] = (LAB + 0.5) / 16.0
c[:, 3] = 1.0
col.data.foreach_set("color", c.ravel())
hi.data.shade_smooth()
log("high mesh", len(V), "verts", len(Fc), "tris")

# ------------------------------------------------------------------ game mesh (decimated)
# lo_source: decimate another model (the weapons' bodies without their blades); lo_extra: parts built directly
# (the blades), joined as they are
def load_npz_mesh(path):
    dd = np.load(path)
    vv, ff = dd["v"].astype(np.float32), dd["f"].astype(np.int32)
    vol = float(np.einsum("ij,ij->i", vv[ff[:, 0]].astype(np.float64),
                          np.cross(vv[ff[:, 1]].astype(np.float64), vv[ff[:, 2]].astype(np.float64))).sum() / 6)
    if vol < 0:
        ff = ff[:, ::-1].copy()
    lab = dd["label"].astype(np.int32) if "label" in dd.files else None
    return vv, ff, lab


def round_parts(v, f, lab, names, rings=12, segments=24):
    """"round_parts": small round parts (the pupils) are left out of the decimation and rebuilt as clean spheres
    (one per connected piece, the radius in each direction taken from the high mesh), so their outlines stay round.
    Returns (faces without those parts, [(verts, faces) of the spheres])."""
    own = np.isin(lab, [LABEL[n] for n in names])
    part = own[f].all(1)
    if not part.any():
        return f, []
    pf = f[part]
    parent = {int(i): int(i) for i in np.unique(pf)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in pf:
        parent[find(int(a))] = find(int(b))
        parent[find(int(b))] = find(int(c))
    groups = {}
    for i in parent:
        groups.setdefault(find(i), []).append(i)
    spheres = []
    for idx in groups.values():
        pts = v[np.array(idx)]
        centre = pts.mean(0)
        rel_ = pts - centre
        dist = np.linalg.norm(rel_, axis=1)
        unit = rel_ / np.maximum(dist[:, None], 1e-9)
        sv, sf = [], []
        for i in range(rings + 1):
            th = np.pi * i / rings
            for j in range(segments if 0 < i < rings else 1):
                ph = 2 * np.pi * j / segments
                d = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
                near = np.argsort(-(unit @ d))[:12]
                sv.append(centre + d * dist[near].mean())
        # rows: 1 (pole), segments x (rings - 1), 1 (pole)
        top, bottom = 0, len(sv) - 1
        row = lambda i, j: 1 + (i - 1) * segments + (j % segments)  # noqa: E731
        for j in range(segments):
            sf.append((top, row(1, j + 1), row(1, j)))
            sf.append((bottom, row(rings - 1, j), row(rings - 1, j + 1)))
        for i in range(1, rings - 1):
            for j in range(segments):
                a, b, c, d2 = row(i, j), row(i, j + 1), row(i + 1, j + 1), row(i + 1, j)
                sf += [(a, b, c), (a, c, d2)]
        sv, sf = np.array(sv, np.float32), np.array(sf, np.int32)
        # outward winding
        if np.einsum("ij,ij->i", sv[sf[:, 0]] - centre, np.cross(sv[sf[:, 1]] - sv[sf[:, 0]],
                                                                 sv[sf[:, 2]] - sv[sf[:, 0]])).sum() < 0:
            sf = sf[:, ::-1].copy()
        spheres.append((sv, sf))
    return f[~part], spheres


rebuilt = []
if cfg.get("lo_source"):
    SV, SF, SL = load_npz_mesh(cfg["lo_source"])
    lo = make_mesh("LOW", SV, SF)
elif cfg.get("round_parts"):
    SV, SL = V, LAB
    SF, rebuilt = round_parts(V, Fc, LAB, cfg["round_parts"])
    lo = make_mesh("LOW", SV, SF)
    log("round parts rebuilt:", len(rebuilt))
else:
    SV, SF, SL = V, Fc, LAB
    lo = bpy.data.objects.new("LOW", hi.data.copy())
    scene.collection.objects.link(lo)
is_glow = np.isin(SL, [LABEL[k] for k in GLOW])
mixed = is_glow[SF].any(1) != is_glow[SF].all(1)
# "keep_labels": the outlines of these materials are kept too (small parts that would fold: teeth, pupils)
for name in cfg.get("keep_labels", []):
    own = SL == LABEL[name]
    mixed |= own[SF].any(1) != own[SF].all(1)
keep = np.zeros(len(SV), bool)
keep[SF[mixed].ravel()] = True
grp = lo.vertex_groups.new(name="keep")
grp.add(np.where(keep)[0].tolist(), 1.0, "REPLACE")
mod = lo.modifiers.new("decimate", "DECIMATE")
mod.decimate_type = "COLLAPSE"
mod.ratio = min(1.0, cfg["target_tris"] / len(SF))
mod.use_collapse_triangulate = True
if cfg.get("symmetry"):
    mod.use_symmetry = True
    mod.symmetry_axis = cfg["symmetry"]
mod.vertex_group = "keep"
mod.invert_vertex_group = bool(cfg.get("invert_group", True))
mod.vertex_group_factor = float(cfg.get("group_factor", 8.0))
bpy.context.view_layer.objects.active = lo
bpy.ops.object.modifier_apply(modifier="decimate")
log("decimated", len(lo.data.polygons), "tris")
extras = []
for path in cfg.get("lo_extra", []):
    ev, ef, _ = load_npz_mesh(path)
    extras.append(make_mesh("EXTRA", ev, ef))
for sv, sf in rebuilt:
    extras.append(make_mesh("ROUND", sv, sf))
if extras:
    bpy.ops.object.select_all(action="DESELECT")
    for ob in extras:
        ob.select_set(True)
    lo.select_set(True)
    bpy.context.view_layer.objects.active = lo
    bpy.ops.object.join()
lo.data.shade_smooth()
log("game mesh", len(lo.data.vertices), "verts", len(lo.data.polygons), "tris")

# labels of the game faces: majority of the nearest high vertices (centroid and corners)
SUB = max(1, len(V) // 450000)        # every SUB-th high vertex is plenty for face majorities
kd = kdtree.KDTree((len(V) + SUB - 1) // SUB)
for i in range(0, len(V), SUB):
    kd.insert(V[i], i)
kd.balance()
lv = np.array([v.co[:] for v in lo.data.vertices], np.float32)
lf = np.array([p.vertices[:] for p in lo.data.polygons], np.int32)
face_lab = np.empty(len(lf), np.int32)
face_glow = np.empty(len(lf), bool)
for i, tri in enumerate(lf):
    pts = [lv[tri].mean(0)] + [lv[k] * 0.6 + lv[tri].mean(0) * 0.4 for k in tri]
    labs = [LAB[kd.find(p)[1]] for p in pts]
    vals, cnt = np.unique(labs, return_counts=True)
    face_lab[i] = vals[np.argmax(cnt)]
    g = sum(1 for x in labs if NAMES[x] in GLOW)
    face_glow[i] = g >= 3
log("face labels", {NAMES[k]: int((face_lab == k).sum()) for k in np.unique(face_lab)}, "glow faces", int(face_glow.sum()))

# ------------------------------------------------------------------ UVs
bpy.ops.object.select_all(action="DESELECT")
lo.select_set(True)
bpy.context.view_layer.objects.active = lo
bpy.ops.object.mode_set(mode="EDIT")
# one projection per material: a smart projection island follows connected faces of similar normals, so surfaces
# stacked in depth but joined by a blend (the shield's jaw in front of the fire panel) would land on the same texels;
# split by material they cannot (the pack below lays every island out again)
for lab_value in np.unique(face_lab):
    bm_uv = bmesh.from_edit_mesh(lo.data)          # taken again each time: the operator may rebuild it
    bm_uv.faces.ensure_lookup_table()
    for f in bm_uv.faces:
        f.select_set(bool(face_lab[f.index] == lab_value))
    bmesh.update_edit_mesh(lo.data)
    bpy.ops.uv.smart_project(angle_limit=math.radians(cfg.get("angle", 62)), island_margin=0.0, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode="OBJECT")

boost = {LABEL[k]: float(s) for k, s in cfg.get("boost", {}).items()}
if boost:
    bm = bmesh.new()
    bm.from_mesh(lo.data)
    uvl = bm.loops.layers.uv.active
    bm.faces.ensure_lookup_table()
    parent = list(range(len(bm.faces)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in bm.edges:
        if len(e.link_faces) != 2:
            continue
        f1, f2 = e.link_faces
        same = True
        for vtx in e.verts:
            u1 = next(l[uvl].uv for l in f1.loops if l.vert == vtx)
            u2 = next(l[uvl].uv for l in f2.loops if l.vert == vtx)
            if (u1 - u2).length > 1e-6:
                same = False
        if same:
            parent[find(f1.index)] = find(f2.index)
    islands = {}
    for f in bm.faces:
        islands.setdefault(find(f.index), []).append(f)
    scaled = 0
    for faces in islands.values():
        labs = [face_lab[f.index] for f in faces]
        s = max(boost.get(x, 1.0) for x in set(labs))
        if s == 1.0:
            continue
        uvs = [l[uvl].uv.copy() for f in faces for l in f.loops]
        cx = sum(u.x for u in uvs) / len(uvs)
        cy = sum(u.y for u in uvs) / len(uvs)
        for f in faces:
            for l in f.loops:
                l[uvl].uv.x = cx + (l[uvl].uv.x - cx) * s
                l[uvl].uv.y = cy + (l[uvl].uv.y - cy) * s
        scaled += 1
    bm.to_mesh(lo.data)
    bm.free()
    log("islands", len(islands), "boosted", scaled)

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=float(cfg.get("margin", 0.003)),
                        shape_method=cfg.get("pack_shape", "CONVEX"))
bpy.ops.object.mode_set(mode="OBJECT")
log("uv packed")

# ------------------------------------------------------------------ bake setup
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "HIP"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "HIP" and "7800" in dev.name
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.render.bake.margin_type = "EXTEND"
scene.world = bpy.data.worlds.new("w")
scene.world.light_settings.distance = float(cfg.get("ao_distance", 6.0))


def node_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree


lo_mat, lo_nt = node_material("lo")
lo.data.materials.append(lo_mat)
img_node = lo_nt.nodes.new("ShaderNodeTexImage")
lo_nt.nodes.active = img_node
# the low mesh emits its own position for the position bake
lo_geo = lo_nt.nodes.new("ShaderNodeNewGeometry")
lo_emit = lo_nt.nodes.new("ShaderNodeEmission")
lo_out = lo_nt.nodes["Material Output"]
hi_mat, hi_nt = node_material("hi")
hi.data.materials.append(hi_mat)
hi_attr = hi_nt.nodes.new("ShaderNodeAttribute")
hi_attr.attribute_name = "lab"
hi_geo = hi_nt.nodes.new("ShaderNodeNewGeometry")
hi_emit = hi_nt.nodes.new("ShaderNodeEmission")
hi_out = hi_nt.nodes["Material Output"]
hi_bsdf = hi_nt.nodes["Principled BSDF"]


def save(img, name, channels, dtype=np.float16):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = np.flipud(px.reshape(h, w, 4))[..., :channels]
    if dtype == np.uint8:
        arr = np.clip(np.round(px[..., 0] * 16.0 - 0.5), 0, 255).astype(np.uint8)
        alpha = np.flipud(np.empty(0)) if False else None
    else:
        arr = px.astype(dtype)
        if channels == 1:
            arr = arr[..., 0]
    np.save(os.path.join(OUT, name + ".npy"), arr)
    return arr


def bake(kind, name, size, channels, selected=False, dtype=np.float16, samples=1, space="TANGENT", empty=(0.0, 0.0, 0.0)):
    img = bpy.data.images.new(name, size, size, alpha=True, float_buffer=True)
    img.generated_color = (empty[0], empty[1], empty[2], 0.0)
    img_node.image = img
    scene.cycles.samples = samples
    scene.render.bake.margin = max(2, int(16 * size / 8192))
    scene.render.bake.use_selected_to_active = selected
    scene.render.bake.cage_extrusion = float(cfg.get("cage", 0.3))
    scene.render.bake.max_ray_distance = float(cfg.get("cage", 0.3)) * 2.5
    bpy.ops.object.select_all(action="DESELECT")
    if selected:
        hi.hide_render = False
        hi.select_set(True)
    else:
        hi.hide_render = True
    lo.select_set(True)
    bpy.context.view_layer.objects.active = lo
    t = time.time()
    if kind == "NORMAL":
        scene.render.bake.normal_space = space
        scene.render.bake.normal_r, scene.render.bake.normal_g, scene.render.bake.normal_b = "POS_X", "NEG_Y" if space == "TANGENT" else "POS_Y", "POS_Z"
        bpy.ops.object.bake(type="NORMAL")
    else:
        bpy.ops.object.bake(type=kind)
    arr = save(img, name, channels, dtype)
    bpy.data.images.remove(img)
    log("baked", name, size, "%.1fs" % (time.time() - t))
    return arr


def link(nt, a, b):
    nt.links.new(a, b)


# tangent normals from the high mesh (high keeps its BSDF output)
link(hi_nt, hi_bsdf.outputs[0], hi_out.inputs[0])
bake("NORMAL", "normal", SIZE, 3, selected=True, empty=(0.5, 0.5, 1.0))     # a miss stays flat
bake("NORMAL", "onrm", SMALL, 3, selected=True, space="OBJECT", empty=(0.5, 0.5, 0.5))
# material labels and pointiness from the high mesh (emission)
link(hi_nt, hi_attr.outputs["Color"], hi_emit.inputs["Color"])
link(hi_nt, hi_emit.outputs[0], hi_out.inputs[0])
label_img = bake("EMIT", "label", SIZE, 1, selected=True, dtype=np.uint8)
link(hi_nt, hi_geo.outputs["Pointiness"], hi_emit.inputs["Color"])
bake("EMIT", "curv", SMALL, 1, selected=True, empty=(0.5, 0.5, 0.5))
# hit mask: 1 where the rays found the high mesh (the painter fills the misses' labels from the nearest high vertex)
for l in list(hi_nt.links):
    if l.to_node == hi_emit and l.to_socket.name == "Color":
        hi_nt.links.remove(l)
hi_emit.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
hit = bake("EMIT", "hit", SIZE, 1, selected=True, dtype=np.float16)
np.save(os.path.join(OUT, "hit.npy"), (np.load(os.path.join(OUT, "hit.npy")) > 0.5).astype(np.uint8))
# position of the low mesh and ambient occlusion
link(lo_nt, lo_geo.outputs["Position"], lo_emit.inputs["Color"])
link(lo_nt, lo_emit.outputs[0], lo_out.inputs[0])
bake("EMIT", "pos", SMALL, 3)
link(lo_nt, lo_nt.nodes["Principled BSDF"].outputs[0], lo_out.inputs[0])
bake("AO", "ao", SMALL, 1, samples=int(cfg.get("samples_ao", 128)))

# coverage: texels inside an island (before the margin) for the painter
cov = bpy.data.images.new("cov", SMALL, SMALL, alpha=True, float_buffer=False)
img_node.image = cov
scene.render.bake.margin = 0
link(lo_nt, lo_emit.outputs[0], lo_out.inputs[0])
lo_emit.inputs["Color"].default_value = (1, 1, 1, 1)
for l in list(lo_nt.links):
    if l.to_node == lo_emit and l.to_socket.name == "Color":
        lo_nt.links.remove(l)
cov.generated_color = (0, 0, 0, 0)
hi.hide_render = True
scene.render.bake.use_selected_to_active = False
bpy.ops.object.bake(type="EMIT")
save(cov, "coverage", 1)

# ------------------------------------------------------------------ game mesh export (corner-split vertices)
me = lo.data
me.calc_loop_triangles()
uv_layer = me.uv_layers.active.data
normals = me.corner_normals
keys, pos, uvs, nrm, tris, tlab, tglow = {}, [], [], [], [], [], []
poly_of_tri = np.empty(len(me.loop_triangles), np.int32)
me.loop_triangles.foreach_get("polygon_index", poly_of_tri)
for k, lt in enumerate(me.loop_triangles):
    tri = []
    for li in lt.loops:
        vi = me.loops[li].vertex_index
        u, v = uv_layer[li].uv
        n = normals[li].vector
        key = (vi, round(u, 6), round(v, 6), round(n.x, 4), round(n.y, 4), round(n.z, 4))
        idx = keys.get(key)
        if idx is None:
            idx = len(pos)
            keys[key] = idx
            pos.append(me.vertices[vi].co[:])
            uvs.append((u, 1.0 - v))
            nrm.append((n.x, n.y, n.z))
        tri.append(idx)
    tris.append(tri)
    tlab.append(face_lab[poly_of_tri[k]])
    tglow.append(face_glow[poly_of_tri[k]])
np.savez_compressed(os.path.join(OUT, "game.npz"), v=np.array(pos, np.float32), n=np.array(nrm, np.float32),
                    uv=np.array(uvs, np.float32), t=np.array(tris, np.int32), label=np.array(tlab, np.int8),
                    glow=np.array(tglow, bool))
cover = float((label_img != 255).mean())
log("game.npz", len(pos), "verts", len(tris), "tris; atlas coverage %.1f%%" % (100 * cover))
# UV check: the baked position at each triangle's UV centroid must be that triangle's own centroid; a texel showing
# another surface means two islands share texels (that triangle would wear the other surface's paint)
_pos = np.load(os.path.join(OUT, "pos.npy")).astype(np.float32)
_v, _uv, _t = np.array(pos, np.float32), np.array(uvs, np.float32), np.array(tris, np.int32)
_c = _v[_t].mean(1)
_u = _uv[_t].mean(1)
_r = np.clip((_u[:, 1] * SMALL).astype(int), 0, SMALL - 1)
_q = np.clip((_u[:, 0] * SMALL).astype(int), 0, SMALL - 1)
_seen = _pos[_r, _q]
_err = np.linalg.norm(_seen - _c, axis=1)
_size = float(np.linalg.norm(_v.max(0) - _v.min(0)))
_a = _uv[_t]
_texels = 0.5 * np.abs((_a[:, 1, 0] - _a[:, 0, 0]) * (_a[:, 2, 1] - _a[:, 0, 1]) -
                       (_a[:, 2, 0] - _a[:, 0, 0]) * (_a[:, 1, 1] - _a[:, 0, 1])) * SMALL * SMALL
_empty = ~np.any(_seen != 0, axis=1)
_judged = _texels > 4                   # slivers under a few texels: their centroid texel belongs to a neighbour
_bad = _judged & ~_empty & (_err > max(0.3, 0.004 * _size))
log("uv check: %d triangles show another surface, %d sit on unbaked texels (of %d judged, %d slivers skipped)" % (
    int(_bad.sum()), int((_judged & _empty).sum()), int(_judged.sum()), int((~_judged).sum())))
print("BAKE DONE")

