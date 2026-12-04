"""Writes the NIFs of one item, one per variant (and the shield's first-person models), with PyNifly (in Blender).

  blender -b --factory-startup --python tools/build_nifs.py -- <item> <game.npz> <anchors.json> <refs dir> <out meshes dir>
      <report.json>

Shapes per model (rigid, like the base game's shields and weapons):
  <Root>:0       gilded metal: environment-mapped lighting shader, the variant's cubemap (gold / bronze / silver)
  <Root>Steel:0  steel, iron, horn, bone, teeth, leather, wood: environment-mapped (steel cubemap), masked per texel
  <Root>Glow:0   eye sockets, fire panel, gem, runes: glow shader (glow map) with a slow emissive flicker
  <Root>Fire*    effect-shader shapes (additive): flames scrolling along their cards, halos, embers; greyscale flame
                 tile coloured by the variant's palette
plus BSXFlags (animated), BSInvMarker and the "Prn" attach string copied from the base game's equivalent, and a convex
collision hull (rigid body settings from the base game's model)."""
import json
import math
import os
import sys

import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
ITEM, GAME, ANCHORS, REFS, OUT, REPORT = argv[:6]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
sys.path.insert(0, HERE)
import bpy  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="io_scene_nifly")
import mk_rigid as lib  # noqa: E402
from io_scene_nifly.pyn.pynifly import NifFile  # noqa: E402
import fxgeom as fx  # noqa: E402
from labels import LABEL  # noqa: E402

VARIANTS = ["crimson", "emerald", "azure"]
TEX = r"textures\Tinesh\Skullflame"
CUBE = {"crimson": r"textures\cubemaps\ore_gold_e.dds", "emerald": r"textures\cubemaps\bronze_e.dds",
        "azure": r"textures\cubemaps\ore_silver_e.dds"}
STEEL_CUBE = r"textures\cubemaps\ore_steel_e.dds"
SPEC = {"crimson": (0.95, 0.84, 0.66), "emerald": (0.84, 0.88, 0.74), "azure": (0.9, 0.93, 0.98)}
ITEMS = {
    "shield": dict(root="SkullflameShield", template=r"meshes\armor\daedric\daedricshield.nif", mass=12.0),
    "sword": dict(root="SkullflameSword", template=r"meshes\weapons\daedric\daedricsword.nif", mass=9.0),
    "axe": dict(root="SkullflameWarAxe", template=r"meshes\weapons\daedric\daedricwaraxe.nif", mass=10.0),
    "mace": dict(root="SkullflameMace", template=r"meshes\weapons\daedric\daedricmace.nif", mass=11.0),
}
EFFECT_BASE = dict(Shader_Flags_2=0x30, falloffStartAngle=0.866, falloffStopAngle=0.174, falloffStartOpacity=1.0,
                   falloffStopOpacity=0.0, textureClampMode=3, UV_Scale_U=1.0, UV_Scale_V=1.0, UV_Offset_U=0.0,
                   UV_Offset_V=0.0, LightingInfluence=255)
FLAME_FLAGS = 0xC0000058          # z-test, falloff, vertex alpha, greyscale to palette colour
EMISSIVE_MULTIPLE, V_OFFSET, U_OFFSET = 0, 8, 6
FLICKER = [(0.0, 1.0), (0.23, 0.82), (0.41, 0.97), (0.62, 0.86), (0.85, 1.0), (1.06, 0.8), (1.3, 0.95), (1.52, 0.84),
           (1.75, 1.0)]
GLOW_FLICKER = [(0.0, (1.0, 1.0, 1.0)), (0.4, (0.86, 0.86, 0.86)), (0.75, (0.97, 0.97, 0.97)), (1.2, (0.82, 0.82, 0.82)),
                (1.6, (0.98, 0.98, 0.98)), (2.1, (0.88, 0.88, 0.88)), (2.6, (1.0, 1.0, 1.0))]
GLOW_SHADER, ENV_FLAG, GLOW_MAP_FLAG, BSX_ANIMATED = 2, 0x80, 0x40, 0x1

cfg = ITEMS[ITEM]
g = np.load(GAME)
V, N, UV, T = g["v"], g["n"], g["uv"], g["t"]
TL, TG = g["label"].astype(int), g["glow"].astype(bool)


def clean_mesh(V, N, T, TL, TG, min_tris=6):
    """Drops zero-area triangles and specks (connected pieces under min_tris triangles: crumbs of teeth the
    decimation flattened), and gives every vertex a unit normal (a degenerate one is rebuilt from its faces)."""
    area = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
    keep = area > 1e-6
    parent = np.arange(len(V))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    # vertices at the same position belong together (the export splits them by UV/normal)
    key = np.round(V / 1e-4).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    for i, j in enumerate(first[inv.ravel()]):
        if i != j:
            parent[find(i)] = find(int(j))
    for a, b, c in T[keep]:
        parent[find(a)] = find(b)
        parent[find(b)] = find(c)
    comp = np.array([find(i) for i in range(len(V))])
    tri_comp = comp[T[:, 0]]
    sizes = np.bincount(tri_comp[keep], minlength=len(V))
    keep &= sizes[tri_comp] >= min_tris
    T2 = T[keep]
    fn = np.cross(V[T2[:, 1]] - V[T2[:, 0]], V[T2[:, 2]] - V[T2[:, 0]])
    acc = np.zeros_like(V)
    for k in range(3):
        np.add.at(acc, T2[:, k], fn)
    ln = np.linalg.norm(N, axis=1)
    weak = ln < 0.5
    N = N.copy()
    N[weak] = acc[weak]
    ln = np.linalg.norm(N, axis=1)
    N[ln < 1e-9] = (0.0, 0.0, 1.0)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    # triangles folded over by the decimation face away from their own (smooth) normals: the game would cull them
    # (pin holes); wound the other way they render like the surface round them
    fn = np.cross(V[T2[:, 1]] - V[T2[:, 0]], V[T2[:, 2]] - V[T2[:, 0]])
    folded = np.einsum("ij,ij->i", fn, N[T2].sum(1)) < 0
    T2 = T2.copy()
    T2[folded] = T2[folded][:, ::-1]
    print("NIF clean: dropped %d triangles, rebuilt %d normals, turned %d folded" % (int((~keep).sum()), int(weak.sum()),
                                                                                    int(folded.sum())))
    return N, T2, TL[keep], TG[keep]


N, T, TL, TG = clean_mesh(V.astype(np.float64), N.astype(np.float64), T, TL, TG)
N = N.astype(np.float32)
A = json.load(open(ANCHORS, encoding="utf-8-sig"))
tmpl = NifFile(os.path.join(REFS, cfg["template"]))
tshape = [s for s in tmpl.shapes if s.name.endswith(":0")][0]
tbsx = next(int(ed.properties.integerData) for ed in tmpl.root.extra_data() if ed.blockname == "BSXFlags")
# rigid body settings: the shield's own template; for the weapons the Daedric sword's (a single convex-type shape;
# the war axe and mace templates use list shapes)
ctmpl = tmpl if ITEM == "shield" else NifFile(os.path.join(REFS, r"meshes\weapons\daedric\daedricsword.nif"))
calibration = lib.inertia_calibration(ctmpl.root.collision_object.body)

METAL = {LABEL["metal"]}
groups = {
    "": (~TG) & np.isin(TL, list(METAL)),
    "Steel": (~TG) & ~np.isin(TL, list(METAL)),
    "Glow": TG,
}


def subset(mask):
    sel = T[mask]
    used = np.unique(sel)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[sel], UV[used], N[used]


def lighting_shader(kind, variant):
    sh = type(tshape.shader.properties)()
    lib.copy_shader(tshape.shader.properties, sh)
    if kind == "Glow":
        sh.Shader_Type = sh.bslspShaderType = GLOW_SHADER
        sh.Shader_Flags_1 &= ~ENV_FLAG
        sh.Shader_Flags_2 |= GLOW_MAP_FLAG
        sh.Emissive_Color[:] = (1.0, 1.0, 1.0, 1.0)
        sh.Emissive_Mult = 1.3
        sh.Glossiness = 40.0
        sh.Spec_Str = 0.9
    elif kind == "":
        # aged metal, near the base game's metal weapons (environment 0.3-0.5, specular 1.0): reflections and highlights
        # held back and broken up by the wear in the masks, so no face reads as smooth plastic or chrome
        sh.Env_Map_Scale = 0.75
        sh.Glossiness = 60.0
        sh.Spec_Str = 0.95
        sh.Spec_Color[:] = SPEC[variant]
    else:
        sh.Env_Map_Scale = 0.7
        sh.Glossiness = 45.0
        sh.Spec_Str = 0.9
        sh.Spec_Color[:] = (1.0, 1.0, 1.0)
    return sh


def textures(kind, variant):
    base = {"Diffuse": r"%s\%s_%s.dds" % (TEX, ITEM, variant), "Normal": r"%s\%s_n.dds" % (TEX, ITEM)}
    if kind == "Glow":
        base["Glow"] = r"%s\%s_%s_g.dds" % (TEX, ITEM, variant)
    else:
        base["EnvMap"] = CUBE[variant] if kind == "" else STEEL_CUBE
        base["EnvMask"] = r"%s\%s_%s_m.dds" % (TEX, ITEM, variant)
    return base


def fx_tex(variant, kind="flame"):
    return {"Diffuse": r"%s\fx\%s.dds" % (TEX, kind), "Greyscale": r"%s\fx\grad_%s.dds" % (TEX, variant)}


def flame_settings(mult, soft=3.0):
    return dict(EFFECT_BASE, Shader_Flags_1=FLAME_FLAGS, Emissive_Color=(1.0, 1.0, 1.0, 1.0), Emissive_Mult=mult,
                softFalloffDepth=soft)


def scroll(speed, mult, flicker=True, u_speed=0.0):
    ch = [(V_OFFSET, [(0.0, 1.0), (speed, 0.0)])]
    if u_speed:
        ch.append((U_OFFSET, [(0.0, 0.0), (u_speed, 1.0)]))
    if flicker:
        ch.append((EMISSIVE_MULTIPLE, [(t, mult * f) for t, f in FLICKER]))
    return ch


# ------------------------------------------------------------------ effects per item
UP = np.array([0.0, 1.0, 0.0])


def mirror_u(part, u_mid):
    v, t, uv, n, c = part
    uv = uv.copy()
    uv[:, 0] = 2 * u_mid - uv[:, 0]
    return v, t, uv, n, c


def eye_flames(scale_len, scale_w, up=UP, alpha=0.9, start=1.9):
    """Flames out of each eye socket: they start at the socket's opening (start x radius along its axis from the
    anchor deep in the socket), or at the pupil where the skull has one, leave forwards and bend upwards. The two
    eyes are mirror images with the same phase (their flames flicker together), so neither eye looks off to a side."""
    outer, core, halos = [], [], []
    for s in A.get("sockets", []):
        c, ax, r = np.array(s["centre"]), np.array(s["axis"]), s["radius"]
        if "eye" in s:
            base = np.array(s["eye"]) + ax * 0.5 * s["eye_radius"]
            halo_at, halo_r, halo_a = np.array(s["eye"]) + ax * 1.2 * s["eye_radius"], 1.9 * s["eye_radius"], 0.6
        else:
            base = c + ax * start * r
            halo_at, halo_r, halo_a = c + ax * (start + 0.25) * r, 1.6 * r, 0.85
        parts = [fx.flame_cards(base, ax, up, scale_len * r, scale_w * r, alpha=alpha, u0=0.0),
                 fx.flame_cards(base, ax, up, 0.62 * scale_len * r, 0.55 * scale_w * r, alpha=1.0, u0=0.37,
                                v_repeat=1.4)]
        if c[0] > 0:
            parts = [mirror_u(parts[0], 0.5), mirror_u(parts[1], 0.87)]
        outer.append(parts[0])
        core.append(parts[1])
        halos.append(fx.halo(halo_at, ax, halo_r, alpha=halo_a))
    return outer, core, halos


def crown_flames(scale, alpha):
    """Shield: a crown of fire rising from behind the skull (roots hidden by the head), tallest over the top, leaning
    out at the temples; their tips lick past the top of the frame."""
    parts = []
    for i, cr in enumerate(A.get("crown", [])):
        ang = np.radians(cr["angle"])
        base = np.array(cr["base"]) + [0.0, 0.0, 0.6]
        out = np.array(cr["out"])
        length = (11.0 + 7.5 * np.cos(ang) ** 2 + 2.0 * ((i * 5) % 3) / 2) * scale
        width = (7.5 + 2.0 * np.cos(ang)) * scale
        direction = UP + out * 0.45 + [0.0, 0.0, -0.15]
        parts.append(fx.flame_cards(base, direction, UP, length, width, cards=3, alpha=alpha, u0=0.29 * i,
                                    roll=0.7 * i, bend=0.75, v_repeat=0.7, u_span=0.2))
    return parts


def effects(variant, first_person=False):
    """[(name, geometry, settings, textures, channels)]"""
    parts = []
    k = 0.65 if first_person else 1.0
    if ITEM == "shield":
        # eyes: a short flame licking up out of each pupil and a soft glow round it (the ember carries the look)
        outer, core, halos = eye_flames(1.7 * k, 0.95, up=UP)
        parts.append(("FireEyes", fx.merge(outer), flame_settings(2.0), fx_tex(variant), scroll(1.6, 2.0)))
        parts.append(("FireEyesCore", fx.merge(core), flame_settings(2.0), fx_tex(variant), scroll(1.1, 2.0)))
        parts.append(("FireEyesHalo", fx.merge(halos), flame_settings(0.85, 2.0) | dict(textureClampMode=0),
                      fx_tex(variant, "glow"), [(EMISSIVE_MULTIPLE, [(t, 0.85 * f) for t, f in FLICKER])]))
        # fire sheet over the panel, flowing upwards
        cav = (TL == LABEL["cavity"]) & TG & (N[T].mean(1)[:, 2] < -0.3)
        if cav.any():
            sheet = fx.overlay(V, T, N, cav, 0.14, lambda p: np.column_stack([p[:, 0] * 0.045 + 0.5, -p[:, 1] * 0.03]),
                               lambda p: np.clip(0.52 - p[:, 1] * 0.006, 0.25, 0.75) * (0.7 if first_person else 1.0))
            parts.append(("FirePanel", sheet, flame_settings(1.9, 1.5), fx_tex(variant), scroll(2.4, 1.9, u_speed=0.0)))
        # the crown of fire rising from behind the skull, over the top of the frame
        crown = crown_flames(0.45 if first_person else 1.0, 0.6 if first_person else 0.95)
        if crown:
            parts.append(("FireBlaze", fx.merge(crown), flame_settings(2.6, 2.0), fx_tex(variant, "blaze"),
                          scroll(1.4, 2.6)))
        # tongues of fire rising along the inside of the frame
        inner = np.array(A["panel"]["inner"])
        bx, by = A["panel"]["bend"]
        wisps = []
        picks = [p for p in inner if -26.0 < p[1] < 14.0]
        picks = picks[::max(1, len(picks) // 12)]
        for i, p in enumerate(picks):
            inward = -np.sign(p[0]) if abs(p[0]) > 1 else 0.0
            base = np.array([p[0] + inward * 3.0, p[1], A["panel"]["z"] - 1.4])
            base[2] += bx * base[0] ** 2 + by * base[1] ** 2
            length = (14.0 + 4.0 * ((i * 7) % 3) / 2) * (0.6 if first_person else 1.0)
            wisps.append(fx.flame_cards(base, [inward * 0.2, 1.0, -0.5], UP, length, 6.5, alpha=0.9,
                                        u0=0.13 * i, roll=0.4 * i, v_repeat=0.8, u_span=0.26))
        parts.append(("FireWisps", fx.merge(wisps), flame_settings(2.3), fx_tex(variant, "blaze"), scroll(1.8, 2.3)))
        gem = np.array(A["gem"])
        parts.append(("FireGemHalo", fx.halo(gem + [0, 0, -0.6], [0, 0, -1], 3.0, alpha=0.45),
                      flame_settings(0.85, 1.0) | dict(textureClampMode=0), fx_tex(variant, "glow"),
                      [(EMISSIVE_MULTIPLE, [(t, 0.85 * f) for t, f in FLICKER])]))
        if not first_person:
            emb = [fx.flame_cards([x, y, -14.0], [0, 1, -0.1], UP, 24.0, 9.0, cards=2, alpha=0.6, u0=0.2 * j,
                                  bend=0.2) for j, (x, y) in enumerate(((-6.0, 12.0), (6.0, 12.0), (-11.0, 2.0),
                                                                         (11.0, 2.0)))]
            parts.append(("FireEmbers", fx.merge(emb), flame_settings(2.0), fx_tex(variant, "embers"),
                          scroll(2.2, 2.0, flicker=False)))
    elif ITEM in ("sword", "axe"):
        outline = fx.polygon_field(np.array(A["blade_outline"]))
        lo, hi = np.array(A["blade_outline"]).min(0), np.array(A["blade_outline"]).max(0)
        sheets = []
        for zs in (1.0, -1.0):
            if ITEM == "sword":
                y0, y1 = 14.0, 77.0
                uvf = lambda p, zs=zs: np.column_stack([p[:, 0] * 0.07 + (0.5 if zs > 0 else 0.2), -p[:, 1] * 0.022])
                alf = lambda p: (np.clip((p[:, 1] - 13.0) / 6.0, 0, 1) * np.clip((81.0 - p[:, 1]) / 14.0, 0, 1) *
                                 np.clip(-outline(p[:, :2]) / 2.2, 0, 1) ** 0.7 * 0.65)
                sh = fx.sheet(outline, (lo[0], hi[0]), (y0, y1), zs * 0.95, [0, 0, zs], 0.45, uvf, alf, margin=0.25)
            else:
                uvf = lambda p, zs=zs: np.column_stack([p[:, 1] * 0.05 + (0.5 if zs > 0 else 0.2), p[:, 0] * 0.035])
                alf = lambda p: (np.clip((-p[:, 0] - 3.0) / 4.0, 0, 1) *
                                 np.clip(-outline(p[:, :2]) / 1.8, 0, 1) ** 0.6 * 0.6)
                sh = fx.sheet(outline, (lo[0], -2.5), (lo[1], hi[1]), zs * 1.25, [0, 0, zs], 0.4, uvf, alf, margin=0.2)
            sheets.append(sh)
        if first_person:
            sheets = [(v, t, uv, n, c * np.array([1, 1, 1, 0.6])) for v, t, uv, n, c in sheets if True]
        # flames licking along the blade: the tongues only (licks tile), so in daylight the steel shows between them
        # instead of a coloured haze
        parts.append(("FireBlade", fx.merge(sheets), flame_settings(2.0, 1.2), fx_tex(variant, "licks"), scroll(1.5, 2.0)))
        outer, core, halos = eye_flames(2.2 * k, 1.0, up=UP, start=1.3)
        parts.append(("FireEyes", fx.merge(outer + core), flame_settings(2.4), fx_tex(variant), scroll(1.3, 2.4)))
        gem = np.array(A["gem"])
        halos.append(fx.halo(gem, [0, 0, 1], 2.2, alpha=0.45))
        halos.append(fx.halo(gem, [0, 0, -1], 2.2, alpha=0.45))
        parts.append(("FireHalo", fx.merge(halos), flame_settings(0.95, 1.0) | dict(textureClampMode=0),
                      fx_tex(variant, "glow"), [(EMISSIVE_MULTIPLE, [(t, 0.95 * f) for t, f in FLICKER])]))
    elif ITEM == "mace":
        crown = []
        y = A["crown_y"]
        for j in range(6):
            a = j * np.pi / 3 + np.pi / 6 + np.pi
            d = np.array([np.cos(a), 0.0, np.sin(a)])
            base = np.array([0, y + 0.8, 0]) + d * 4.9
            crown.append(fx.flame_cards(base, d * 0.35 + UP, UP, 10.5 * k, 4.6, alpha=1.0, u0=0.17 * j, roll=0.5 * j))
        tip = np.array(A["spike_tip"])
        crown.append(fx.flame_cards(tip - [0, 3.5, 0], UP, UP, 8.5 * k, 3.8, alpha=1.0, u0=0.6))
        parts.append(("FireCrown", fx.merge(crown), flame_settings(2.5), fx_tex(variant), scroll(1.6, 2.5)))
        outer, core, halos = eye_flames(2.8 * k, 1.25, up=UP, start=2.0)
        parts.append(("FireEyes", fx.merge(outer + core), flame_settings(2.4), fx_tex(variant), scroll(1.3, 2.4)))
        gem = np.array(A["gem"])
        halos.append(fx.halo(gem, [0, 0, 1], 2.2, alpha=0.45))
        halos.append(fx.halo(gem, [0, 0, -1], 2.2, alpha=0.45))
        parts.append(("FireHalo", fx.merge(halos), flame_settings(0.95, 1.0) | dict(textureClampMode=0),
                      fx_tex(variant, "glow"), [(EMISSIVE_MULTIPLE, [(t, 0.95 * f) for t, f in FLICKER])]))
    return parts


# ------------------------------------------------------------------ write
def write(path, root_name, variant, first_person=False):
    nif = NifFile()
    nif.initialize("SKYRIMSE", path, root_type="BSFadeNode", root_name=root_name)
    root = nif.root
    root.flags = tmpl.root.flags
    lib.copy_root_extra_data(tmpl.root, nif, root, bsx_flags=tbsx | BSX_ANIMATED)
    counts = {}
    for kind, mask in groups.items():
        if not mask.any():
            continue
        sv, st, suv, sn = subset(mask)
        shape = lib.add_shape(nif, root, root_name + kind + ":0", sv, st, suv, sn, tshape.flags,
                              lighting_shader(kind, variant), textures(kind, variant))
        if kind == "Glow":
            lib.add_emissive_loop(nif, shape, GLOW_FLICKER)
        counts[kind or "Metal"] = int(mask.sum())
    allfx = []
    for name, geo, settings, texs, channels in effects(variant, first_person):
        shape = lib.add_effect_shape(nif, root, root_name + name, *geo, settings, texs)
        lib.add_effect_float_controllers(nif, shape, channels)
        counts[name] = len(geo[1])
        allfx.append(geo[0])
    info = lib.add_convex_collision(root, V, ctmpl.root.collision_object, cfg["mass"], calibration, 64)
    nif.save()
    pts = np.vstack([V] + allfx)
    return {"shapes": counts, "collision": info, "bounds": lib.bounds(pts), "mesh_bounds": lib.bounds(V)}


os.makedirs(OUT, exist_ok=True)
report = {"item": ITEM, "tris": len(T), "verts": len(V), "variants": {}}
for var in VARIANTS:
    name = "%s_%s.nif" % (ITEM, var)
    report["variants"][var] = {"nif": name, **write(os.path.join(OUT, name), cfg["root"], var)}
    if ITEM == "shield":
        fp = "1stperson%s_%s.nif" % (ITEM, var)
        report["variants"][var]["first_person"] = fp
        report["variants"][var]["first_person_info"] = write(os.path.join(OUT, fp), "1stPerson" + cfg["root"], var, True)
    print("NIF", ITEM, var, report["variants"][var]["shapes"], report["variants"][var]["bounds"]["obnd"])
with open(REPORT, "w") as fh:
    json.dump(report, fh, indent=1)
print("NIF DONE")

