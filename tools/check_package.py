"""Offline validation of a built package (the files a mod manager installs).

  python tools/check_package.py <package dir> [--strict]

Checks every NIF (root, BSXFlags animated, BSInvMarker, the Prn attach string per item type, collision, shapes with
under 65535 vertices, finite geometry, unit normals, UVs, the effect shapes' controllers), that every texture a NIF
uses is in the package or is a base-game cubemap, that every model and effect texture path in the plugins exists (the
effect shader records' paths relative to Textures\\, as the base game writes them), the DDS headers (format, size, full
mip chain) and that the Keyword Item Distributor file lists exactly the plugin's weapons. Prints PROBLEMS <n>; exit
code 1 when there are problems."""
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import mk_nif  # noqa: E402

root = sys.argv[1]
problems = []
VANILLA_CUBES = {r"textures\cubemaps\ore_gold_e.dds", r"textures\cubemaps\bronze_e.dds",
                 r"textures\cubemaps\ore_silver_e.dds", r"textures\cubemaps\ore_steel_e.dds"}
PRN = {"shield": "SHIELD", "1stpersonshield": "SHIELD", "sword": "WeaponSword", "axe": "WeaponAxe",
       "mace": "WeaponMace"}
DXGI = {98: "BC7_UNORM", 71: "BC1_UNORM", 28: "R8G8B8A8_UNORM", 87: "B8G8R8A8_UNORM"}


def bad(msg):
    problems.append(msg)
    print("  PROBLEM", msg)


def exists(rel):
    return os.path.isfile(os.path.join(root, rel))


def dds_info(path):
    raw = open(path, "rb").read(148)
    h, w = struct.unpack_from("<II", raw, 12)
    mips = struct.unpack_from("<I", raw, 28)[0]
    fourcc = raw[84:88]
    fmt = DXGI.get(struct.unpack_from("<I", raw, 128)[0], "?") if fourcc == b"DX10" else fourcc.decode("ascii", "replace")
    return w, h, mips, fmt


nifs = []
for dp, _, fs in os.walk(os.path.join(root, "meshes")):
    nifs += [os.path.join(dp, f) for f in fs if f.lower().endswith(".nif")]
used_textures = set()
for path in sorted(nifs):
    rel = os.path.relpath(path, root)
    name = os.path.basename(path).lower()
    kind = name.split("_")[0]
    nif = mk_nif.NifFile(path)
    extra = {ed.blockname: ed for ed in nif.root.extra_data()}
    bsx = int(extra["BSXFlags"].properties.integerData) if "BSXFlags" in extra else None
    prn = extra["NiStringExtraData"].string_data if "NiStringExtraData" in extra else None
    tris = sum(len(s.tris) for s in nif.shapes)
    print("%-40s shapes %2d tris %6d bsx %s prn %s inv %s coll %s" % (
        rel, len(nif.shapes), tris, hex(bsx) if bsx is not None else None, prn, "BSInvMarker" in extra,
        nif.root.collision_object.blockname if nif.root.collision_object else None))
    if bsx is None or not bsx & 1:
        bad("%s: BSXFlags missing or not animated" % rel)
    if prn != PRN.get(kind):
        bad("%s: Prn %s, expected %s" % (rel, prn, PRN.get(kind)))
    if "BSInvMarker" not in extra:
        bad("%s: no BSInvMarker" % rel)
    if nif.root.collision_object is None:
        bad("%s: no collision" % rel)
    for s in nif.shapes:
        v = np.array(s.verts, float)
        if len(v) >= 65535:
            bad("%s/%s: %d vertices" % (rel, s.name, len(v)))
        if not np.isfinite(v).all():
            bad("%s/%s: non-finite vertices" % (rel, s.name))
        if s.normals:
            n = np.linalg.norm(np.array(s.normals, float), axis=1)
            if np.abs(n - 1).max() > 0.02:
                bad("%s/%s: normals not unit (%.3f)" % (rel, s.name, np.abs(n - 1).max()))
        uv = np.array(s.uvs, float)
        if len(uv) and not np.isfinite(uv).all():
            bad("%s/%s: non-finite UVs" % (rel, s.name))
        for slot, tex in s.textures.items():
            if not tex:
                continue
            t = tex.lower().replace("/", "\\")
            used_textures.add(t)
            if not exists(t) and t not in VANILLA_CUBES:
                bad("%s/%s: texture %s missing" % (rel, s.name, tex))
        if s.shader.blockname == "BSEffectShaderProperty" and s.shader.controller is None:
            bad("%s/%s: effect shape without controller" % (rel, s.name))
        if s.shader.blockname == "BSLightingShaderProperty" and s.name.endswith("Glow:0") and s.shader.controller is None:
            bad("%s/%s: glow shape without controller" % (rel, s.name))

print()
for f in os.listdir(root):                 # the effect shader records' palettes count as used
    if f.lower().endswith(".esp"):
        for m in re.findall(rb"Tinesh\\Skullflame\\fx\\[A-Za-z0-9_]+\.dds", open(os.path.join(root, f), "rb").read()):
            used_textures.add("textures\\" + m.decode("ascii").lower())
for dp, _, fs in os.walk(os.path.join(root, "textures")):
    for f in sorted(fs):
        p = os.path.join(dp, f)
        w, h, mips, fmt = dds_info(p)
        full = int(np.log2(max(w, h))) + 1
        rel = os.path.relpath(p, root).lower()
        flag = "" if mips == full else "  (mips %d of %d)" % (mips, full)
        print("%-52s %5dx%-5d %-16s mips %2d%s%s" % (rel, w, h, fmt, mips, flag, "" if rel in used_textures else "  UNUSED"))
        if mips != full:
            bad("%s: incomplete mip chain" % rel)
        if rel not in used_textures and "\\fx\\" not in rel:
            bad("%s: not used by any mesh" % rel)

def weapon_ids(data):
    """Local form IDs of the WEAP records of a plugin (top-level group walk)."""
    pos = 24 + struct.unpack_from("<I", data, 4)[0]          # past the TES4 header record
    ids = []
    while pos < len(data):
        size, label = struct.unpack_from("<I4s", data, pos + 4)
        if label == b"WEAP":
            p = pos + 24
            while p < pos + size:
                rtype, rsize, _, fid = struct.unpack_from("<4sIII", data, p)
                if rtype == b"WEAP":
                    ids.append(fid & 0xFFF)
                p += 24 + rsize
        pos += size
    return ids


print()
plugin_weapons = None
for f in os.listdir(root):
    if f.lower().endswith(".esp"):
        data = open(os.path.join(root, f), "rb").read()
        models = sorted(set(m.decode("ascii").lower() for m in re.findall(rb"Tinesh\\Skullflame\\[A-Za-z0-9_]+\.nif", data)))
        texs = sorted(set(m.decode("ascii").lower() for m in re.findall(rb"Tinesh\\Skullflame\\fx\\[A-Za-z0-9_]+\.dds", data)))
        print("%s: %d models, %d effect textures referenced" % (f, len(models), len(texs)))
        for m in models:
            if not exists("meshes\\" + m):
                bad("%s: model %s missing" % (f, m))
        for t in texs:
            if not exists("textures\\" + t):
                bad("%s: texture %s missing" % (f, t))
        if re.search(rb"(?i)textures\\tinesh\\", data):
            bad("%s: an effect shader path starts with Textures\\ (the game reads them relative to Textures\\)" % f)
        if f.lower() == "[tinesh] skullflame arsenal.esp":
            plugin_weapons = sorted(weapon_ids(data))
kid = os.path.join(root, "[Tinesh] Skullflame Arsenal_KID.ini")
if not os.path.isfile(kid):
    bad("Keyword Item Distributor file missing")
else:
    lines = [ln.strip() for ln in open(kid, encoding="utf-8") if ln.strip() and not ln.lstrip().startswith(";")]
    listed = []
    for ln in lines:
        key, _, value = ln.partition("=")
        parts = value.strip().split("|")
        if key.strip() != "Keyword" or len(parts) < 3 or parts[0] != "VWDisableFX" or parts[1] != "Weapon":
            bad("KID: unexpected line %r" % ln)
            continue
        for entry in parts[2].split(","):
            fid, _, plugin = entry.partition("~")
            if plugin != "[Tinesh] Skullflame Arsenal.esp":
                bad("KID: %r is not one of this mod's forms" % entry)
            listed.append(int(fid, 16))
    print("KID: VWDisableFX on %d weapons %s; plugin weapons %s" % (len(listed), [hex(x) for x in sorted(listed)],
                                                                    [hex(x) for x in plugin_weapons or []]))
    if plugin_weapons is not None and sorted(listed) != plugin_weapons:
        bad("KID: the listed weapons differ from the plugin's")
print("PROBLEMS", len(problems))
sys.exit(1 if problems else 0)
