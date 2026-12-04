"""Prints what matters about reference / built NIFs: root, node tree with transforms, extra data (BSXFlags,
BSInvMarker), shapes (bounds in root space, skin bones, shader type/flags, textures, alpha), collision.
  python tools/dev/inspect_nif.py <nif> [<nif> ...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import mk_nif  # noqa: E402


def mat(node):
    try:
        return mk_nif.xf_to_mat(node.transform)
    except Exception:
        return np.eye(4)


def walk(node, parent_m, depth, out):
    m = parent_m @ mat(node)
    t = node.transform
    out.append("   " + "  " * depth + "%s '%s' t=(%.2f %.2f %.2f) s=%.3f" % (
        node.blockname, node.name, t.translation[0], t.translation[1], t.translation[2], t.scale))
    for ch in getattr(node, "children", []) or []:
        walk(ch, m, depth + 1, out)


for path in sys.argv[1:]:
    nif = mk_nif.NifFile(path)
    root = nif.root
    print("==", os.path.basename(path), "| root", root.blockname, repr(root.name), "flags", hex(root.flags))
    for ed in root.extra_data():
        p = getattr(ed, "properties", None)
        if ed.blockname == "BSXFlags":
            print("   BSXFlags", hex(int(p.integerData)))
        elif ed.blockname == "BSInvMarker":
            print("   BSInvMarker '%s' rot=(%d %d %d) zoom=%.3f" % (ed.name, p.rot0, p.rot1, p.rot2, p.zoom))
        else:
            print("   extra", ed.blockname, getattr(ed, "name", ""), getattr(ed, "string_data", ""))
    lines = []
    walk(root, np.eye(4), 0, lines)
    print("\n".join(lines[:40]))
    allv = []
    for s in nif.shapes:
        v = np.array(s.verts, dtype=float)
        m = mk_nif.xf_to_mat(s.transform)
        par = s.parent
        while par is not None and par.id != root.id:
            m = mat(par) @ m
            par = par.parent
        vw = (np.c_[v, np.ones(len(v))] @ m.T)[:, :3] if len(v) else v
        if len(vw):
            allv.append(vw)
        sh = s.shader
        sp = sh.properties
        tex = {k: x for k, x in s.textures.items() if x}
        bones = list(s.bone_names) if getattr(s, "bone_names", None) else []
        print("   SHAPE %-28s %s v=%5d t=%5d bones=%s" % (repr(s.name), s.blockname, len(v), len(s.tris), bones[:4]))
        if len(vw):
            print("      bounds min=%s max=%s" % (np.round(vw.min(0), 2), np.round(vw.max(0), 2)))
        print("      shader %s type=%s f1=%s f2=%s glow=%s envscale=%.2f spec=%.2f gloss=%.1f emis=%s x%.2f" % (
            sh.blockname, getattr(sp, "Shader_Type", "?"), hex(int(getattr(sp, "Shader_Flags_1", 0))),
            hex(int(getattr(sp, "Shader_Flags_2", 0))), "", getattr(sp, "Env_Map_Scale", 0),
            getattr(sp, "Spec_Str", 0), getattr(sp, "Glossiness", 0),
            [round(c, 2) for c in getattr(sp, "Emissive_Color", [])], getattr(sp, "Emissive_Mult", 0)))
        print("      textures", tex)
        if s.has_alpha_property:
            print("      alpha flags", hex(s.alpha_property.properties.flags), "thr", s.alpha_property.properties.threshold)
    if allv:
        a = np.vstack(allv)
        print("   ALL bounds min=%s max=%s size=%s" % (np.round(a.min(0), 2), np.round(a.max(0), 2),
                                                     np.round(a.max(0) - a.min(0), 2)))
    co = root.collision_object
    if co is not None:
        body = co.body
        print("   COLLISION", co.blockname, "flags", hex(co.flags), "body", body.blockname if body else None,
              "shape", body.shape.blockname if body and body.shape else None,
              "mass %.2f" % body.properties.mass if body else "")
        if body is not None:
            bp = body.properties
            print("      layer", getattr(bp, "collisionFilter_layer", "?"), "motion", getattr(bp, "motionSystem", "?"),
                  "quality", getattr(bp, "qualityType", "?"), "friction %.2f restit %.2f" % (bp.friction, bp.restitution))
