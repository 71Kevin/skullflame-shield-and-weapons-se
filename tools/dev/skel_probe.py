"""Where the hand and forearm sit in the frame of an attach node (SHIELD, WeaponSword, ...) in a skeleton's bind pose.
  python tools/dev/skel_probe.py <skeleton.nif> <attach node> [<node> ...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import mk_nif  # noqa: E402

path, attach = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or ["NPC L Hand [LHnd]", "NPC L Forearm [LLar]", "NPC L UpperArm [LUar]", "NPC L Finger20 [LF20]",
                         "NPC R Hand [RHnd]", "NPC R Forearm [RLar]", "NPC R Finger20 [RF20]"]
nif = mk_nif.NifFile(path)
nodes = nif.nodes


def world(node):
    m = mk_nif.xf_to_mat(node.transform)
    p = node.parent
    while p is not None:
        m = mk_nif.xf_to_mat(p.transform) @ m
        p = p.parent
    return m


a = nodes[attach]
A = world(a)
Ainv = np.linalg.inv(A)
print("attach", attach, "parent", a.parent.name if a.parent else None)
print("  local translation", np.round([a.transform.translation[k] for k in range(3)], 2))
print("  world pos", np.round(A[:3, 3], 2), "world axes (cols x,y,z):")
print(np.round(A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0), 3))
for n in names:
    if n not in nodes:
        print("  (missing)", n)
        continue
    W = world(nodes[n])
    local = Ainv @ W
    print("  %-26s in %s frame: pos %s  x-axis %s" % (n, attach, np.round(local[:3, 3], 2),
                                                     np.round(local[:3, 0] / np.linalg.norm(local[:3, 0]), 2)))
