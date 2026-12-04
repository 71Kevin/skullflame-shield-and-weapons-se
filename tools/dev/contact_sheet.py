"""The README's contact sheet: every item NIF rendered (tools/dev/render_nif.py, Cycles), items in rows, variants in
columns.

  python tools/dev/contact_sheet.py <out.jpg> [--tile 640] [--blender <blender.exe>]

Reads out/data/meshes/Tinesh/Skullflame/<item>_<variant>.nif with the painter sources in cache/tex and cache/fx."""
import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ITEMS = [("shield", "threequarter"), ("sword", "front"), ("axe", "front"), ("mace", "front")]
VARIANTS = ["crimson", "emerald", "azure"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--blender", default=r"C:\Modding\_tools\blender\blender-4.5.10-windows-x64\blender.exe")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="skullflame_sheet_")
    rows = []
    for item, view in ITEMS:
        row = []
        for v in VARIANTS:
            nif = os.path.join(ROOT, "out", "data", "meshes", "Tinesh", "Skullflame", "%s_%s.nif" % (item, v))
            png = os.path.join(tmp, "%s_%s.png" % (item, v))
            subprocess.run([a.blender, "-b", "--factory-startup", "--python",
                            os.path.join(ROOT, "tools", "dev", "render_nif.py"), "--", nif,
                            os.path.join(ROOT, "cache", "tex"), os.path.join(ROOT, "cache", "fx"), png, "--views", view,
                            "--size", str(a.tile), "--res", "4096"], check=True, stdout=subprocess.DEVNULL)
            img = cv2.imread(png, cv2.IMREAD_UNCHANGED)
            rgb = img[..., :3].astype(np.float32)
            alpha = img[..., 3:4].astype(np.float32) / 255 if img.shape[2] == 4 else 1.0
            bg = np.array([38, 33, 32], np.float32)                    # BGR, the sheet's dark grey
            row.append((rgb * alpha + bg * (1 - alpha)).astype(np.uint8))
            print("rendered", item, v, flush=True)
        rows.append(np.concatenate(row, 1))
    sheet = np.concatenate(rows, 0)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", a.out, sheet.shape)


if __name__ == "__main__":
    main()
