# Releasing

1. Set the version in `CHANGELOG.md` and pass it to the build: `.\build.ps1 -Version <x.y>` (the plugin header's
   description and the package names take it).
2. Build everything (`.\build.ps1`) or the changed stages (see the stage list in `build.ps1`).
3. Validate every package:

   ```powershell
   python tools\check_package.py out\package\8K      # must end with PROBLEMS 0
   python tools\check_package.py out\package\4K
   python tools\check_package.py out\package\2K
   ```

   After a change in the look, refresh the README's contact sheet:
   `python tools\dev\contact_sheet.py docs\images\variants.jpg` (Cycles renders of the twelve NIFs).
4. Test in game (new save and an existing one): crafting at a forge and tempering, the three variants of each item
   in first and third person, the inventory preview, the enchantments (shield procs, weapon effects), the fire
   effects in each variant's colour (on the weapons, on struck targets, the shield's burst; with Vibrant Weapons
   installed: none of its orange flames on these weapons), the look in daylight and in a dark interior, and the shield
   on a UBE character with the UBE patch.
   For a lighting check without the game: `tools\dev\render_nif.py ... --light outdoor` (midday sun and sky).
5. Upload to Nexus Mods:
   - Main files: the 8K, 4K and 2K packages (the same plugin, meshes and script; only the textures differ).
   - Optional file: the UBE patch.
   - Requirements: none (optional: UBE 2.0 for the patch). Category: Weapons and Armour.
   - Description: `docs/NEXUS.md`. Credits and permissions: the README's last section.
   - Images: in-game screenshots of the three variants (no text or watermark on the cover).
6. GitHub: push `main`, tag `v<x.y>` and attach the same archives to the release.
