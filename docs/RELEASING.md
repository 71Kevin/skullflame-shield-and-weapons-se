# Releasing

1. **Version.** Add a section to `CHANGELOG.md` and pass the version to the build: `.\build.ps1 -Version <x.y>` (the
   plugin header's description, `fomod\info.xml` in the archive and the archive name take it).
2. **Build.** Everything (`.\build.ps1`) or the changed stages (see the stage list in `build.ps1`). The release
   archive lands in `dist\` as `Skullflame Shield and Weapons - <version>.7z`.
3. **Check the archive.**
   - `7z t` passes.
   - It holds `fomod\` (`info.xml`, `ModuleConfig.xml`, `images\`), `00 Core` (the plugin, the KID file, `meshes`,
     `Scripts`, `Source`), `01 Textures 8K`, `01 Textures 4K`, `01 Textures 2K` and `02 UBE Patch`.
   - Every texture choice passes the package check (`00 Core` + one texture folder = `out\package\<set>`):

     ```powershell
     python tools\check_package.py out\package\8K      # must end with PROBLEMS 0
     python tools\check_package.py out\package\4K
     python tools\check_package.py out\package\2K
     ```

   - `fomod\ModuleConfig.xml` validates against the FOMOD 5.0 schema (`ModConfig5.0.xsd`).
   - Install the archive in Mod Organizer 2 (with and without UBE 2.0) and check the installer's choices.
4. **Test in game** (new save and an existing one): crafting at a forge and tempering, the three variants of each
   item in first and third person, the inventory preview, the enchantments (shield procs, weapon effects), the fire
   effects in each variant's colour (on the weapons, on struck targets, the shield's burst; with Vibrant Weapons
   installed: none of its orange flames on these weapons), the look in daylight and in a dark interior, and the shield
   on a UBE character with the UBE patch.
   For a lighting check without the game: `tools\dev\render_nif.py ... --light outdoor` (midday sun and sky).
5. **Nexus Mods.** Main file: the release archive. Requirements: none (optional: UBE 2.0 for the patch). Category:
   Weapons and Armour. Description: `docs/NEXUS.md`; credits: the README's last section. Images: in-game screenshots
   of the three variants, no text or watermark on the cover.
6. **GitHub.** Push `main`, tag `v<x.y>`, attach the archive to the release, then add the Nexus Mods page to the
   README and the repository's website field.
