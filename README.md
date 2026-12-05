# Tinesh's Skullflame Shield and Weapons for Skyrim SE/AE

An original reimagining of the **Skullflame Shield** from World of Warcraft Classic for Skyrim, with a sword, a war axe
and a mace inspired by the same theme. Every model, texture and effect was made from scratch for this mod; it is not a
conversion or an extraction of World of Warcraft files.

![The Skullflame Shield in Crimson, Emerald and Azure](docs/images/skullflame-shields.jpg)

**[Download the latest release](https://github.com/71Kevin/skullflame-shield-and-weapons-se/releases/latest)** · Also on
[Nexus Mods](https://www.nexusmods.com/skyrimspecialedition/mods/201983)

## Equipment

| Item | Type | Armor / Damage | Enchantment |
|---|---|---|---|
| Skullflame Shield | Heavy shield | 38 | Resist Fire 30%, Resist Magic 10%. When struck in melee, 15% chance to steal 50 health; when struck, 10% chance to burst into fire (60 damage to enemies within 15 feet) |
| Skullflame Sword | One-handed sword | 15 | 20 fire damage, absorbs 8 health |
| Skullflame War Axe | One-handed war axe | 16 | 20 fire damage, sets the target ablaze (4 per second for 5 seconds) |
| Skullflame Mace | One-handed mace | 17 | 20 fire damage, one blow in four staggers |

## Variants

Each item comes in three fires, twelve items in all. The gem in the recipe chooses the variant.

| Variant | Metal | Gem | Fire |
|---|---|---|---|
| Crimson | Antique gold | Ruby | Red |
| Emerald | Dark bronze with verdigris | Emerald | Green |
| Azure | Old silver | Sapphire | Blue |

## Features

- **Original models and textures**: an angry skull with ember eyes bursting out of a panel of living fire, a gilded
  frame with a crest gem and dark horns; weathered metal and bone calibrated on Skyrim's own gear.
- **Living fire**: animated flames in the meshes (the shield's crown and panel, the blades, the mace's crown), all in
  the variant's colour, like the enchantment shimmer, burning targets and the shield's burst.
- **Enchantments that never run out**: no charge, no soul gems. The shield's burst never hurts the player, followers
  or actors that are not hostile.
- **Any forge, no perk**: 2 Steel Ingots, 1 Leather Strips, 1 Bone Meal and a Ruby, Emerald or Sapphire (not the
  flawless ones). Tempering: 1 Steel Ingot.
- **First-person shield models**, inventory previews and collision for dropped items.
- **2K, 4K or 8K textures**, chosen in the installer.
- **ESL-flagged plugin** with new records only; the only master is `Skyrim.esm`. Optional UBE 2.0 patch.

## Installation

Skyrim Special Edition or Anniversary Edition (built on 1.6.1170); no SKSE, no DLC.

Install the archive with Mod Organizer 2 or Vortex. The installer asks for the texture size and offers the UBE 2.0
patch when `UBE_AllRace.esp` is installed. Enable `[Tinesh] Skullflame Arsenal.esp`, and with UBE 2.0
`[Tinesh] Skullflame Arsenal UBE patch.esp` after it. Console: `help skullflame 4`, then `player.additem <ID> 1`.

The archive includes a Keyword Item Distributor file that keeps the orange flames of *Vibrant Weapons (Enchantment
Art Extender)* off these weapons; without those mods it does nothing.

## Building from source

Windows, Python 3 (NumPy, SciPy, OpenCV, scikit-image), Blender 4.5 with PyNifly, the .NET 9 SDK (Mutagen), DirectXTex
texconv, 7-Zip and the Papyrus Compiler from the Creation Kit. `.\build.ps1` builds everything into `dist\`; see the
stage list at the top of the script and [docs/RELEASING.md](docs/RELEASING.md).

| Path | Contents |
|---|---|
| `tools/` | Signed-distance-field models, Blender bakes, texture painting, NIF export, DDS compression, package check |
| `plugin/` | Plugin generator (C#, Mutagen) and the Keyword Item Distributor file |
| `scripts/` | Papyrus source of the shield's enchantment |
| `config/` | Bake settings per item |
| `fomod/` | Installer configuration |

## Credits

- **Tinesh**: design, models, textures, effects, plugin and script.
- **Blizzard Entertainment**: the original *Skullflame Shield* of World of Warcraft, which inspired this design. No
  game data, model or texture from World of Warcraft is used.
- **Antoine Racicot**: his *Skullflame Shield* fan art was a visual reference; no part of it is used.
- **Bethesda Game Studios**: the base game records and cubemaps the items build on (referenced, not included).
- Tools, not distributed with the mod: Blender, PyNifly, Mutagen, DirectXTex, NumPy, SciPy, OpenCV, scikit-image,
  Triangle (Jonathan Shewchuk), 7-Zip and the Papyrus Compiler.

## Support My Work

If you enjoy my mods and want to support future projects, you can buy me a coffee on Ko-fi:
[**Support me on Ko-fi**](https://ko-fi.com/tinesh)
