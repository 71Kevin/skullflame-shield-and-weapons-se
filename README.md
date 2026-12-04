# Tinesh's Skullflame Arsenal for Skyrim SE/AE

An original Skyrim reinterpretation of the **Skullflame Shield** from World of Warcraft, with three new one-handed
weapons in the same style. Every item comes in three fires: **Crimson**, **Emerald** and **Azure**. Twelve items in all,
made at any forge without perks.

- **Skullflame Shield**: a heater shield of old gold with a crest gem, four riveted clamps holding dark horns and an
  angry skull with ember eyes bursting out of a panel of living fire, flames rising from behind it.
- **Skullflame Sword**: a broad double-edged blade with flame tongues near the hilt, a glowing rune channel, a skull
  guard with horn quillons and a gem pommel.
- **Skullflame War Axe**: a bearded crescent blade on a gilded collar with a skull on each face and a horn spur.
- **Skullflame Mace**: three skulls back to back under a crown of golden flames.

All the meshes, textures and effects are new: the models are built and textured by the scripts in this repository
(no assets from World of Warcraft or from other mods are used).

![The twelve items: Crimson, Emerald and Azure](docs/images/variants.jpg)

## Features

- **Three variants per item**, each with its own metal, gem, fire and effects:

  | Variant | Metal | Gem | Fire |
  |---|---|---|---|
  | Crimson | antique gold | ruby | red and orange |
  | Emerald | dark bronze with verdigris | emerald | fel green |
  | Azure | old silver | sapphire | blue |

  Hammered, tarnished and scratched metals, weathered bone and charred fire beds, calibrated on Skyrim's own gear
  (its brightness, reflections and highlights) so the items sit with it instead of standing out.
- **Living fire**: animated flames rising from the skulls' eyes, a crown of fire behind the shield's skull and a fire
  panel flowing under it, fire running along the blades and over the mace's crown, ember eyes, gems and runes. The
  flames are part of the meshes (no scripts, no performance cost beyond the meshes).
- **Enchantments that never run out** (no charge, no soul gems). Every effect is in the variant's own colour: the
  weapons' flames, their enchantment shimmer (as faint as the base game's), burning targets and the shield's burst of
  fire.
- **First-person models** for the shield, inventory markers, collision for dropped items.
- **8K, 4K and 2K** texture packages.
- ESL-flagged plugin, new records only, the only master is `Skyrim.esm`. Optional UBE 2.0 patch.

## Stats

| Item | Type | Armor / Damage | Weight | Value | Speed |
|---|---|---|---|---|---|
| Skullflame Shield | Heavy shield | 38 | 14 | 3200 | |
| Skullflame Sword | One-handed sword | 15 | 15 | 2600 | 1.0 |
| Skullflame War Axe | One-handed war axe | 16 | 17 | 2800 | 0.9 |
| Skullflame Mace | One-handed mace | 17 | 19 | 3000 | 0.8 |

### Enchantments

- **Shield**: Resist Fire 30%, Resist Magic 10%, and the two effects of the original item:
  - when struck in melee, a 15% chance to **steal 50 health** from the attacker;
  - when struck by anything, a 10% chance to **burst into fire**, burning enemies within 15 feet for 60 points.
  Short cooldowns; the burst never hurts the player, the player's followers or actors that are not hostile.
- **Sword**: 20 fire damage and absorbs 8 health per hit.
- **War Axe**: 20 fire damage and sets the target ablaze (4 points per second for 5 seconds).
- **Mace**: 20 fire damage; one blow in four staggers the target.

## Crafting

Any forge, no perk needed. Each variant has its own recipe; the gem chooses the fire:

| Recipe | Materials |
|---|---|
| Any Skullflame item (Crimson) | 2 Steel Ingots, 1 Leather Strips, 1 Bone Meal, 1 Flawed Ruby |
| Any Skullflame item (Emerald) | 2 Steel Ingots, 1 Leather Strips, 1 Bone Meal, 1 Flawed Emerald |
| Any Skullflame item (Azure) | 2 Steel Ingots, 1 Leather Strips, 1 Bone Meal, 1 Flawed Sapphire |

Tempering: 1 Steel Ingot at a workbench (shield) or grindstone (weapons), no perk needed.
Console: `help skullflame 4`, then `player.additem <ID> 1`.

## Requirements

- Skyrim Special Edition or Anniversary Edition (built on 1.6.1170). No SKSE, no DLC.
- Optional: UBE 2.0 for the UBE patch.

## Installation

Install **one** texture package (8K, 4K or 2K) with your mod manager and enable `[Tinesh] Skullflame Arsenal.esp`. With
UBE 2.0, also install the UBE patch and enable `[Tinesh] Skullflame Arsenal UBE patch.esp` after the main plugin
(without it, characters of the UBE races do not show the shield).

| File | Contents |
|---|---|
| `Skullflame Arsenal SE (8K) - <version>.7z` | Plugin, meshes, script and 8192 px textures (masks 4096 px) |
| `Skullflame Arsenal SE (4K) - <version>.7z` | The same with 4096 px textures (masks 2048 px) |
| `Skullflame Arsenal SE (2K) - <version>.7z` | The same with 2048 px textures (masks 1024 px) |
| `Skullflame Arsenal SE - UBE patch - <version>.7z` | Optional: `[Tinesh] Skullflame Arsenal UBE patch.esp` (masters: `Skyrim.esm`, `UBE_AllRace.esp`, the main plugin) |

Every archive holds the `Data` folder's contents (`meshes\Tinesh\Skullflame`, `textures\Tinesh\Skullflame`,
`Scripts\SkullflameWardScript.pex`, `Source\Scripts\SkullflameWardScript.psc`, the plugin and
`[Tinesh] Skullflame Arsenal_KID.ini`). The plugin is ESL-flagged and only adds records, so its place in the load order
does not matter; loading it last keeps the console codes of other light plugins unchanged.

## Compatibility

- New records only; no base game record is changed.
- The effect shaders, magic effects and recipes are copies of base game records with their own form IDs and their own
  palettes; the items' reflections use the base game's cubemaps (`ore_gold_e`, `bronze_e`, `ore_silver_e`,
  `ore_steel_e`).
- **Vibrant Weapons (Enchantment Art Extender)** adds orange flames to every weapon with a fire enchantment. These
  weapons carry their own fire, so `[Tinesh] Skullflame Arsenal_KID.ini` gives them Vibrant Weapons' opt-out keyword
  (`VWDisableFX`) through Keyword Item Distributor. Neither mod is required: without them the file does nothing.
- No True PBR textures: PG Patcher leaves these meshes on the base game's shaders.

## Building from source

The pipeline runs on Windows with Python 3 (NumPy, SciPy, OpenCV, scikit-image), Blender 4.5 with PyNifly, the .NET 9
SDK (Mutagen), DirectXTex texconv, 7-Zip and the Papyrus Compiler from the Creation Kit.

```powershell
.\build.ps1                      # models, bakes, textures, meshes, script, plugins and the packages in dist\
.\build.ps1 -Stages package -Install   # copy the 8K build into the Mod Organizer 2 mod folder (MO2 closed)
```

| Path | Contents |
|---|---|
| `tools/model_skull.py`, `model_shield.py`, `model_weapons.py` | Signed distance field models, meshed at high resolution |
| `tools/blade_lowpoly.py` | The blades' game meshes, built from their outlines (constrained triangulation) |
| `tools/bake_item.py` | Blender: game mesh, UVs and GPU bakes (normal, ambient occlusion, curvature, material labels) |
| `tools/make_textures.py`, `make_fx.py` | Texture painting from the bakes (procedural, per variant) and the effect textures |
| `tools/build_nifs.py` | NIF meshes: shaders, glow, animated flames, collision, inventory markers (PyNifly) |
| `tools/compress.py` | DDS sets (BC7/BC1) in 8K, 4K and 2K |
| `tools/check_package.py` | Offline validation of a package (meshes, textures, plugin paths, DDS headers, KID file) |
| `tools/dev/` | Look-development renders of the meshes and the built NIFs, skeleton and reference probes |
| `plugin/` | Plugin generator (C#, Mutagen) and the Keyword Item Distributor file |
| `scripts/` | Papyrus source of the shield's enchantment |
| `config/` | Bake settings per item |

## Credits and permissions

- **Blizzard Entertainment**: the design is inspired by the *Skullflame Shield* of World of Warcraft. No game data,
  model or texture from World of Warcraft is used; this is a fan reinterpretation.
- **Antoine Racicot**: his *Skullflame Shield - WoW fan art* was a visual reference for the shield's proportions
  (no part of it is used).
- **Bethesda Game Studios**: the base game's effect shaders, cubemaps and records the items are built on (referenced,
  not redistributed).
- **Tinesh**: models, textures, effects, plugin and scripts.

Everything in the packages was made for this mod: the meshes, textures and effect textures come out of the scripts
in this repository, the Papyrus script is original, and the plugin only adds records. The packages contain no
third-party assets and no tool code. The UBE patch only names the UBE 2.0 races (it ships no UBE files).

Tools used to build it, not distributed with the mod: Blender (GPL), PyNifly (GPL-3.0), Mutagen (GPL-3.0),
DirectXTex texconv (MIT), NumPy/SciPy/OpenCV/scikit-image (BSD-style), Triangle by Jonathan Shewchuk (free for
non-commercial use), 7-Zip (LGPL), the Papyrus Compiler from the Creation Kit.
