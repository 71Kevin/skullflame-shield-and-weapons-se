// Generates "[Tinesh] Skullflame Arsenal.esp" (ESL-flagged, new records only, master Skyrim.esm) and the optional
// "[Tinesh] Skullflame Arsenal UBE patch.esp" (the shield's armor addon for the UBE 2.0 races).
// args: <Skyrim.esm> <UBE_AllRace.esp or "-"> <out dir> <meshes report dir> <version>
//
// Twelve items: the Skullflame Shield, Sword, War Axe and Mace in three variants (Crimson, Emerald, Azure). Every
// variant has its own effect shaders (its fire colour on the weapons, on struck targets and round the shield's wearer),
// magic effects, enchantments, forge recipe and tempering recipe, so each can be crafted and worn on its own.
using System.Drawing;
using System.Text.Json;
using Mutagen.Bethesda;
using Mutagen.Bethesda.Plugins;
using Mutagen.Bethesda.Plugins.Records;
using Mutagen.Bethesda.Skyrim;
using Noggog;

var skyrimPath = args[0];
var ubePath = args[1];
var outDir = args[2];
var reportDir = args[3];
var version = args[4];
const SkyrimRelease release = SkyrimRelease.SkyrimSE;

var modKey = ModKey.FromFileName("[Tinesh] Skullflame Arsenal.esp");
var patchKey = ModKey.FromFileName("[Tinesh] Skullflame Arsenal UBE patch.esp");
FormKey Mine(uint id) => new(modKey, id);
using var skyrim = SkyrimMod.CreateFromBinaryOverlay(skyrimPath, release);
T Find<T>(IEnumerable<T> records, string editorId) where T : IMajorRecordGetter =>
    records.FirstOrDefault(r => r.EditorID == editorId) ?? throw new InvalidOperationException($"{editorId} not found in Skyrim.esm");
IFormLinkGetter<IKeywordGetter> Kw(string editorId) => Find(skyrim.Keywords, editorId).ToLinkGetter();
FormKey Item(string editorId) =>
    skyrim.MiscItems.Cast<IMajorRecordGetter>().Concat(skyrim.Ingredients).Concat(skyrim.Ingestibles)
        .FirstOrDefault(r => r.EditorID == editorId)?.FormKey ?? throw new InvalidOperationException($"{editorId} not found");

ObjectBounds Bounds(string item, string variant)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(reportDir, item + ".json")));
    var o = doc.RootElement.GetProperty("variants").GetProperty(variant).GetProperty("bounds").GetProperty("obnd")
        .EnumerateArray().Select(e => (short)e.GetInt32()).ToArray();
    return new ObjectBounds { First = new P3Int16(o[0], o[1], o[2]), Second = new P3Int16(o[3], o[4], o[5]) };
}

SkyrimMod NewMod(ModKey key, string description)
{
    var m = new SkyrimMod(key, release);
    m.ModHeader.Flags |= SkyrimModHeader.HeaderFlag.Small;
    m.ModHeader.Stats.Version = 1.7f;     // form IDs 0x800+: loads on every SE/AE runtime
    m.ModHeader.Author = "Tinesh";
    m.ModHeader.Description = description;
    return m;
}

var mod = NewMod(modKey, $"Skullflame Arsenal {version}: the Skullflame Shield, Sword, War Axe and Mace, each in crimson, emerald and azure fire, crafted at any forge without perks.");
const string meshDir = @"Tinesh\Skullflame\";
const string fx = @"Tinesh\Skullflame\fx\";     // effect shader textures are relative to Textures\, like the base game's

var forge = Kw("CraftingSmithingForge");
var armorTable = Kw("CraftingSmithingArmorTable");
var wheel = Kw("CraftingSmithingSharpeningWheel");
var steel = Item("IngotSteel");
var strips = Item("LeatherStrips");
var boneMeal = Item("BoneMeal");
var noEnchanting = Kw("MagicDisallowEnchanting");
var brawl = Find(skyrim.Factions, "DGIntimidateFaction").FormKey;
var playerRef = new FormKey(ModKey.FromFileName("Skyrim.esm"), 0x000014);

// Edge: the rim glow of burning targets, as bright as the base game's (146, 65, 5) in the variant's hue
var variants = new[]
{
    new { Key = "crimson", Name = "Crimson", Gem = Item("GemRuby"), Edge = Color.FromArgb(0, 150, 50, 12) },
    new { Key = "emerald", Name = "Emerald", Gem = Item("GemEmerald"), Edge = Color.FromArgb(0, 40, 98, 26) },
    new { Key = "azure", Name = "Azure", Gem = Item("GemSapphire"), Edge = Color.FromArgb(0, 30, 76, 160) },
};

// ---------------------------------------------------------------- helpers
EffectShader Shader(uint id, string editorId, string src, Action<EffectShader> tweak)
{
    var s = Find(skyrim.EffectShaders, src).Duplicate(Mine(id));
    s.EditorID = editorId;
    s.FormVersion = 44;
    tweak(s);
    mod.EffectShaders.Add(s);
    return s;
}
MagicEffect Effect(string baseEffect, uint id, string editorId, string name, string description, Action<MagicEffect> tweak)
{
    var m = Find(skyrim.MagicEffects, baseEffect).Duplicate(Mine(id));
    m.EditorID = editorId;
    m.Name = name;
    m.Description = description;
    m.FormVersion = 44;
    tweak(m);
    mod.MagicEffects.Add(m);
    return m;
}
ConstructibleObject Recipe(uint id, string editorId, FormKey created, IFormLinkGetter<IKeywordGetter> bench, IEnumerable<(FormKey, int)> items)
{
    var c = new ConstructibleObject(Mine(id), release)
    {
        EditorID = editorId,
        CreatedObjectCount = 1,
        Items = new ExtendedList<ContainerEntry>(items.Select(i => new ContainerEntry
        {
            Item = new ContainerItem { Item = new FormLink<IItemGetter>(i.Item1), Count = i.Item2 },
        })),
    };
    c.CreatedObject.SetTo(created);
    c.WorkbenchKeyword.SetTo(bench.FormKey);
    mod.ConstructibleObjects.Add(c);
    return c;
}
ConditionFloat Cond(ConditionData data, CompareOperator op, float value, Condition.Flag flags = 0) =>
    new() { CompareOperator = op, ComparisonValue = value, Data = data, Flags = flags };
ConditionFloat Chance(float percent) => Cond(new GetRandomPercentConditionData(), CompareOperator.LessThan, percent);
ConditionFloat NotPlayer()
{
    var d = new GetIsReferenceConditionData();
    d.Target.Link.SetTo(playerRef);
    return Cond(d, CompareOperator.EqualTo, 0);
}
ConditionFloat HostileToPlayer()
{
    var d = new IsHostileToActorConditionData();
    d.TargetNpc.Link.SetTo(playerRef);
    return Cond(d, CompareOperator.EqualTo, 1);
}
void Keywords(ExtendedList<IFormLinkGetter<IKeywordGetter>> list)
{
    // no material keyword: the items are their own material (not Daedric); not enchantable, not disenchantable
    list.RemoveWhere(k => skyrim.Keywords.FirstOrDefault(x => x.FormKey == k.FormKey)?.EditorID?.Contains("Material") == true);
    if (!list.Any(k => k.FormKey == noEnchanting.FormKey)) list.Add(noEnchanting);
}

var weaponTypes = new[]
{
    new { Key = "sword", Name = "Sword", Template = "DaedricSword", Damage = (ushort)15, Weight = 15f, Value = 2600u, Speed = 1.0f, Crit = (ushort)7, Offset = 0x02u },
    new { Key = "axe", Name = "War Axe", Template = "DaedricWarAxe", Damage = (ushort)16, Weight = 17f, Value = 2800u, Speed = 0.9f, Crit = (ushort)8, Offset = 0x04u },
    new { Key = "mace", Name = "Mace", Template = "DaedricMace", Damage = (ushort)17, Weight = 19f, Value = 3000u, Speed = 0.8f, Crit = (ushort)8, Offset = 0x06u },
};
var shieldTemplate = Find(skyrim.Armors, "ArmorDaedricShield");
var shieldAddonTemplate = Find(skyrim.ArmorAddons, "DaedricShieldAA");
var shieldAddons = new List<ArmorAddon>();
var shields = new List<Armor>();

for (var vi = 0; vi < variants.Length; vi++)
{
    var v = variants[vi];
    var b = 0x800u + (uint)vi * 0x40u;
    // the variant's palettes, at the brightness and opacity of the base game's fire effects (tools/make_fx.py)
    var enchPalette = fx + $"ench_{v.Key}.dds";
    var burnPalette = fx + $"burn_{v.Key}.dds";
    var burstPalette = fx + $"burst_{v.Key}.dds";

    // ---- effect shaders: flames on struck targets, the shimmer of the enchanted weapons, the burst round the wearer
    var hitFx = Shader(b + 0x10, $"Skullflame{v.Name}HitFXS", "FireFXShader", s =>
    {
        s.MembranePaletteTexture = burnPalette;
        s.ParticlePaletteTexture = burstPalette;
        s.EdgeEffectColor = v.Edge;
    });
    var enchFx = Shader(b + 0x11, $"Skullflame{v.Name}EnchFXS", "EnchFireFXShader", s =>
    {
        // a faint shimmer like the base game's fire enchantment, no rim light: the weapons' own flames carry the fire
        s.MembranePaletteTexture = enchPalette;
        s.ParticlePaletteTexture = enchPalette;
        s.EdgeEffectColor = Color.FromArgb(0, 0, 0, 0);
        s.FillAlphaPulseFrequency = 0.12f;
    });
    var burstFx = Shader(b + 0x12, $"Skullflame{v.Name}NovaFXS", "FireFXShader", s =>
    {
        s.MembranePaletteTexture = burnPalette;
        s.ParticlePaletteTexture = burstPalette;
        s.EdgeEffectColor = v.Edge;
        s.ParticleFullBirthRatio = 140;
        s.ParticlePeristentCount = 90;
        s.AmbientSound.Clear();
    });

    // ---- weapon enchantments (no charge: the weapons carry no enchantment amount, like the Ebony Blade). Every visual
    //      is the variant's own: the base game's orange impact sets, the red absorb beam and the red absorb streams
    //      (its magicAbsorbFXScript: target and caster visual effects, a red screen flash) are left out.
    var brand = Effect("EnchFireDamageFFContact", b + 0x13, $"Skullflame{v.Name}BrandFFContact", "Skullflame",
        "Burns the target for <mag> points of fire damage.", m =>
        {
            m.EnchantShader.SetTo(enchFx);
            m.HitShader.SetTo(hitFx);
            m.ImpactData.Clear();
        });
    var leechWeapon = Effect("EnchAbsorbHealthFFContact", b + 0x14, $"Skullflame{v.Name}DrainFFContact", "Soul Drain",
        "Absorbs <mag> points of health.", m =>
        {
            m.EnchantShader.Clear();
            m.HitShader.SetTo(hitFx);
            m.Projectile.Clear();
            m.ImpactData.Clear();
            m.VirtualMachineAdapter = null;
        });
    var sear = Effect("EnchFireDamageFFContact", b + 0x15, $"Skullflame{v.Name}SearFFContact", "Searing",
        "The target burns for <mag> points per second for <dur> seconds.", m =>
        {
            m.EnchantShader.Clear();
            m.HitShader.SetTo(hitFx);
            m.ImpactData.Clear();
            m.Flags &= ~MagicEffect.Flag.NoDuration;
        });
    var stagger = new MagicEffect(Mine(b + 0x16), release)
    {
        EditorID = $"Skullflame{v.Name}SkullbreakerFFContact",
        Name = "Skullbreaker",
        Description = "One blow in four staggers the target.",
        Archetype = new MagicEffectArchetype { Type = MagicEffectArchetype.TypeEnum.Stagger, ActorValue = ActorValue.None },
        CastType = CastType.FireAndForget,
        TargetType = TargetType.Touch,
        Flags = MagicEffect.Flag.Hostile | MagicEffect.Flag.NoArea | MagicEffect.Flag.NoDuration | MagicEffect.Flag.NoMagnitude,
        MagicSkill = ActorValue.None,
        ResistValue = ActorValue.None,
        SecondActorValue = ActorValue.None,
        CastingSoundLevel = SoundLevel.Silent,
        DualCastScale = 1,
        FormVersion = 44,
    };
    stagger.HitShader.SetTo(hitFx);
    mod.MagicEffects.Add(stagger);

    ObjectEffect WeaponEnch(uint id, string type, params Effect[] effects)
    {
        var e = new ObjectEffect(Mine(id), release)
        {
            EditorID = $"Skullflame{v.Name}{type}Ench",
            Name = $"Skullflame ({v.Name})",
            EnchantType = ObjectEffect.EnchantTypeEnum.Enchantment,
            CastType = CastType.FireAndForget,
            TargetType = TargetType.Touch,
            Flags = ObjectEffect.Flag.NoAutoCalc,
            EnchantmentCost = 0,
            EnchantmentAmount = 0,
            FormVersion = 44,
            Effects = new ExtendedList<Effect>(effects),
        };
        mod.ObjectEffects.Add(e);
        return e;
    }
    Effect Eff(IFormLinkGetter<IMagicEffectGetter> m, float mag, int dur = 0, params Condition[] conds) => new()
    {
        BaseEffect = new FormLinkNullable<IMagicEffectGetter>(m.FormKey),
        Data = new EffectData { Magnitude = mag, Area = 0, Duration = dur },
        Conditions = new ExtendedList<Condition>(conds),
    };
    var enchSword = WeaponEnch(b + 0x17, "Sword", Eff(brand.ToLinkGetter(), 20), Eff(leechWeapon.ToLinkGetter(), 8));
    var enchAxe = WeaponEnch(b + 0x18, "Axe", Eff(brand.ToLinkGetter(), 20), Eff(sear.ToLinkGetter(), 4, 5));
    var enchMace = WeaponEnch(b + 0x19, "Mace", Eff(brand.ToLinkGetter(), 20), Eff(stagger.ToLinkGetter(), 0, 0, Chance(25)));
    var enchByType = new Dictionary<string, ObjectEffect> { ["sword"] = enchSword, ["axe"] = enchAxe, ["mace"] = enchMace };

    // ---- the shield's procs (the item tooltip of the original: struck in melee -> steal life from the attacker;
    //      struck by anything -> fire damage to everything round the wearer)
    var leech = Effect("EnchAbsorbHealthFFContact", b + 0x1A, $"Skullflame{v.Name}LeechTarget", "Skullflame Leech",
        "Steals <mag> points of health.", m =>
        {
            m.EnchantShader.Clear();
            m.HitShader.SetTo(hitFx);
            m.Projectile.Clear();
            m.ImpactData.Clear();
            m.VirtualMachineAdapter = null;
            m.TargetType = TargetType.TargetActor;
            m.CastType = CastType.FireAndForget;
            m.MagicSkill = ActorValue.None;
            m.MinimumSkillLevel = 0;
        });
    var leechSpell = new Spell(Mine(b + 0x1B), release)
    {
        EditorID = $"Skullflame{v.Name}LeechSpell",
        Name = "Skullflame Leech",
        Description = "",
        Type = SpellType.Spell,
        CastType = CastType.FireAndForget,
        TargetType = TargetType.TargetActor,
        Flags = SpellDataFlag.ManualCostCalc | SpellDataFlag.NoAbsorbOrReflect,
        BaseCost = 0,
        FormVersion = 44,
    };
    leechSpell.EquipmentType.SetTo(Find(skyrim.EquipTypes, "EitherHand").FormKey);
    leechSpell.Effects.Add(Eff(leech.ToLinkGetter(), 50));
    mod.Spells.Add(leechSpell);

    var nova = Effect("FireDamageFFSelfArea100", b + 0x1C, $"Skullflame{v.Name}NovaSelfArea", "Skullflame Nova",
        "Fire bursts from the shield, burning enemies nearby for <mag> points.", m =>
        {
            m.HitShader.SetTo(hitFx);
            m.EnchantShader.Clear();
            m.Explosion.Clear();     // the base game's Fire Storm explosion is orange and 100 feet wide
            m.CastingArt.Clear();    // ... and so are its hand flames, casting light and impacts: the burst round the
            m.CastingLight.Clear();  //     wearer is the variant's own effect shader (NovaBurstFX, played by the script)
            m.ImpactData.Clear();
            m.MagicSkill = ActorValue.None;
            m.MinimumSkillLevel = 0;
            m.Keywords?.RemoveWhere(k => skyrim.Keywords.FirstOrDefault(x => x.FormKey == k.FormKey)?.EditorID is "RitualSpellEffect");
        });
    var novaSpell = new Spell(Mine(b + 0x1D), release)
    {
        EditorID = $"Skullflame{v.Name}NovaSpell",
        Name = "Skullflame Nova",
        Description = "",
        Type = SpellType.Spell,
        CastType = CastType.FireAndForget,
        TargetType = TargetType.Self,
        Flags = SpellDataFlag.ManualCostCalc | SpellDataFlag.NoAbsorbOrReflect | SpellDataFlag.AreaEffectIgnoresLOS,
        BaseCost = 0,
        FormVersion = 44,
    };
    novaSpell.EquipmentType.SetTo(Find(skyrim.EquipTypes, "EitherHand").FormKey);
    // 15 feet round the wearer; never the player, never the player's followers, only actors hostile to the player
    // (no crimes in towns; when a follower wears the shield the same rules keep its friends safe)
    var novaEffect = Eff(nova.ToLinkGetter(), 60, 0, NotPlayer(),
        Cond(new GetPlayerTeammateConditionData(), CompareOperator.EqualTo, 0), HostileToPlayer());
    novaEffect.Data!.Area = 15;
    novaSpell.Effects.Add(novaEffect);
    mod.Spells.Add(novaSpell);

    var ward = new MagicEffect(Mine(b + 0x1E), release)
    {
        EditorID = $"Skullflame{v.Name}WardScript",
        Name = "Skullflame",
        Description = "When struck in melee, 15% chance to steal 50 health from the attacker. When struck, 10% chance to burst into fire, burning nearby enemies for 60 points.",
        Archetype = new MagicEffectArchetype { Type = MagicEffectArchetype.TypeEnum.Script, ActorValue = ActorValue.None },
        CastType = CastType.ConstantEffect,
        TargetType = TargetType.Self,
        Flags = MagicEffect.Flag.NoDuration | MagicEffect.Flag.NoMagnitude | MagicEffect.Flag.NoArea,
        BaseCost = 20,
        MagicSkill = ActorValue.None,
        ResistValue = ActorValue.None,
        SecondActorValue = ActorValue.None,
        CastingSoundLevel = SoundLevel.Silent,
        DualCastScale = 1,
        FormVersion = 44,
        VirtualMachineAdapter = new VirtualMachineAdapter
        {
            Scripts =
            {
                new ScriptEntry
                {
                    Name = "SkullflameWardScript",
                    Flags = ScriptEntry.Flag.Local,
                    Properties =
                    {
                        new ScriptObjectProperty { Name = "LeechSpell", Flags = ScriptProperty.Flag.Edited, Object = leechSpell.ToLink<ISkyrimMajorRecordGetter>() },
                        new ScriptObjectProperty { Name = "NovaSpell", Flags = ScriptProperty.Flag.Edited, Object = novaSpell.ToLink<ISkyrimMajorRecordGetter>() },
                        new ScriptObjectProperty { Name = "NovaBurstFX", Flags = ScriptProperty.Flag.Edited, Object = burstFx.ToLink<ISkyrimMajorRecordGetter>() },
                        new ScriptObjectProperty { Name = "DGIntimidateFaction", Flags = ScriptProperty.Flag.Edited, Object = new FormLink<ISkyrimMajorRecordGetter>(brawl) },
                    },
                },
            },
        },
    };
    ward.MenuDisplayObject.SetTo(Find(skyrim.MagicEffects, "EnchFireDamageFFContact").MenuDisplayObject.FormKeyNullable);
    mod.MagicEffects.Add(ward);
    var shieldEnch = new ObjectEffect(Mine(b + 0x1F), release)
    {
        EditorID = $"Skullflame{v.Name}ShieldEnch",
        Name = $"Skullflame ({v.Name})",
        EnchantType = ObjectEffect.EnchantTypeEnum.Enchantment,
        CastType = CastType.ConstantEffect,
        TargetType = TargetType.Self,
        Flags = ObjectEffect.Flag.NoAutoCalc,
        EnchantmentCost = 0,
        EnchantmentAmount = 0,
        FormVersion = 44,
        Effects = new ExtendedList<Effect>
        {
            Eff(Find(skyrim.MagicEffects, "EnchResistFireConstantSelf").ToLinkGetter(), 30),
            Eff(Find(skyrim.MagicEffects, "EnchResistMagicConstantSelf").ToLinkGetter(), 10),
            Eff(ward.ToLinkGetter(), 0),
        },
    };
    mod.ObjectEffects.Add(shieldEnch);

    // ---- shield
    var nif = meshDir + $"shield_{v.Key}.nif";
    var addon = shieldAddonTemplate.Duplicate(Mine(b + 0x01));
    addon.EditorID = $"Skullflame{v.Name}ShieldAA";
    addon.FormVersion = 44;
    addon.WorldModel = new GenderedItem<Model?>(new Model { File = nif }, new Model { File = nif });
    addon.FirstPersonModel = new GenderedItem<Model?>(new Model { File = meshDir + $"1stpersonshield_{v.Key}.nif" },
                                                     new Model { File = meshDir + $"1stpersonshield_{v.Key}.nif" });
    mod.ArmorAddons.Add(addon);
    shieldAddons.Add(addon);
    var shield = shieldTemplate.Duplicate(Mine(b + 0x00));
    shield.EditorID = $"Skullflame{v.Name}Shield";
    shield.FormVersion = 44;
    shield.Name = $"Skullflame Shield ({v.Name})";
    shield.ObjectBounds = Bounds("shield", v.Key);
    shield.WorldModel = new GenderedItem<ArmorModel?>(new ArmorModel { Model = new Model { File = nif } },
                                                      new ArmorModel { Model = new Model { File = nif } });
    shield.ArmorRating = 38;
    shield.Weight = 14;
    shield.Value = 3200;
    shield.ObjectEffect.SetTo(shieldEnch);
    shield.Armature.Clear();
    shield.Armature.Add(addon.ToLink());
    shield.TemplateArmor.Clear();
    shield.Description = null;
    Keywords(shield.Keywords!);
    mod.Armors.Add(shield);
    shields.Add(shield);
    Recipe(b + 0x08, $"RecipeSkullflame{v.Name}Shield", shield.FormKey, forge, new[] { (steel, 2), (strips, 1), (boneMeal, 1), (v.Gem, 1) });
    Recipe(b + 0x0C, $"TemperSkullflame{v.Name}Shield", shield.FormKey, armorTable, new[] { (steel, 1) });

    // ---- weapons
    var k = 0u;
    foreach (var w in weaponTypes)
    {
        var template = Find(skyrim.Weapons, w.Template);
        var wnif = meshDir + $"{w.Key}_{v.Key}.nif";
        var bounds = Bounds(w.Key, v.Key);
        var firstPerson = skyrim.Statics.First(s => s.FormKey == template.FirstPersonModel.FormKey).Duplicate(Mine(b + w.Offset + 1));
        firstPerson.EditorID = $"1stPersonSkullflame{v.Name}{w.Name.Replace(" ", "")}";
        firstPerson.FormVersion = 44;
        firstPerson.Model = new Model { File = wnif };
        firstPerson.ObjectBounds = bounds;
        mod.Statics.Add(firstPerson);
        var weapon = template.Duplicate(Mine(b + w.Offset));
        weapon.EditorID = $"Skullflame{v.Name}{w.Name.Replace(" ", "")}";
        weapon.FormVersion = 44;
        weapon.Name = $"Skullflame {w.Name} ({v.Name})";
        weapon.Model = new Model { File = wnif };
        weapon.ObjectBounds = bounds;
        weapon.FirstPersonModel.SetTo(firstPerson.FormKey);
        weapon.BasicStats = new WeaponBasicStats { Damage = w.Damage, Weight = w.Weight, Value = w.Value };
        weapon.Critical!.Damage = w.Crit;
        weapon.Data!.Speed = w.Speed;
        weapon.ObjectEffect.SetTo(enchByType[w.Key]);
        weapon.EnchantmentAmount = null;
        weapon.Template.Clear();
        weapon.Description = null;
        Keywords(weapon.Keywords!);
        mod.Weapons.Add(weapon);
        Recipe(b + 0x09 + k, $"RecipeSkullflame{v.Name}{w.Name.Replace(" ", "")}", weapon.FormKey, forge, new[] { (steel, 2), (strips, 1), (boneMeal, 1), (v.Gem, 1) });
        Recipe(b + 0x0D + k, $"TemperSkullflame{v.Name}{w.Name.Replace(" ", "")}", weapon.FormKey, wheel, new[] { (steel, 1) });
        k++;
    }
}

mod.ModHeader.Stats.NextFormID = 0x8C0;
Directory.CreateDirectory(outDir);
var outPath = Path.Combine(outDir, modKey.FileName);
mod.BeginWrite.ToPath(outPath).WithNoLoadOrder().Write();
Console.WriteLine($"WROTE {outPath} ({new FileInfo(outPath).Length} bytes)");
var written = new List<string> { outPath };

// ---------------------------------------------------------------- Keyword Item Distributor: Vibrant Weapons opt-out
// Vibrant Weapons (an Enchantment Art Extender configuration) gives every weapon whose enchantment carries the fire
// keyword its own orange flames; these weapons bring their own fire in their variant's colour. VWDisableFX is Vibrant
// Weapons' opt-out keyword, found by its editor ID at runtime: no master, and without those mods the line does nothing.
var kidPath = Path.Combine(outDir, Path.GetFileNameWithoutExtension(modKey.FileName) + "_KID.ini");
var kidWeapons = string.Join(",", mod.Weapons.Select(w => $"0x{w.FormKey.ID:X3}~{modKey.FileName}"));
File.WriteAllText(kidPath,
    "; Skullflame Arsenal: the weapons carry their own fire, in the colour of their variant. This keeps Vibrant Weapons\r\n" +
    "; (Enchantment Art Extender) from adding its orange flames to them. Needs Keyword Item Distributor; harmless without.\r\n" +
    $"Keyword = VWDisableFX|Weapon|{kidWeapons}\r\n", new System.Text.UTF8Encoding(false));
Console.WriteLine($"WROTE {kidPath} ({mod.Weapons.Count} weapons)");

// ---------------------------------------------------------------- UBE patch (optional)
if (ubePath != "-" && File.Exists(ubePath))
{
    using var ube = SkyrimMod.CreateFromBinaryOverlay(ubePath, release);
    var ubeRaces = ube.Races.Where(r => r.FormKey.ModKey == ube.ModKey && r.EditorID != null && r.EditorID.StartsWith("00UBE_"))
        .OrderBy(r => r.FormKey.ID).ToList();
    if (ubeRaces.Count == 0) throw new InvalidOperationException("no UBE races");
    var patch = NewMod(patchKey, $"Skullflame Arsenal {version} UBE patch: the Skullflame Shields on the UBE 2.0 races (load after the Skullflame Arsenal plugin).");
    for (var i = 0; i < shields.Count; i++)
    {
        var aa = shieldAddons[i].DeepCopy();
        var ubeAddon = new ArmorAddon(new FormKey(patchKey, 0x800u + (uint)i), release)
        {
            EditorID = shieldAddons[i].EditorID + "_UBE",
            BodyTemplate = aa.BodyTemplate,
            Priority = aa.Priority,
            WeightSliderEnabled = aa.WeightSliderEnabled,
            WorldModel = aa.WorldModel,
            FirstPersonModel = aa.FirstPersonModel,
            FormVersion = 44,
        };
        ubeAddon.Race.SetTo(ubeRaces[0].FormKey);
        foreach (var r in ubeRaces.Skip(1)) ubeAddon.AdditionalRaces.Add(r.ToLinkGetter());
        patch.ArmorAddons.Add(ubeAddon);
        var over = shields[i].DeepCopy();
        over.Armature.Clear();
        over.Armature.Add(ubeAddon.ToLink());
        over.Armature.Add(shieldAddons[i].ToLink());
        patch.Armors.Add(over);
    }
    patch.ModHeader.Stats.NextFormID = 0x810;
    var patchPath = Path.Combine(outDir, patchKey.FileName);
    patch.BeginWrite.ToPath(patchPath).WithNoLoadOrder().Write();
    Console.WriteLine($"WROTE {patchPath} ({new FileInfo(patchPath).Length} bytes, {ubeRaces.Count} UBE races)");
    written.Add(patchPath);
}

// ---------------------------------------------------------------- read back
foreach (var path in written)
{
    using var back = SkyrimMod.CreateFromBinaryOverlay(path, release);
    Console.WriteLine($"HEADER {Path.GetFileName(path)} ESL={back.ModHeader.Flags.HasFlag(SkyrimModHeader.HeaderFlag.Small)} version={back.ModHeader.Stats.Version} next={back.ModHeader.Stats.NextFormID:X} records={back.ModHeader.Stats.NumRecords} masters={string.Join(",", back.ModHeader.MasterReferences.Select(m => m.Master.FileName))} author='{back.ModHeader.Author}'");
    foreach (var a in back.Armors)
        Console.WriteLine($"  ARMO {a.FormKey.ID:X3} {a.EditorID}: '{a.Name?.String}' type={a.BodyTemplate?.ArmorType} slots={a.BodyTemplate?.FirstPersonFlags} AR={a.ArmorRating} W={a.Weight} V={a.Value} ench={a.ObjectEffect.FormKey.ID:X3} model={a.WorldModel?.Male?.Model?.File} addons={string.Join("+", a.Armature.Select(x => x.FormKey.ToString()))} kw={string.Join(",", a.Keywords!.Select(x => skyrim.Keywords.FirstOrDefault(y => y.FormKey == x.FormKey)?.EditorID ?? x.FormKey.ToString()))}");
    foreach (var aa in back.ArmorAddons)
        Console.WriteLine($"  ARMA {aa.FormKey.ID:X3} {aa.EditorID}: race={aa.Race.FormKey} +{aa.AdditionalRaces.Count} model={aa.WorldModel?.Male?.File} 1st={aa.FirstPersonModel?.Male?.File}");
    foreach (var w in back.Weapons)
        Console.WriteLine($"  WEAP {w.FormKey.ID:X3} {w.EditorID}: '{w.Name?.String}' anim={w.Data?.AnimationType} dmg={w.BasicStats?.Damage} W={w.BasicStats?.Weight} V={w.BasicStats?.Value} speed={w.Data?.Speed} crit={w.Critical?.Damage} ench={w.ObjectEffect.FormKey.ID:X3} charge={(w.EnchantmentAmount?.ToString() ?? "none")} model={w.Model?.File} 1st={w.FirstPersonModel.FormKey.ID:X3} kw={string.Join(",", w.Keywords!.Select(x => skyrim.Keywords.FirstOrDefault(y => y.FormKey == x.FormKey)?.EditorID ?? x.FormKey.ToString()))}");
    foreach (var c in back.ConstructibleObjects)
        Console.WriteLine($"  COBJ {c.FormKey.ID:X3} {c.EditorID}: creates={c.CreatedObject.FormKey.ID:X3} bench={c.WorkbenchKeyword.FormKey.ID:X6} items={string.Join("+", c.Items!.Select(i => $"{i.Item.Count}x{i.Item.Item.FormKey.ID:X6}"))} conditions={c.Conditions.Count}");
    foreach (var e in back.ObjectEffects)
        Console.WriteLine($"  ENCH {e.FormKey.ID:X3} {e.EditorID}: type={e.CastType}/{e.TargetType} cost={e.EnchantmentCost} effects={string.Join(", ", e.Effects.Select(x => $"{x.BaseEffect.FormKey.ID:X}={x.Data?.Magnitude}/{x.Data?.Duration}s/{x.Data?.Area}ft c{x.Conditions.Count}"))}");
    foreach (var sp in back.Spells)
        Console.WriteLine($"  SPEL {sp.FormKey.ID:X3} {sp.EditorID}: {sp.CastType}/{sp.TargetType} {string.Join(", ", sp.Effects.Select(x => $"{x.BaseEffect.FormKey.ID:X}={x.Data?.Magnitude} area={x.Data?.Area} conds={x.Conditions.Count}"))}");
    foreach (var m in back.MagicEffects)
        Console.WriteLine($"  MGEF {m.FormKey.ID:X3} {m.EditorID}: '{m.Name?.String}' {m.Archetype.Type} {m.CastType}/{m.TargetType} flags={m.Flags} hit={m.HitShader.FormKey.ID:X3} ench={m.EnchantShader.FormKey.ID:X3} expl={m.Explosion.FormKeyNullable} scripts={m.VirtualMachineAdapter?.Scripts.Count ?? 0}");
    foreach (var s in back.EffectShaders)
        Console.WriteLine($"  EFSH {s.FormKey.ID:X3} {s.EditorID}: membrane={s.MembranePaletteTexture} particles={s.ParticlePaletteTexture} edge={s.EdgeEffectColor}");
}



