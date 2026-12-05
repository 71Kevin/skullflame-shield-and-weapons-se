<#
.SYNOPSIS
    Builds Tinesh's Skullflame Shield and Weapons (Skyrim SE/AE): models, bakes, textures, meshes, script, plugins and
    the release archive.

.DESCRIPTION
    Stages (all by default, in this order; -Stages picks a subset):
      refs      the base game's Daedric shield, sword, war axe and mace meshes (templates for the attach node, the
                inventory marker and the collision settings), read from the game's BSA archives (cache\refs\)
      models    signed-distance-field models -> high-resolution meshes (cache\<item>_hi.npz, anchors)
      bake      Blender: decimated game mesh, UVs, GPU bakes (cache\<item>\)
      textures  painted 8192 px texture sources for the three variants (cache\tex\<item>\)
      fx        effect textures: flame tile, embers, glow, palettes (cache\fx\)
      nifs      Blender + PyNifly: the item NIFs (out\data\meshes\Tinesh\Skullflame\)
      script    Papyrus: SkullflameWardScript.pex (header without user/computer names)
      plugin    Mutagen: "[Tinesh] Skullflame Arsenal.esp" + the UBE patch, and the Keyword Item Distributor file
                that keeps Vibrant Weapons' flames off the weapons ("[Tinesh] Skullflame Arsenal_KID.ini")
      compress  BC7/BC1 DDS sets 8K, 4K and 2K (out\textures\<set>\)
      package   out\package\<set>\ (the Data folder of each texture set) and the release archive
                dist\Skullflame Shield and Weapons - <version>.7z: a FOMOD installer with the shared files, the 8K,
                4K and 2K texture sets and the optional UBE patch (fomod\)
    -Install copies the -InstallSet build into the Mod Organizer 2 mod folder (MO2 must be closed).

.EXAMPLE
    .\build.ps1                                   # everything
    .\build.ps1 -Stages nifs,plugin,package       # after a change in the effects or the records
    .\build.ps1 -Stages package -Install          # install the 8K build
#>
param(
    [string] $Version = "1.0",
    [string[]] $Stages = @("refs", "models", "bake", "textures", "fx", "nifs", "script", "plugin", "compress", "package"),
    [string[]] $Items = @("shield", "sword", "axe", "mace"),
    [string] $Blender = "C:\Modding\_tools\blender\blender-4.5.10-windows-x64\blender.exe",
    [string] $SevenZip = "C:\Modding\_tools\7z\7z.exe",
    [string] $DotNet = "C:\Modding\_tools\dotnet\dotnet.exe",
    [string] $Game = "C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition",
    [string] $SkyrimEsm = "C:\Modding\TrueNorth\Stock Game\Data\Skyrim.esm",
    [string] $UbeEsp = "C:\Modding\TrueNorth\mods\[NoDelete] UBE 2.0 - Ultimate Body Enhancer\UBE_AllRace.esp",
    [string] $PapyrusSources = "C:\Modding\_staging\papyrus_vanilla\Source\Scripts",
    [string] $ModFolder = "C:\Modding\TrueNorth\mods\[NoDelete] Tinesh - Skullflame Arsenal",
    [ValidateSet("8K", "4K", "2K")] [string] $InstallSet = "8K",
    [switch] $Install
)
$ErrorActionPreference = "Continue"     # native tools write progress to stderr
$here = $PSScriptRoot
$cache = Join-Path $here "cache"
$out = Join-Path $here "out"
$data = Join-Path $out "data"
$dist = Join-Path $here "dist"
$env:DOTNET_ROOT = Split-Path $DotNet
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
function Step($name) { Write-Host "`n=== $name" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" } }
New-Item -ItemType Directory -Force $cache, $data | Out-Null
$gameData = Split-Path $SkyrimEsm

if ($Stages -contains "refs") {
    Step "refs"
    $refs = Join-Path $cache "refs"
    python "$here\tools\lib\bsa_get.py" "$gameData\Skyrim - Meshes0.bsa" $refs "meshes\armor\daedric\daedricshield.nif"
    Check "refs (Meshes0)"
    python "$here\tools\lib\bsa_get.py" "$gameData\Skyrim - Meshes1.bsa" $refs "meshes\weapons\daedric\daedricsword.nif" `
        "meshes\weapons\daedric\daedricwaraxe.nif" "meshes\weapons\daedric\daedricmace.nif"
    Check "refs (Meshes1)"
}

if ($Stages -contains "models") {
    Step "models"
    foreach ($it in $Items) {
        if ($it -eq "shield") { python "$here\tools\model_shield.py" "$cache\shield_hi.npz" "$cache\shield_anchors.json" --step 0.085 }
        else { python "$here\tools\model_weapons.py" $it "$cache\${it}_hi.npz" "$cache\${it}_anchors.json" --step 0.045 }
        Check "model $it"
        if ($it -in @("sword", "axe")) {
            # the game mesh: the body without its blade (decimated) + the blade built from its outline
            python "$here\tools\model_weapons.py" $it "$cache\${it}_body_hi.npz" "$cache\${it}_body_anchors.json" --step 0.045 --exclude steel,rune
            Check "body $it"
            python "$here\tools\blade_lowpoly.py" $it "$cache\${it}_blade_lo.npz" --step $(if ($it -eq "sword") { 0.75 } else { 0.65 })
            Check "blade $it"
        }
    }
}
if ($Stages -contains "bake") {
    Step "bake"
    foreach ($it in $Items) {
        & $Blender -b --factory-startup --python "$here\tools\bake_item.py" -- "$here\config\bake_$it.json" | Select-String "BAKE"
        if (-not (Test-Path "$cache\$it\game.npz")) { throw "bake $it failed" }
    }
}
if ($Stages -contains "textures") {
    Step "textures"
    foreach ($it in $Items) {
        python "$here\tools\make_textures.py" $it "$cache\$it" "$cache\${it}_anchors.json" "$cache\tex\$it" --hi "$cache\${it}_hi.npz"
        Check "textures $it"
    }
}
if ($Stages -contains "fx") {
    Step "fx"
    python "$here\tools\make_fx.py" "$cache\fx"; Check "fx"
}
if ($Stages -contains "nifs") {
    Step "nifs"
    $meshes = Join-Path $data "meshes\Tinesh\Skullflame"
    New-Item -ItemType Directory -Force $meshes, "$cache\reports" | Out-Null
    foreach ($it in $Items) {
        & $Blender -b --factory-startup --python "$here\tools\build_nifs.py" -- $it "$cache\$it\game.npz" "$cache\${it}_anchors.json" "$cache\refs" $meshes "$cache\reports\$it.json" | Select-String "NIF"
        if (-not (Test-Path "$cache\reports\$it.json")) { throw "nifs $it failed" }
    }
}
if ($Stages -contains "script") {
    Step "script"
    $compiler = Join-Path $Game "Papyrus Compiler\PapyrusCompiler.exe"
    New-Item -ItemType Directory -Force "$data\Scripts", "$data\Source\Scripts" | Out-Null
    if (-not (Test-Path "$PapyrusSources\Actor.psc")) {
        # the base game's script sources ship zipped with the Creation Kit (Data\Scripts.zip)
        & $SevenZip x -y "-o$(Split-Path (Split-Path $PapyrusSources))" (Join-Path $Game "Data\Scripts.zip") | Out-Null
        Check "Scripts.zip"
    }
    & $compiler "$here\scripts\SkullflameWardScript.psc" -f="$PapyrusSources\TESV_Papyrus_Flags.flg" -i="$here\scripts;$PapyrusSources" -o="$data\Scripts" -op -q
    Check "Papyrus"
    python "$here\tools\lib\pex_anonymize.py" "$data\Scripts\SkullflameWardScript.pex"
    Copy-Item "$here\scripts\SkullflameWardScript.psc" "$data\Source\Scripts\" -Force
}
if ($Stages -contains "plugin") {
    Step "plugin"
    & $DotNet run -c Release --project "$here\plugin" -- $SkyrimEsm $UbeEsp "$out\plugins" "$cache\reports" $Version
    Check "plugin"
}
if ($Stages -contains "compress") {
    Step "compress"
    python "$here\tools\compress.py" "$cache\tex" "$cache\fx" "$out\textures" --sets "8K,4K,2K" --items ($Items -join ","); Check "compress"
}
if ($Stages -contains "package") {
    Step "package"
    New-Item -ItemType Directory -Force $dist | Out-Null
    $shared = "[Tinesh] Skullflame Arsenal.esp", "[Tinesh] Skullflame Arsenal_KID.ini"
    $ubePatch = "[Tinesh] Skullflame Arsenal UBE patch.esp"
    # one Data folder per texture set: what a mod manager installs (check_package.py and -Install read these)
    foreach ($set in "8K", "4K", "2K") {
        $stage = Join-Path $out "package\$set"
        if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
        New-Item -ItemType Directory -Force $stage | Out-Null
        Copy-Item -Recurse "$data\*" $stage
        Copy-Item -Recurse "$out\textures\$set\textures" $stage
        foreach ($f in $shared) {
            Copy-Item -LiteralPath "$out\plugins\$f" -Destination $stage
            if (-not (Test-Path -LiteralPath "$stage\$f")) { throw "$f missing from the $set package" }
        }
    }
    # the release archive: a FOMOD installer with the shared files, the three texture sets and the UBE patch
    $fomod = Join-Path $out "package\fomod"
    if (Test-Path $fomod) { Remove-Item -Recurse -Force $fomod }
    $core = Join-Path $fomod "00 Core"
    New-Item -ItemType Directory -Force $core | Out-Null
    Copy-Item -Recurse "$data\*" $core
    foreach ($f in $shared) { Copy-Item -LiteralPath "$out\plugins\$f" -Destination $core }
    foreach ($set in "8K", "4K", "2K") {
        $t = Join-Path $fomod "01 Textures $set"
        New-Item -ItemType Directory -Force $t | Out-Null
        Copy-Item -Recurse "$out\textures\$set\textures" $t
    }
    $ube = Join-Path $fomod "02 UBE Patch"
    New-Item -ItemType Directory -Force $ube | Out-Null
    Copy-Item -LiteralPath "$out\plugins\$ubePatch" -Destination $ube
    if (-not (Test-Path -LiteralPath "$ube\$ubePatch")) { throw "UBE patch missing from the package" }
    Copy-Item -Recurse "$here\fomod" $fomod
    $info = Join-Path $fomod "fomod\info.xml"
    $xml = [IO.File]::ReadAllText($info) -replace '<Version MachineVersion="[^"]*">[^<]*</Version>', "<Version MachineVersion=`"$Version`">$Version</Version>"
    [IO.File]::WriteAllText($info, $xml, (New-Object Text.UTF8Encoding $false))
    $pkg = Join-Path $dist "Skullflame Shield and Weapons - $Version.7z"
    if (Test-Path -LiteralPath $pkg) { Remove-Item -LiteralPath $pkg }
    & $SevenZip a -t7z -mx=9 $pkg "$fomod\*" | Out-Null; Check "7z"
    "{0}  {1:N1} MB" -f $pkg, ((Get-Item -LiteralPath $pkg).Length / 1MB)
}
if ($Install) {
    Step "install $InstallSet"
    if (Get-Process ModOrganizer -ErrorAction SilentlyContinue) { throw "Close Mod Organizer 2 before installing." }
    $stage = Join-Path $out "package\$InstallSet"
    if (-not (Test-Path $stage)) { throw "Run the package stage first." }
    New-Item -ItemType Directory -Force -Path $ModFolder | Out-Null
    Get-ChildItem -LiteralPath $ModFolder | Where-Object { $_.Name -ne "meta.ini" } | Remove-Item -Recurse -Force
    Get-ChildItem -LiteralPath $stage | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $ModFolder -Recurse -Force }
    Copy-Item -LiteralPath "$out\plugins\[Tinesh] Skullflame Arsenal UBE patch.esp" -Destination $ModFolder -Force
    $meta = Join-Path $ModFolder "meta.ini"
    if (-not (Test-Path -LiteralPath $meta)) {
        [IO.File]::WriteAllText($meta, "[General]`r`ngameName=SkyrimSE`r`nmodid=0`r`nversion=$Version`r`ncategory=`"`"`r`ncomments=Skullflame Arsenal $Version ($InstallSet)`r`n[installedFiles]`r`nsize=0`r`n",
            (New-Object Text.UTF8Encoding $false))
    }
    Write-Host "Installed $InstallSet to $ModFolder"
}
