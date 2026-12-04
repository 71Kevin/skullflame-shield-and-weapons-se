Scriptname SkullflameWardScript extends ActiveMagicEffect
{Skullflame Shield. When the wearer is struck in melee, a chance to steal life from the attacker; when struck by
anything (melee, arrows, spells), a chance to burst into fire, burning the enemies nearby. Each proc has a short
cooldown; allies, non-hostile actors and brawls are left alone.}

Spell Property LeechSpell Auto
{Absorb Health cast from the wearer at the attacker.}
Spell Property NovaSpell Auto
{Fire damage round the wearer (self, area; the spell's conditions spare the player and the player's followers).}
EffectShader Property NovaBurstFX Auto
{The burst of fire played on the wearer.}
Faction Property DGIntimidateFaction Auto
{Brawls: no procs against a brawl opponent.}
Float Property LeechChance = 0.15 Auto
Float Property NovaChance = 0.10 Auto
Float Property LeechCooldown = 2.0 Auto
Float Property NovaCooldown = 4.0 Auto

Actor Wearer
Float LeechReady
Float NovaReady

Event OnEffectStart(Actor akTarget, Actor akCaster)
	Wearer = akTarget
	LeechReady = 0.0
	NovaReady = 0.0
EndEvent

Event OnEffectFinish(Actor akTarget, Actor akCaster)
	Wearer = None
EndEvent

Event OnHit(ObjectReference akAggressor, Form akSource, Projectile akProjectile, Bool abPowerAttack, Bool abSneakAttack, Bool abBashAttack, Bool abHitBlocked)
	Actor attacker = akAggressor as Actor
	If !attacker || !Wearer || attacker == Wearer || attacker.IsDead() || Wearer.IsDead()
		Return
	EndIf
	If attacker.IsInFaction(DGIntimidateFaction) || !attacker.IsHostileToActor(Wearer)
		Return
	EndIf
	Float now = Utility.GetCurrentRealTime()
	; melee: a weapon (or bare hands) without a projectile
	If !akProjectile && (akSource as Weapon) && now >= LeechReady
		If Utility.RandomFloat() < LeechChance
			LeechReady = now + LeechCooldown
			LeechSpell.Cast(Wearer, attacker)
		EndIf
	EndIf
	If now >= NovaReady && Utility.RandomFloat() < NovaChance
		NovaReady = now + NovaCooldown
		NovaBurstFX.Play(Wearer, 1.2)
		NovaSpell.Cast(Wearer, Wearer)
	EndIf
EndEvent
