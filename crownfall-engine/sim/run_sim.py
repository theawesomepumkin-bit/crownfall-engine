#!/usr/bin/env python3
"""Crownfall v2.0 Monte Carlo balance simulator.

Loads data/cards.json, plays complete 8-round games of Crownfall (rulebook_v2.md)
with heuristic AI agents, and writes a Markdown balance report.

The agents score each decision on these factors:
  * VP: printed VP, synergy tiers, objective progress, policy VP, gold-to-VP conversion
  * Instability risk: how far each faction is over Crown Authority, disaster thresholds, collapse risk
  * Chain discounts: free or cheaper Policies, and drafting the buildings that unlock them
  * Sabotage targets: hitting the score leader where a plant causes the most tokens or disasters

Usage:
    python sim/run_sim.py                      # 2,500 games each for 3/4/5 players
    python sim/run_sim.py --games 200 --seed 7 # quick run
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDS_PATH = ROOT / "data" / "cards.json"
REPORT_PATH = ROOT / "reports" / "balance_v2.md"

ROUNDS = 8
FACTIONS = ("crown", "church", "merchants", "army")
NONCROWN = ("church", "merchants", "army")
METRIC_FACTION = {"church_influence": "church", "merchant_influence": "merchants", "army_influence": "army"}
TIER_VP = (0, 0, 2, 6, 12)

# Asset ids with special effects
PALACE, CHANCERY, TAXBUREAU, HIGHCOURT, MINT, SECRETPOLICE, MONUMENT = (
    "crown_asset_01_royal_palace", "crown_asset_02_imperial_chancery", "crown_asset_03_taxation_bureau",
    "crown_asset_04_crown_high_court", "crown_asset_05_royal_mint", "crown_asset_06_secret_police_hq",
    "crown_asset_07_dynastic_monument")
GRANDMOSQUE, WAQF, SHRINE, TRIBUNAL = (
    "church_asset_02_grand_friday_mosque_cathedral", "church_asset_04_charitable_waqf_abbey",
    "church_asset_05_pilgrimage_shrine", "church_asset_06_morality_tribunal")
CARAVAN, BANK, GUILDHALL = (
    "merchant_asset_01_caravanserai_trade_post", "merchant_asset_04_merchant_banking_house",
    "merchant_asset_05_spice_and_silk_guildhall")
GARRISON, BARRACKS, PRAETORIAN, ARSENAL, ACADEMY = (
    "army_asset_01_frontier_garrison", "army_asset_02_conscript_barracks", "army_asset_04_elite_praetorian_guard",
    "army_asset_05_naval_arsenal", "army_asset_06_imperial_war_academy")

OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
       ">": lambda a, b: a > b, "<": lambda a, b: a < b}

MILITARY_POLICIES = {3, 6, 11}      # Policies carrying a Military tag
SCIENCE_REQ_POLICIES = {9}          # Policies whose prerequisite requires Science tags

# --------------------------------------------------------------------------------------
# Card model
# --------------------------------------------------------------------------------------


class Card:
    __slots__ = ("id", "kind", "num", "name", "faction", "auth", "inf", "income", "tags", "vp",
                 "conds", "cost", "chain_ids", "chain_cost", "targets", "decoy", "auth_mod", "dtype",
                 "succession", "dnum")

    def __init__(self, **kw):
        for s in self.__slots__:
            setattr(self, s, kw.get(s))


def _conds(spec):
    return tuple((c["metric"], OPS[c["operator"]], c["value"]) for c in spec["conditions"])


def load_cards(path: Path = CARDS_PATH):
    data = json.loads(path.read_text(encoding="utf-8"))
    sets = {s["id"]: s["cards"] for s in data["sets"]}
    out = {"governments": sets["governments"], "traits": sets["traits"], "objectives": sets["secret_objectives"],
           "faction": {}, "policy": [], "sabotage": [], "diplomacy": [], "events": []}
    for sid, fac in (("crown_deck", "crown"), ("church_deck", "church"), ("merchant_deck", "merchants"),
                     ("army_deck", "army")):
        assets, disasters = [], []
        for c in sets[sid]:
            if c["card_type"] == "faction_asset":
                card = Card(id=c["id"], kind="asset", name=c["name"], faction=fac, auth=c["authority"],
                            inf=c["influence"], income=c["income"], tags=tuple(c["tags"]), vp=c["vp"])
                assets += [card] * c["copies"]
            else:
                dnum = int(c["id"].split("_")[2])
                card = Card(id=c["id"], kind="disaster", name=c["name"], faction=fac, conds=_conds(c["threshold"]),
                            dnum=dnum)
                disasters += [card] * c["copies"]
        out["faction"][fac] = (assets, disasters)
    for c in sets["policy_deck"]:
        ch = c["cost"]["chain_discount"]
        card = Card(id=c["id"], kind="policy", num=c["number"], name=c["name"], conds=_conds(c["threshold"]),
                    cost=c["cost"]["gold"], chain_ids=frozenset(ch["building_ids"]),
                    chain_cost=ch["discounted_cost_gold"], tags=tuple(c["tags"]), vp=c["vp"])
        out["policy"] += [card] * c["copies"]
    for c in sets["sabotage_deck"]:
        card = Card(id=c["id"], kind="sabotage", num=c["number"], name=c["name"],
                    targets=tuple(c["valid_target_factions"]), decoy=c["is_decoy"], inf=c["influence"],
                    auth_mod=c["authority_modifier"])
        out["sabotage"] += [card] * c["copies"]
    for c in sets["diplomacy_deck"]:
        card = Card(id=c["id"], kind="diplomacy", num=c["number"], name=c["name"], dtype=c["diplomacy_type"],
                    cost=c["cost"]["gold"], tags=tuple(c["tags"]), vp=c["vp"])
        out["diplomacy"] += [card] * c["copies"]
    for c in sets["global_event_deck"]:
        out["events"].append(Card(id=c["id"], kind="event", num=c["number"], name=c["name"],
                                  succession=c["is_succession"]))
    return out


class Deck:
    """Shared deck that reshuffles its discard pile when empty."""

    def __init__(self, cards, rng):
        self.cards = list(cards)
        self.discard = []
        self.rng = rng
        rng.shuffle(self.cards)

    def draw(self):
        if not self.cards:
            if not self.discard:
                return None
            self.cards, self.discard = self.discard, []
            self.rng.shuffle(self.cards)
        return self.cards.pop()


class FactionDeck:
    """Faction deck: 7 guaranteed assets on top, then 15 assets + 6 disasters shuffled. Top = end of list."""

    def __init__(self, assets, disasters, rng):
        a = list(assets)
        rng.shuffle(a)
        rest = a[7:] + list(disasters)
        rng.shuffle(rest)
        self.cards = rest + a[:7]
        self.safe = 7
        self.rng = rng

    def draw(self):
        if not self.cards:
            return None
        self.safe = max(0, self.safe - 1)
        return self.cards.pop()

    def shuffle_in(self, card):
        pos = self.rng.randint(0, len(self.cards))
        self.cards.insert(pos, card)
        depth = len(self.cards) - 1 - pos
        if depth < self.safe:
            self.safe = depth


# --------------------------------------------------------------------------------------
# Player state
# --------------------------------------------------------------------------------------


class Player:
    def __init__(self, idx, gov, trait, obj):
        self.idx = idx
        self.gov = gov
        self.gnum = gov["number"]
        self.cat = gov["regime_category"]
        self.side = "A"
        self.junta = False
        self.trait = trait["number"]
        self.trait_name = trait["name"]
        self.obj = obj["number"]
        self.obj_name = obj["name"]
        self.cols = {f: [] for f in FACTIONS}
        self.sabo = []              # [card, faction, owner_idx, expires_round_or_None]
        self.gold = 6
        self.instab = 0
        self.collapses = 0
        self.collapse_rounds = []
        self.policies = []
        self.base_tags = Counter()  # trait/diplomacy/event tags (count as "in your Base")
        self.policy_tags = Counter()  # "Any" tag picks
        self.vp_tokens = 0
        self.auth_bonus = 0
        self.inf_bonus = {"church": 0, "merchants": 0, "army": 0}
        self.hand = []
        self.sab_hand = []
        self.marks = set()
        self.church_disaster = False
        self.purge = False
        self.merchant_zero_until = 0
        self.no_crown_round = 0
        self.embargo_round = 0
        self.skip_income_round = 0
        self.temp_inf_round = 0
        self.martial_round = 0
        self.temp_auth = (0, 0)     # (round, amount) Divine Mandate
        self.treaties = []          # [type, partner, until_round]
        self.mercantile = 0
        self.divine_right = False
        self.conscription = False
        self.printing = 0
        self.evolved = False
        self.evolved_round = None
        self.arch_faction = None
        self.arch_round = 0
        self.disasters = Counter()

    # ---- identity helpers ----
    def side_data(self):
        return self.gov["side_a"] if self.side == "A" else self.gov["side_b"]

    def ability(self, gnum, side):
        return self.gnum == gnum and self.side == side and not self.junta

    @property
    def synarchy(self):
        return self.ability(4, "B")

    # ---- core stats ----
    def authority(self, rnd):
        a = (2 if self.junta else self.side_data()["base_authority"]) + self.auth_bonus
        extra = 1 if self.ability(3, "B") else 0
        for c in self.cols["crown"]:
            a += c.auth + extra
        for c in self.cols["army"]:
            if c.id == PRAETORIAN:
                a += 1
        for s in self.sabo:
            a += s[0].auth_mod
        if self.temp_auth[0] == rnd:
            a += self.temp_auth[1]
        return a

    def inf(self, f, rnd):
        v = self.inf_bonus[f]
        for c in self.cols[f]:
            v += c.inf
        red = 1 if self.ability(3, "B") else 0
        for s in self.sabo:
            if s[1] == f:
                v += max(0, s[0].inf - red)
        if self.temp_inf_round == rnd:
            v += 1
        return v

    def counts(self):
        """Synergy building counts per faction (Monument also counts for Church)."""
        mon = sum(1 for c in self.cols["crown"] if c.id == MONUMENT)
        cnt = {"crown": len(self.cols["crown"]), "church": len(self.cols["church"]) + mon,
               "merchants": len(self.cols["merchants"]), "army": len(self.cols["army"])}
        if self.synarchy:
            comb = cnt["church"] + cnt["army"]
            cnt["church"] = cnt["army"] = comb
        return cnt

    def eff_count(self, f, cnt=None):
        cnt = cnt or self.counts()
        n = cnt[f]
        if self.arch_faction == f and n == 2:
            return 3
        return n

    def t3(self, f, cnt=None):
        return self.eff_count(f, cnt) >= 3

    def tags(self, base_only=False):
        t = Counter(self.base_tags)
        for f in FACTIONS:
            for c in self.cols[f]:
                for tg in c.tags:
                    t[tg] += 1
        if not base_only:
            for p in self.policies:
                for tg in p.tags:
                    if tg != "Any":
                        t[tg] += 1
            t.update(self.policy_tags)
        for k in list(t):
            if t[k] < 0:
                t[k] = 0
        return t

    def has(self, cid):
        f = cid.split("_")[0]
        f = {"merchant": "merchants"}.get(f, f)
        return any(c.id == cid for c in self.cols[f])

    def n_treaties(self, rnd):
        return sum(1 for t in self.treaties if t[2] >= rnd)

    def buffer(self):
        b = 1 if any(c.id == PALACE for c in self.cols["crown"]) else 0
        if self.t3("crown"):
            b += 1
        return b

    def excesses(self, rnd, auth=None, d_inf=None):
        a = self.authority(rnd) if auth is None else auth
        a += self.buffer()
        out = {}
        for f in NONCROWN:
            e = self.inf(f, rnd) - a + (d_inf.get(f, 0) if d_inf else 0)
            if f == "merchants" and self.ability(6, "B"):
                e -= 2
            if f == "church" and self.ability(2, "B"):
                e -= 2
            out[f] = e
        return out

    def income(self, g):
        rnd = g.rnd
        if self.skip_income_round == rnd:
            return 0
        inc = self.side_data()["income"]
        cnt = self.counts()
        for f in FACTIONS:
            if f == "merchants" and self.merchant_zero_until >= rnd:
                continue
            for c in self.cols[f]:
                inc += c.income
        cols = ("crown", "church", "merchants") if self.synarchy else FACTIONS
        inc += sum(1 for f in cols if cnt[f] >= 2)
        if self.t3("merchants", cnt):
            inc += 3
        nb = sum(1 for c in self.cols["crown"] if c.id == TAXBUREAU)
        if nb:
            inc += nb * sum(1 for f in NONCROWN if self.inf(f, rnd) >= 3)
        if self.trait == 1 and self.embargo_round != rnd:
            inc += self.tags()["Trade"]
        inc += 2 * sum(1 for t in self.treaties if t[0] == "corridor")
        inc += 2 * self.mercantile
        ng = sum(1 for c in self.cols["merchants"] if c.id == GUILDHALL)
        inc += 2 * ng * self.n_treaties(rnd)
        if g.plague_round == rnd and self.tags()["Science"] < 2:
            inc -= 1
        return max(0, inc)

    def metric(self, m, g):
        rnd = g.rnd
        if m == "crown_authority":
            return self.authority(rnd)
        if m in METRIC_FACTION:
            return self.inf(METRIC_FACTION[m], rnd)
        if m == "gold":
            return self.gold
        if m == "income":
            return self.income(g)
        if m == "total_buildings":
            return sum(len(v) for v in self.cols.values())
        return self.tags()[m.split("_")[0].capitalize()]

    def metrics(self, g):
        rnd = g.rnd
        t = self.tags()
        return {"crown_authority": self.authority(rnd), "church_influence": self.inf("church", rnd),
                "merchant_influence": self.inf("merchants", rnd), "army_influence": self.inf("army", rnd),
                "gold": self.gold, "total_buildings": sum(len(v) for v in self.cols.values()),
                "science_tags": t["Science"], "trade_tags": t["Trade"], "military_tags": t["Military"],
                "piety_tags": t["Piety"], "civic_tags": t["Civic"]}


def check(conds, m):
    for metric, op, val in conds:
        if not op(m[metric], val):
            return False
    return True


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def objective_vp(p, g, tags=None, base=None, auth=None, infs=None, instab=None):
    rnd = g.rnd
    o = p.obj
    if o == 1:
        tags = tags or p.tags()
        return min(21, 3 * tags["Trade"])
    if o == 2:
        if p.synarchy:
            return 0
        tags = tags or p.tags()
        v = min(20, 4 * tags["Science"])
        return v // 2 if p.church_disaster else v
    if o == 3:
        base = base or p.tags(base_only=True)
        my = infs["army"] if infs else p.inf("army", rnd)
        top = all(my > q.inf("army", rnd) for q in g.players if q is not p)
        return 4 * base["Military"] + (6 if top else 0)
    if o == 4:
        ins = p.instab if instab is None else instab
        infs = infs or {f: p.inf(f, rnd) for f in NONCROWN}
        return 16 if ins <= 2 and all(infs[f] >= 3 for f in NONCROWN) else 0
    if o == 5:
        base = base or p.tags(base_only=True)
        return 4 * base["Piety"] + (5 if len(p.cols["church"]) >= 3 else 0)
    if o == 6:
        a = p.authority(rnd) if auth is None else auth
        infs = infs or {f: p.inf(f, rnd) for f in NONCROWN}
        return 3 * max(0, a - max(infs.values()))
    if o == 7:
        return 5 * sum(1 for q in g.players if q is not p for s in q.sabo if s[2] == p.idx)
    if o == 8:
        tags = tags or p.tags()
        full = all(tags[t] >= 1 for t in ("Science", "Trade", "Military", "Piety"))
        return (15 if full else 0) + 3 * p.n_treaties(rnd)
    return 0


def score(p, g, breakdown=False):
    cnt = p.counts()
    tags = p.tags()
    b = {}
    b["buildings"] = sum(c.vp for f in FACTIONS for c in p.cols[f]) + p.vp_tokens
    if p.synarchy:
        cols = {"crown": cnt["crown"], "holy": cnt["church"], "merchants": cnt["merchants"]}
    else:
        cols = cnt
    syn = 0
    for f, n in cols.items():
        if p.arch_faction == f and n == 2:
            n = 3
        syn += TIER_VP[min(n, 4)]
    b["synergy"] = syn
    pol = sum(x.vp for x in p.policies)
    sci = 0 if p.synarchy else tags["Science"]
    pol += 2 * sci * p.printing
    if p.t3("army", cnt):
        pol += tags["Military"]
    if p.synarchy:
        pol += 2 * min(tags["Piety"], tags["Military"])
    if p.ability(6, "B"):
        pol -= 2 * len(p.cols["army"])
    b["policies"] = pol
    b["objective"] = objective_vp(p, g, tags=tags)
    b["treasury"] = p.gold // 3
    b["penalties"] = -2 * p.instab - 10 * p.collapses
    total = sum(b.values())
    return (total, b) if breakdown else total


# --------------------------------------------------------------------------------------
# Game engine
# --------------------------------------------------------------------------------------


class Game:
    def __init__(self, n, rng, C):
        self.n, self.rng, self.C = n, rng, C
        self.rnd = 0
        self.fdecks = {f: FactionDeck(*C["faction"][f], rng) for f in FACTIONS}
        self.policy = Deck(C["policy"], rng)
        self.sabotage = Deck(C["sabotage"], rng)
        self.diplomacy = Deck(C["diplomacy"], rng)
        self.events = Deck(C["events"], rng)
        self.plague_round = self.summit_round = self.revival_round = 0
        self.resets = 0
        self.stat = Counter()
        self.players = []
        self._setup()

    # ---------- setup ----------
    def _setup(self):
        rng = self.rng
        govs, traits, objs = list(self.C["governments"]), list(self.C["traits"]), list(self.C["objectives"])
        picks = []
        for i in range(self.n):
            # Deal 2, keep 1; the unchosen card returns to the pool (only 6 Gov/Trait cards exist for up to 5 players).
            g = rng.choice(rng.sample(govs, min(2, len(govs))))
            govs.remove(g)
            t = rng.choice(rng.sample(traits, min(2, len(traits))))
            traits.remove(t)
            if len(objs) >= 2:
                oo = rng.sample(objs, 2)
                for o in oo:
                    objs.remove(o)
            else:  # 5P shortage (8 objectives for 10 dealt slots): top up from cards already dealt
                oo = list(objs) + rng.sample([o for o in self.C["objectives"] if o not in objs], 2 - len(objs))
                objs.clear()
            picks.append((g, t, oo))
        for i, (g, t, oo) in enumerate(picks):
            p = Player(i, g, t, oo[0])
            p.offered_objs = oo
            self.players.append(p)
        # return unchosen objective cards to the pool is irrelevant after dealing
        for p in self.players:
            tb = next(x for x in self.C["traits"] if x["number"] == p.trait)["starting_bonus"]
            p.gold += tb["gold"]
            for tg in tb["tags"]:
                p.base_tags[tg] += 1
            for sc in p.gov["side_a"]["setup"]["starting_cards"]:
                for _ in range(sc["count"]):
                    d = self.fdecks[sc["faction"]]
                    c = d.draw()
                    while c is not None and c.kind != "asset":
                        d.shuffle_in(c)
                        c = d.draw()
                    if c is not None:
                        p.cols[c.faction].append(c)
            p.hand = [self.policy.draw() for _ in range(4)] + [self.diplomacy.draw()]
            p.sab_hand = [self.sabotage.draw() for _ in range(3 + (1 if p.trait == 6 else 0))]
        self.rnd = 1
        taken = set()
        for p in self.players:   # Objective choice: keep the better-progressing one (chosen objectives are unique)
            offers = [o for o in p.offered_objs if o["number"] not in taken]
            if not offers:
                offers = [self.rng.choice([o for o in self.C["objectives"] if o["number"] not in taken])]
            best = max(offers, key=lambda o: self._obj_potential(p, o))
            p.obj, p.obj_name = best["number"], best["name"]
            taken.add(p.obj)

    def _obj_potential(self, p, o):
        old = p.obj
        p.obj = o["number"]
        v = objective_vp(p, self) + {1: 6, 2: 5, 3: 6, 4: 4, 5: 6, 6: 3, 7: 6, 8: 6}[o["number"]] + self.rng.random() * 4
        p.obj = old
        return v

    def neighbors(self, i):
        return [(i - 1) % self.n, (i + 1) % self.n]

    # ---------- instability ----------
    def add_instab(self, p, n):
        if n <= 0:
            return
        p.instab += n
        if p.instab >= 6 and p.collapses < 2:
            self.regime_reset(p)

    def regime_reset(self, p):
        rnd = self.rnd
        p.collapses += 1
        p.collapse_rounds.append(rnd)
        self.resets += 1
        p.sabo = []
        a = p.authority(rnd)
        for f in NONCROWN:
            while p.cols[f] and p.inf(f, rnd) > a:
                worst = max(p.cols[f], key=lambda c: c.inf)
                p.cols[f].remove(worst)
            if p.inf(f, rnd) > a and p.inf_bonus[f] > 0:
                p.inf_bonus[f] = max(0, p.inf_bonus[f] - (p.inf(f, rnd) - a))
        p.instab = 2

    # ---------- generic helpers ----------
    def gold_value(self):
        return 0.34 + 0.035 * (ROUNDS - self.rnd)

    def instab_cost(self, p, n):
        if n <= 0:
            return 0.0
        c = 2.2 * n
        if p.instab + n >= 6 and p.collapses < 2:
            c += 5.0
        elif p.instab + n >= 4:
            c += 0.6 * n
        return c

    def leader_weights(self, p):
        """Relative 'threat' weight for each opponent: leaders weigh more."""
        sc = {q.idx: score(q, self) for q in self.players}
        mine = sc[p.idx]
        w = {}
        for q in self.players:
            if q is p:
                continue
            w[q.idx] = max(0.3, 1.0 + 0.08 * (sc[q.idx] - mine) + (0.6 if sc[q.idx] == max(sc.values()) else 0))
        return w

    def discard_crown(self, p):
        if p.cols["crown"]:
            worst = min(p.cols["crown"], key=lambda c: (c.auth + c.vp + c.income))
            p.cols["crown"].remove(worst)

    def build(self, p, c):
        rnd = self.rnd
        cnt_before = p.counts()
        p.cols[c.faction].append(c)
        if p.trait == 5:
            if p.arch_round != rnd:
                p.arch_round = rnd
                p.vp_tokens += 1
            if p.arch_faction is None:
                cnt = p.counts()
                for f in FACTIONS:
                    if cnt[f] >= 2:
                        p.arch_faction = f
                        break
        if c.faction == "crown" and p.ability(2, "A"):
            p.gold += 2
        if c.faction == "army":
            for q in self.players:
                if q is not p and q.ability(5, "B"):
                    q.gold += 2
        cid = c.id
        if cid == CHANCERY:
            a, b = self.policy.draw(), self.policy.draw()
            opts = [x for x in (a, b) if x]
            if opts:
                keep = max(opts, key=lambda x: self.hold_value(p, x))
                p.hand.append(keep)
                for x in opts:
                    if x is not keep:
                        self.policy.discard.append(x)
        elif cid == MINT:
            p.gold += 3
        elif cid == CARAVAN:
            p.gold += 1
        elif cid == WAQF:
            p.instab = max(0, p.instab - 1)
        elif cid == GRANDMOSQUE:
            if cnt_before["church"] >= 2:
                p.vp_tokens += 3
        elif cid == TRIBUNAL:
            real = [s for s in p.sabo]
            if real:
                worst = max(real, key=lambda s: s[0].inf + 2 * abs(s[0].auth_mod))
                p.sabo.remove(worst)
                self.stat["tribunal_cleanse"] += 1
            elif p.obj != 2 and p.printing == 0 and p.tags()["Science"] > 0:
                p.base_tags["Science"] -= 1
                p.vp_tokens += 3
        elif cid == BARRACKS:
            for j in set(self.neighbors(p.idx)):
                q = self.players[j]
                if q.gold >= 1:
                    q.gold -= 1
                else:
                    self.add_instab(q, 1)

    def trigger_threshold(self, p, d):
        m = p.metrics(self)
        if d.faction != "crown" and p.counts()[d.faction] >= 4:
            key = {"church": "church_influence", "merchants": "merchant_influence", "army": "army_influence"}[d.faction]
            m[key] += 1
        for metric, op, val in d.conds:
            v = p.income(self) if metric == "income" else m[metric]
            if not op(v, val):
                return False
        if d.faction == "crown" and d.dnum == 1 and p.divine_right:
            return False
        return True

    def apply_disaster(self, p, d):
        rnd = self.rnd
        sw = p.trait == 3
        f, k = d.faction, d.dnum
        p.disasters[d.name] += 1
        self.stat["disasters"] += 1
        if f == "crown":
            if k == 1:
                self.add_instab(p, 2)
                self.discard_crown(p)
                p.temp_inf_round = rnd
            elif k == 2:
                p.gold -= p.gold // 2
                self.add_instab(p, 1)
            else:
                self.add_instab(p, 2)
                p.skip_income_round = rnd
        elif f == "church":
            p.church_disaster = True
            if k == 1:
                p.purge = True
                self.add_instab(p, 2)
            elif k == 2:
                if p.cols["church"]:
                    p.cols["church"].remove(min(p.cols["church"], key=lambda c: c.vp + c.income))
                p.gold = max(0, p.gold - 3)
                self.add_instab(p, 2)
            else:
                if p.policies:
                    p.policies.remove(max(p.policies, key=lambda x: x.vp))
                self.add_instab(p, 2)
        elif f == "merchants":
            if k == 1:
                p.gold -= min(p.gold, 10)
                self.add_instab(p, 2)
            elif k == 2:
                p.merchant_zero_until = rnd + 1
                self.add_instab(p, 1)
            else:
                self.discard_crown(p)
                self.add_instab(p, 2)
        else:
            if k == 1:
                n = min(3, math.ceil(p.inf("army", rnd) / 3))
                if sw:
                    n = max(0, n - 2)
                else:
                    self.discard_crown(p)
                self.add_instab(p, n)
            elif k == 2:
                p.gold = max(0, p.gold - 4)
                if not sw and p.cols["merchants"]:
                    p.cols["merchants"].remove(min(p.cols["merchants"], key=lambda c: c.vp + c.income))
                self.add_instab(p, 0 if sw else 2)
            else:
                p.junta = True
                self.add_instab(p, 0 if sw else 2)
        for q in self.players:
            if q is not p and q.ability(5, "A"):
                q.gold += 3 if self.n == 3 else 2

    def evolve(self, p):
        if p.side == "A" and not p.junta:
            p.side = "B"
            p.evolved = True
            p.evolved_round = self.rnd

    # ---------- AI valuation ----------
    def excess_cost(self, p, exc):
        """Expected VP cost of a set of faction excesses persisting ~1.5 rounds."""
        rounds_left = ROUNDS - self.rnd + 1
        persist = min(1.6, rounds_left)
        tok = 0
        gold = 0
        draws = 0
        for e in exc.values():
            if e >= 3:
                tok += 2
                gold += 2
            elif e >= 1:
                tok += 1
            if e >= 1:
                draws += 1
        return persist * (self.instab_cost(p, tok) + gold * self.gold_value() + 0.8 * draws)

    def disaster_risk(self, p, f, inf_value):
        """Expected VP loss from disasters remaining in deck f at given influence (per future draw)."""
        deck = self.fdecks[f]
        if not deck.cards:
            return 0.0
        sev = 1 if p.counts()[f] >= 4 else 0
        n_bad = 0
        for c in deck.cards:
            if c.kind == "disaster" and f != "crown":
                thr = c.conds[0][2]
                if inf_value + sev >= thr:
                    n_bad += 1
        return n_bad / len(deck.cards) * 6.5

    def policy_cost(self, p, pol):
        c = pol.cost
        if any(p.has(b) for b in pol.chain_ids):
            c = pol.chain_cost
        if p.t3("church"):
            c -= 2
        if pol.num in MILITARY_POLICIES and p.ability(3, "A"):
            c -= 2
        return max(0, c)

    def policy_value(self, p, pol, m=None):
        """Net VP value of playing policy now (ignores playability)."""
        gv = self.gold_value()
        rnd = self.rnd
        rleft = ROUNDS - rnd
        v = pol.vp
        if pol.num in MILITARY_POLICIES and p.has(ACADEMY):
            v += 3
        if pol.num in SCIENCE_REQ_POLICIES and p.trait == 4:
            v += 2
        n = pol.num
        tags = p.tags()
        base = p.tags(base_only=True)
        cur_obj = objective_vp(p, self, tags=tags, base=base)
        newt = Counter(tags)
        for tg in pol.tags:
            if tg != "Any":
                newt[tg] += 1
        if n == 14:
            newt[self.best_any_tag(p)] += 1
        auth_d = {5: 1, 11: 1, 12: 2}.get(n, 0)
        v += objective_vp(p, self, tags=newt, base=base, auth=p.authority(rnd) + auth_d) - cur_obj
        if auth_d:
            v += self.excess_cost(p, p.excesses(rnd)) - self.excess_cost(p, p.excesses(rnd, p.authority(rnd) + auth_d))
            v += 0.4 * auth_d
        if n == 1:
            v += self.instab_cost(p, 1) * 0.9 if p.instab else 0
        elif n == 2:
            v += 4 * gv
        elif n == 3:
            v += 0.3
        elif n == 4:
            v += 2.5
        elif n == 6:
            v += 0.8
        elif n == 7:
            v += 2 * (rleft + 1) * gv
        elif n == 8:
            v += 6 * gv
        elif n == 9:
            v += 0 if p.synarchy else 2 * newt["Science"]
        elif n == 10:
            if p.sabo:
                exc0 = self.excess_cost(p, p.excesses(rnd))
                saved = sorted(p.sabo, key=lambda s: -s[0].inf)[:2]
                d = Counter()
                for s in saved:
                    d[s[1]] -= s[0].inf
                v += exc0 - self.excess_cost(p, p.excesses(rnd, d_inf=d))
            v -= self.instab_cost(p, 1)
        elif n == 12:
            v += 0.3
        elif n == 13:
            v += 2.5
        elif n == 14:
            v += self.instab_cost(p, min(2, p.instab)) * 0.9
        elif n == 15:
            exc = p.excesses(rnd)
            tok = sum(2 if e >= 3 else 1 for e in exc.values() if e >= 1)
            v += self.instab_cost(p, tok) - self.instab_cost(p, 1)
        v -= self.policy_cost(p, pol) * gv
        return v

    def best_any_tag(self, p):
        return {1: "Trade", 2: "Science", 3: "Military", 5: "Piety"}.get(p.obj, None) or (
            min(("Science", "Trade", "Military", "Piety"), key=lambda t: p.tags()[t]) if p.obj == 8 else "Trade")

    def hold_value(self, p, card):
        if card.kind == "policy":
            m = p.metrics(self)
            pv = self.policy_value(p, card)
            return pv if check(card.conds, m) else 0.35 * pv
        return 2.0

    def card_value(self, p, c, m, hand_play):
        """Heuristic VP value of drawing card c in Phase 2."""
        rnd = self.rnd
        gv = self.gold_value()
        rleft = ROUNDS - rnd + 1
        if c.kind == "disaster":
            if self.trigger_threshold(p, c):
                return -self.disaster_cost(p, c)
            return 0.0
        v = c.vp
        cnt = p.counts()
        f = c.faction
        n0 = p.eff_count(f, cnt)
        v += TIER_VP[min(n0 + 1, 4)] - TIER_VP[min(n0, 4)]
        if c.id == MONUMENT:
            n1 = p.eff_count("church", cnt)
            v += TIER_VP[min(n1 + 1, 4)] - TIER_VP[min(n1, 4)]
        inc = c.income + (1 if cnt[f] == 1 else 0)
        v += inc * rleft * gv
        # immediate effects
        v += {MINT: 3 * gv, CARAVAN: gv, CHANCERY: 2.0, BARRACKS: 0.6}.get(c.id, 0)
        if c.id == WAQF and p.instab:
            v += self.instab_cost(p, 1) * 0.9
        if c.id == GRANDMOSQUE and cnt["church"] >= 2:
            v += 3
        if c.id == TRIBUNAL and p.sabo:
            v += 3
        if p.trait == 5 and p.arch_round != rnd:
            v += 1
        # authority / influence effects
        d_auth = c.auth + (1 if (f == "crown" and p.ability(3, "B")) else 0) + (1 if c.id == PRAETORIAN else 0)
        d_inf = {f: c.inf} if f != "crown" else {}
        a0 = m["crown_authority"]
        exc0 = p.excesses(rnd)
        exc1 = p.excesses(rnd, a0 + d_auth + (1 if c.id == PALACE and not p.has(PALACE) else 0), d_inf)
        v -= self.excess_cost(p, exc1) - self.excess_cost(p, exc0)
        if f != "crown" and c.inf:
            cur = m[{"church": "church_influence", "merchants": "merchant_influence", "army": "army_influence"}[f]]
            v -= 1.6 * (self.disaster_risk(p, f, cur + c.inf) - self.disaster_risk(p, f, cur))
        # objective delta
        tags = p.tags()
        base = p.tags(base_only=True)
        infs = {g: m[k] for k, g in METRIC_FACTION.items()}
        cur_obj = objective_vp(p, self, tags=tags, base=base, auth=a0, infs=infs)
        nt, nb = Counter(tags), Counter(base)
        for tg in c.tags:
            nt[tg] += 1
            nb[tg] += 1
        ninfs = dict(infs)
        if f != "crown":
            ninfs[f] += c.inf
        v += 0.85 * (objective_vp(p, self, tags=nt, base=nb, auth=a0 + d_auth, infs=ninfs) - cur_obj)
        # policy prerequisites & chain discounts for hand
        m2 = dict(m)
        m2["crown_authority"] += d_auth
        for k, g in METRIC_FACTION.items():
            m2[k] = ninfs[g]
        for tg in c.tags:
            key = tg.lower() + "_tags"
            if key in m2:
                m2[key] += 1
        for pol, pv in hand_play:
            before = check(pol.conds, m)
            after = check(pol.conds, m2)
            if after and not before:
                v += 0.45 * max(0.0, pv)
            elif before and not after:
                v -= 0.45 * max(0.0, pv)
            if c.id in pol.chain_ids and not any(p.has(b) for b in pol.chain_ids):
                v += 0.7 * (pol.cost - pol.chain_cost) * gv
        return v

    def disaster_cost(self, p, d):
        gv = self.gold_value()
        f, k = d.faction, d.dnum
        if f == "crown":
            return {1: self.instab_cost(p, 2) + 4, 2: (p.gold // 2) * gv + self.instab_cost(p, 1),
                    3: self.instab_cost(p, 2) + p.income(self) * gv}[k]
        if f == "church":
            return {1: self.instab_cost(p, 2) + 3, 2: self.instab_cost(p, 2) + 4 + 3 * gv,
                    3: self.instab_cost(p, 2) + max([x.vp for x in p.policies] or [0])}[k]
        if f == "merchants":
            return {1: self.instab_cost(p, 2) + min(p.gold, 10) * gv, 2: self.instab_cost(p, 1) + 4,
                    3: self.instab_cost(p, 2) + 4}[k]
        n = min(3, math.ceil(p.inf("army", self.rnd) / 3))
        return {1: self.instab_cost(p, n) + 4, 2: self.instab_cost(p, 2) + 4 * gv + 3,
                3: self.instab_cost(p, 2) + 10}[k]

    def deck_value(self, p, f, m, hand_play):
        deck = self.fdecks[f]
        if not deck.cards:
            return None
        pool = deck.cards
        if deck.safe > 0:
            pool = [c for c in pool if c.kind == "asset"] or pool
        cache = {}
        tot = 0.0
        for c in pool:
            if c.id not in cache:
                cache[c.id] = self.card_value(p, c, m, hand_play)
            tot += cache[c.id]
        return tot / len(pool)

    # ---------- phases ----------
    def phase_event(self):
        ev = self.events.draw()
        self.stat["event_" + ev.name] += 1
        n = ev.num
        rnd = self.rnd
        ps = self.players
        if n in (1, 2):
            for p in ps:
                if p.cat in ("monarchy", "sultanate"):
                    if p.gold >= 4:
                        p.gold -= 4
                    else:
                        p.auth_bonus -= 1
                        self.add_instab(p, 1)
                elif p.cat == "republic":
                    if p.side == "A" and not p.junta:
                        self.evolve(p)
                    else:
                        p.gold += 2
                if n == 2 and p.cat in ("theocracy", "non_state"):
                    p.gold += 3
        elif n == 3:
            for p in ps:
                cost = 3 - (1 if len(p.cols["merchants"]) >= 2 else 0)
                if p.gold >= cost:
                    p.gold -= cost
                else:
                    self.add_instab(p, 2)
        elif n == 4:
            for p in ps:
                ci = p.inf("church", rnd)
                if ci <= 3:
                    p.base_tags["Science"] += 1
                    p.vp_tokens += 2
                elif ci >= 5:
                    self.add_instab(p, 1)
        elif n == 5:
            self.revival_round = rnd
        elif n == 6:
            arm = {p.idx: p.inf("army", rnd) for p in ps}
            lo, hi = min(arm.values()), max(arm.values())
            if lo != hi:
                for p in ps:
                    if arm[p.idx] == lo and not (p.has(GARRISON) or p.t3("army")):
                        p.gold = max(0, p.gold - 3)
                        self.add_instab(p, 1)
                    if arm[p.idx] == hi:
                        p.vp_tokens += 3
        elif n == 7:
            self.plague_round = rnd
            for p in ps:
                if p.tags()["Science"] >= 2:
                    p.vp_tokens += 2
        elif n == 8:
            for p in ps:
                if p.embargo_round != rnd:
                    p.gold += 2 * p.tags(base_only=True)["Trade"]
        elif n == 9:
            for p in ps:
                if any(e > 0 for e in p.excesses(rnd).values()):
                    self.add_instab(p, 1)
        elif n == 10:
            self.summit_round = rnd
        elif n == 11:
            for p in ps:
                if p.gold >= 8:
                    p.gold -= 3
                elif p.gold <= 3:
                    p.gold += 3
        elif n == 12:
            for p in ps:
                p.instab = max(0, p.instab - 1)
                p.gold += 2

    def phase_purge(self):
        rnd = self.rnd
        for p in self.players:
            if not p.purge:
                continue
            if p.inf("church", rnd) < 6:
                p.purge = False
                continue
            for f in FACTIONS:
                sc = [c for c in p.cols[f] if "Science" in c.tags]
                if sc:
                    if p.trait == 4 and p.gold >= 3:
                        p.gold -= 3
                    else:
                        p.cols[f].remove(sc[0])
                    break

    def phase_draw(self):
        rnd = self.rnd
        plan = []
        for p in self.players:
            m = p.metrics(self)
            hand_play = [(x, self.policy_value(p, x)) for x in p.hand if x.kind == "policy"]
            vals = {}
            for f in FACTIONS:
                if f == "crown" and p.no_crown_round == rnd:
                    continue
                v = self.deck_value(p, f, m, hand_play)
                if v is not None:
                    vals[f] = v
            if not vals:
                plan.append((p, None, list(p.marks)))
                continue
            choice = max(vals, key=vals.get)
            if self.revival_round == rnd and "church" in vals and choice != "church":
                if p.gold >= 4 and vals[choice] - vals["church"] > 4 * self.gold_value():
                    p.gold -= 4
                else:
                    choice = "church"
            self.stat["choose_" + choice] += 1
            plan.append((p, choice, list(p.marks)))
            p.marks = set()
        start = (rnd - 1) % self.n
        order = plan[start:] + plan[:start]
        for p, choice, extra in order:
            for f in ([choice] if choice else []) + extra:
                deck = self.fdecks[f]
                c = deck.draw()
                if c is None:
                    alts = [g for g in FACTIONS if self.fdecks[g].cards]
                    if not alts:
                        continue
                    deck = self.fdecks[self.rng.choice(alts)]
                    c = deck.draw()
                if c.faction == "church":
                    for q in self.players:
                        q.gold += sum(1 for b in q.cols["church"] if b.id == SHRINE)
                if c.kind == "asset":
                    self.build(p, c)
                elif self.trigger_threshold(p, c):
                    self.apply_disaster(p, c)
                else:
                    deck.shuffle_in(c)
                    self.stat["disasters_dodged"] += 1

    def diplo_value(self, p, card, target):
        gv = self.gold_value()
        rnd = self.rnd
        n = card.num
        q = self.players[target]
        opp_w = 1.0 / (self.n - 1)
        rleft = ROUNDS - rnd
        cur = objective_vp(p, self)
        if n == 1:
            treaty_gain = (3 if p.obj == 8 else 0) + 2 * gv * sum(1 for c in p.cols["merchants"] if c.id == GUILDHALL) * 3
            protect = 1.2 if rnd < ROUNDS else 0
            return 2 + treaty_gain + protect - 2 * opp_w
        if n == 2:
            if p.gold < 4:
                return None
            t = p.tags()
            nt = Counter(t)
            nt["Science"] += 1
            nb = p.tags(base_only=True)
            nb["Science"] += 1
            obj = objective_vp(p, self, tags=nt, base=nb) - cur
            bonus = 2 * gv if p.trait == 2 else 0
            return 3 + obj + bonus - 4 * gv - 4 * gv * opp_w
        if n == 3:
            if p.gold < 3:
                return None
            nb = p.tags(base_only=True)
            nb["Military"] += 1
            nt = p.tags()
            nt["Military"] += 1
            infs = {f: p.inf(f, rnd) for f in NONCROWN}
            infs["army"] += 2
            obj = objective_vp(p, self, tags=nt, base=nb, infs=infs) - cur
            exc = self.excess_cost(p, p.excesses(rnd, d_inf={"army": 2})) - self.excess_cost(p, p.excesses(rnd))
            bonus = 2 * gv if p.trait == 2 else 0
            return obj - exc + bonus - 3 * gv - 3 * gv * opp_w
        if n == 4:
            return 2 * (rleft + 1) * gv * (1 - opp_w) + (3 if p.obj == 8 else 0)
        if n == 5:
            if q.conscription or q.t3("army"):
                return None
            return min(3, q.gold) * gv * self._lw[target] * opp_w * 2.5
        if n == 6:
            return (self.instab_cost(q, 1) + 0.8) * self._lw[target] * opp_w * 2.5
        return None

    def play_diplo(self, p, card, target):
        rnd = self.rnd
        q = self.players[target]
        n = card.num
        self.stat["diplo_" + card.name] += 1
        if n == 1:
            p.vp_tokens += 2
            q.vp_tokens += 2
            p.treaties.append(["nap", target, rnd + 3])
            q.treaties.append(["nap", p.idx, rnd + 3])
        elif n == 2:
            p.gold -= 4
            q.gold += 4
            p.base_tags["Science"] += 1
            p.vp_tokens += 3
            for x in (p, q):
                if x.trait == 2:
                    x.gold += 2
        elif n == 3:
            p.gold -= 3
            q.gold += 3
            p.base_tags["Military"] += 1
            p.inf_bonus["army"] += 2
            for x in (p, q):
                if x.trait == 2:
                    x.gold += 2
        elif n == 4:
            p.treaties.append(["corridor", target, 99])
            q.treaties.append(["corridor", p.idx, 99])
        elif n == 5:
            q.gold = max(0, q.gold - 3)
            if not q.has(ARSENAL):
                q.embargo_round = rnd + 1
        elif n == 6:
            q.no_crown_round = rnd + 1
            self.add_instab(q, 1)
        self.diplomacy.discard.append(card)

    def best_diplo(self, p, cards):
        best = None
        for card in cards:
            for q in self.players:
                if q is p:
                    continue
                v = self.diplo_value(p, card, q.idx)
                if v is not None and (best is None or v > best[0]):
                    best = (v, card, q.idx)
        return best

    def phase_action(self):
        rnd = self.rnd
        gv = self.gold_value()
        decisions = []
        for p in self.players:
            self._lw = self.leader_weights(p)
            m = p.metrics(self)
            # Banking House: buy a Policy card if stuck
            if p.has(BANK) and p.gold >= 10 and not any(
                    x.kind == "policy" and check(x.conds, m) and self.policy_cost(p, x) <= p.gold - 4 for x in p.hand):
                c = self.policy.draw()
                if c:
                    p.gold -= 4
                    p.hand.append(c)
            # Theocracy Divine Mandate may unlock a Crown Authority prerequisite
            options = []
            for x in p.hand:
                if x.kind != "policy":
                    continue
                cost = self.policy_cost(p, x)
                mm = m
                mand = 0
                if not check(x.conds, m) and p.ability(4, "A"):
                    for k in (1, 2):
                        mm = dict(m)
                        mm["crown_authority"] += k
                        if check(x.conds, mm) and p.gold >= cost + 2 * k:
                            mand = k
                            break
                    if not mand:
                        continue
                elif not check(x.conds, m):
                    continue
                if cost + 2 * mand > p.gold:
                    continue
                options.append((self.policy_value(p, x) - 2 * mand * gv, "policy", x, mand))
            dip_cards = [x for x in p.hand if x.kind == "diplomacy"]
            bd = self.best_diplo(p, dip_cards)
            if bd:
                options.append((bd[0], "diplo", bd[1], bd[2]))
            if p.hand:
                worst = min(p.hand, key=lambda x: self.hold_value(p, x))
                tax_gold = 4 if (p.trait == 2 and worst.kind == "diplomacy") else 3
                options.append((tax_gold * gv + 1.4 - max(0.0, self.hold_value(p, worst)), "tax", worst, tax_gold))
            if not options:
                decisions.append((p, None))
                continue
            decisions.append((p, max(options, key=lambda o: o[0])))
        # reveal & resolve simultaneously (in seat order)
        for p, dec in decisions:
            if dec is None:
                continue
            _, kind, card, extra = dec
            if kind == "policy":
                if extra:
                    p.gold -= 2 * extra
                    p.temp_auth = (rnd, extra)
                if not check(card.conds, p.metrics(self)) or self.policy_cost(p, card) > p.gold:
                    kind = "tax"  # board changed by a rival's effect; fall back to Tax
                    extra = 3
                else:
                    self.resolve_policy(p, card)
                    continue
            if kind == "diplo":
                p.hand.remove(card)
                self.play_diplo(p, card, extra)
                continue
            if kind == "tax":
                p.hand.remove(card)
                (self.diplomacy if card.kind == "diplomacy" else self.policy).discard.append(card)
                p.gold += extra
                opts = [c for c in (self.policy.draw(), self.policy.draw()) if c]
                if opts:
                    keep = max(opts, key=lambda x: self.hold_value(p, x))
                    p.hand.append(keep)
                    for x in opts:
                        if x is not keep:
                            self.policy.discard.append(x)
                self.stat["tax_actions"] += 1
        # Free diplomacy: Diplomatic Summit, and Black Banner Embargoes
        for p in self.players:
            self._lw = self.leader_weights(p)
            dips = [x for x in p.hand if x.kind == "diplomacy"]
            if self.summit_round == rnd and dips:
                bd = self.best_diplo(p, dips)
                if bd and bd[0] > 0:
                    p.hand.remove(bd[1])
                    self.play_diplo(p, bd[1], bd[2])
            if p.ability(5, "B"):
                emb = [x for x in p.hand if x.kind == "diplomacy" and x.num == 5]
                if emb:
                    bd = self.best_diplo(p, emb[:1])
                    if bd:
                        p.hand.remove(bd[1])
                        self.play_diplo(p, bd[1], bd[2])
        # End of phase 3: draw 1 Policy; check Evolution
        for p in self.players:
            c = self.policy.draw()
            if c:
                p.hand.append(c)
            if p.side == "A" and not p.junta:
                trig = p.gov["evolution_trigger"]
                ok = any(all(OPS[c_["operator"]](p.metric(c_["metric"], self), c_["value"]) for c_ in grp)
                         for grp in trig["condition_groups"])
                if ok:
                    if p.gnum == 1:
                        p.gold -= trig.get("cost_gold", 0)
                    self.evolve(p)

    def resolve_policy(self, p, pol):
        rnd = self.rnd
        p.gold -= self.policy_cost(p, pol)
        p.hand.remove(pol)
        p.policies.append(pol)
        self.stat["policy_" + pol.name] += 1
        if any(p.has(b) for b in pol.chain_ids):
            self.stat["chain_discounts"] += 1
        self.stat["policies_played"] += 1
        if pol.num in MILITARY_POLICIES and p.has(ACADEMY):
            p.vp_tokens += 3
        if pol.num in SCIENCE_REQ_POLICIES and p.trait == 4:
            p.vp_tokens += 2
        n = pol.num
        if n == 1:
            p.instab = max(0, p.instab - 1)
        elif n == 2:
            p.gold += 4
        elif n == 3:
            p.conscription = True
        elif n == 4:
            for _ in range(2):
                c = self.policy.draw()
                if c:
                    p.hand.append(c)
        elif n == 5:
            p.auth_bonus += 1
        elif n == 6:
            for j in set(self.neighbors(p.idx)):
                self.add_instab(self.players[j], 1)
        elif n == 7:
            p.mercantile += 1
        elif n == 8:
            p.gold += 6
        elif n == 9:
            p.printing += 1
        elif n == 10:
            for s in sorted(p.sabo, key=lambda s: -(s[0].inf + 2 * abs(s[0].auth_mod)))[:2]:
                p.sabo.remove(s)
            self.add_instab(p, 1)
        elif n == 11:
            p.auth_bonus += 1
        elif n == 12:
            p.auth_bonus += 2
            p.divine_right = True
        elif n == 13:
            for _ in range(2):
                c = self.sabotage.draw()
                if c:
                    p.sab_hand.append(c)
            plan = self.best_sabotage(p, set())
            if plan and plan[0] > 0.5:
                _, card, tgt, fac = plan
                p.sab_hand.remove(card)
                self.plant(p, card, tgt, fac)
        elif n == 14:
            p.instab = max(0, p.instab - 2)
            p.policy_tags[self.best_any_tag(p)] += 1
        elif n == 15:
            p.martial_round = rnd
            self.add_instab(p, 1)

    def phase_income(self):
        rnd = self.rnd
        gv = self.gold_value()
        for p in self.players:
            p.gold += p.income(self)
            if p.martial_round == rnd:
                continue
            exc = p.excesses(rnd)
            # Divine Mandate (Theocracy A): pay 2 Gold for +1 Authority, up to twice
            if p.ability(4, "A"):
                for _ in range(2):
                    if p.gold < 2 or max(exc.values()) <= 0:
                        break
                    na = p.authority(rnd) + 1
                    new = p.excesses(rnd, na)
                    if self.excess_cost(p, exc) - self.excess_cost(p, new) > 2 * gv:
                        p.gold -= 2
                        r, a = p.temp_auth
                        p.temp_auth = (rnd, (a if r == rnd else 0) + 1)
                        exc = p.excesses(rnd)
                    else:
                        break
            # Corporate Charter (Syndicate A): pay 4 Gold, -1 Influence on one faction this check
            if p.ability(6, "A") and p.gold >= 4:
                f = max(exc, key=exc.get)
                if exc[f] in (1, 3) and (self.instab_cost(p, 1) > 4 * gv):
                    p.gold -= 4
                    exc[f] -= 1
            # Experienced Cabinet (Directorate B): ignore 1 excess Influence in one faction
            if p.ability(1, "B"):
                f = max(exc, key=exc.get)
                if exc[f] > 0:
                    exc[f] -= 1
            for f, e in exc.items():
                if e >= 3:
                    self.add_instab(p, 2)
                    p.gold = max(0, p.gold - 2)
                    p.marks.add(f)
                elif e >= 1:
                    self.add_instab(p, 1)
                    p.marks.add(f)

    def cleanup(self):
        rnd = self.rnd
        for p in self.players:
            p.sabo = [s for s in p.sabo if s[3] is None or s[3] > rnd]

    # ---------- sabotage ----------
    def sabotage_damage(self, p, q, card, fac):
        """Estimated VP damage of planting card into q's faction fac (from p's point of view)."""
        rnd = self.rnd + 1
        nxt = q.inf(fac, self.rnd) if fac != "crown" else 0
        if fac == "crown":
            exc0 = q.excesses(self.rnd)
            exc1 = q.excesses(self.rnd, q.authority(self.rnd) + card.auth_mod)
            dmg = (self.excess_cost(q, exc1) - self.excess_cost(q, exc0)) * 1.2
            dmg += 3 * abs(card.auth_mod) if q.obj == 6 else 0
            return dmg
        red = 1 if q.ability(3, "B") else 0
        d = max(0, card.inf - red)
        exc0 = q.excesses(self.rnd)
        exc1 = q.excesses(self.rnd, d_inf={fac: d})
        dmg = self.excess_cost(q, exc1) - self.excess_cost(q, exc0)
        dmg += 2.0 * (self.disaster_risk(q, fac, nxt + d) - self.disaster_risk(q, fac, nxt))
        if card.num == 4:
            dmg += self.instab_cost(q, 1)
        if card.num == 6:
            dmg += min(3, q.gold) * self.gold_value() * 2
        if card.num == 7:
            dmg = dmg * 0.6 + self.gold_value()
        # Policy max-caps broken
        if q.obj == 6:
            dmg += 3 * max(0, nxt + d - max(q.inf(f, self.rnd) for f in NONCROWN))
        if q.obj == 4 and nxt < 3 <= nxt + d:
            dmg -= 4
        return dmg

    def best_sabotage(self, p, blocked):
        lw = self.leader_weights(p)
        best = None
        for card in p.sab_hand:
            if card.decoy:
                continue
            for q in self.players:
                if q is p or q.idx in blocked:
                    continue
                if any(t[0] == "nap" and t[1] == q.idx and t[2] >= self.rnd for t in p.treaties):
                    continue
                for fac in card.targets:
                    v = self.sabotage_damage(p, q, card, fac) * lw[q.idx]
                    if p.obj == 7 and card.num not in (5, 7):
                        v += 3.0
                    if q.has(HIGHCOURT):
                        v *= 0.3
                    if best is None or v > best[0]:
                        best = (v, card, q.idx, fac)
        return best

    def plant(self, p, card, tgt, fac):
        q = self.players[tgt]
        if card.decoy:
            self.sabotage.discard.append(card)
            self.stat["decoys"] += 1
            return
        expires = self.rnd + 2 if card.num == 5 else (self.rnd + 1 if card.num == 7 else None)
        q.sabo.append([card, fac, p.idx, expires])
        self.stat["sabotage_planted"] += 1
        if card.num == 4:
            self.add_instab(q, 1)
        elif card.num == 6:
            st = min(3, q.gold)
            q.gold -= st
            p.gold += st
        elif card.num == 7:
            q.gold = max(0, q.gold - 1)

    def phase_meddling(self):
        n = self.n
        rnd = self.rnd
        if n == 3:
            if rnd not in (3, 5, 7):
                return
        elif rnd not in (2, 4, 6, 8):
            return
        placements = []  # (owner, card, tgt, fac)
        for p in self.players:
            k = 2 if (p.trait == 6 and n >= 4) else 1
            blocked = set()
            for _ in range(k):
                if not p.sab_hand:
                    break
                plan = self.best_sabotage(p, blocked)
                decoys = [c for c in p.sab_hand if c.decoy]
                if plan and (plan[0] > 1.0 or not decoys):
                    _, card, tgt, fac = plan
                elif decoys:
                    card = decoys[0]
                    tgt = self.rng.choice([q.idx for q in self.players if q is not p])
                    fac = "crown"
                else:
                    break
                p.sab_hand.remove(card)
                placements.append([p, card, tgt, fac])
                blocked.add(tgt)
        # 3P: at most 1 Sabotage card per target (lower-Authority owner's card stays)
        if n == 3:
            by_t = defaultdict(list)
            for pl in placements:
                if not pl[1].decoy:
                    by_t[pl[2]].append(pl)
            for t, pls in by_t.items():
                if len(pls) > 1:
                    pls.sort(key=lambda x: x[0].authority(rnd))
                    for pl in pls[1:]:
                        pl[0].sab_hand.append(pl[1])
                        placements.remove(pl)
                        self.stat["sabotage_bounced"] += 1
        # Secret Police HQ peek & bounce; Crown High Court discard
        police_used, court_used = set(), set()
        for p, card, tgt, fac in placements:
            q = self.players[tgt]
            if not card.decoy and q.has(SECRETPOLICE) and tgt not in police_used:
                police_used.add(tgt)
                nb = [j for j in set(self.neighbors(tgt)) if j != p.idx] or list(set(self.neighbors(tgt)))
                tgt = self.rng.choice(nb)
                q = self.players[tgt]
                self.stat["sabotage_bounced_police"] += 1
                if tgt == p.idx:
                    self.sabotage.discard.append(card)
                    continue
            if not card.decoy and q.has(HIGHCOURT) and tgt not in court_used:
                court_used.add(tgt)
                self.sabotage.discard.append(card)
                self.stat["sabotage_courted"] += 1
                continue
            self.plant(p, card, tgt, fac)
        # Replacement draws
        for p in self.players:
            need = (3 + (1 if p.trait == 6 else 0)) - len(p.sab_hand)
            if p.trait == 6 and n == 3:
                need += 1
            for _ in range(max(0, min(need, 2))):
                c = self.sabotage.draw()
                if c:
                    p.sab_hand.append(c)

    # ---------- main loop ----------
    def play(self):
        for rnd in range(1, ROUNDS + 1):
            self.rnd = rnd
            self.phase_purge()
            if rnd in (1, 3, 5, 7):
                self.phase_event()
            self.phase_draw()
            self.phase_action()
            self.phase_income()
            self.cleanup()
            self.phase_meddling()
        return self.results()

    def results(self):
        scores = []
        for p in self.players:
            tot, b = score(p, self, breakdown=True)
            scores.append((tot, p.authority(self.rnd), p.gold, p, b))
        best = max((s[0], s[1], s[2]) for s in scores)
        winners = [s for s in scores if (s[0], s[1], s[2]) == best]
        out = []
        for tot, auth, gold, p, b in scores:
            out.append({
                "seat": p.idx, "gov": p.gov["side_a"]["name"], "trait": p.trait_name, "obj": p.obj_name,
                "score": tot, "breakdown": b, "win": (1.0 / len(winners)) if any(w[3] is p for w in winners) else 0.0,
                "obj_vp": b["objective"], "collapses": p.collapses, "collapse_rounds": p.collapse_rounds,
                "evolved": p.evolved, "junta": p.junta, "instab": p.instab, "policies": len(p.policies),
                "disasters": sum(p.disasters.values()), "sab_in_base": len(p.sabo),
            })
        return {"players": out, "resets": self.resets, "stat": dict(self.stat)}


# --------------------------------------------------------------------------------------
# Batch running & reporting
# --------------------------------------------------------------------------------------

_CARDS = None


def _worker(args):
    n, seeds = args
    global _CARDS
    if _CARDS is None:
        _CARDS = load_cards()
    res = []
    for s in seeds:
        g = Game(n, random.Random(s), _CARDS)
        res.append(g.play())
    return res


def run_batch(n, games, seed, workers):
    seeds = [seed * 1_000_003 + n * 100_000 + i for i in range(games)]
    chunks = [(n, seeds[i::workers]) for i in range(workers)]
    if workers <= 1:
        return _worker(chunks[0])
    with Pool(workers) as pool:
        parts = pool.map(_worker, chunks)
    return [r for part in parts for r in part]


def ci95(p, n):
    if n == 0:
        return 0.0
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)


def pct(x):
    return f"{100 * x:.1f}%"


def aggregate(results, n):
    A = {"n": n, "games": len(results)}
    gov = defaultdict(lambda: {"games": 0, "wins": 0.0, "score": 0.0, "collapses": 0, "evolved": 0, "junta": 0,
                               "reset_any": 0})
    obj = defaultdict(lambda: {"held": 0, "trig": 0, "vp": 0.0, "wins": 0.0, "big": 0})
    trait = defaultdict(lambda: {"games": 0, "wins": 0.0, "score": 0.0})
    seat = defaultdict(lambda: {"games": 0, "wins": 0.0})
    comp = Counter()
    resets_per_game = Counter()
    collapse_round = Counter()
    player_collapses = Counter()
    stat = Counter()
    win_scores, all_scores, margins = [], [], []
    for r in results:
        resets_per_game[r["resets"]] += 1
        stat.update(r["stat"])
        sc = sorted((p["score"] for p in r["players"]), reverse=True)
        win_scores.append(sc[0])
        margins.append(sc[0] - sc[1])
        for p in r["players"]:
            all_scores.append(p["score"])
            G = gov[p["gov"]]
            G["games"] += 1
            G["wins"] += p["win"]
            G["score"] += p["score"]
            G["collapses"] += p["collapses"]
            G["reset_any"] += 1 if p["collapses"] else 0
            G["evolved"] += p["evolved"]
            G["junta"] += p["junta"]
            O = obj[p["obj"]]
            O["held"] += 1
            O["trig"] += 1 if p["obj_vp"] > 0 else 0
            O["big"] += 1 if p["obj_vp"] >= 10 else 0
            O["vp"] += p["obj_vp"]
            O["wins"] += p["win"]
            T = trait[p["trait"]]
            T["games"] += 1
            T["wins"] += p["win"]
            T["score"] += p["score"]
            S = seat[p["seat"]]
            S["games"] += 1
            S["wins"] += p["win"]
            comp.update(p["breakdown"])
            player_collapses[p["collapses"]] += 1
            for cr in p["collapse_rounds"]:
                collapse_round[cr] += 1
    A.update(gov=gov, obj=obj, trait=trait, seat=seat, comp=comp, resets_per_game=resets_per_game,
             collapse_round=collapse_round, player_collapses=player_collapses, stat=stat,
             win_scores=win_scores, all_scores=all_scores, margins=margins)
    return A


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))


def write_report(aggs, args, elapsed, path=REPORT_PATH):
    L = []
    w = L.append
    w("# Crownfall v2.0 — Monte Carlo Balance Report\n")
    w(f"*Generated by `sim/run_sim.py` — {args.games:,} complete 8-round games per player count "
      f"(seed {args.seed}, {elapsed:.0f}s runtime). All players are heuristic AI agents.*\n")
    w("## 1. Headline Summary\n")
    w("| Metric | 3 Players | 4 Players | 5 Players |")
    w("|:--|--:|--:|--:|")
    rows = [
        ("Average score (all players)", lambda A: f"{mean(A['all_scores']):.1f} ± {stdev(A['all_scores']):.1f}"),
        ("Average winning score", lambda A: f"{mean(A['win_scores']):.1f}"),
        ("Average win margin (1st − 2nd)", lambda A: f"{mean(A['margins']):.1f}"),
        ("Regime Resets per game", lambda A: f"{sum(k * v for k, v in A['resets_per_game'].items()) / A['games']:.2f}"),
        ("Games with ≥1 Regime Reset", lambda A: pct(1 - A['resets_per_game'][0] / A['games'])),
        ("Players collapsing ≥1 time", lambda A: pct(1 - A['player_collapses'][0] / sum(A['player_collapses'].values()))),
        ("Disasters triggered per game", lambda A: f"{A['stat']['disasters'] / A['games']:.2f}"),
        ("Policies played per player", lambda A: f"{A['stat']['policies_played'] / (A['games'] * A['n']):.2f}"),
        ("Policies played via Chain discount", lambda A: pct(A['stat']['chain_discounts'] / max(1, A['stat']['policies_played']))),
        ("Sabotage cards planted per game", lambda A: f"{A['stat']['sabotage_planted'] / A['games']:.2f}"),
    ]
    for label, fn in rows:
        w(f"| {label} | " + " | ".join(fn(aggs[n]) for n in (3, 4, 5)) + " |")
    w("")

    # Government win rates
    w("## 2. Government Win Rates\n")
    w("Win rate is each Government's share of wins (ties split). **Fair share** = 1/N. "
      "Δ = win rate ÷ fair share − 1. ⚠️ marks a deviation over ±25% that is statistically significant (95% CI).\n")
    flags = []
    for n in (3, 4, 5):
        A = aggs[n]
        fair = 1 / n
        w(f"### {n} Players (fair share {pct(fair)})\n")
        w("| Government (Side A) | Seats | Win Rate | 95% CI | Δ vs Fair | Avg Score | Collapsed ≥1 | Evolved | Junta |")
        w("|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
        for name, G in sorted(A["gov"].items(), key=lambda kv: -kv[1]["wins"] / kv[1]["games"]):
            wr = G["wins"] / G["games"]
            ci = ci95(wr, G["games"])
            delta = wr / fair - 1
            flag = ""
            if abs(delta) > 0.25 and abs(wr - fair) > ci:
                flag = " ⚠️"
                flags.append(f"**{name}** ({n}P): win rate {pct(wr)} vs fair {pct(fair)} ({delta:+.0%}).")
            w(f"| {name}{flag} | {G['games']:,} | {pct(wr)} | ±{100 * ci:.1f} | {delta:+.0%} | "
              f"{G['score'] / G['games']:.1f} | {pct(G['reset_any'] / G['games'])} | "
              f"{pct(G['evolved'] / G['games'])} | {pct(G['junta'] / G['games'])} |")
        w("")

    # Objectives
    w("## 3. Secret Objective Trigger Rates\n")
    w("*Triggered* = the objective scored > 0 VP at final scoring. *Strong* = scored ≥ 10 VP. "
      "Win-rate index = holder win rate ÷ fair share.\n")
    for n in (3, 4, 5):
        A = aggs[n]
        w(f"### {n} Players\n")
        w("| Secret Objective | Held | Trigger Rate | Strong (≥10 VP) | Avg VP (all) | Avg VP (when triggered) | Win-Rate Index |")
        w("|:--|--:|--:|--:|--:|--:|--:|")
        for name, O in sorted(A["obj"].items(), key=lambda kv: -kv[1]["trig"] / kv[1]["held"]):
            tr = O["trig"] / O["held"]
            wri = (O["wins"] / O["held"]) * n
            w(f"| {name} | {O['held']:,} | {pct(tr)} | {pct(O['big'] / O['held'])} | {O['vp'] / O['held']:.1f} | "
              f"{(O['vp'] / O['trig']) if O['trig'] else 0:.1f} | {wri:.2f} |")
            if tr < 0.2 or wri < 0.6 or wri > 1.5:
                flags.append(f"Objective **{name}** ({n}P): trigger {pct(tr)}, win-rate index {wri:.2f}.")
        w("")

    # Regime resets
    w("## 4. Regime Reset (State Collapse) Frequency\n")
    w("| Metric | 3P | 4P | 5P |")
    w("|:--|--:|--:|--:|")
    for k in range(0, 5):
        w(f"| Games with exactly {k} reset(s) | " + " | ".join(
            pct(aggs[n]["resets_per_game"][k] / aggs[n]["games"]) for n in (3, 4, 5)) + " |")
    w("| Games with 5+ resets | " + " | ".join(
        pct(sum(v for k, v in aggs[n]["resets_per_game"].items() if k >= 5) / aggs[n]["games"]) for n in (3, 4, 5)) + " |")
    for k in (0, 1, 2):
        w(f"| Players with {k} collapse(s) | " + " | ".join(
            pct(aggs[n]["player_collapses"][k] / sum(aggs[n]["player_collapses"].values())) for n in (3, 4, 5)) + " |")
    w("")
    w("**Collapses by round** (share of all resets):\n")
    w("| Round | " + " | ".join(str(r) for r in range(1, 9)) + " |")
    w("|:--|" + "--:|" * 8)
    for n in (3, 4, 5):
        cr = aggs[n]["collapse_round"]
        tot = max(1, sum(cr.values()))
        w(f"| {n}P | " + " | ".join(pct(cr[r] / tot) for r in range(1, 9)) + " |")
    w("")

    # Scores
    w("## 5. Average Scores\n")
    w("### Score composition (average VP per player)\n")
    w("| Source | 3P | 4P | 5P |")
    w("|:--|--:|--:|--:|")
    for k, label in (("buildings", "Asset VP + VP tokens"), ("synergy", "Faction Synergy tiers"),
                     ("policies", "Policies (+ongoing bonuses)"), ("objective", "Secret Objective"),
                     ("treasury", "Treasury (1 VP / 3 Gold)"), ("penalties", "Instability & Collapse penalties")):
        w(f"| {label} | " + " | ".join(f"{aggs[n]['comp'][k] / (aggs[n]['games'] * n):.1f}" for n in (3, 4, 5)) + " |")
    w(f"| **Total** | " + " | ".join(f"**{mean(aggs[n]['all_scores']):.1f}**" for n in (3, 4, 5)) + " |")
    w("")
    w("### Score distribution\n")
    w("| Player count | Mean | Std Dev | Min | Median | Max | Avg Winner |")
    w("|:--|--:|--:|--:|--:|--:|--:|")
    for n in (3, 4, 5):
        s = sorted(aggs[n]["all_scores"])
        w(f"| {n}P | {mean(s):.1f} | {stdev(s):.1f} | {s[0]} | {s[len(s) // 2]} | {s[-1]} | {mean(aggs[n]['win_scores']):.1f} |")
    w("")

    # Traits & seats
    w("## 6. Supplementary: Trait & Seat Win Rates\n")
    w("| Trait | 3P Win | 4P Win | 5P Win | 4P Avg Score |")
    w("|:--|--:|--:|--:|--:|")
    for name in sorted(aggs[4]["trait"]):
        cells = []
        for n in (3, 4, 5):
            T = aggs[n]["trait"].get(name)
            cells.append(f"{pct(T['wins'] / T['games'])} ({T['wins'] / T['games'] * n:.2f}×)" if T else "—")
        T4 = aggs[4]["trait"][name]
        w(f"| {name} | " + " | ".join(cells) + f" | {T4['score'] / T4['games']:.1f} |")
    w("")
    w("| Seat | " + " | ".join(f"{n}P" for n in (3, 4, 5)) + " |")
    w("|:--|--:|--:|--:|")
    for s in range(5):
        w(f"| {s + 1} | " + " | ".join(
            pct(aggs[n]["seat"][s]["wins"] / aggs[n]["seat"][s]["games"]) if s < n else "—" for n in (3, 4, 5)) + " |")
    w("")
    w("### Policy play frequency (plays per game)\n")
    pol_names = sorted({k[7:] for n in (3, 4, 5) for k in aggs[n]["stat"] if k.startswith("policy_") and k != "policies_played"})
    w("| Policy | 3P | 4P | 5P |")
    w("|:--|--:|--:|--:|")
    for pn in sorted(pol_names, key=lambda x: -aggs[4]["stat"].get("policy_" + x, 0)):
        w(f"| {pn} | " + " | ".join(f"{aggs[n]['stat'].get('policy_' + pn, 0) / aggs[n]['games']:.2f}" for n in (3, 4, 5)) + " |")
    w("")

    # Flags
    w("## 7. Balance Flags (auto-generated)\n")
    if flags:
        for f in flags:
            w(f"- {f}")
    else:
        w("- No Government deviated more than ±25% from fair share with statistical significance.")
    w("")

    w("## 8. Simulation Model & Rule Interpretations\n")
    w("""**AI agents.** Every seat uses the same greedy, one-step heuristic, so differences in results come from the asymmetric components, not from different AI skill levels.
- **Faction draw (Phase 2):** picks the deck with the highest expected value over the cards still in it. The agent knows the 7-safe-assets-on-top structure. Each card is valued by printed VP, marginal Synergy tier, income × rounds left × gold→VP rate, change to Secret Objective score, Policy prerequisites gained or lost for cards in hand, and the **Chain-discount** value of buildings that make hand Policies free. From that it subtracts the **Instability risk** (expected tokens and forced draws from Influence above Authority, plus the chance of drawing a disaster at or above its threshold). A disaster that would trigger is valued at its full cost.
- **Hand action (Phase 3):** compares every legal Policy (VP + effect value + objective change − chain-adjusted cost × gold value), every Diplomacy card × target, and Tax & Reorganize, then plays the best. Hostile Diplomacy targets are weighted toward the score leader.
- **Sabotage (Phase 5):** for every card × opponent × legal column, estimates the damage done: new excess above Authority, higher disaster exposure, broken objectives (Autocrat/Equilibrium), and gold stolen. This is weighted by how far the target leads. Shadow Puppeteer holders prefer permanent cards. If no plant is worth enough, a Decoy is played.
- **Setup draft:** Government and Trait are taken at random from the 2 dealt (so win rates show each component's own strength). The agent keeps the Secret Objective it is closest to completing.

**Rule interpretations, where the rulebook is ambiguous or incomplete:**
1. **Component shortage:** there are only 6 Governments and 6 Traits, so "deal 2 to each" can't be done at 4–5P. The sim deals 2, the player keeps 1, and the unchosen card goes back to the pool. Every Government is unique at the table, and in 5P exactly one Government sits out each game. There are only 8 Secret Objectives, so the 2-card deal also runs short at 5P. There, the last player is topped up with cards already dealt to others, and kept objectives stay unique.
2. Royal Palace's +1 threshold does not stack. Crown Tier III adds a +1 threshold buffer. Caliphate and Monopoly thresholds are applied as −2 to that faction's excess.
3. "4+ buildings: +1 severity" is modeled as +1 Influence when checking that faction's disaster thresholds.
4. Synarchy's combined Church+Army count is scored as one Synergy column. Grand Architects' Tier III-at-2 (VP and ability) goes to the first faction that reaches 2 buildings.
5. Iron Hegemon and Pious Sovereign count tags in the Base (buildings + Trait/Diplomacy/Event tags), not Policy tags. Merchant Prince, Enlightened Patron and Cosmopolitan count all tags. A Mutual Treaty counts as active for both parties (NAP for 3 rounds, Trade Corridor permanently).
6. Crown High Court cancels the first Sabotage planted on its owner each Meddling phase. Secret Police HQ bounces the first real Sabotage to the planter's-side neighbor once per phase.
7. Morality Tribunal: removes a planted Sabotage card if there is one. Otherwise it may spend a Science tag for +3 VP.
8. Federal Republic always flips on a Succession event (Side B is strictly better). Its 5-Gold flip happens at the end of Phase 3 if affordable. Monarchies/Sultanates pay 4 Gold to avoid the Succession penalty when they can.
9. A Disaster below its threshold is shuffled back into a random position. Faction cards discarded by disasters or resets leave the game. Starting cards ignore "when built" effects.
10. Instability is checked right after each gain. A Regime Reset happens at once when a player reaches 6 or more tokens (at most 2 per player). After the second collapse, tokens keep building up with no further reset.
11. Not modeled: the Seafarers one-time swap and Private Printing Press deck rearranging. Divine Mandate is used in Phase 4 (to stay stable) and in Phase 3 (to meet a Crown Authority prerequisite).
""")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Crownfall v2.0 Monte Carlo simulator")
    ap.add_argument("--games", type=int, default=2500, help="games per player count")
    ap.add_argument("--players", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=max(1, min(8, cpu_count() - 1)))
    ap.add_argument("--out", type=Path, default=REPORT_PATH)
    args = ap.parse_args()

    t0 = time.time()
    aggs = {}
    for n in args.players:
        t = time.time()
        res = run_batch(n, args.games, args.seed, args.workers)
        aggs[n] = aggregate(res, n)
        A = aggs[n]
        print(f"{n}P: {len(res):,} games in {time.time() - t:.1f}s | avg score {mean(A['all_scores']):.1f} | "
              f"resets/game {sum(k * v for k, v in A['resets_per_game'].items()) / A['games']:.2f}")
    elapsed = time.time() - t0
    if set(args.players) >= {3, 4, 5}:
        write_report(aggs, args, elapsed, args.out)
        print(f"Report written to {args.out}")
    print(f"Total {elapsed:.1f}s")


if __name__ == "__main__":
    main()
