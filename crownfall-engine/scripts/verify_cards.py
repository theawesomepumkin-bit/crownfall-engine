#!/usr/bin/env python3
"""Validate data/cards.json against data/cards.schema.json and verify all 11 sets sum to 225 cards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
CARDS_PATH = ROOT / "data" / "cards.json"
SCHEMA_PATH = ROOT / "data" / "cards.schema.json"

EXPECTED_SETS = {
    1: ("governments", "asymmetric_setup", 6, 6),
    2: ("traits", "asymmetric_setup", 6, 6),
    3: ("secret_objectives", "asymmetric_setup", 8, 8),
    4: ("crown_deck", "faction_deck", 28, 10),
    5: ("church_deck", "faction_deck", 28, 9),
    6: ("merchant_deck", "faction_deck", 28, 9),
    7: ("army_deck", "faction_deck", 28, 9),
    8: ("policy_deck", "shared_deck", 45, 15),
    9: ("sabotage_deck", "shared_deck", 24, 8),
    10: ("diplomacy_deck", "shared_deck", 12, 6),
    11: ("global_event_deck", "shared_deck", 12, 12),
}

EXPECTED_CATEGORY_TOTALS = {
    "asymmetric_setup": 20,
    "faction_deck": 112,
    "shared_deck": 93,
}


def main() -> int:
    data = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        print(f"FAIL: JSON Schema validation failed with {len(errors)} error(s):", file=sys.stderr)
        for err in errors[:10]:
            loc = ".".join(str(p) for p in err.absolute_path) or "<root>"
            print(f"  - {loc}: {err.message}", file=sys.stderr)
        return 1

    seen_ids: set[str] = set()
    faction_asset_ids: set[str] = set()
    category_totals = {k: 0 for k in EXPECTED_CATEGORY_TOTALS}
    grand_total = 0
    unique_total = 0

    print(f"{'Set':<5} {'ID':<20} {'Name':<38} {'Unique':>7} {'Copies':>7}")
    print("-" * 81)

    for card_set in data["sets"]:
        s_num = card_set["set_number"]
        exp_id, exp_cat, exp_total, exp_unique = EXPECTED_SETS[s_num]
        cards = card_set["cards"]

        actual_unique = len(cards)
        actual_copies = sum(c["copies"] for c in cards)

        assert card_set["id"] == exp_id, f"Set {s_num} id mismatch: {card_set['id']} != {exp_id}"
        assert card_set["category"] == exp_cat, f"Set {s_num} category mismatch"
        assert card_set["unique_cards"] == actual_unique == exp_unique, (
            f"Set {s_num} unique count mismatch: got {actual_unique}, expected {exp_unique}"
        )
        assert card_set["total_cards"] == actual_copies == exp_total, (
            f"Set {s_num} copy count mismatch: got {actual_copies}, expected {exp_total}"
        )

        for card in cards:
            cid = card["id"]
            assert cid not in seen_ids, f"Duplicate card id: {cid}"
            seen_ids.add(cid)
            assert card["set_number"] == s_num, f"{cid} set_number mismatch"
            assert card["set_id"] == exp_id, f"{cid} set_id mismatch"
            if card["card_type"] == "faction_asset":
                faction_asset_ids.add(cid)

        if exp_cat == "faction_deck":
            asset_copies = sum(c["copies"] for c in cards if c["card_type"] == "faction_asset")
            disaster_copies = sum(c["copies"] for c in cards if c["card_type"] == "faction_disaster")
            assert asset_copies == 22, f"Set {s_num} assets expected 22, got {asset_copies}"
            assert disaster_copies == 6, f"Set {s_num} disasters expected 6, got {disaster_copies}"

        category_totals[exp_cat] += actual_copies
        grand_total += actual_copies
        unique_total += actual_unique

        print(f"#{s_num:<4} {card_set['id']:<20} {card_set['name']:<38} {actual_unique:>7} {actual_copies:>7}")

    # Cross-validate Policy chain discount building references & arithmetic
    policy_set = next(s for s in data["sets"] if s["id"] == "policy_deck")
    for policy in policy_set["cards"]:
        cost = policy["cost"]
        chain = cost["chain_discount"]
        for bid in chain["building_ids"]:
            assert bid in faction_asset_ids, f"Policy {policy['id']} references unknown building {bid}"
        if chain["type"] == "free":
            assert chain["discounted_cost_gold"] == 0
        else:
            assert chain["discounted_cost_gold"] == cost["gold"] - chain["discount_amount_gold"]

    for cat, exp_sum in EXPECTED_CATEGORY_TOTALS.items():
        assert category_totals[cat] == exp_sum, (
            f"Category {cat} total mismatch: {category_totals[cat]} != {exp_sum}"
        )

    assert grand_total == data["total_cards"] == 225, f"Grand total mismatch: {grand_total} != 225"

    print("-" * 81)
    print(f"{'TOTAL':<26} {'All 11 Sets':<38} {unique_total:>7} {grand_total:>7}")
    print("\nCategory Breakdown:")
    for cat, count in category_totals.items():
        print(f"  - {cat:<18}: {count:>3} cards")
    print("\nPASS: JSON Schema valid, chain references verified, exact total = 225 cards.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
