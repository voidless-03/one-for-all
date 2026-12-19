"""Generate strictly prompt/entity-disjoint datasets for Tact Extract (/v1/extract)."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Sequence, TypeVar

T = TypeVar("T")


def _split_pool(items: Sequence[T], split: str) -> list[T]:
    pool = list(items)
    # Shuffle deterministically BEFORE slicing so train/val/test all cover low, mid, and high values.
    random.Random(1337).shuffle(pool)
    n = len(pool)
    t_end = max(1, int(round(n * 0.70)))
    v_end = max(t_end + 1, int(round(n * 0.85)))
    if split == "train":
        return pool[:t_end]
    if split == "val":
        return pool[t_end:v_end]
    if split == "test":
        return pool[v_end:]
    raise ValueError(f"Unknown split: {split}")


# ---------------------------------------------------------------------------
# Combinatorial Entity Pools (Zero train/val/test overlap)
# ---------------------------------------------------------------------------

SCALE_OBJECTS = [
    ("ant", 0.01, 0.005, 0.02), ("coin", 0.03, 0.02, 0.05), ("key", 0.08, 0.05, 0.12),
    ("potion_vial", 0.18, 0.12, 0.28), ("apple", 0.09, 0.07, 0.12), ("lantern", 0.35, 0.25, 0.50),
    ("helmet", 0.32, 0.24, 0.42), ("dagger", 0.40, 0.25, 0.55), ("boot", 0.34, 0.25, 0.45),
    ("skull", 0.24, 0.18, 0.32), ("scroll", 0.30, 0.20, 0.42), ("shield", 0.75, 0.55, 0.95),
    ("broad_sword", 1.05, 0.85, 1.30), ("battle_axe", 1.15, 0.90, 1.45), ("spear", 2.10, 1.70, 2.50),
    ("wooden_chest", 0.65, 0.45, 0.90), ("barrel", 0.90, 0.75, 1.10), ("campfire", 0.55, 0.35, 0.85),
    ("wooden_chair", 0.95, 0.80, 1.15), ("workbench", 0.90, 0.75, 1.10), ("anvil", 0.80, 0.65, 1.00),
    ("goblin", 1.10, 0.85, 1.35), ("dwarf", 1.35, 1.15, 1.55), ("knight", 1.80, 1.65, 2.00),
    ("wizard", 1.75, 1.60, 1.95), ("skeleton", 1.72, 1.55, 1.90), ("robot_mech", 3.40, 2.50, 4.80),
    ("troll", 3.20, 2.50, 4.20), ("golem", 3.80, 2.80, 5.20), ("horse", 1.65, 1.45, 1.90),
    ("wolf", 0.85, 0.65, 1.10), ("bear", 1.40, 1.10, 1.85), ("deer", 1.35, 1.10, 1.65),
    ("pine_tree", 9.0, 5.5, 14.0), ("oak_tree", 11.5, 7.0, 17.0), ("palm_tree", 8.5, 5.0, 13.0),
    ("well_stone", 1.30, 0.95, 1.80), ("street_lamp", 3.80, 2.90, 4.80), ("market_stall", 2.80, 2.30, 3.40),
    ("cottage", 5.20, 4.00, 7.00), ("windmill", 12.5, 9.0, 17.5), ("watchtower", 15.0, 11.0, 20.0),
    ("lighthouse", 19.0, 14.0, 26.0), ("dragon", 8.0, 5.5, 12.5), ("pirate_ship", 15.5, 11.0, 22.0),
    ("castle_gate", 9.5, 7.0, 13.0), ("wooden_cart", 1.50, 1.20, 1.90), ("pickup_truck", 1.85, 1.65, 2.15),
    ("computer_terminal", 1.65, 1.30, 2.10), ("vending_machine", 1.95, 1.75, 2.20), ("spaceship", 16.0, 10.0, 25.0),
    ("cactus", 2.40, 1.40, 3.80), ("rock_boulder", 1.60, 0.90, 2.80), ("mushroom_giant", 2.20, 1.40, 3.20),
    ("sailboat", 7.50, 5.00, 11.0), ("rowboat", 0.70, 0.50, 0.95), ("archway", 3.60, 2.80, 4.60),
    ("cannon", 1.20, 0.90, 1.60), ("totem_pole", 4.50, 3.00, 6.50), ("windmill_ruin", 11.0, 7.5, 15.5),
]
_ADJECTIVES = ["rusty", "weathered", "ancient", "mossy", "wooden", "stylized", "low-poly", "metallic", "painted", "pixel"]
_SIZE_MODS = [("tiny", 0.65), ("miniature", 0.55), ("small", 0.78), ("", 1.0), ("large", 1.35), ("giant", 1.75), ("colossal", 2.25)]

VENDOR_LIST = [
    "Harborworks Digital", "Runware Inc", "Cloudflare Workers", "OpenRouter AI", "Stripe Canada", "IONOS Hosting",
    "HarborCraft Studio", "Kestrel Optics", "BlueStone HVAC", "IronRidge Roofing", "BrightPath Dental",
    "SummitCamp Gear", "Cobalt Works", "Oakwood Millwork", "SilverCreek Vet", "ClearWater Plumbing",
    "MapleGrove Foods", "ApexTools Corp", "Horizon Freight", "Granite Peak Tech", "Driftwood Roasters",
    "Cascade Marine", "Veritas Legal", "Cornerstone CPA", "Crestline Ortho", "Redwood Builders",
    "Tempo Fitness", "Verve Audio", "Meridian Desk", "Tundra Apparel",
]

PERSON_NAMES = [
    "Jordan Mercer", "Priya Ramanathan", "Carlos Mendoza", "Hannah Lindstrom", "Devon Brooks", "Nadia Al-Mansoor",
    "Tyler Kowalczyk", "Mei-Ling Zhou", "Gavin O'Connor", "Sonia Benitez", "Kieran Gallagher", "Tessa Vermeulen",
    "Claire Beaumont", "Mateusz Zielinski", "Yuki Watanabe", "Rachelle Gagnon", "Omar El-Sayed", "Caleb Vance",
    "Fatima Zahra", "Henrik Solberg", "Isabela Rojas", "Sanjay Deshmukh", "Natalie Cho", "Dominic Moreau",
    "Aisha Siddiqui", "Bram Van Dijk", "Keiko Tanaka", "Trevor Holloway", "Lucia Conti", "Rohan Kulkarni",
]

ACTION_ITEMS = [
    "billing", "auth", "exports", "webhooks", "caching", "search", "analytics", "notifications",
    "reporting", "backup", "security", "compliance", "routing", "indexing", "sync", "logging",
    "monitoring", "deploy",
]

PRICE_ITEMS = [
    ("coffee_mug", 14.0, 9.0, 22.0), ("usb_cable", 12.0, 7.0, 20.0), ("mechanical_keyboard", 130.0, 85.0, 210.0),
    ("noise_canceling_headphones", 260.0, 170.0, 380.0), ("standing_desk", 480.0, 320.0, 720.0),
    ("ergonomic_chair", 550.0, 350.0, 900.0), ("cloud_vps_monthly", 28.0, 15.0, 65.0), ("saas_pro_seat", 29.0, 18.0, 49.0),
    ("domestic_flight", 290.0, 160.0, 480.0), ("transatlantic_flight", 820.0, 520.0, 1350.0),
    ("restaurant_lunch", 19.0, 12.0, 30.0), ("team_dinner", 180.0, 110.0, 320.0), ("winter_jacket", 190.0, 110.0, 320.0),
    ("running_shoes", 140.0, 95.0, 200.0), ("portable_monitor", 210.0, 140.0, 320.0), ("ssd_drive_2tb", 155.0, 115.0, 220.0),
    ("espresso_machine", 580.0, 350.0, 950.0), ("car_oil_change", 75.0, 50.0, 115.0),
    ("wireless_mouse", 45.0, 25.0, 85.0), ("laptop_stand", 38.0, 22.0, 65.0), ("webcam_4k", 145.0, 95.0, 210.0),
    ("backpack_travel", 125.0, 80.0, 195.0), ("desk_lamp", 48.0, 28.0, 80.0), ("usb_hub_dock", 95.0, 55.0, 160.0),
]

DURATION_ITEMS = [
    ("boil_eggs", 9.0, 7.0, 12.0), ("espresso_shot", 0.5, 0.4, 0.7), ("unit_test_suite", 2.5, 1.0, 5.0),
    ("docker_build", 4.5, 2.0, 9.0), ("sprint_standup", 15.0, 10.0, 20.0), ("urban_bus_commute", 32.0, 20.0, 50.0),
    ("bake_sourdough_loaf", 45.0, 35.0, 60.0), ("tire_rotation", 40.0, 25.0, 60.0), ("dental_cleaning", 50.0, 35.0, 65.0),
    ("deep_code_review", 35.0, 20.0, 55.0), ("full_db_restore", 95.0, 50.0, 180.0), ("short_haul_flight", 110.0, 75.0, 160.0),
    ("quarterly_board_meeting", 120.0, 90.0, 180.0), ("phone_battery_charge", 65.0, 45.0, 95.0),
    ("pasta_dinner_prep", 25.0, 18.0, 35.0), ("marathon_run", 240.0, 180.0, 320.0), ("home_deep_clean", 180.0, 120.0, 260.0),
    ("ci_e2e_pipeline", 14.0, 8.0, 24.0), ("weekly_1on1_sync", 30.0, 25.0, 45.0), ("ssl_cert_renewal", 3.0, 1.0, 8.0),
    ("coffee_pour_over", 4.0, 3.0, 5.5), ("airport_security_line", 25.0, 12.0, 45.0),
    ("dishwasher_cycle", 130.0, 95.0, 170.0), ("microwave_reheat", 2.0, 1.0, 4.0),
]

WEIGHT_ITEMS = [
    ("smartphone", 0.19, 0.16, 0.24), ("paperback_book", 0.35, 0.22, 0.55), ("laptop_ultrabook", 1.30, 1.00, 1.65),
    ("gallon_milk", 3.90, 3.70, 4.10), ("carry_on_suitcase", 9.5, 6.5, 13.0), ("checked_luggage", 22.0, 17.0, 26.0),
    ("microwave_oven", 13.5, 10.0, 18.0), ("desktop_tower", 11.0, 8.0, 16.0), ("mountain_bike", 13.5, 11.0, 16.5),
    ("office_chair", 18.0, 13.5, 24.0), ("espresso_bag", 0.50, 0.25, 1.00), ("parcel_envelope", 0.25, 0.08, 0.60),
    ("washer_appliance", 72.0, 58.0, 88.0), ("electric_guitar", 3.6, 3.0, 4.4), ("cat_adult", 4.5, 3.5, 6.0),
    ("golden_retriever", 31.0, 25.0, 36.0), ("cast_iron_skillet", 3.4, 2.5, 4.5), ("toolbox_loaded", 8.5, 5.5, 13.0),
    ("tennis_racket", 0.31, 0.27, 0.36), ("watermelon", 7.0, 4.5, 10.5), ("toaster_oven", 5.5, 4.0, 7.5),
    ("car_battery", 18.5, 15.0, 23.0), ("yoga_mat", 1.4, 0.9, 2.2), ("backpack_loaded", 6.5, 4.0, 10.0),
]

LATENCY_ITEMS = [
    ("in_memory_cache_hit", 0.4, 0.15, 1.2), ("local_ssd_read", 1.2, 0.4, 3.0), ("indexed_sql_lookup", 6.5, 2.5, 15.0),
    ("same_region_rpc", 4.0, 1.5, 10.0), ("json_auth_verify", 12.0, 5.0, 25.0), ("cross_coast_http_call", 75.0, 55.0, 110.0),
    ("transatlantic_api_call", 135.0, 95.0, 190.0), ("pdf_render_job", 320.0, 180.0, 600.0),
    ("serverless_cold_start", 680.0, 350.0, 1400.0), ("complex_analytics_query", 950.0, 450.0, 2200.0),
    ("tls_handshake_rtt", 28.0, 15.0, 55.0), ("dns_recursive_resolve", 22.0, 10.0, 48.0),
    ("image_thumbnail_resize", 55.0, 25.0, 110.0), ("webhook_delivery", 190.0, 90.0, 420.0),
    ("llm_first_token", 450.0, 220.0, 900.0), ("redis_ping_pong", 0.6, 0.2, 1.5),
    ("graphql_list_query", 38.0, 18.0, 75.0), ("s3_small_object_get", 42.0, 20.0, 90.0),
    ("bcrypt_password_hash", 95.0, 60.0, 160.0), ("stripe_checkout_create", 260.0, 160.0, 440.0),
    ("email_smtp_relay", 340.0, 180.0, 650.0), ("healthcheck_probe", 3.5, 1.2, 8.0),
    ("csv_stream_export", 210.0, 100.0, 450.0), ("search_vector_lookup", 24.0, 10.0, 52.0),
]

TEAM_ITEMS = [
    ("pair_programming_pod", 2.0, 2.0, 3.0), ("early_seed_startup", 5.0, 3.0, 9.0),
    ("agile_scrum_squad", 7.0, 5.0, 10.0), ("string_quartet", 4.0, 4.0, 4.0), ("basketball_lineup", 5.0, 5.0, 5.0),
    ("restaurant_kitchen_shift", 8.0, 5.0, 12.0), ("hospital_er_shift", 16.0, 11.0, 24.0),
    ("series_a_engineering_org", 28.0, 18.0, 45.0), ("orchestra_symphony", 75.0, 55.0, 95.0),
    ("university_department", 32.0, 18.0, 55.0), ("regional_sales_division", 42.0, 25.0, 68.0),
    ("tech_workshop_cohort", 22.0, 14.0, 34.0), ("fire_station_crew", 10.0, 6.0, 14.0),
    ("film_indie_crew", 18.0, 10.0, 32.0), ("design_studio_team", 9.0, 5.0, 15.0),
    ("soccer_starting_eleven", 11.0, 11.0, 11.0), ("baseball_field_team", 9.0, 9.0, 9.0),
    ("podcast_production_crew", 3.0, 2.0, 5.0), ("oncall_incident_brigade", 6.0, 4.0, 9.0),
    ("retail_store_shift", 7.0, 4.0, 12.0), ("clinical_trial_panel", 12.0, 8.0, 18.0),
    ("jazz_quintet", 5.0, 5.0, 5.0), ("conference_track_committee", 14.0, 8.0, 22.0),
    ("series_b_company", 85.0, 55.0, 130.0),
]


def _load_clairic_log(path: Path, rng: random.Random) -> dict[str, list[dict]]:
    """Load real Clairic logs and split 80/10/10 strictly by unique normalized `state` string."""
    by_state: dict[str, list[dict]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            state = str(row.get("state") or "").strip()
            if not state:
                continue
            by_state.setdefault(state.lower(), []).append(row)

    keys = sorted(by_state.keys())
    rng.shuffle(keys)
    n = len(keys)
    tr_end = max(1, int(round(n * 0.80)))
    va_end = max(tr_end + 1, int(round(n * 0.90)))
    split_keys = {"train": keys[:tr_end], "val": keys[tr_end:va_end], "test": keys[va_end:]}

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for sp, k_list in split_keys.items():
        for sk in k_list:
            for raw in by_state[sk]:
                state = str(raw["state"]).strip()
                schema = raw.get("schema") or {}
                answers = raw.get("answers") or {}
                for fname, spec in schema.items():
                    ans = answers.get(fname) or {}
                    kind = spec.get("type", "text")
                    instr = str(spec.get("instructions") or "")
                    if kind == "estimate":
                        med = ans.get("median") if ans.get("median") is not None else ans.get("value")
                        mean_v = ans.get("mean") if ans.get("mean") is not None else med
                        p10 = ans.get("p10") if ans.get("p10") is not None else med
                        p90 = ans.get("p90") if ans.get("p90") is not None else med
                        if med is None:
                            continue
                        p10_v, med_v, p90_v = sorted([float(p10), float(med), float(p90)])
                        out[sp].append({
                            "task": "extract",
                            "source": "clairic_log",
                            "field_name": fname,
                            "kind": "estimate",
                            "instructions": instr,
                            "state": state,
                            "min_val": float(spec.get("min", 0.05)),
                            "max_val": float(spec.get("max", 30.0)),
                            "p10": p10_v,
                            "median": med_v,
                            "p90": p90_v,
                            "mean": float(mean_v),
                            "is_null": False,
                            "spans": [],
                            "value_str": None,
                            "entity_ids": [f"clairic_state:{sk}"],
                        })
                    elif kind in ("number", "text"):
                        val = ans.get("value")
                        is_null = val is None
                        spans: list[list[int]] = []
                        v_str = None if is_null else str(val)
                        if not is_null and v_str:
                            m = re.search(re.escape(v_str), state, flags=re.IGNORECASE)
                            if m:
                                spans.append([m.start(), m.end()])
                            else:
                                continue  # skip ungrounded numbers without exact substring match
                        out[sp].append({
                            "task": "extract",
                            "source": "clairic_log",
                            "field_name": fname,
                            "kind": kind,
                            "instructions": instr,
                            "state": state,
                            "min_val": None,
                            "max_val": None,
                            "is_null": is_null,
                            "spans": spans,
                            "value_str": v_str,
                            "entity_ids": [f"clairic_state:{sk}"],
                        })
    return out


def _gen_synthetic_extract(rng: random.Random, split: str) -> dict:
    mode = rng.choices(["estimate", "number", "text", "list"], weights=[0.35, 0.25, 0.25, 0.15], k=1)[0]

    if mode == "estimate":
        domain = rng.choice(["height_meters", "price_usd", "duration_minutes", "weight_kg", "latency_ms", "team_size"])
        if domain == "height_meters":
            oid, base_v, base_lo, base_hi = rng.choice(_split_pool(SCALE_OBJECTS, split))
            adj = rng.choice(_ADJECTIVES)
            sz_lbl, mult = rng.choice(_SIZE_MODS)
            desc = f"{sz_lbl} {adj} {oid.replace('_', ' ')}".strip()
            instr = "Estimate the real-world standing height of this item in meters."
            lo_b, hi_b = 0.05, 30.0
            ent_tag = f"ext_obj:{oid}"
        elif domain == "price_usd":
            oid, base_v, base_lo, base_hi = rng.choice(_split_pool(PRICE_ITEMS, split))
            qual = rng.choice(["budget", "standard", "mid-range", "premium"])
            mult = {"budget": 0.75, "standard": 1.0, "mid-range": 1.05, "premium": 1.4}[qual]
            desc = f"{qual} {oid.replace('_', ' ')} retail listing"
            instr = "Estimate typical US retail price in USD."
            lo_b, hi_b = 1.0, 2000.0
            ent_tag = f"ext_price:{oid}"
        elif domain == "duration_minutes":
            oid, base_v, base_lo, base_hi = rng.choice(_split_pool(DURATION_ITEMS, split))
            desc = f"typical {oid.replace('_', ' ')} session"
            mult = 1.0
            instr = "Estimate expected duration in minutes."
            lo_b, hi_b = 0.1, 400.0
            ent_tag = f"ext_dur:{oid}"
        elif domain == "weight_kg":
            oid, base_v, base_lo, base_hi = rng.choice(_split_pool(WEIGHT_ITEMS, split))
            desc = f"standard packaged {oid.replace('_', ' ')}"
            mult = 1.0
            instr = "Estimate physical weight in kilograms."
            lo_b, hi_b = 0.05, 150.0
            ent_tag = f"ext_wt:{oid}"
        elif domain == "latency_ms":
            oid, base_v, base_lo, base_hi = rng.choice(_split_pool(LATENCY_ITEMS, split))
            desc = f"production {oid.replace('_', ' ')} under normal load"
            mult = 1.0
            instr = "Estimate p50 latency in milliseconds."
            lo_b, hi_b = 0.1, 3000.0
            ent_tag = f"ext_lat:{oid}"
        else:
            oid, base_v, base_lo, base_hi = rng.choice(_split_pool(TEAM_ITEMS, split))
            desc = f"typical {oid.replace('_', ' ')} headcount"
            mult = 1.0
            instr = "Estimate typical team or group headcount."
            lo_b, hi_b = 1.0, 150.0
            ent_tag = f"ext_team:{oid}"

        p50 = max(lo_b, min(hi_b * 0.98, round(base_v * mult, 3)))
        p10 = max(lo_b, min(p50, round(base_lo * mult, 3)))
        p90 = max(p50, min(hi_b, round(base_hi * mult, 3)))
        mean_v = round(0.5 * (p50 + 0.5 * (p10 + p90)), 3)
        return {
            "task": "extract",
            "source": "synthetic",
            "field_name": domain,
            "kind": "estimate",
            "instructions": instr,
            "state": desc,
            "min_val": lo_b,
            "max_val": hi_b,
            "p10": p10,
            "median": p50,
            "p90": p90,
            "mean": mean_v,
            "is_null": False,
            "spans": [],
            "value_str": None,
            "entity_ids": [ent_tag],
        }

    # Multi-field shared document builder for number, text, and list modes:
    # Forces the model to read `Field: <name> (<kind>)` instead of memorizing single-field sentence templates.
    vend = rng.choice(_split_pool(VENDOR_LIST, split))
    person = rng.choice(_split_pool(PERSON_NAMES, split))
    acts = _split_pool(ACTION_ITEMS, split)
    chosen_mods = rng.sample(acts, k=rng.randint(2, min(3, len(acts))))
    lat_svc = rng.choice(_split_pool(LATENCY_ITEMS, split))[0].replace("_", "-")
    inv = f"INV-{rng.randint(1000, 9999)}"
    amt = f"{rng.uniform(12.0, 980.0):.2f}"
    qty = str(rng.choice([2, 4, 8, 12, 24, 50, 100]))
    port = str(rng.choice([443, 3000, 5432, 6379, 8080, 8443, 9090]))
    tsec = str(rng.choice([5, 10, 15, 30, 60, 120]))

    doc_type = rng.choice(["invoice", "service"])
    if doc_type == "invoice":
        inc_v = rng.random() < 0.78
        inc_p = rng.random() < 0.75
        inc_i = rng.random() < 0.78
        inc_a = rng.random() < 0.78
        inc_q = rng.random() < 0.72
        inc_m = rng.random() < 0.65

        clauses: list[str] = []
        entity_ids: list[str] = []
        field_vals: dict[str, tuple[str, str, str | None]] = {}

        if inc_v:
            entity_ids.append(f"ext_vend:{vend}")
        if inc_p:
            entity_ids.append(f"ext_person:{person}")
        if inc_m:
            entity_ids.extend(f"ext_act:{a}" for a in chosen_mods)

        clauses.append(
            rng.choice([
                f"Invoice {inv}" if inc_i else "Billing statement",
                f"Purchase order {inv}" if inc_i else "Order summary",
                f"Receipt #{inv}" if inc_i else "Payment receipt",
            ])
        )
        if inc_v:
            clauses.append(rng.choice([f"from {vend}", f"issued by {vend}", f"vendor {vend}"]))
        if inc_p:
            clauses.append(rng.choice([f"contact {person}", f"prepared by {person}", f"submitted by {person}"]))
        if inc_q:
            clauses.append(rng.choice([f"for {qty} units", f"qty {qty} seats"]))
        if inc_a:
            clauses.append(rng.choice([f"total ${amt} USD", f"amount ${amt} CAD due net 30"]))
        if inc_m:
            clauses.append(f"covering {', '.join(chosen_mods)} modules")

        state = " ".join(clauses) + "."
        candidates = [
            ("vendor_name", "text", "Extract the vendor or merchant name, or null if absent.", vend if inc_v else None),
            ("contact_name", "text", "Extract the person full name if present, else null.", person if inc_p else None),
            ("invoice_id", "text", "Extract invoice identifier if stated, else null.", inv if inc_i else None),
            ("total_amount", "number", "Invoice total numeric amount if present, else null.", amt if inc_a else None),
            ("quantity", "number", "Explicit unit quantity if stated, else null.", qty if inc_q else None),
            ("port", "number", "Explicit TCP port number if stated, else null.", None),
            ("modules", "list", "List all enabled product modules.", ", ".join(chosen_mods) if inc_m else None),
        ]
    else:
        inc_v = rng.random() < 0.72
        inc_p = rng.random() < 0.75
        inc_pt = rng.random() < 0.75
        inc_ts = rng.random() < 0.75
        inc_m = rng.random() < 0.65

        entity_ids = [f"ext_lat:{lat_svc.replace('-', '_')}"]
        if inc_v:
            entity_ids.append(f"ext_vend:{vend}")
        if inc_p:
            entity_ids.append(f"ext_person:{person}")
        if inc_m:
            entity_ids.extend(f"ext_act:{a}" for a in chosen_mods)

        clauses = [f"Service {lat_svc}" + (f" for {vend}" if inc_v else " on internal cluster")]
        if inc_p:
            clauses.append(f"owner {person}")
        if inc_pt:
            clauses.append(rng.choice([f"listening on port {port} over TLS", f"bound to :{port}"]))
        if inc_ts:
            clauses.append(rng.choice([f"with {tsec}s request timeout", f"timeout={tsec}s"]))
        if inc_m:
            clauses.append(f"enables {', '.join(chosen_mods)}")

        state = "; ".join(clauses) + "."
        candidates = [
            ("vendor_name", "text", "Extract the vendor or merchant name, or null if absent.", vend if inc_v else None),
            ("contact_name", "text", "Extract the person full name if present, else null.", person if inc_p else None),
            ("port", "number", "Explicit TCP port number if stated, else null.", port if inc_pt else None),
            ("timeout_seconds", "number", "Explicit timeout duration in seconds if stated, else null.", tsec if inc_ts else None),
            ("total_amount", "number", "Invoice total numeric amount if present, else null.", None),
            ("modules", "list", "List all enabled product modules.", ", ".join(chosen_mods) if inc_m else None),
        ]

    # Pick field matching chosen mode (number/text/list)
    by_kind = [c for c in candidates if c[1] == mode]
    fname, kind, instr, val = rng.choice(by_kind if by_kind else candidates)
    is_null = val is None
    spans: list[list[int]] = []
    if not is_null:
        if kind == "list":
            for part in chosen_mods:
                s = state.find(part)
                if s >= 0:
                    spans.append([s, s + len(part)])
        else:
            s = state.find(val)
            if s >= 0:
                spans.append([s, s + len(val)])
            else:
                is_null = True
                val = None

    return {
        "task": "extract",
        "source": "synthetic",
        "field_name": fname,
        "kind": kind,
        "instructions": instr,
        "state": state,
        "min_val": None,
        "max_val": None,
        "is_null": is_null,
        "spans": spans,
        "value_str": val,
        "entity_ids": sorted(set(entity_ids)),
    }


_NO_SPACE_BEFORE = {".", ",", ";", ":", "!", "?", "%", ")", "]", "}", "'s", "n't", "'re", "'ve", "'ll", "'d", "'m", "'"}
_NO_SPACE_AFTER = {"(", "[", "{", "$", "#"}


def _detokenize_with_spans(tokens: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Reconstruct readable text from word tokens while tracking exact character spans per token."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    prev_tok = ""
    for idx, tok in enumerate(tokens):
        if idx > 0 and tok not in _NO_SPACE_BEFORE and prev_tok not in _NO_SPACE_AFTER:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(tok)
        cursor += len(tok)
        spans.append((start, cursor))
        prev_tok = tok
    return "".join(parts), spans


def _collect_ner_spans(
    tok_spans: Sequence[tuple[int, int]],
    tags: Sequence[int],
    label_names: Sequence[str],
    bio: bool,
) -> dict[str, list[tuple[int, int]]]:
    """Group contiguous NER tags into `{canonical_type: [(char_start, char_end), ...]}`."""
    alias_map = {
        "PER": "person",
        "ORG": "organization",
        "LOC": "location",
        "MISC": "miscellaneous",
        "art": "art",
        "building": "building",
        "event": "event",
        "location": "location",
        "organization": "organization",
        "other": "other",
        "person": "person",
        "product": "product",
    }
    by_type: dict[str, list[tuple[int, int]]] = {}
    cur_type: str | None = None
    cur_s = cur_e = -1

    def _flush() -> None:
        nonlocal cur_type, cur_s, cur_e
        if cur_type is not None and cur_e > cur_s:
            by_type.setdefault(cur_type, []).append((cur_s, cur_e))
        cur_type = None
        cur_s = cur_e = -1

    for idx, tag_id in enumerate(tags):
        if idx >= len(tok_spans):
            break
        raw_lbl = label_names[tag_id] if 0 <= tag_id < len(label_names) else "O"
        if raw_lbl == "O":
            _flush()
            continue
        cs, ce = tok_spans[idx]
        if bio:
            prefix, _, base = raw_lbl.partition("-")
            canon = alias_map.get(base or raw_lbl, (base or raw_lbl).lower())
            if prefix == "B" or cur_type != canon:
                _flush()
                cur_type, cur_s, cur_e = canon, cs, ce
            else:
                cur_e = ce
        else:
            canon = alias_map.get(raw_lbl, raw_lbl.lower())
            if cur_type == canon:
                cur_e = ce
            else:
                _flush()
                cur_type, cur_s, cur_e = canon, cs, ce
    _flush()
    return by_type


def _ner_split_rows(
    ds_split,
    label_names: Sequence[str],
    bio: bool,
    split_tag: str,
    src_name: str,
    limit: int,
    rng: random.Random,
) -> list[dict]:
    if limit <= 0:
        return []
    alias_types = sorted({"person", "organization", "location", "product", "event", "building", "art"} if not bio else {"person", "organization", "location"})
    rows_out: list[dict] = []
    idxs = list(range(len(ds_split)))
    rng.shuffle(idxs)
    for r_i in idxs:
        item = ds_split[r_i]
        tokens = item.get("tokens") or []
        tags = item.get("ner_tags") or []
        if len(tokens) < 5 or len(tokens) > 120 or len(tokens) != len(tags):
            continue
        text, tok_spans = _detokenize_with_spans(tokens)
        by_type = _collect_ner_spans(tok_spans, tags, label_names, bio=bio)
        if not by_type:
            continue
        ent_id = f"ner:{src_name}:{split_tag}:{r_i}"
        for ent_type, sp_list in by_type.items():
            kind = "list" if len(sp_list) > 1 else rng.choice(["text", "list"])
            vals = [text[s:e] for s, e in sp_list]
            rows_out.append({
                "task": "extract",
                "source": src_name,
                "field_name": ent_type,
                "kind": kind,
                "instructions": f"Extract {ent_type} from the text, or null if absent.",
                "state": text,
                "min_val": None,
                "max_val": None,
                "is_null": False,
                "spans": [[s, e] for s, e in sp_list],
                "value_str": ", ".join(vals) if kind == "list" else vals[0],
                "entity_ids": [ent_id],
            })
            if len(rows_out) >= limit:
                return rows_out
        # Negative null sample on same passage
        absent = [t for t in alias_types if t not in by_type]
        if absent and rng.random() < 0.45:
            neg_t = rng.choice(absent)
            rows_out.append({
                "task": "extract",
                "source": src_name,
                "field_name": neg_t,
                "kind": "text",
                "instructions": f"Extract {neg_t} from the text, or null if absent.",
                "state": text,
                "min_val": None,
                "max_val": None,
                "is_null": True,
                "spans": [],
                "value_str": None,
                "entity_ids": [ent_id],
            })
            if len(rows_out) >= limit:
                return rows_out
    return rows_out


def _load_hf_extract_datasets(
    rng: random.Random,
    squad_counts: tuple[int, int, int],
    ner_counts: tuple[int, int, int],
) -> dict[str, list[dict]]:
    """Load real open-domain HF datasets (`rajpurkar/squad_v2`, `lhoestq/conll2003`, `DFKI-SLT/few-nerd`) with zero leakage."""
    from datasets import load_dataset

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    s_tr_n, s_va_n, s_te_n = squad_counts
    n_tr_n, n_va_n, n_te_n = ner_counts

    if any(x > 0 for x in squad_counts):
        print("Downloading rajpurkar/squad_v2 for universal extractive + null QA...")
        sq = load_dataset("rajpurkar/squad_v2")

        def _convert_squad(row: dict, split_prefix: str = "") -> dict | None:
            ctx = str(row.get("context") or "")
            q = str(row.get("question") or "").strip()
            title = str(row.get("title") or "unknown").strip()
            ans = row.get("answers") or {}
            texts = ans.get("text") or []
            starts = ans.get("answer_start") or []
            if not ctx or not q:
                return None
            if texts and starts:
                a_txt = str(texts[0])
                a_st = int(starts[0])
                a_en = a_st + len(a_txt)
                if a_en > len(ctx) or a_en > 1800 or ctx[a_st:a_en] != a_txt:
                    idx = ctx.find(a_txt)
                    if idx < 0 or idx + len(a_txt) > 1800:
                        return None
                    a_st, a_en = idx, idx + len(a_txt)
                return {
                    "task": "extract",
                    "source": "squad_v2",
                    "field_name": "answer",
                    "kind": "text",
                    "instructions": q,
                    "state": ctx,
                    "min_val": None,
                    "max_val": None,
                    "is_null": False,
                    "spans": [[a_st, a_en]],
                    "value_str": a_txt,
                    "entity_ids": [f"squad:{split_prefix}{title}"],
                }
            if len(ctx) > 1800:
                return None
            return {
                "task": "extract",
                "source": "squad_v2",
                "field_name": "answer",
                "kind": "text",
                "instructions": q,
                "state": ctx,
                "min_val": None,
                "max_val": None,
                "is_null": True,
                "spans": [],
                "value_str": None,
                "entity_ids": [f"squad:{split_prefix}{title}"],
            }

        def _take_balanced(pool_rows: list[dict], target_n: int) -> list[dict]:
            if target_n <= 0 or not pool_rows:
                return []
            pos = [r for r in pool_rows if not r["is_null"]]
            neg = [r for r in pool_rows if r["is_null"]]
            rng.shuffle(pos)
            rng.shuffle(neg)
            n_neg = min(len(neg), int(round(target_n * 0.42)))
            n_pos = min(len(pos), target_n - n_neg)
            sel = pos[:n_pos] + neg[:n_neg]
            rng.shuffle(sel)
            return sel

        tr_titles: set[str] = set()
        tr_pool: list[dict] = []
        for r in sq["train"]:
            conv = _convert_squad(r)
            if conv is not None:
                tr_titles.add(str(r.get("title") or "unknown").strip())
                tr_pool.append(conv)
        out["train"].extend(_take_balanced(tr_pool, s_tr_n))

        val_by_title: dict[str, list[dict]] = {}
        for r in sq["validation"]:
            title = str(r.get("title") or "unknown").strip()
            if title in tr_titles:
                continue
            conv = _convert_squad(r, split_prefix="eval:")
            if conv is not None:
                val_by_title.setdefault(title, []).append(conv)
        titles_sorted = sorted(val_by_title.keys())
        rng.shuffle(titles_sorted)
        half = len(titles_sorted) // 2
        va_pool = [x for t in titles_sorted[:half] for x in val_by_title[t]]
        te_pool = [x for t in titles_sorted[half:] for x in val_by_title[t]]
        out["val"].extend(_take_balanced(va_pool, s_va_n))
        out["test"].extend(_take_balanced(te_pool, s_te_n))
        print(f"Loaded SQuAD v2 extract rows: train={len(out['train'])} val={len(out['val'])} test={len(out['test'])}")

    if any(x > 0 for x in ner_counts):
        print("Downloading DFKI-SLT/few-nerd (inter) for commercial-safe open NER extract...")
        fnerd = load_dataset("DFKI-SLT/few-nerd", "inter")
        fnerd_labels = list(fnerd["train"].features["ner_tags"].feature.names)

        for sp_dst, sp_src, tot in (("train", "train", n_tr_n), ("val", "validation", n_va_n), ("test", "test", n_te_n)):
            if tot <= 0:
                continue
            out[sp_dst].extend(_ner_split_rows(fnerd[sp_src], fnerd_labels, False, sp_dst, "few_nerd", tot, rng))
        print(f"Total real HF extract rows: train={len(out['train'])} val={len(out['val'])} test={len(out['test'])}")

    return out


def verify_extract_disjoint(train_rows: Sequence[dict], val_rows: Sequence[dict], test_rows: Sequence[dict]) -> dict[str, int]:
    tr_ent = {e for r in train_rows for e in r.get("entity_ids", [])}
    va_ent = {e for r in val_rows for e in r.get("entity_ids", [])}
    te_ent = {e for r in test_rows for e in r.get("entity_ids", [])}
    if tr_ent & va_ent or tr_ent & te_ent:
        raise AssertionError(f"Extract entity/prompt leakage: train&val={sorted(tr_ent & va_ent)[:3]}")
    return {"train_entities": len(tr_ent), "val_entities": len(va_ent), "test_entities": len(te_ent)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate prompt/entity-disjoint datasets for One For All Extract.")
    ap.add_argument("--out-dir", default="data/ofa-extract")
    ap.add_argument("--clairic-log", default="", help="Optional path to logged extraction-*.jsonl.")
    ap.add_argument("--use-hf-datasets", action="store_true", help="Mix SQuAD v2 + Few-NERD open corpora.")
    ap.add_argument("--squad-train", type=int, default=24000)
    ap.add_argument("--squad-val", type=int, default=600)
    ap.add_argument("--squad-test", type=int, default=600)
    ap.add_argument("--ner-train", type=int, default=12000)
    ap.add_argument("--ner-val", type=int, default=400)
    ap.add_argument("--ner-test", type=int, default=400)
    ap.add_argument("--syn-train", type=int, default=6000)
    ap.add_argument("--syn-val", type=int, default=400)
    ap.add_argument("--syn-test", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    if args.clairic_log and Path(args.clairic_log).exists():
        real = _load_clairic_log(Path(args.clairic_log), rng)
        for sp in ("train", "val", "test"):
            splits[sp].extend(real[sp])
        print(f"Loaded extraction logs: train={len(real['train'])} val={len(real['val'])} test={len(real['test'])}")

    if args.use_hf_datasets:
        hf = _load_hf_extract_datasets(
            rng,
            squad_counts=(args.squad_train, args.squad_val, args.squad_test),
            ner_counts=(args.ner_train, args.ner_val, args.ner_test),
        )
        for sp in ("train", "val", "test"):
            splits[sp].extend(hf[sp])

    for sp, n in (("train", args.syn_train), ("val", args.syn_val), ("test", args.syn_test)):
        splits[sp].extend(_gen_synthetic_extract(rng, sp) for _ in range(n))
        rng.shuffle(splits[sp])

    counts = verify_extract_disjoint(splits["train"], splits["val"], splits["test"])
    print(f"Disjoint Tact Extract check PASSED: {counts}")
    for sp in ("train", "val", "test"):
        with open(out / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in splits[sp]:
                f.write(json.dumps(r) + "\n")
    print(f"Wrote train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} to {out}")


if __name__ == "__main__":
    main()
