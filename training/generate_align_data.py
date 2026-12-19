"""Generate strictly disjoint combinatorial Alignment datasets across 6 domains."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence, TypeVar

T = TypeVar("T")

DOMAINS = (
    "bank_receipts",
    "csv_schema",
    "sku_catalog",
    "crm_dedupe",
    "3d_bones",
    "estimate_diff",
)


def _split_pool(items: Sequence[T], split: str) -> list[T]:
    """Deterministically partition a pool into strictly disjoint 70% train / 15% val / 15% test slices."""
    n = len(items)
    t_end = max(1, int(round(n * 0.70)))
    v_end = max(t_end + 1, int(round(n * 0.85)))
    if split == "train":
        return list(items[:t_end])
    if split == "val":
        return list(items[t_end:v_end])
    if split == "test":
        return list(items[v_end:])
    raise ValueError(f"Unknown split: {split}")


def _typo(word: str, rng: random.Random) -> str:
    if len(word) <= 3:
        return word
    idx = rng.randint(1, len(word) - 2)
    op = rng.choice(["drop", "swap", "dup"])
    if op == "drop":
        return word[:idx] + word[idx + 1 :]
    if op == "swap":
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    return word[:idx] + word[idx] + word[idx:]


def _finalize(
    domain: str,
    mode: str,
    left_tagged: list[tuple[str, int]],
    right_tagged: list[tuple[str, int]],
    entity_ids: list[str],
    rng: random.Random,
    rel_by_pid: dict[int, str] | None = None,
) -> dict:
    rng.shuffle(left_tagged)
    rng.shuffle(right_tagged)

    right_pos = {pid: j for j, (_, pid) in enumerate(right_tagged) if pid >= 0}
    matches: list[list[int]] = []
    match_relations: list[str] = []
    for i, (_, pid) in enumerate(left_tagged):
        if pid >= 0 and pid in right_pos:
            matches.append([i, right_pos[pid]])
            match_relations.append(rel_by_pid.get(pid, "exact") if rel_by_pid else "exact")

    return {
        "domain": domain,
        "mode": mode,
        "left": [x[0] for x in left_tagged],
        "right": [x[0] for x in right_tagged],
        "matches": matches,
        "match_relations": match_relations,
        "entity_ids": sorted(set(entity_ids)),
    }


# ---------------------------------------------------------------------------
# 1. Bank <-> Receipts (60 vendors, FX spread, settlement lag, 20% many_to_one)
# ---------------------------------------------------------------------------

BANK_VENDORS = [
    ("runware", "RUNWARE*INC", "Runware, Inc.", "GPU inference"),
    ("anthropic", "ANTHROPIC", "Anthropic PBC", "Claude API"),
    ("cloudflare", "CLOUDFLARE", "Cloudflare Inc", "Workers & R2"),
    ("openrouter", "OPENROUTER*AI", "OpenRouter, Inc", "LLM Credits"),
    ("stripe_fee", "STRIPE*FEE", "Stripe Canada", "Processing fee"),
    ("ionos", "IONOS*HOST", "IONOS Inc", "VPS & Mail"),
    ("amazon_ca", "AMZN MKTP CA", "Amazon.ca", "Hardware"),
    ("fal_ai", "FAL.AI*GEN", "fal.ai", "Voice & media"),
    ("namecheap", "NAMECHEAP", "Namecheap Inc", "Domain renewal"),
    ("github", "GITHUB*COP", "GitHub Inc", "Code seats"),
    ("runpod", "RUNPOD.IO", "RunPod Inc", "GPU pods"),
    ("posthog", "POSTHOG*CLD", "PostHog Inc", "Analytics"),
    ("hetzner", "HETZNER*ONL", "Hetzner Online", "Dedicated server"),
    ("digitalocean", "DIGITALOCEAN", "DigitalOcean LLC", "Droplets"),
    ("vercel", "VERCEL*PRO", "Vercel Inc", "Edge hosting"),
    ("supabase", "SUPABASE*DB", "Supabase Inc", "Managed Postgres"),
    ("linear", "LINEAR.APP", "Linear Orbit", "Issue tracker"),
    ("figma", "FIGMA*DESIGN", "Figma Inc", "UI seat"),
    ("notion", "NOTION LABS", "Notion Labs", "Workspace"),
    ("sentry", "SENTRY.IO", "Functional Software", "Error tracking"),
    ("datadog", "DATADOG*APM", "Datadog Inc", "Telemetry"),
    ("resend", "RESEND*MAIL", "Resend Inc", "Transactional mail"),
    ("twilio", "TWILIO*SMS", "Twilio Inc", "SMS verify"),
    ("sendgrid", "SENDGRID*API", "Twilio SendGrid", "Email relay"),
    ("elevenlabs", "ELEVENLABS", "ElevenLabs Inc", "TTS credits"),
    ("openai", "OPENAI*CHAT", "OpenAI LLC", "API usage"),
    ("replicate", "REPLICATE*AI", "Replicate Inc", "Model runs"),
    ("modal", "MODAL LABS", "Modal Labs Inc", "Serverless GPU"),
    ("huggingface", "HUGGINGFACE", "Hugging Face Inc", "Pro compute"),
    ("weights_bias", "WANDB*ML", "Weights & Biases", "Experiment tracking"),
    ("home_depot", "HOME DEPOT #70", "The Home Depot Canada", "Jobsite supplies"),
    ("lowes", "LOWES CANADA", "Lowe's Home Centers", "Lumber & trim"),
    ("uline", "ULINE*SHIP", "Uline Canada Corp", "Shipping boxes"),
    ("staples", "STAPLES BUS", "Staples Professional", "Office toner"),
    ("canada_post", "CANADAPOST", "Canada Post Corp", "Parcel labels"),
    ("fedex", "FEDEX*GROUND", "FedEx Canada", "Freight label"),
    ("ups_ca", "UPS*CANADA", "UPS Canada Ltd", "Express courier"),
    ("rogers", "ROGERS*BUS", "Rogers Communications", "Fiber uplink"),
    ("bell_ca", "BELL CANADA", "Bell Business", "SIP trunk"),
    ("telus", "TELUS*MOBIL", "Telus Mobility", "Field tablets"),
    ("quickbooks", "INTUIT*QB", "Intuit QuickBooks", "Bookkeeping"),
    ("xero", "XERO*ACCT", "Xero Software", "Ledger seat"),
    ("gusto", "GUSTO*PAY", "Gusto Payroll", "Payroll run"),
    ("deel", "DEEL*CNTR", "Deel Inc", "Contractor payout"),
    ("slack", "SLACK*TECH", "Slack Technologies", "Team chat"),
    ("zoom", "ZOOM.US", "Zoom Video Comm", "Meetings"),
    ("loom", "LOOM*VIDEO", "Loom Inc", "Screen recordings"),
    ("adobe", "ADOBE*CREATIVE", "Adobe Systems", "Creative Cloud"),
    ("jetbrains", "JETBRAINS", "JetBrains s.r.o.", "IDE license"),
    ("porkbun", "PORKBUN*DOM", "Porkbun LLC", "TLD reg"),
    ("bunny_net", "BUNNY.NET", "BunnyWay d.o.o.", "CDN bandwidth"),
    ("backblaze", "BACKBLAZE", "Backblaze Inc", "B2 backup"),
    ("wasabi", "WASABI*S3", "Wasabi Tech", "Cold archive"),
    ("tailscale", "TAILSCALE", "Tailscale Inc", "Mesh VPN"),
    ("1password", "1PASSWORD", "AgileBits Inc", "Vault teams"),
    ("shopify", "SHOPIFY*PLUS", "Shopify Inc", "Storefront plan"),
    ("klaviyo", "KLAVIYO*MKT", "Klaviyo Inc", "Retention flows"),
    ("zendesk", "ZENDESK*SUP", "Zendesk Inc", "Support desk"),
    ("intercom", "INTERCOM*IO", "Intercom R&D", "Live chat"),
    ("canva", "CANVA*TEAMS", "Canva Pty Ltd", "Ad creatives"),
]

_FX_RATES = [("USD", 1.38), ("EUR", 1.49), ("GBP", 1.74), ("CAD", 1.00)]
_CARD_PREFIXES = ["", "SQ *", "PAYPAL *", "TST* ", "SP ", "POS "]
_MONTHS = [(10, "Oct"), (11, "Nov"), (12, "Dec")]


def _gen_bank_receipts(rng: random.Random, split: str) -> dict:
    pool = _split_pool(BANK_VENDORS, split)
    is_many_to_one = rng.random() < 0.22
    chosen = rng.sample(pool, k=rng.randint(4, min(7, len(pool))))
    entity_ids = [f"bank:{c[0]}" for c in chosen]

    left_tagged: list[tuple[str, int]] = []
    right_tagged: list[tuple[str, int]] = []
    rel_by_pid: dict[int, str] = {}
    pid = 0

    for idx, (_, bank_tag, inv_name, desc) in enumerate(chosen):
        mo_num, mo_name = rng.choice(_MONTHS)
        r_day = rng.randint(1, 24)
        b_day = min(28, r_day + rng.randint(0, 3))
        cur, rate = rng.choice(_FX_RATES)
        spread = rng.uniform(1.0, 1.028) if cur != "CAD" else 1.0
        prefix = rng.choice(_CARD_PREFIXES)
        bank_str = f"{prefix}{bank_tag}".strip()

        if is_many_to_one and idx == 0:
            amt1 = round(rng.uniform(14.0, 140.0), 2)
            amt2 = round(rng.uniform(14.0, 140.0), 2)
            total_cad = round((amt1 + amt2) * rate * spread, 2)
            left_tagged.append((f"Receipt {inv_name} ({desc}) #{rng.randint(1000,9999)} 2026-{mo_num:02d}-{r_day:02d} ${amt1:.2f} {cur}", pid))
            left_tagged.append((f"Receipt {inv_name} (add-on) #{rng.randint(1000,9999)} 2026-{mo_num:02d}-{r_day:02d} ${amt2:.2f} {cur}", pid))
            right_tagged.append((f"{bank_str} #{rng.randint(100,999)} {mo_name} {b_day:02d} {total_cad:.2f} CAD", pid))
            rel_by_pid[pid] = "split_match"
            pid += 1
            continue

        amt = round(rng.uniform(9.5, 320.0), 2)
        cad = round(amt * rate * spread, 2)
        left_tagged.append((f"{bank_str} #{rng.randint(100,999)} {mo_name} {b_day:02d} {cad:.2f} CAD", pid))
        right_tagged.append((f"Receipt {inv_name} ({desc}) Inv-{rng.randint(1000,9999)} 2026-{mo_num:02d}-{r_day:02d} ${amt:.2f} {cur}", pid))
        rel_by_pid[pid] = "fx_match" if cur != "CAD" else "exact"
        pid += 1

    # Hard distractors: unmatched hold or different vendor/amount
    unused = [v for v in pool if f"bank:{v[0]}" not in entity_ids]
    if unused and rng.random() < 0.7:
        d = rng.choice(unused)
        entity_ids.append(f"bank:{d[0]}")
        left_tagged.append((f"PENDING HOLD {d[1]} {rng.uniform(15, 95):.2f} CAD", -1))
    if unused and rng.random() < 0.55:
        d2 = rng.choice(unused)
        entity_ids.append(f"bank:{d2[0]}")
        right_tagged.append((f"Draft Quote {d2[2]} #{rng.randint(10,99)} ${rng.uniform(40, 180):.2f} USD", -1))

    if is_many_to_one:
        # Ensure all non-split items follow same left->right schema direction cleanly:
        # Rebuild strictly in left=receipts -> right=bank for many_to_one!
        left_m: list[tuple[str, int]] = []
        right_m: list[tuple[str, int]] = []
        rel_m: dict[int, str] = {}
        cur_pid = 0
        for item_i, (_, bank_tag, inv_name, desc) in enumerate(chosen[:4]):
            mo_num, mo_name = rng.choice(_MONTHS)
            r_day = rng.randint(1, 24)
            b_day = min(28, r_day + rng.randint(0, 3))
            cur, rate = rng.choice(_FX_RATES)
            spread = rng.uniform(1.0, 1.025) if cur != "CAD" else 1.0
            prefix = rng.choice(_CARD_PREFIXES)
            bank_str = f"{prefix}{bank_tag}".strip()
            if item_i < 2:
                a1 = round(rng.uniform(12.0, 110.0), 2)
                a2 = round(rng.uniform(12.0, 110.0), 2)
                tot = round((a1 + a2) * rate * spread, 2)
                left_m.append((f"Receipt {inv_name} ({desc}) #{rng.randint(1000,9999)} 2026-{mo_num:02d}-{r_day:02d} ${a1:.2f} {cur}", cur_pid))
                left_m.append((f"Receipt {inv_name} (extra usage) #{rng.randint(1000,9999)} 2026-{mo_num:02d}-{r_day:02d} ${a2:.2f} {cur}", cur_pid))
                right_m.append((f"{bank_str} #{rng.randint(100,999)} {mo_name} {b_day:02d} {tot:.2f} CAD", cur_pid))
                rel_m[cur_pid] = "split_match"
            else:
                amt = round(rng.uniform(18.0, 220.0), 2)
                cad = round(amt * rate * spread, 2)
                left_m.append((f"Receipt {inv_name} ({desc}) Inv-{rng.randint(1000,9999)} 2026-{mo_num:02d}-{r_day:02d} ${amt:.2f} {cur}", cur_pid))
                right_m.append((f"{bank_str} #{rng.randint(100,999)} {mo_name} {b_day:02d} {cad:.2f} CAD", cur_pid))
                rel_m[cur_pid] = "fx_match" if cur != "CAD" else "exact"
            cur_pid += 1
        if rng.random() < 0.5 and unused:
            entity_ids.append(f"bank:{unused[0][0]}")
            left_m.append((f"Receipt {unused[0][2]} voided ${rng.uniform(10,50):.2f} CAD", -1))
        return _finalize("bank_receipts", "many_to_one", left_m, right_m, entity_ids, rng, rel_by_pid=rel_m)

    return _finalize("bank_receipts", "one_to_one", left_tagged, right_tagged, entity_ids, rng, rel_by_pid=rel_by_pid)


# ---------------------------------------------------------------------------
# 2. CSV <-> Schema Matching (54 distinct schema fields)
# ---------------------------------------------------------------------------

SCHEMA_FIELDS = [
    ("cust_name", "full_name (string)", ["cust_nm", "client_name", "Full Name", "customer_full_name", "buyer_name"]),
    ("phone", "phone_number (string)", ["ph#", "phone_num", "tel", "mobile_no", "contact_phone"]),
    ("amount_cad", "total_cad (decimal)", ["amt_cad", "total_amt", "price_cad", "invoice_total_cad", "cad_gross"]),
    ("created_at", "created_at (datetime)", ["dt_signed", "created_dt", "signup_date", "ts_created", "reg_timestamp"]),
    ("email", "email (string)", ["e-mail", "email_addr", "contact_mail", "mail_id", "primary_email"]),
    ("invoice_no", "invoice_number (string)", ["inv_id", "invoice_no", "doc_num", "bill_id", "inv_ref"]),
    ("quantity", "quantity (integer)", ["qty", "units", "count_items", "item_qty", "order_count"]),
    ("postal", "postal_code (string)", ["postal", "zip_code", "post_cd", "zip", "mailing_postal"]),
    ("tax_rate", "tax_rate_pct (decimal)", ["hst_pct", "vat_rate", "tax_perc", "sales_tax_rt", "gst_rate"]),
    ("tax_amt", "tax_amount (decimal)", ["hst_amt", "vat_total", "tax_due", "collected_tax", "gst_cad"]),
    ("currency", "currency_code (string)", ["curr", "ccy", "iso_currency", "fx_cur", "pay_currency"]),
    ("country", "country_iso2 (string)", ["cntry", "nation_cd", "geo_country", "iso_ctry", "billing_country"]),
    ("province", "region_state (string)", ["prov", "state_cd", "st_prov", "admin_area", "territory"]),
    ("city", "city (string)", ["town", "municipality", "ship_city", "locality", "addr_city"]),
    ("street1", "street_line1 (string)", ["addr1", "street_addr", "mailing_line1", "road_addr", "address_1"]),
    ("street2", "unit_suite (string)", ["apt_no", "suite", "addr2", "unit_num", "floor_unit"]),
    ("dob", "birth_date (date)", ["birth_dt", "date_of_birth", "bday", "dob_ymd", "applicant_dob"]),
    ("ssn_sin", "tax_id_last4 (string)", ["tin_last4", "sin_4", "ssn_tail", "taxpayer_tail", "gov_id_suffix"]),
    ("sku_code", "sku (string)", ["item_sku", "part_num", "catalog_code", "stock_id", "product_sku"]),
    ("barcode", "upc_ean (string)", ["ean13", "upc_code", "gtin", "scan_barcode", "retail_upc"]),
    ("weight_kg", "weight_kg (decimal)", ["mass_kg", "parcel_wt", "gross_wt_kg", "ship_weight", "kg_weight"]),
    ("discount", "discount_amt (decimal)", ["promo_off", "rebate_val", "disc_total", "coupon_deduct", "markdown"]),
    ("shipping", "shipping_fee (decimal)", ["freight_cost", "postage_amt", "delivery_chg", "ship_fee", "carrier_rate"]),
    ("tracking", "tracking_number (string)", ["waybill", "awb_no", "parcel_track", "shipment_ref", "courier_trk"]),
    ("carrier", "carrier_name (string)", ["ship_via", "courier_co", "freight_vendor", "delivery_svc", "transporter"]),
    ("status", "order_status (enum)", ["ord_stat", "fulfillment_st", "state_flag", "ticket_status", "stage_cd"]),
    ("paid_flag", "is_paid (boolean)", ["paid_ind", "settled_yn", "payment_done", "is_settled", "cleared_flag"]),
    ("refund_amt", "refund_amount (decimal)", ["credited_amt", "returned_val", "refund_total", "chargeback_amt", "credit_back"]),
    ("account_id", "account_id (string)", ["acct_num", "org_uid", "cust_acct", "tenant_id", "client_key"]),
    ("user_role", "role_name (string)", ["perm_lvl", "access_role", "seat_type", "member_role", "grp_perm"]),
    ("last_login", "last_seen_at (datetime)", ["last_auth_ts", "recent_visit", "seen_dt", "last_active", "login_time"]),
    ("plan_tier", "subscription_tier (string)", ["pkg_plan", "billing_tier", "plan_nm", "license_lvl", "sub_tier"]),
    ("mrr", "monthly_recurring_rev (decimal)", ["mrr_val", "monthly_fee", "recurring_amt", "sub_monthly", "plan_mrr"]),
    ("churn_dt", "canceled_at (datetime)", ["churn_date", "cancel_ts", "term_dt", "end_sub_dt", "unsub_at"]),
    ("utm_src", "utm_source (string)", ["acq_source", "ref_channel", "traffic_src", "lead_origin", "mkt_source"]),
    ("utm_cmp", "utm_campaign (string)", ["promo_camp", "ad_campaign", "cmp_tag", "mkt_camp_id", "campaign_nm"]),
    ("lat", "latitude (float)", ["geo_lat", "coord_y", "gps_lat", "lat_deg", "site_lat"]),
    ("lon", "longitude (float)", ["geo_lng", "coord_x", "gps_lon", "lng_deg", "site_lon"]),
    ("warranty", "warranty_months (integer)", ["warr_mo", "guarantee_len", "coverage_mths", "service_term_m", "rma_months"]),
    ("serial_no", "serial_number (string)", ["sn_code", "device_serial", "mfg_serial", "unit_sn", "asset_tag"]),
    ("batch_lot", "lot_number (string)", ["batch_id", "mfg_lot", "prod_lot_no", "run_batch", "lot_ref"]),
    ("expiry_dt", "expires_at (date)", ["exp_date", "best_before", "valid_thru", "shelf_end", "ttl_date"]),
    ("warehouse", "warehouse_code (string)", ["wh_loc", "depot_id", "fc_code", "bin_facility", "stock_hub"]),
    ("bin_loc", "shelf_bin (string)", ["aisle_bin", "rack_slot", "pick_loc", "bay_pos", "storage_bin"]),
    ("lead_time", "lead_time_days (integer)", ["eta_days", "procure_days", "vendor_lead_d", "restock_days", "transit_d"]),
    ("min_stock", "reorder_point (integer)", ["safety_lvl", "min_qty", "par_level", "reorder_qty", "low_thresh"]),
    ("vendor_id", "supplier_id (string)", ["supp_cd", "mfg_id", "wholesaler_no", "vend_key", "maker_id"]),
    ("po_num", "purchase_order (string)", ["po_ref", "requisition_no", "buy_order_id", "po_id", "purch_no"]),
    ("notes", "internal_notes (text)", ["remarks", "memo_txt", "agent_note", "free_comment", "ops_memo"]),
    ("locale", "locale_tag (string)", ["lang_cd", "i18n_loc", "pref_lang", "culture_cd", "ui_locale"]),
    ("tz", "timezone (string)", ["tz_iana", "utc_offset_nm", "user_tz", "time_zone", "local_tz"]),
    ("ip_addr", "client_ip (string)", ["remote_ip", "src_ip_v4", "req_ip", "caller_ip", "origin_ip"]),
    ("user_agent", "browser_ua (string)", ["ua_string", "http_ua", "client_device_ua", "agent_hdr", "req_ua"]),
    ("verified", "email_verified (boolean)", ["is_verif", "confirmed_ind", "email_ok", "kyc_email", "acct_verified"]),
]


def _gen_csv_schema(rng: random.Random, split: str) -> dict:
    pool = _split_pool(SCHEMA_FIELDS, split)
    chosen = rng.sample(pool, k=rng.randint(4, min(7, len(pool))))
    entity_ids = [f"schema:{c[0]}" for c in chosen]
    left_tagged: list[tuple[str, int]] = []
    right_tagged: list[tuple[str, int]] = []

    prefixes = ["", "src_", "raw_", "ext.", "imp_"]
    for idx, (_, target, aliases) in enumerate(chosen):
        col = rng.choice(aliases)
        if rng.random() < 0.35:
            col = col.upper() if rng.random() < 0.5 else col.lower()
        if rng.random() < 0.25:
            col = _typo(col, rng)
        col = f"{rng.choice(prefixes)}{col}"
        left_tagged.append((f"CSV col: {col}", idx))
        right_tagged.append((f"schema field: {target}", idx))

    unused = [c for c in pool if f"schema:{c[0]}" not in entity_ids]
    if unused and rng.random() < 0.65:
        d = rng.choice(unused)
        entity_ids.append(f"schema:{d[0]}")
        left_tagged.append((f"CSV col: legacy_unused_{rng.randint(1,9)}", -1))
    if unused and rng.random() < 0.55:
        d2 = rng.choice(unused)
        entity_ids.append(f"schema:{d2[0]}")
        right_tagged.append((f"schema field: {d2[1]}", -1))

    return _finalize("csv_schema", "one_to_one", left_tagged, right_tagged, entity_ids, rng)


# ---------------------------------------------------------------------------
# 3. SKU <-> Catalog (disjoint brands + product nouns + attribute distractors)
# ---------------------------------------------------------------------------

SKU_BRANDS = [
    ("apex", "APX", "ApexGear"), ("nordic", "NRD", "NordicTrail"), ("cobalt", "CBL", "CobaltWorks"),
    ("verve", "VRV", "VerveAudio"), ("kestrel", "KST", "KestrelOptics"), ("harbor", "HRB", "HarborCraft"),
    ("solaris", "SLR", "SolarisLab"), ("granite", "GRN", "GranitePeak"), ("cedar", "CDR", "CedarHome"),
    ("zenith", "ZNT", "ZenithKitchen"), ("ridge", "RDG", "RidgeLine"), ("atlas", "ATL", "AtlasTools"),
    ("prism", "PRS", "PrismLighting"), ("vector", "VCT", "VectorCycling"), ("summit", "SMT", "SummitCamp"),
    ("anvil", "ANV", "AnvilHardware"), ("ember", "EMB", "EmberRoast"), ("cascade", "CSC", "CascadeMarine"),
    ("tempo", "TMP", "TempoFitness"), ("meridian", "MRD", "MeridianDesk"), ("tundra", "TND", "TundraWear"),
]

SKU_ITEMS = [
    ("merino_sock", "Merino Crew Socks", "MRN-SCK"),
    ("ti_mug", "Titanium Mug", "TI-MUG"),
    ("braided_cable", "Braided USB-C Cable", "USBC-CBL"),
    ("roof_membrane", "Roof Membrane Roll", "RF-MEMB"),
    ("ceramic_pads", "Ceramic Brake Pads", "BRK-PAD"),
    ("mech_keyboard", "Mechanical Keyboard", "KB-MECH"),
    ("tamper", "Espresso Tamper", "ESP-TMP"),
    ("torque_wrench", "Torque Wrench", "TRQ-WRN"),
    ("headlamp", "Rechargeable Headlamp", "HDLMP"),
    ("dry_bag", "Waterproof Dry Bag", "DRY-BAG"),
    ("cutting_board", "End-Grain Cutting Board", "CUT-BRD"),
    ("bike_pump", "Floor Track Pump", "BIKE-PMP"),
    ("studio_mic", "Condenser Microphone", "MIC-STD"),
    ("tripod_head", "Ball Tripod Head", "TRP-HD"),
    ("impact_driver", "Brushless Impact Driver", "IMP-DRV"),
    ("chef_knife", "Forged Chef Knife", "CHF-KNF"),
    ("sleeping_pad", "Insulated Sleeping Pad", "SLP-PAD"),
    ("surge_bar", "Surge Protector Strip", "SRG-BAR"),
    ("drill_bit_set", "Carbide Drill Bit Set", "DRL-SET"),
    ("pour_kettle", "Gooseneck Pour Kettle", "KTL-GSN"),
    ("chain_lube", "Ceramic Chain Lube", "CHN-LUB"),
    ("camp_stove", "Isobutane Camp Stove", "CMP-STV"),
    ("bar_clamp", "Parallel Bar Clamp", "BAR-CLP"),
    ("laser_level", "Cross-Line Laser Level", "LSR-LVL"),
    ("solder_iron", "USB-C Soldering Iron", "SLD-IRN"),
    ("air_filter", "HEPA Cabin Air Filter", "CAB-FLT"),
    ("ratchet_set", "Metric Socket Ratchet", "RCT-SET"),
    ("thermos_flask", "Vacuum Insulated Flask", "THM-FLK"),
]

_SPECS = [
    ("Black", "BLK", "Large", "L"),
    ("Olive", "OLV", "Medium", "M"),
    ("Slate", "SLT", "Small", "S"),
    ("Copper", "CPR", "450ml", "450"),
    ("Silver", "SLV", "2m", "2M"),
    ("Matte", "MAT", "58mm", "58"),
]


def _gen_sku_catalog(rng: random.Random, split: str) -> dict:
    brands = _split_pool(SKU_BRANDS, split)
    items = _split_pool(SKU_ITEMS, split)
    hi = min(6, len(items))
    lo = min(4, hi)
    k = rng.randint(lo, hi)
    chosen_items = rng.sample(items, k=k)
    chosen_brands = [rng.choice(brands) for _ in chosen_items]
    chosen_specs = [rng.choice(_SPECS) for _ in chosen_items]

    entity_ids = [f"brand:{b[0]}" for b in chosen_brands] + [f"prod:{it[0]}" for it in chosen_items]
    left_tagged: list[tuple[str, int]] = []
    right_tagged: list[tuple[str, int]] = []

    for idx, (brand, item, spec) in enumerate(zip(chosen_brands, chosen_items, chosen_specs)):
        _, b_code, b_name = brand
        _, p_name, p_code = item
        color, c_code, size, s_code = spec
        retail = round(rng.uniform(14.0, 220.0), 2)
        cost = round(retail * rng.uniform(0.48, 0.62), 2)

        noisy_p = " ".join(w[:4] if rng.random() < 0.35 else w for w in p_name.split())
        left_tagged.append((f"Store: {b_name} {color} {p_name} - {size} (${retail:.2f})", idx))
        right_tagged.append((f"Supplier [{b_code}-{p_code}-{c_code}-{s_code}] {noisy_p} ({size}/{color}) cost=${cost:.2f}", idx))

    # Hard distractor: same product & brand with DIFFERENT color/size!
    if rng.random() < 0.75:
        b0, i0, s0 = chosen_brands[0], chosen_items[0], chosen_specs[0]
        alt_spec = rng.choice([sp for sp in _SPECS if sp != s0])
        if rng.random() < 0.5:
            left_tagged.append((f"Store: {b0[2]} {alt_spec[0]} {i0[1]} - {alt_spec[2]} (${rng.uniform(18, 90):.2f})", -1))
        else:
            right_tagged.append((f"Supplier [{b0[1]}-{i0[2]}-{alt_spec[1]}-{alt_spec[3]}] {i0[1]} ({alt_spec[2]}/{alt_spec[0]})", -1))

    return _finalize("sku_catalog", "one_to_one", left_tagged, right_tagged, entity_ids, rng)


# ---------------------------------------------------------------------------
# 4. CRM <-> Customer Dedupe (disjoint names + orgs + domain roots)
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Maya", "David", "Sarah", "Alex", "Rafael", "Hannah", "Omar", "Elena", "Liam", "Priya",
    "Noah", "Chloe", "Mateo", "Nadia", "lucas", "Zoe", "Kieran", "Mei", "Samir", "Tessa",
    "Gavin", "Sofia", "Tariq", "Clara", "Isaac", "Leila", "owen", "mina", "Caleb", "Yuki",
    "Victor", "Amara", "jonah", "Iris", "Roman", "Freya",
]
LAST_NAMES = [
    "Patel", "Chen", "Kowalski", "Tremblay", "Santos", "Nguyen", "Haddad", "Bergman", "Okafor", "Murphy",
    "Keller", "Silva", "Rossi", "Park", "Bauer", "Morin", "Alvarez", "Vargas", "Lindqvist", "Das",
    "Fischer", "Gomez", "Khoury", "Novak", "Richter", "Dubois", "Ito", "Solis", "brennan", "Choi",
    "Larsen", "Mendoza", "Kapoor", "Walsh", "Costa", "Takahashi",
]
ORG_NAMES = [
    ("lakeview", "Lakeview Dental", "lakeviewdental.ca"),
    ("tremblay", "Tremblay Auto", "tremblayauto.qc.ca"),
    ("pixelcraft", "PixelCraft Studio", "pixelcraft.br"),
    ("ironridge", "IronRidge Roofing", "ironridgeroof.com"),
    ("harborline", "Harborline Freight", "harborfreight.io"),
    ("brightpath", "BrightPath Clinic", "brightpathmed.ca"),
    ("oakwood", "Oakwood Millwork", "oakwoodmill.com"),
    ("silvercreek", "SilverCreek Vet", "silvercreekvet.ca"),
    ("bluestone", "BlueStone HVAC", "bluestonehvac.com"),
    ("clearwater", "ClearWater Plumb", "clearwaterplumb.ca"),
    ("sunpeak", "SunPeak Solar", "sunpeakenergy.com"),
    ("maplegrove", "MapleGrove Foods", "maplegrove.ca"),
    ("veritas", "Veritas Legal", "veritaslaw.co"),
    ("redwood", "Redwood Builders", "redwoodbuild.com"),
    ("driftwood", "Driftwood Roasters", "driftwoodcoffee.ca"),
    ("crestline", "Crestline Ortho", "crestlineortho.com"),
    ("kinetic", "Kinetic Physio", "kineticphysio.ca"),
    ("cornerstone", "Cornerstone CPA", "cornerstonecpa.com"),
    ("bayside", "Bayside Marine", "baysidemarine.ca"),
    ("northbound", "Northbound Tech", "northbound.dev"),
    ("cobalt_arch", "Cobalt Architects", "cobaltarch.com"),
    ("fernwood", "Fernwood Floral", "fernwood.ca"),
    ("granite_tax", "Granite Tax", "granitetax.ca"),
    ("beacon_ins", "Beacon Insurance", "beaconinsure.com"),
    ("windward", "Windward Logistics", "windwardlog.com"),
    ("spruce", "Spruce Interiors", "sprucedesign.ca"),
    ("highland", "Highland Turf", "highlandturf.com"),
    ("keystone", "Keystone Glass", "keystoneglass.ca"),
    ("mesa", "Mesa Surveying", "mesasurvey.com"),
    ("cascade_el", "Cascade Electric", "cascadeelectric.ca"),
]


def _gen_crm_dedupe(rng: random.Random, split: str) -> dict:
    fn_pool = _split_pool(FIRST_NAMES, split)
    ln_pool = _split_pool(LAST_NAMES, split)
    org_pool = _split_pool(ORG_NAMES, split)

    k = rng.randint(4, min(6, len(org_pool)))
    f_list = rng.choices(fn_pool, k=k)
    l_list = rng.sample(ln_pool, k=k)
    o_list = rng.sample(org_pool, k=k)

    entity_ids = (
        [f"fn:{f.lower()}" for f in f_list]
        + [f"ln:{l.lower()}" for l in l_list]
        + [f"org:{o[0]}" for o in o_list]
    )
    left_tagged: list[tuple[str, int]] = []
    right_tagged: list[tuple[str, int]] = []

    for idx, (fn, ln, org) in enumerate(zip(f_list, l_list, o_list)):
        fn_c = fn.capitalize()
        ln_c = ln.capitalize()
        _, org_title, org_dom = org
        handle = f"{fn.lower()[0]}.{ln.lower()}" if rng.random() < 0.5 else f"{fn.lower()}.{ln.lower()}"
        email = f"{handle}@{org_dom}"
        noisy_user = _typo(handle.replace(".", ""), rng) if rng.random() < 0.4 else handle
        left_tagged.append((f"Stripe: {fn_c[0]}. {ln_c} <{email}>", idx))
        right_tagged.append((f"Ticket: {noisy_user} ({org_title}) · {org_dom}", idx))

    # Hard distractor: same org as contact 0, DIFFERENT person!
    if rng.random() < 0.7 and len(fn_pool) >= 2:
        alt_fn = next((f for f in fn_pool if f.lower() != f_list[0].lower()), fn_pool[0]).capitalize()
        org0 = o_list[0]
        entity_ids.append(f"fn:{alt_fn.lower()}")
        if rng.random() < 0.5:
            left_tagged.append((f"Stripe: {alt_fn[0]}. {alt_fn} <{alt_fn.lower()}@{org0[2]}>", -1))
        else:
            right_tagged.append((f"Ticket: Guest ({org0[1]}) · no-reply@{org0[2]}", -1))

    return _finalize("crm_dedupe", "one_to_one", left_tagged, right_tagged, entity_ids, rng)


# ---------------------------------------------------------------------------
# 5. 3D Skeleton Bone Remapping (36 disjoint bones across 5 rig styles)
# ---------------------------------------------------------------------------

BONE_RIGS = [
    ("hips", "Hips", ["mixamorig:Hips", "pelvis.M", "pelvis_jnt", "Bip01 Pelvis", "root_hip"]),
    ("spine", "Spine", ["mixamorig:Spine", "spine_01.M", "spine_01", "Bip01 Spine", "torso_low"]),
    ("chest", "Chest", ["mixamorig:Spine2", "chest.M", "spine_03", "Bip01 Spine2", "ribcage"]),
    ("neck", "Neck", ["mixamorig:Neck", "neck.M", "neck_01", "Bip01 Neck", "cervical_01"]),
    ("head", "Head", ["mixamorig:Head", "head.M", "head_jnt", "Bip01 Head", "cranium"]),
    ("jaw", "Jaw", ["mixamorig:Jaw", "jaw.M", "jaw_01", "Bip01 Jaw", "mandible_jnt"]),
    ("l_eye", "LeftEye", ["mixamorig:LeftEye", "eye.L", "eye_l", "Bip01 L Eye", "ocular_left"]),
    ("r_eye", "RightEye", ["mixamorig:RightEye", "eye.R", "eye_r", "Bip01 R Eye", "ocular_right"]),
    ("l_clav", "LeftShoulder", ["mixamorig:LeftShoulder", "clavicle.L", "clavicle_l", "Bip01 L Clavicle", "shldr_clav_L"]),
    ("r_clav", "RightShoulder", ["mixamorig:RightShoulder", "clavicle.R", "clavicle_r", "Bip01 R Clavicle", "shldr_clav_R"]),
    ("l_uarm", "LeftUpperArm", ["mixamorig:LeftArm", "upper_arm.L", "upperarm_l", "Bip01 L UpperArm", "arm_up_L"]),
    ("r_uarm", "RightUpperArm", ["mixamorig:RightArm", "upper_arm.R", "upperarm_r", "Bip01 R UpperArm", "arm_up_R"]),
    ("l_farm", "LeftLowerArm", ["mixamorig:LeftForeArm", "forearm.L", "lowerarm_l", "Bip01 L Forearm", "elbow_L"]),
    ("r_farm", "RightLowerArm", ["mixamorig:RightForeArm", "forearm.R", "lowerarm_r", "Bip01 R Forearm", "elbow_R"]),
    ("l_hand", "LeftHand", ["mixamorig:LeftHand", "hand.L", "hand_l", "Bip01 L Hand", "wrist_L"]),
    ("r_hand", "RightHand", ["mixamorig:RightHand", "hand.R", "hand_r", "Bip01 R Hand", "wrist_R"]),
    ("l_uleg", "LeftUpperLeg", ["mixamorig:LeftUpLeg", "thigh.L", "thigh_l", "Bip01 L Thigh", "hip_leg_L"]),
    ("r_uleg", "RightUpperLeg", ["mixamorig:RightUpLeg", "thigh.R", "thigh_r", "Bip01 R Thigh", "hip_leg_R"]),
    ("l_lleg", "LeftLowerLeg", ["mixamorig:LeftLeg", "shin.L", "calf_l", "Bip01 L Calf", "knee_L"]),
    ("r_lleg", "RightLowerLeg", ["mixamorig:RightLeg", "shin.R", "calf_r", "Bip01 R Calf", "knee_R"]),
    ("l_foot", "LeftFoot", ["mixamorig:LeftFoot", "foot.L", "foot_l", "Bip01 L Foot", "ankle_L"]),
    ("r_foot", "RightFoot", ["mixamorig:RightFoot", "foot.R", "foot_r", "Bip01 R Foot", "ankle_R"]),
    ("l_toes", "LeftToes", ["mixamorig:LeftToeBase", "toe.L", "ball_l", "Bip01 L Toe0", "toebase_L"]),
    ("r_toes", "RightToes", ["mixamorig:RightToeBase", "toe.R", "ball_r", "Bip01 R Toe0", "toebase_R"]),
    ("l_thumb", "LeftThumbProximal", ["mixamorig:LeftHandThumb1", "thumb.01.L", "thumb_01_l", "Bip01 L Finger0", "pollex_L"]),
    ("r_thumb", "RightThumbProximal", ["mixamorig:RightHandThumb1", "thumb.01.R", "thumb_01_r", "Bip01 R Finger0", "pollex_R"]),
    ("l_index", "LeftIndexProximal", ["mixamorig:LeftHandIndex1", "f_index.01.L", "index_01_l", "Bip01 L Finger1", "idx_finger_L"]),
    ("r_index", "RightIndexProximal", ["mixamorig:RightHandIndex1", "f_index.01.R", "index_01_r", "Bip01 R Finger1", "idx_finger_R"]),
    ("l_mid", "LeftMiddleProximal", ["mixamorig:LeftHandMiddle1", "f_middle.01.L", "middle_01_l", "Bip01 L Finger2", "mid_finger_L"]),
    ("r_mid", "RightMiddleProximal", ["mixamorig:RightHandMiddle1", "f_middle.01.R", "middle_01_r", "Bip01 R Finger2", "mid_finger_R"]),
    ("l_ring", "LeftRingProximal", ["mixamorig:LeftHandRing1", "f_ring.01.L", "ring_01_l", "Bip01 L Finger3", "ring_finger_L"]),
    ("r_ring", "RightRingProximal", ["mixamorig:RightHandRing1", "f_ring.01.R", "ring_01_r", "Bip01 R Finger3", "ring_finger_R"]),
    ("l_pinky", "LeftLittleProximal", ["mixamorig:LeftHandPinky1", "f_pinky.01.L", "pinky_01_l", "Bip01 L Finger4", "pinky_L"]),
    ("r_pinky", "RightLittleProximal", ["mixamorig:RightHandPinky1", "f_pinky.01.R", "pinky_01_r", "Bip01 R Finger4", "pinky_R"]),
    ("tail_01", "TailBase", ["rig:Tail1", "tail.01.M", "tail_01", "Bip01 Tail", "caudal_base"]),
    ("wing_l", "LeftWing", ["rig:WingL", "wing_root.L", "wing_01_l", "Bip01 L Wing", "pinion_L"]),
]


def _gen_3d_bones(rng: random.Random, split: str) -> dict:
    pool = _split_pool(BONE_RIGS, split)
    chosen = rng.sample(pool, k=rng.randint(4, min(6, len(pool))))
    entity_ids = [f"bone:{c[0]}" for c in chosen]
    left_tagged: list[tuple[str, int]] = []
    right_tagged: list[tuple[str, int]] = []

    for idx, (_, slot, aliases) in enumerate(chosen):
        l_name = rng.choice(aliases)
        r_style = rng.random()
        r_name = slot if r_style < 0.65 else f"{slot} ({rng.choice(aliases)})"
        left_tagged.append((f"glb bone: {l_name}", idx))
        right_tagged.append((f"godot profile: {r_name}", idx))

    if rng.random() < 0.65:
        prop = rng.choice(["cape_cloth_01", "weapon_socket_R", "holster_hip", "antenna_tip"])
        left_tagged.append((f"glb bone: {prop}", -1))
    unused = [b for b in pool if f"bone:{b[0]}" not in entity_ids]
    if unused and rng.random() < 0.5:
        u = rng.choice(unused)
        entity_ids.append(f"bone:{u[0]}")
        right_tagged.append((f"godot profile: {u[1]}", -1))

    return _finalize("3d_bones", "one_to_one", left_tagged, right_tagged, entity_ids, rng)


# ---------------------------------------------------------------------------
# 6. Estimate <-> Carrier Line-Item Diff (42 disjoint construction scopes)
# ---------------------------------------------------------------------------

ESTIMATE_SCOPES = [
    ("shingles_tear", "Tear off architectural shingles", "R&R Laminated comp shingle roofing", "SQ", 16, 36),
    ("ice_water", "Ice & water barrier eaves", "Ice & water shield membrane", "LF", 90, 240),
    ("drip_edge", "Drip edge aluminum perimeter", "Metal drip edge apron", "LF", 140, 280),
    ("ridge_vent", "Ridge vent continuous intake", "Continuous aluminum ridge ventilation", "LF", 30, 80),
    ("synth_felt", "Synthetic roofing underlayment", "Roofing felt synthetic 30lb eq", "SQ", 16, 36),
    ("step_flash", "Step flashing chimney kit", "Replace chimney step & counter flashing", "EA", 1, 2),
    ("pipe_boot", "Neoprene plumbing vent boot", "Flash plumbing stack boot", "EA", 2, 6),
    ("osb_deck", "Replace damaged 1/2 OSB decking", "Sheathing plywood 1/2 inch CDX", "SF", 64, 320),
    ("valley_metal", "W-profile galvanized valley pan", "Valley metal painted 24ga", "LF", 24, 65),
    ("gutter_5in", "5-inch seamless K-style gutter", "Gutter / downspout aluminum 5in", "LF", 80, 190),
    ("fascia_wrap", "PVC coated aluminum fascia trim", "Fascia metal wrap", "LF", 70, 160),
    ("soffit_vent", "Perforated vinyl soffit panels", "Soffit vent replacement", "SF", 90, 220),
    ("air_scrubber", "HEPA air scrubber negative pressure", "Neg air fan / HEPA air scrub 24hr", "DA", 3, 7),
    ("dehumidifier", "Commercial LGR dehumidifier rental", "Dehumidifier large >110 ppd", "DA", 3, 7),
    ("drywall_flood", "Flood-cut drywall 2ft perimeter", "Tear out wet drywall 2ft", "LF", 35, 110),
    ("hang_tape", "Hang tape & skim 1/2 gypsum board", "1/2 drywall hung taped ready paint", "SF", 120, 450),
    ("insul_r13", "R-13 kraft-faced fiberglass batt", "Batt insulation 3.5in R13", "SF", 120, 400),
    ("baseboard_mdf", "Prime-grade 5.25in MDF baseboard", "Baseboard 5-1/4 stain/paint grade", "LF", 45, 140),
    ("lvp_floor", "Waterproof rigid-core vinyl plank", "Snaplock LVP flooring R&R", "SF", 180, 600),
    ("tack_pad", "8lb rebond carpet cushion pad", "Carpet pad 1/2in rebond", "SF", 150, 500),
    ("seal_killz", "Shellac stain-blocking smoke primer", "Seal stud framing odor/smoke", "SF", 200, 750),
    ("paint_2coat", "Two coats eggshell wall paint", "Paint walls two coats interior", "SF", 300, 950),
    ("subfloor_tg", "3/4 T&G Advantech subfloor", "Subfloor plywood 3/4 tongue groove", "SF", 64, 256),
    ("gfci_breaker", "20A dual-function AFCI/GFCI breaker", "Breaker 20A arc/ground fault", "EA", 2, 6),
    ("pex_repipe", "1/2 PEX-A supply manifold run", "PEX water supply line 1/2in", "LF", 40, 130),
    ("shutoff_valve", "Quarter-turn brass angle stop", "Replace plumbing angle stop valve", "EA", 2, 8),
    ("vanity_reset", "Detach & reset bath vanity", "D&R Bathroom vanity & top", "EA", 1, 2),
    ("toilet_reset", "Reset commode w/ new wax ring", "Detach & reset toilet", "EA", 1, 2),
    ("condensate_pan", "Aux HVAC galvanized drain pan", "Furnace/AHU secondary drain pan", "EA", 1, 2),
    ("flex_duct", "R-8 insulated 6in HVAC flex duct", "Ductwork flex insulated 6in", "LF", 25, 90),
    ("coil_clean", "Evaporator A-coil chemical clean", "Clean HVAC evaporator coil", "EA", 1, 2),
    ("thermostat", "Programmable WiFi heat-pump stat", "Thermostat digital programmable", "EA", 1, 2),
    ("vinyl_siding", "Double-4 insulated vinyl siding", "Siding vinyl dutchlap R&R", "SF", 180, 540),
    ("housewrap", "Tyvek breathable weather barrier", "Moisture barrier house wrap", "SF", 180, 540),
    ("window_trim", "Exterior J-channel window casing", "Window wrap / J-channel trim", "LF", 40, 110),
    ("garage_seal", "Bottom EPDM garage door astragal", "Overhead door weatherstripping", "LF", 16, 32),
    ("sump_pump", "1/2HP cast-iron backup sump pump", "Submersible sump pump w/ battery", "EA", 1, 2),
    ("mold_biocide", "EPA antimicrobial mist treatment", "Apply botanical antimicrobial", "SF", 120, 400),
    ("dumpster", "20-yard roll-off debris haul", "Dumpster load approx 20 yds", "EA", 1, 2),
    ("lead_test", "EPA RRP swab lead paint check", "Lead paint swab test sample", "EA", 2, 5),
    ("permits", "Municipal building & trade permit", "Permit fees / inspections", "EA", 1, 2),
    ("packout", "Contents pack-out & climate vault", "Inventory & pack-out room contents", "HR", 6, 18),
]


def _gen_estimate_diff(rng: random.Random, split: str) -> dict:
    pool = _split_pool(ESTIMATE_SCOPES, split)
    chosen = rng.sample(pool, k=rng.randint(4, min(6, len(pool))))
    entity_ids = [f"est:{c[0]}" for c in chosen]
    left_tagged: list[tuple[str, int]] = []
    right_tagged: list[tuple[str, int]] = []
    rel_by_pid: dict[int, str] = {}

    for idx, (_, c_txt, a_txt, unit, q_lo, q_hi) in enumerate(chosen):
        qty = rng.randint(q_lo, q_hi)
        left_tagged.append((f"Contractor: {c_txt} {qty} {unit}", idx))
        if idx == 0 and rng.random() < 0.35 and q_hi > q_lo + 4:
            # Conflicting quantity on the same line item scope
            alt_qty = q_hi if qty < (q_lo + q_hi) // 2 else q_lo
            right_tagged.append((f"Carrier: {a_txt} {alt_qty} {unit}", idx))
            rel_by_pid[idx] = "conflict"
        else:
            qty_str = f"{float(qty):.1f}" if rng.random() < 0.4 else str(qty)
            unit_str = {"LF": rng.choice(["LF", "linear ft"]), "SF": rng.choice(["SF", "sq ft"])}.get(unit, unit)
            right_tagged.append((f"Carrier: {a_txt} {qty_str} {unit_str}", idx))
            rel_by_pid[idx] = "partial" if (qty_str != str(qty) or unit_str != unit) else "exact"

    if rng.random() < 0.65:
        left_tagged.append((f"Contractor: Steep pitch charge 9/12 ({rng.randint(12, 26)} SQ)", -1))
    unused = [c for c in pool if f"est:{c[0]}" not in entity_ids]
    if unused and rng.random() < 0.5:
        d = rng.choice(unused)
        entity_ids.append(f"est:{d[0]}")
        right_tagged.append((f"Carrier: {d[2]} {rng.randint(d[4], d[5])} {d[3]}", -1))

    return _finalize("estimate_diff", "one_to_one", left_tagged, right_tagged, entity_ids, rng, rel_by_pid=rel_by_pid)


GENERATORS = {
    "bank_receipts": _gen_bank_receipts,
    "csv_schema": _gen_csv_schema,
    "sku_catalog": _gen_sku_catalog,
    "crm_dedupe": _gen_crm_dedupe,
    "3d_bones": _gen_3d_bones,
    "estimate_diff": _gen_estimate_diff,
}


def verify_disjoint_splits(
    train_rows: Sequence[dict],
    val_rows: Sequence[dict],
    test_rows: Sequence[dict],
) -> dict[str, int]:
    """Assert zero canonical entity leakage between train and val/test splits."""
    train_ids = {eid for r in train_rows for eid in r.get("entity_ids", [])}
    val_ids = {eid for r in val_rows for eid in r.get("entity_ids", [])}
    test_ids = {eid for r in test_rows for eid in r.get("entity_ids", [])}

    tv_overlap = train_ids & val_ids
    tt_overlap = train_ids & test_ids
    if tv_overlap or tt_overlap:
        raise AssertionError(
            f"Entity leakage detected! train&val={sorted(tv_overlap)[:5]} train&test={sorted(tt_overlap)[:5]}"
        )
    return {
        "train_entities": len(train_ids),
        "val_entities": len(val_ids),
        "test_entities": len(test_ids),
    }


def generate_split(n: int, rng: random.Random, split: str) -> list[dict]:
    rows = []
    for i in range(n):
        domain = DOMAINS[i % len(DOMAINS)]
        rows.append(GENERATORS[domain](rng, split))
    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate strictly disjoint multi-domain Alignment datasets.")
    ap.add_argument("--out-dir", default="data/align-disjoint")
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--val", type=int, default=120)
    ap.add_argument("--test", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    train_rows = generate_split(args.train, rng, "train")
    val_rows = generate_split(args.val, rng, "val")
    test_rows = generate_split(args.test, rng, "test")

    counts = verify_disjoint_splits(train_rows, val_rows, test_rows)
    print(
        f"Disjoint split check PASSED: "
        f"train_entities={counts['train_entities']} "
        f"val_entities={counts['val_entities']} "
        f"test_entities={counts['test_entities']}"
    )

    for fname, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows), ("test.jsonl", test_rows)):
        with open(out / fname, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"Wrote train={args.train}, val={args.val}, test={args.test} examples to {out}")


if __name__ == "__main__":
    main()
