"""VyaparSutra Data Loader, Indian Retail Enrichment, Hygiene & SHA-256 Privacy Layer.

Attempts to ingest a live public retail CSV with a strict short timeout and safe
fallback to a curated, realistic Indian retail dataset in INR (₹). All customer
identifiers are masked with one-way SHA-256 hashing so zero raw PII is exposed,
and corrupted/negative stock or cost rows are sanitized with full audit logging.
"""

from __future__ import annotations

import hashlib
import io
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

LIVE_SUPERSTORE_CSV_URL = (
    "https://gist.githubusercontent.com/nnbphuong/"
    "38db511db14542f3ba9ef16e69d3814c/raw/Superstore.csv"
)

REGIONS: List[str] = [
    "South (Vijayawada / Bengaluru)",
    "West (Mumbai)",
    "North (Delhi NCR)",
    "East (Kolkata)",
]

SEGMENTS: List[str] = [
    "Value Family Shoppers",
    "Festival & Bulk Buyers",
    "Quick-Basket Urban",
]

AISLE_ZONES: List[str] = [
    "Staples & Grain Bazaar",
    "Cooking Oils & Ghee Vault",
    "Chai, Coffee & Morning Pantry",
    "Spices & Masala Mandap",
    "Festive Sweets & Dry Fruits",
    "Home & Personal Care",
]

IST_OFFSET = timezone(timedelta(hours=5, minutes=30))


def mask_customer_id(raw_customer_id: Any) -> str:
    """Return a deterministic, one-way SHA-256 masked customer identifier.

    Format: ``CUST_<10-char-uppercase-hex>``. Never returns raw PII.
    """
    if raw_customer_id is None or (isinstance(raw_customer_id, float) and np.isnan(raw_customer_id)):
        raw_str = "ANONYMOUS_WALKIN"
    else:
        raw_str = str(raw_customer_id).strip()
        if not raw_str:
            raw_str = "ANONYMOUS_WALKIN"
    digest = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:10].upper()
    return f"CUST_{digest}"


def _redact_for_audit_preview(raw_value: str) -> str:
    """Return a heavily redacted synthetic token so raw identifiers never appear in logs."""
    cleaned = str(raw_value).strip()
    if len(cleaned) <= 4:
        return "****"
    return f"{cleaned[:2]}****{cleaned[-2:]}"


def _now_ist_str() -> str:
    """Return current timestamp formatted in IST."""
    return datetime.now(IST_OFFSET).strftime("%Y-%m-%d %H:%M:%S IST")


def _fetch_live_superstore(timeout_seconds: float = 4.0) -> Tuple[pd.DataFrame | None, str, str]:
    """Attempt to fetch the live public Superstore CSV with a strict timeout.

    Returns ``(dataframe_or_none, status_code, message)``.
    """
    try:
        req = urllib.request.Request(
            LIVE_SUPERSTORE_CSV_URL,
            headers={"User-Agent": "VyaparSutra-RetailPlanner/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            raw_bytes = response.read()
        if not raw_bytes:
            return None, "FALLBACK", "Live CSV returned an empty payload; switched to curated Indian dataset."
        buffer = io.BytesIO(raw_bytes)
        df = pd.read_csv(buffer, encoding="utf-8", on_bad_lines="skip")
        if df.empty:
            return None, "FALLBACK", "Live CSV parsed with 0 rows; switched to curated Indian dataset."
        return (
            df,
            "SUCCESS",
            f"Ingested {len(df):,} live retail benchmark rows within {timeout_seconds:.0f}s timeout and normalized to Indian retail (₹ INR).",
        )
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        ValueError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        safe_err = type(exc).__name__
        return (
            None,
            "FALLBACK",
            f"Live retail feed unreachable ({safe_err}) within {timeout_seconds:.0f}s; seamlessly activated curated Indian retail dataset.",
        )


def _build_raw_indian_catalog() -> List[Dict[str, Any]]:
    """Build the curated Indian retail catalog with realistic merchandising edge cases.

    Explicitly includes:
      1. Low-stock high-demand festival item (Sunflower Oil & Cow Ghee)
      2. Loss-making / tight-margin discount cases (Madhur Sugar cost ₹50, Toor Dal cost ₹110)
      3. Overstocked / slow-moving items (Darjeeling Tea, Kashmiri Almonds, Malabar Masala, Sandalwood Soap)
      4. High-affinity Indian pantry pairs (Basmati Rice + Toor Dal + Sunflower Oil + Ghee, Tea + Sugar + Biscuits)
      5. Dirty/missing/negative stock, cost, demand, and buffer rows for visible hygiene repair
    """
    return [
        # --- Edge Case 1: Low-stock high-demand item (stock < safety buffer -> BLOCKED) ---
        {
            "product_id": "IND-OIL-001",
            "product_name": "Freedom Refined Sunflower Oil (1L Pouch)",
            "category": "Edible Oils",
            "aisle_zone": "Cooking Oils & Ghee Vault",
            "region": "South (Vijayawada / Bengaluru)",
            "customer_segment": "Festival & Bulk Buyers",
            "festival_season": "Sankranti / Pongal Harvest",
            "cost_price": 122.0,
            "selling_price": 148.0,
            "stock_qty": 18,
            "safety_buffer": 35,
            "daily_demand": 14.5,
            "price_elasticity": 1.85,
            "basket_co_items": "India Gate Classic Basmati Rice (5kg); Tata Sampann Unpolished Toor Dal (1kg)",
            "promo_pressure": 0.15,
        },
        # --- Edge Case 1B: Borderline stock (safe at 5%, stockout + margin breach at steep 15% promo) ---
        {
            "product_id": "IND-GHE-002",
            "product_name": "Amul Pure Cow Ghee (500ml Jar)",
            "category": "Dairy & Ghee",
            "aisle_zone": "Cooking Oils & Ghee Vault",
            "region": "North (Delhi NCR)",
            "customer_segment": "Festival & Bulk Buyers",
            "festival_season": "Diwali & Dhanteras Wave",
            "cost_price": 275.0,
            "selling_price": 345.0,
            "stock_qty": 82,
            "safety_buffer": 28,
            "daily_demand": 3.4,
            "price_elasticity": 2.25,
            "basket_co_items": "India Gate Classic Basmati Rice (5kg); Haldiram's Kaju Katli Festive Box (500g)",
            "promo_pressure": 0.18,
        },
        # --- Edge Case 2A: Loss-making discount case (cost ₹50, MRP ₹56 -> 15% off drops to ₹47.60 < ₹50) ---
        {
            "product_id": "IND-SUG-003",
            "product_name": "Madhur Pure Sulphur-Free Sugar (1kg)",
            "category": "Daily Essentials",
            "aisle_zone": "Staples & Grain Bazaar",
            "region": "West (Mumbai)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Everyday Monthly Ration",
            "cost_price": 50.0,
            "selling_price": 56.0,
            "stock_qty": 210,
            "safety_buffer": 40,
            "daily_demand": 11.0,
            "price_elasticity": 2.40,
            "basket_co_items": "Red Label Natural Care Tea (500g); Parle-G Gold Family Pack (1kg)",
            "promo_pressure": 0.20,
        },
        # --- Edge Case 2B: Tight-margin staple (cost ₹110, MRP ₹132 -> steep discount breaches cost/margin floor) ---
        {
            "product_id": "IND-DAL-004",
            "product_name": "Tata Sampann Unpolished Toor Dal (1kg)",
            "category": "Pulses & Lentils",
            "aisle_zone": "Staples & Grain Bazaar",
            "region": "South (Vijayawada / Bengaluru)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Everyday Monthly Ration",
            "cost_price": 110.0,
            "selling_price": 134.0,
            "stock_qty": 195,
            "safety_buffer": 35,
            "daily_demand": 8.2,
            "price_elasticity": 2.35,
            "basket_co_items": "India Gate Classic Basmati Rice (5kg); Freedom Refined Sunflower Oil (1L Pouch)",
            "promo_pressure": 0.18,
        },
        # --- Edge Case 3A: Overstocked / slow-moving item (East - Kolkata, great smart discount candidate) ---
        {
            "product_id": "IND-TEA-005",
            "product_name": "Darjeeling First Flush Loose Leaf Tea (250g)",
            "category": "Specialty Beverages",
            "aisle_zone": "Chai, Coffee & Morning Pantry",
            "region": "East (Kolkata)",
            "customer_segment": "Quick-Basket Urban",
            "festival_season": "Navratri & Durga Puja",
            "cost_price": 180.0,
            "selling_price": 340.0,
            "stock_qty": 360,
            "safety_buffer": 25,
            "daily_demand": 3.0,
            "price_elasticity": 3.40,
            "basket_co_items": "Madhur Pure Sulphur-Free Sugar (1kg); Parle-G Gold Family Pack (1kg)",
            "promo_pressure": 0.10,
        },
        # --- Edge Case 3B: Overstocked festive slow-mover (North - Delhi NCR) ---
        {
            "product_id": "IND-DRY-006",
            "product_name": "Kashmiri Mamra Almonds Festive Tin (500g)",
            "category": "Dry Fruits & Gifting",
            "aisle_zone": "Festive Sweets & Dry Fruits",
            "region": "North (Delhi NCR)",
            "customer_segment": "Festival & Bulk Buyers",
            "festival_season": "Diwali & Dhanteras Wave",
            "cost_price": 400.0,
            "selling_price": 720.0,
            "stock_qty": 285,
            "safety_buffer": 25,
            "daily_demand": 2.6,
            "price_elasticity": 3.40,
            "basket_co_items": "Haldiram's Kaju Katli Festive Box (500g); Amul Pure Cow Ghee (500ml Jar)",
            "promo_pressure": 0.12,
        },
        # --- Edge Case 3C: Overstocked spice gift box (West - Mumbai) ---
        {
            "product_id": "IND-SPI-007",
            "product_name": "Malabar Whole Garam Masala Heritage Box (200g)",
            "category": "Whole Spices",
            "aisle_zone": "Spices & Masala Mandap",
            "region": "West (Mumbai)",
            "customer_segment": "Quick-Basket Urban",
            "festival_season": "Onam / Ganesh Chaturthi",
            "cost_price": 130.0,
            "selling_price": 250.0,
            "stock_qty": 310,
            "safety_buffer": 24,
            "daily_demand": 2.9,
            "price_elasticity": 3.15,
            "basket_co_items": "India Gate Classic Basmati Rice (5kg); Everest Kashmiri Lal Chilli Powder (200g)",
            "promo_pressure": 0.10,
        },
        # --- Edge Case 4A: High-affinity anchor staple (Basmati Rice) ---
        {
            "product_id": "IND-RIC-008",
            "product_name": "India Gate Classic Basmati Rice (5kg)",
            "category": "Premium Grains",
            "aisle_zone": "Staples & Grain Bazaar",
            "region": "South (Vijayawada / Bengaluru)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Sankranti / Pongal Harvest",
            "cost_price": 430.0,
            "selling_price": 680.0,
            "stock_qty": 240,
            "safety_buffer": 35,
            "daily_demand": 7.5,
            "price_elasticity": 3.20,
            "basket_co_items": "Tata Sampann Unpolished Toor Dal (1kg); Amul Pure Cow Ghee (500ml Jar); Freedom Refined Sunflower Oil (1L Pouch)",
            "promo_pressure": 0.10,
        },
        # --- Edge Case 4B: High-affinity morning pantry staple ---
        {
            "product_id": "IND-TEA-009",
            "product_name": "Red Label Natural Care Tea (500g)",
            "category": "Tea & Coffee",
            "aisle_zone": "Chai, Coffee & Morning Pantry",
            "region": "West (Mumbai)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Everyday Monthly Ration",
            "cost_price": 175.0,
            "selling_price": 290.0,
            "stock_qty": 230,
            "safety_buffer": 30,
            "daily_demand": 6.4,
            "price_elasticity": 3.05,
            "basket_co_items": "Madhur Pure Sulphur-Free Sugar (1kg); Parle-G Gold Family Pack (1kg)",
            "promo_pressure": 0.08,
        },
        # --- Regional Favorite: South Filter Coffee ---
        {
            "product_id": "IND-COF-010",
            "product_name": "Bru Roasted South Indian Filter Coffee (500g)",
            "category": "Tea & Coffee",
            "aisle_zone": "Chai, Coffee & Morning Pantry",
            "region": "South (Vijayawada / Bengaluru)",
            "customer_segment": "Quick-Basket Urban",
            "festival_season": "Sankranti / Pongal Harvest",
            "cost_price": 155.0,
            "selling_price": 275.0,
            "stock_qty": 215,
            "safety_buffer": 25,
            "daily_demand": 5.1,
            "price_elasticity": 3.10,
            "basket_co_items": "Madhur Pure Sulphur-Free Sugar (1kg); Parle-G Gold Family Pack (1kg)",
            "promo_pressure": 0.08,
        },
        # --- North Core Staple: Chakki Atta ---
        {
            "product_id": "IND-ATT-011",
            "product_name": "Aashirvaad Shudh Chakki Atta (5kg)",
            "category": "Flours & Staples",
            "aisle_zone": "Staples & Grain Bazaar",
            "region": "North (Delhi NCR)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Everyday Monthly Ration",
            "cost_price": 175.0,
            "selling_price": 285.0,
            "stock_qty": 265,
            "safety_buffer": 40,
            "daily_demand": 8.0,
            "price_elasticity": 3.10,
            "basket_co_items": "Tata Sampann Unpolished Toor Dal (1kg); Everest Kashmiri Lal Chilli Powder (200g)",
            "promo_pressure": 0.08,
        },
        # --- Festive Sweet Box (High margin, great for Diwali/Puja bundles) ---
        {
            "product_id": "IND-SWE-012",
            "product_name": "Haldiram's Kaju Katli Festive Box (500g)",
            "category": "Festive Mithai",
            "aisle_zone": "Festive Sweets & Dry Fruits",
            "region": "North (Delhi NCR)",
            "customer_segment": "Festival & Bulk Buyers",
            "festival_season": "Diwali & Dhanteras Wave",
            "cost_price": 310.0,
            "selling_price": 550.0,
            "stock_qty": 190,
            "safety_buffer": 25,
            "daily_demand": 4.2,
            "price_elasticity": 3.15,
            "basket_co_items": "Kashmiri Mamra Almonds Festive Tin (500g); Amul Pure Cow Ghee (500ml Jar)",
            "promo_pressure": 0.10,
        },
        # --- East Culinary Hero: Kachi Ghani Mustard Oil ---
        {
            "product_id": "IND-OIL-013",
            "product_name": "Dhara Kachi Ghani Mustard Oil (1L Bottle)",
            "category": "Edible Oils",
            "aisle_zone": "Cooking Oils & Ghee Vault",
            "region": "East (Kolkata)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Navratri & Durga Puja",
            "cost_price": 130.0,
            "selling_price": 210.0,
            "stock_qty": 190,
            "safety_buffer": 30,
            "daily_demand": 6.2,
            "price_elasticity": 3.15,
            "basket_co_items": "India Gate Classic Basmati Rice (5kg); Everest Kashmiri Lal Chilli Powder (200g)",
            "promo_pressure": 0.10,
        },
        # --- Masala Mandap Hero ---
        {
            "product_id": "IND-SPI-014",
            "product_name": "Everest Kashmiri Lal Chilli Powder (200g)",
            "category": "Ground Spices",
            "aisle_zone": "Spices & Masala Mandap",
            "region": "West (Mumbai)",
            "customer_segment": "Value Family Shoppers",
            "festival_season": "Onam / Ganesh Chaturthi",
            "cost_price": 92.0,
            "selling_price": 165.0,
            "stock_qty": 250,
            "safety_buffer": 28,
            "daily_demand": 5.5,
            "price_elasticity": 3.15,
            "basket_co_items": "Aashirvaad Shudh Chakki Atta (5kg); Dhara Kachi Ghani Mustard Oil (1L Bottle)",
            "promo_pressure": 0.08,
        },
        # --- Quick-Basket Biscuit Pair ---
        {
            "product_id": "IND-BIS-015",
            "product_name": "Parle-G Gold Family Pack (1kg)",
            "category": "Biscuits & Snacks",
            "aisle_zone": "Chai, Coffee & Morning Pantry",
            "region": "East (Kolkata)",
            "customer_segment": "Quick-Basket Urban",
            "festival_season": "Everyday Monthly Ration",
            "cost_price": 70.0,
            "selling_price": 125.0,
            "stock_qty": 290,
            "safety_buffer": 30,
            "daily_demand": 6.8,
            "price_elasticity": 3.10,
            "basket_co_items": "Red Label Natural Care Tea (500g); Darjeeling First Flush Loose Leaf Tea (250g)",
            "promo_pressure": 0.08,
        },
        # --- Overstocked Heritage Personal Care ---
        {
            "product_id": "IND-CAR-016",
            "product_name": "Mysore Sandal Heritage Soap Value Pack (3x125g)",
            "category": "Personal Care",
            "aisle_zone": "Home & Personal Care",
            "region": "South (Vijayawada / Bengaluru)",
            "customer_segment": "Quick-Basket Urban",
            "festival_season": "Sankranti / Pongal Harvest",
            "cost_price": 140.0,
            "selling_price": 265.0,
            "stock_qty": 340,
            "safety_buffer": 25,
            "daily_demand": 3.1,
            "price_elasticity": 3.25,
            "basket_co_items": "Surf Excel Matic Liquid Refill (2L); Bru Roasted South Indian Filter Coffee (500g)",
            "promo_pressure": 0.10,
        },
        # --- Edge Case 5A: Dirty Row — Negative Stock (-14) -> Clamped to 0 & Blocked ---
        {
            "product_id": "IND-CAR-017",
            "product_name": "Surf Excel Matic Liquid Refill (2L)",
            "category": "Home Care",
            "aisle_zone": "Home & Personal Care",
            "region": "West (Mumbai)",
            "customer_segment": "Quick-Basket Urban",
            "festival_season": "Everyday Monthly Ration",
            "cost_price": 270.0,
            "selling_price": 395.0,
            "stock_qty": -14,  # Intentional dirty negative stock for hygiene repair!
            "safety_buffer": 30,
            "daily_demand": 6.0,
            "price_elasticity": 1.90,
            "basket_co_items": "Mysore Sandal Heritage Soap Value Pack (3x125g)",
            "promo_pressure": 0.10,
        },
        # --- Edge Case 5B: Dirty Row — Missing (NaN) Cost Price & Missing Safety Buffer ---
        {
            "product_id": "IND-DRY-018",
            "product_name": "Goan Roasted Cashew Festive Pack (500g)",
            "category": "Dry Fruits & Gifting",
            "aisle_zone": "Festive Sweets & Dry Fruits",
            "region": "East (Kolkata)",
            "customer_segment": "Festival & Bulk Buyers",
            "festival_season": "Navratri & Durga Puja",
            "cost_price": np.nan,  # Intentional missing cost for hygiene repair!
            "selling_price": 560.0,
            "stock_qty": 175,
            "safety_buffer": np.nan,  # Intentional missing safety buffer!
            "daily_demand": 3.8,
            "price_elasticity": 1.95,
            "basket_co_items": "Haldiram's Kaju Katli Festive Box (500g); Kashmiri Mamra Almonds Festive Tin (500g)",
            "promo_pressure": 0.10,
        },
        # --- Edge Case 5C: Dirty Row — Negative Cost (-45) & Negative Daily Demand (-2.5) ---
        {
            "product_id": "IND-SPI-019",
            "product_name": "Guntur Teja Red Chilli Whole (500g)",
            "category": "Whole Spices",
            "aisle_zone": "Spices & Masala Mandap",
            "region": "South (Vijayawada / Bengaluru)",
            "customer_segment": "Festival & Bulk Buyers",
            "festival_season": "Sankranti / Pongal Harvest",
            "cost_price": -45.0,  # Intentional negative cost for hygiene repair!
            "selling_price": 215.0,
            "stock_qty": 160,
            "safety_buffer": 25,
            "daily_demand": -2.5,  # Intentional negative demand for hygiene repair!
            "price_elasticity": 1.80,
            "basket_co_items": "India Gate Classic Basmati Rice (5kg); Tata Sampann Unpolished Toor Dal (1kg)",
            "promo_pressure": 0.08,
        },
    ]


def _enrich_with_live_signals(
    catalog_df: pd.DataFrame,
    live_df: pd.DataFrame | None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Use live Superstore statistics (when available) to calibrate regional demand & extract masked customer pool."""
    df = catalog_df.copy()
    raw_customer_pool: List[str] = []

    if live_df is not None and not live_df.empty:
        # Map Superstore regions -> Indian retail regions to derive mild real-world demand weights
        region_col = next((c for c in live_df.columns if c.strip().lower() == "region"), None)
        cust_col = next(
            (c for c in live_df.columns if c.strip().lower() in ("customer id", "customer_id", "customer name")),
            None,
        )

        if region_col is not None:
            region_map = {
                "South": "South (Vijayawada / Bengaluru)",
                "West": "West (Mumbai)",
                "Central": "North (Delhi NCR)",
                "East": "East (Kolkata)",
            }
            counts = live_df[region_col].map(region_map).value_counts(normalize=True).to_dict()
            if counts:
                avg_share = sum(counts.values()) / max(len(counts), 1)
                for reg_name, share in counts.items():
                    ratio = float(np.clip(share / max(avg_share, 1e-6), 0.88, 1.15))
                    mask = (df["region"] == reg_name) & (df["daily_demand"].notna()) & (df["daily_demand"] > 0)
                    df.loc[mask, "daily_demand"] = (df.loc[mask, "daily_demand"] * ratio).round(2)

        if cust_col is not None:
            raw_customer_pool = (
                live_df[cust_col].dropna().astype(str).unique().tolist()[:120]
            )

    if not raw_customer_pool:
        raw_customer_pool = [f"IN-SHOPPER-{i:04d}" for i in range(1, 101)]

    return df, raw_customer_pool


def _sanitize_catalog(
    raw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int], int, List[Dict[str, str]]]:
    """Sanitize dirty, missing, or negative stock, cost, price, demand, and buffer fields.

    Returns ``(clean_df, anomaly_breakdown, repaired_row_count, log_entries)``.
    """
    df = raw_df.reset_index(drop=True).copy()
    breakdown: Dict[str, int] = {
        "negative_stock_clamped": 0,
        "missing_or_negative_cost_repaired": 0,
        "invalid_demand_clamped": 0,
        "missing_buffer_imputed": 0,
        "invalid_price_repaired": 0,
    }
    log_entries: List[Dict[str, str]] = []
    row_anomaly_notes: List[List[str]] = [[] for _ in range(len(df))]
    repaired_rows_set = set()

    for idx in range(len(df)):
        row = df.iloc[idx]
        pid = str(row["product_id"])
        pname = str(row["product_name"])

        # 1. Selling price hygiene
        sp = row["selling_price"]
        if pd.isna(sp) or float(sp) <= 0:
            repaired_sp = 100.0
            df.at[idx, "selling_price"] = repaired_sp
            breakdown["invalid_price_repaired"] += 1
            repaired_rows_set.add(idx)
            row_anomaly_notes[idx].append("Missing/invalid selling price repaired to ₹100.00")
            log_entries.append({
                "timestamp": _now_ist_str(),
                "stage": "Data Hygiene",
                "severity": "WARN",
                "message": f"[{pid}] Repaired invalid selling_price ({sp}) -> ₹{repaired_sp:.2f} for {pname}.",
            })
        else:
            repaired_sp = float(sp)
            df.at[idx, "selling_price"] = round(repaired_sp, 2)

        # 2. Cost price hygiene
        cp = row["cost_price"]
        if pd.isna(cp) or float(cp) <= 0:
            imputed_cost = round(repaired_sp * 0.72, 2)
            df.at[idx, "cost_price"] = imputed_cost
            breakdown["missing_or_negative_cost_repaired"] += 1
            repaired_rows_set.add(idx)
            reason = "Missing (NaN) cost" if pd.isna(cp) else f"Negative cost (₹{float(cp):.2f})"
            row_anomaly_notes[idx].append(f"{reason} imputed to ₹{imputed_cost:.2f} (72% of MRP)")
            log_entries.append({
                "timestamp": _now_ist_str(),
                "stage": "Data Hygiene",
                "severity": "WARN",
                "message": f"[{pid}] {reason} detected on {pname}; imputed safely to ₹{imputed_cost:.2f}.",
            })
        else:
            df.at[idx, "cost_price"] = round(float(cp), 2)

        # 3. Stock quantity hygiene
        sq = row["stock_qty"]
        if pd.isna(sq) or float(sq) < 0:
            orig_sq = "NaN" if pd.isna(sq) else str(int(float(sq)))
            df.at[idx, "stock_qty"] = 0
            breakdown["negative_stock_clamped"] += 1
            repaired_rows_set.add(idx)
            row_anomaly_notes[idx].append(f"Corrupted stock ({orig_sq}) clamped to 0 units")
            log_entries.append({
                "timestamp": _now_ist_str(),
                "stage": "Data Hygiene",
                "severity": "CRITICAL",
                "message": f"[{pid}] Negative/missing stock_qty ({orig_sq}) on {pname}; clamped to 0 units and flagged.",
            })
        else:
            df.at[idx, "stock_qty"] = int(round(float(sq)))

        # 4. Daily demand hygiene
        dd = row["daily_demand"]
        if pd.isna(dd) or float(dd) <= 0:
            orig_dd = "NaN" if pd.isna(dd) else f"{float(dd):.1f}"
            repaired_dd = 3.5
            df.at[idx, "daily_demand"] = repaired_dd
            breakdown["invalid_demand_clamped"] += 1
            repaired_rows_set.add(idx)
            row_anomaly_notes[idx].append(f"Invalid daily_demand ({orig_dd}) clamped to {repaired_dd:.1f}/day")
            log_entries.append({
                "timestamp": _now_ist_str(),
                "stage": "Data Hygiene",
                "severity": "WARN",
                "message": f"[{pid}] Negative/missing daily_demand ({orig_dd}) on {pname}; clamped to {repaired_dd:.1f}/day.",
            })
        else:
            df.at[idx, "daily_demand"] = round(float(dd), 2)

        # 5. Safety buffer hygiene
        sb = row["safety_buffer"]
        if pd.isna(sb) or float(sb) < 0:
            imputed_sb = max(15, int(round(float(df.at[idx, "daily_demand"]) * 5)))
            df.at[idx, "safety_buffer"] = imputed_sb
            breakdown["missing_buffer_imputed"] += 1
            repaired_rows_set.add(idx)
            row_anomaly_notes[idx].append(f"Missing safety_buffer imputed to {imputed_sb} units (5-day cover)")
            log_entries.append({
                "timestamp": _now_ist_str(),
                "stage": "Data Hygiene",
                "severity": "INFO",
                "message": f"[{pid}] Missing safety_buffer on {pname}; imputed to {imputed_sb} units.",
            })
        else:
            df.at[idx, "safety_buffer"] = int(round(float(sb)))

        # 6. Elasticity clamp
        el = row["price_elasticity"]
        df.at[idx, "price_elasticity"] = float(np.clip(1.8 if pd.isna(el) else float(el), 0.4, 3.5))

    df["stock_qty"] = df["stock_qty"].astype(int)
    df["safety_buffer"] = df["safety_buffer"].astype(int)
    df["has_data_anomaly"] = [len(notes) > 0 for notes in row_anomaly_notes]
    df["data_anomaly_notes"] = ["; ".join(notes) if notes else "" for notes in row_anomaly_notes]

    return df, breakdown, len(repaired_rows_set), log_entries


def _generate_masked_transactions(
    catalog_df: pd.DataFrame,
    raw_customer_pool: List[str],
    seed: int = 2026,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], int]:
    """Generate a realistic Indian retail basket transaction ledger with SHA-256 masked customer IDs.

    Encodes authentic high-affinity Indian grocery & festival co-purchase patterns so
    Support, Confidence, and Lift calculations produce meaningful merchandising bundles.
    """
    rng = np.random.default_rng(seed)

    # Mask all customer IDs immediately; raw identifiers are never placed in the output DataFrame
    masked_pool = [mask_customer_id(cid) for cid in raw_customer_pool]
    masking_samples: List[Dict[str, Any]] = []
    for raw_cid in raw_customer_pool[:6]:
        first_hash = mask_customer_id(raw_cid)
        second_hash = mask_customer_id(raw_cid)
        masking_samples.append({
            "redacted_source_token": _redact_for_audit_preview(raw_cid),
            "masked_customer_id": first_hash,
            "algorithm": "SHA-256 (10-hex truncated)",
            "deterministic_verified": first_hash == second_hash,
        })

    # Strong Indian retail affinity basket templates (probabilistic co-occurrence)
    affinity_templates: List[Tuple[List[str], float, str, str]] = [
        # Staple Pantry Combo: Basmati Rice + Toor Dal + Sunflower Oil + Cow Ghee
        (["IND-RIC-008", "IND-DAL-004", "IND-OIL-001"], 0.16, "South (Vijayawada / Bengaluru)", "Value Family Shoppers"),
        (["IND-RIC-008", "IND-DAL-004", "IND-GHE-002"], 0.10, "South (Vijayawada / Bengaluru)", "Festival & Bulk Buyers"),
        # Morning Chai Ritual: Tea + Sugar + Parle-G
        (["IND-TEA-009", "IND-SUG-003", "IND-BIS-015"], 0.14, "West (Mumbai)", "Value Family Shoppers"),
        (["IND-TEA-005", "IND-SUG-003", "IND-BIS-015"], 0.08, "East (Kolkata)", "Quick-Basket Urban"),
        (["IND-COF-010", "IND-SUG-003", "IND-BIS-015"], 0.09, "South (Vijayawada / Bengaluru)", "Quick-Basket Urban"),
        # Festive Gifting Combo: Kaju Katli + Kashmiri Almonds + Cow Ghee + Goan Cashews
        (["IND-SWE-012", "IND-DRY-006", "IND-GHE-002"], 0.11, "North (Delhi NCR)", "Festival & Bulk Buyers"),
        (["IND-SWE-012", "IND-DRY-018", "IND-DRY-006"], 0.07, "East (Kolkata)", "Festival & Bulk Buyers"),
        # Everyday North/West Kitchen: Atta + Toor Dal + Chilli Powder + Garam Masala
        (["IND-ATT-011", "IND-DAL-004", "IND-SPI-014"], 0.10, "North (Delhi NCR)", "Value Family Shoppers"),
        (["IND-SPI-007", "IND-SPI-014", "IND-RIC-008"], 0.06, "West (Mumbai)", "Quick-Basket Urban"),
        # East Kitchen: Mustard Oil + Basmati Rice + Chilli Powder
        (["IND-OIL-013", "IND-RIC-008", "IND-SPI-014"], 0.06, "East (Kolkata)", "Value Family Shoppers"),
        # Home & Personal Care + South Spice
        (["IND-CAR-016", "IND-CAR-017", "IND-COF-010"], 0.05, "South (Vijayawada / Bengaluru)", "Quick-Basket Urban"),
        (["IND-SPI-019", "IND-RIC-008", "IND-DAL-004"], 0.05, "South (Vijayawada / Bengaluru)", "Festival & Bulk Buyers"),
    ]

    weights = np.array([t[1] for t in affinity_templates], dtype=float)
    weights = weights / weights.sum()

    all_product_ids = catalog_df["product_id"].tolist()
    price_lookup = dict(zip(catalog_df["product_id"], catalog_df["selling_price"]))
    name_lookup = dict(zip(catalog_df["product_id"], catalog_df["product_name"]))

    records: List[Dict[str, Any]] = []
    num_orders = 320

    for order_idx in range(1, num_orders + 1):
        order_id = f"ORD-IN-{order_idx:04d}"
        masked_cid = str(rng.choice(masked_pool))
        template_idx = int(rng.choice(len(affinity_templates), p=weights))
        core_items, _, region, segment = affinity_templates[template_idx]

        # Keep 2 to 3 items from core template, optionally add 1 impulse item
        basket_items = list(core_items)
        if rng.random() < 0.20 and len(basket_items) > 2:
            basket_items.pop(int(rng.integers(0, len(basket_items))))
        if rng.random() < 0.22:
            extra = str(rng.choice(all_product_ids))
            if extra not in basket_items:
                basket_items.append(extra)

        for pid in basket_items:
            qty = int(rng.choice([1, 1, 1, 2, 3], p=[0.50, 0.20, 0.10, 0.14, 0.06]))
            unit_price = float(price_lookup.get(pid, 150.0))
            records.append({
                "order_id": order_id,
                "masked_customer_id": masked_cid,
                "region": region,
                "customer_segment": segment,
                "product_id": pid,
                "product_name": name_lookup.get(pid, pid),
                "quantity": qty,
                "line_total_inr": round(unit_price * qty, 2),
            })

    tx_df = pd.DataFrame(records)
    unique_masked_count = int(tx_df["masked_customer_id"].nunique())
    return tx_df, masking_samples, unique_masked_count


def load_indian_retail_data(
    timeout_seconds: float = 4.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load, normalize, sanitize, and audit the VyaparSutra Indian retail dataset.

    Returns:
        catalog_df: Cleaned SKU catalog in ₹ INR with inventory, margin, and elasticity fields.
        transactions_df: Order-line transaction ledger with SHA-256 masked customer IDs.
        data_audit: Structured dictionary documenting ingestion source, hygiene repairs, and masking proof.
    """
    audit_log: List[Dict[str, str]] = []

    live_df, live_status, live_msg = _fetch_live_superstore(timeout_seconds=timeout_seconds)
    audit_log.append({
        "timestamp": _now_ist_str(),
        "stage": "Live Data Ingestion",
        "severity": "INFO" if live_status == "SUCCESS" else "WARN",
        "message": live_msg,
    })

    raw_catalog_df = pd.DataFrame(_build_raw_indian_catalog())
    enriched_df, raw_customer_pool = _enrich_with_live_signals(raw_catalog_df, live_df)

    clean_catalog_df, anomaly_breakdown, repaired_row_count, hygiene_logs = _sanitize_catalog(enriched_df)
    audit_log.extend(hygiene_logs)

    transactions_df, masking_samples, masked_id_count = _generate_masked_transactions(
        clean_catalog_df, raw_customer_pool
    )
    audit_log.append({
        "timestamp": _now_ist_str(),
        "stage": "Privacy & PII Masking",
        "severity": "INFO",
        "message": (
            f"Masked {masked_id_count} unique shopper identities using one-way SHA-256 "
            f"(CUST_<10-char-hash>) across {len(transactions_df):,} transaction lines. Zero raw PII retained."
        ),
    })

    source_type = (
        "Live Public Retail CSV (Superstore) + Indian Retail Enrichment (₹ INR)"
        if live_status == "SUCCESS"
        else "Fail-Safe Curated Indian Retail Dataset (₹ INR)"
    )

    data_audit: Dict[str, Any] = {
        "source_type": source_type,
        "live_fetch_status": live_status,
        "live_fetch_message": live_msg,
        "live_source_url": LIVE_SUPERSTORE_CSV_URL,
        "loaded_at_ist": _now_ist_str(),
        "total_catalog_records": int(len(clean_catalog_df)),
        "total_transaction_rows": int(len(transactions_df)),
        "total_unique_baskets": int(transactions_df["order_id"].nunique()),
        "cleaned_repaired_rows": int(repaired_row_count),
        "anomaly_breakdown": anomaly_breakdown,
        "masked_customer_id_count": int(masked_id_count),
        "masking_samples": masking_samples,
        "audit_log": audit_log,
    }

    return clean_catalog_df, transactions_df, data_audit
