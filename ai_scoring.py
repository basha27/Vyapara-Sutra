"""VyaparSutra AI / Statistical Scoring & Market-Basket Affinity Engine.

Computes:
  1. Order-level basket affinity (Support, Confidence, Lift) for bundle & cross-sell pairings.
  2. Regional, customer-segment, and festival demand lift projections.
  3. Price-elasticity simulation across discount tiers (0%, 5%, 10%, 15%, 20%, 25%).
  4. Grounded plain-English explanations strictly citing computed figures.

Note: This module intentionally represents statistical/AI demand optimization BEFORE
deterministic business guardrails (cost floor, min margin %, and safety stock) are
applied in ``guardrails.py``.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DISCOUNT_TIERS: Tuple[int, ...] = (0, 5, 10, 15, 20, 25)
PROMO_HORIZON_DAYS: int = 7

# Regional demand sensitivity weights for Indian retail categories
REGION_CATEGORY_LIFT: Dict[str, Dict[str, float]] = {
    "South (Vijayawada / Bengaluru)": {
        "Edible Oils": 1.15,
        "Premium Grains": 1.14,
        "Tea & Coffee": 1.16,
        "Whole Spices": 1.12,
        "Personal Care": 1.10,
    },
    "West (Mumbai)": {
        "Daily Essentials": 1.12,
        "Tea & Coffee": 1.14,
        "Whole Spices": 1.15,
        "Ground Spices": 1.14,
        "Home Care": 1.12,
    },
    "North (Delhi NCR)": {
        "Dairy & Ghee": 1.18,
        "Flours & Staples": 1.15,
        "Dry Fruits & Gifting": 1.18,
        "Festive Mithai": 1.20,
    },
    "East (Kolkata)": {
        "Specialty Beverages": 1.18,
        "Edible Oils": 1.14,
        "Festive Mithai": 1.14,
        "Dry Fruits & Gifting": 1.12,
        "Biscuits & Snacks": 1.10,
    },
}

SEGMENT_DEMAND_LIFT: Dict[str, float] = {
    "Value Family Shoppers": 1.08,
    "Festival & Bulk Buyers": 1.18,
    "Quick-Basket Urban": 1.04,
}


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division-by-zero safe floating-point division."""
    if denominator is None or abs(float(denominator)) < 1e-12:
        return default
    return float(numerator) / float(denominator)


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a numeric value in Indian numbering style with the ₹ symbol (e.g. ₹1,24,500)."""
    if amount is None or (isinstance(amount, float) and np.isnan(amount)):
        return "₹0"
    negative = amount < 0
    val = abs(float(amount))
    if decimals > 0:
        formatted = f"{val:.{decimals}f}"
        int_part, frac_part = formatted.split(".")
    else:
        int_part = str(int(round(val)))
        frac_part = ""

    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups: List[str] = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        indian_int = ",".join(groups + [last3])
    else:
        indian_int = int_part

    sign = "-" if negative else ""
    if frac_part:
        return f"{sign}₹{indian_int}.{frac_part}"
    return f"{sign}₹{indian_int}"


def compute_basket_affinity(
    transactions_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    min_co_occurrence: int = 3,
) -> pd.DataFrame:
    """Compute exact Support, Confidence, and Lift for all directed item pairs (A -> B).

    Returns a DataFrame sorted by Lift descending, then Confidence descending.
    """
    columns = [
        "antecedent_id",
        "antecedent_name",
        "consequent_id",
        "consequent_name",
        "co_occurrence_count",
        "support",
        "confidence",
        "lift",
        "consequent_selling_price",
        "consequent_cost_price",
        "consequent_stock_qty",
        "consequent_safety_buffer",
    ]
    if transactions_df.empty or "order_id" not in transactions_df.columns:
        return pd.DataFrame(columns=columns)

    baskets = (
        transactions_df.groupby("order_id")["product_id"]
        .apply(lambda s: sorted(set(s.dropna().astype(str))))
        .tolist()
    )
    total_baskets = len(baskets)
    if total_baskets == 0:
        return pd.DataFrame(columns=columns)

    item_counts: Counter[str] = Counter()
    pair_counts: Counter[Tuple[str, str]] = Counter()

    for items in baskets:
        for item in items:
            item_counts[item] += 1
        for a, b in combinations(items, 2):
            pair_counts[(a, b)] += 1

    catalog_lookup = catalog_df.set_index("product_id").to_dict(orient="index")

    rows: List[Dict[str, Any]] = []
    for (item_a, item_b), co_cnt in pair_counts.items():
        if co_cnt < min_co_occurrence:
            continue
        support_ab = safe_divide(co_cnt, total_baskets)
        support_a = safe_divide(item_counts[item_a], total_baskets)
        support_b = safe_divide(item_counts[item_b], total_baskets)

        for ant, cons, sup_ant, sup_cons in (
            (item_a, item_b, support_a, support_b),
            (item_b, item_a, support_b, support_a),
        ):
            confidence = safe_divide(support_ab, sup_ant)
            lift = safe_divide(confidence, sup_cons)
            ant_meta = catalog_lookup.get(ant, {})
            cons_meta = catalog_lookup.get(cons, {})
            rows.append({
                "antecedent_id": ant,
                "antecedent_name": str(ant_meta.get("product_name", ant)),
                "consequent_id": cons,
                "consequent_name": str(cons_meta.get("product_name", cons)),
                "co_occurrence_count": int(co_cnt),
                "support": round(support_ab, 4),
                "confidence": round(confidence, 4),
                "lift": round(lift, 3),
                "consequent_selling_price": float(cons_meta.get("selling_price", 0.0)),
                "consequent_cost_price": float(cons_meta.get("cost_price", 0.0)),
                "consequent_stock_qty": int(cons_meta.get("stock_qty", 0)),
                "consequent_safety_buffer": int(cons_meta.get("safety_buffer", 0)),
            })

    if not rows:
        return pd.DataFrame(columns=columns)

    affinity_df = pd.DataFrame(rows)
    return affinity_df.sort_values(
        by=["lift", "confidence", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)


def select_best_bundle_partner(
    product_id: str,
    affinity_df: pd.DataFrame,
    global_safety_buffer: int = 30,
) -> Optional[Dict[str, Any]]:
    """Select the highest-lift affinity partner, prioritizing well-stocked SKUs."""
    if affinity_df.empty:
        return None

    candidates = affinity_df[affinity_df["antecedent_id"] == product_id].copy()
    if candidates.empty:
        return None

    candidates["partner_effective_buffer"] = candidates["consequent_safety_buffer"].apply(
        lambda b: max(int(b), int(global_safety_buffer))
    )
    candidates["partner_well_stocked"] = (
        candidates["consequent_stock_qty"] >= candidates["partner_effective_buffer"] + 25
    )

    healthy = candidates[candidates["partner_well_stocked"]]
    best_row = healthy.iloc[0] if not healthy.empty else candidates.iloc[0]

    partner_price = float(best_row["consequent_selling_price"])
    partner_cost = float(best_row["consequent_cost_price"])
    partner_margin_pct = safe_divide(partner_price - partner_cost, partner_price) * 100.0

    return {
        "partner_id": str(best_row["consequent_id"]),
        "partner_name": str(best_row["consequent_name"]),
        "support": float(best_row["support"]),
        "confidence": float(best_row["confidence"]),
        "lift": float(best_row["lift"]),
        "co_occurrence_count": int(best_row["co_occurrence_count"]),
        "partner_price": round(partner_price, 2),
        "partner_cost": round(partner_cost, 2),
        "partner_margin_pct": round(partner_margin_pct, 1),
        "partner_stock_qty": int(best_row["consequent_stock_qty"]),
        "partner_well_stocked": bool(best_row["partner_well_stocked"]),
    }


def evaluate_discount_tiers_for_sku(
    sku: Dict[str, Any],
    effective_daily_demand: float,
    horizon_days: int = PROMO_HORIZON_DAYS,
) -> List[Dict[str, Any]]:
    """Evaluate all candidate discount tiers (0%–25%) using price elasticity."""
    selling_price = float(sku["selling_price"])
    cost_price = float(sku["cost_price"])
    stock_qty = int(sku["stock_qty"])
    elasticity = float(sku["price_elasticity"])

    baseline_units = effective_daily_demand * horizon_days
    baseline_sellable = min(baseline_units, float(stock_qty))
    baseline_unit_margin = selling_price - cost_price
    baseline_profit = baseline_sellable * baseline_unit_margin

    days_of_cover = safe_divide(stock_qty, effective_daily_demand, default=999.0)
    promo_pressure = float(sku.get("promo_pressure", 0.08))

    evaluations: List[Dict[str, Any]] = []
    for discount_pct in DISCOUNT_TIERS:
        post_price = round(selling_price * (1.0 - discount_pct / 100.0), 2)
        unit_margin_inr = round(post_price - cost_price, 2)
        unit_margin_pct = round(safe_divide(unit_margin_inr, post_price, default=-1.0) * 100.0, 2)

        unit_lift_factor = 1.0 + elasticity * (discount_pct / 100.0)
        projected_units = round(baseline_units * unit_lift_factor, 1)
        sellable_units = round(min(projected_units, float(stock_qty)), 1)
        unmet_demand_units = round(max(0.0, projected_units - float(stock_qty)), 1)

        projected_revenue = round(sellable_units * post_price, 2)
        projected_profit = round(sellable_units * unit_margin_inr, 2)
        profit_lift_inr = round(projected_profit - baseline_profit, 2)

        # Unconstrained statistical/AI utility score (intentionally ignores hard business guardrails
        # so the guardrail layer visibly intercepts risky margin/stockout proposals).
        # Captures expected profit + overstock clearance incentive + festival traffic-pull pressure.
        unconstrained_demand_revenue = projected_units * post_price
        overstock_bonus = 0.0
        if days_of_cover > 28.0 and discount_pct > 0:
            overstock_bonus = min(days_of_cover - 28.0, 60.0) * 18.0 * (discount_pct / 10.0)

        traffic_pull_bonus = 0.0
        if promo_pressure >= 0.14 and discount_pct in (15, 20):
            # Simulates an aggressive AI traffic-driver / basket-pull bias on high-elasticity festival staples
            traffic_pull_bonus = unconstrained_demand_revenue * promo_pressure * (discount_pct / 10.0) * 0.65

        ai_utility_score = round(projected_profit + overstock_bonus + traffic_pull_bonus, 2)

        evaluations.append({
            "discount_pct": int(discount_pct),
            "post_discount_price": post_price,
            "unit_margin_inr": unit_margin_inr,
            "unit_margin_pct": unit_margin_pct,
            "unit_lift_pct": round((unit_lift_factor - 1.0) * 100.0, 1),
            "projected_7d_units": projected_units,
            "sellable_7d_units": sellable_units,
            "unmet_demand_units": unmet_demand_units,
            "projected_7d_revenue_inr": projected_revenue,
            "projected_7d_profit_inr": projected_profit,
            "profit_lift_inr": profit_lift_inr,
            "ai_utility_score": ai_utility_score,
        })

    return evaluations


def score_catalog(
    catalog_df: pd.DataFrame,
    affinity_df: pd.DataFrame,
    selected_region: str = "All India",
    selected_segment: str = "All Segments",
    festival_spike_multiplier: float = 1.25,
    global_safety_buffer: int = 30,
) -> List[Dict[str, Any]]:
    """Run AI statistical scoring across the filtered catalog and attach grounded explanations."""
    spike = float(np.clip(festival_spike_multiplier, 0.5, 3.0))

    df = catalog_df.copy()
    if selected_region and selected_region != "All India":
        df = df[df["region"] == selected_region]
    if selected_segment and selected_segment != "All Segments":
        df = df[df["customer_segment"] == selected_segment]

    scored_items: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        sku = row.to_dict()
        region = str(sku["region"])
        segment = str(sku["customer_segment"])
        category = str(sku["category"])

        regional_mult = REGION_CATEGORY_LIFT.get(region, {}).get(category, 1.05)
        segment_mult = SEGMENT_DEMAND_LIFT.get(segment, 1.05)
        combined_demand_mult = round(regional_mult * segment_mult * spike, 3)

        base_daily_demand = float(sku["daily_demand"])
        effective_daily_demand = round(base_daily_demand * combined_demand_mult, 2)
        baseline_7d_units = round(effective_daily_demand * PROMO_HORIZON_DAYS, 1)

        stock_qty = int(sku["stock_qty"])
        days_of_cover = round(safe_divide(stock_qty, effective_daily_demand, default=999.0), 1)

        if stock_qty == 0:
            inventory_posture = "Out of Stock (0 units)"
        elif stock_qty < max(int(sku["safety_buffer"]), int(global_safety_buffer)):
            inventory_posture = "Critically Low Stock"
        elif days_of_cover >= 35.0:
            inventory_posture = "Overstocked / Slow-Moving"
        elif days_of_cover <= 10.0:
            inventory_posture = "Tight Stock Cover"
        else:
            inventory_posture = "Healthy Stock"

        tier_evals = evaluate_discount_tiers_for_sku(
            sku=sku,
            effective_daily_demand=effective_daily_demand,
            horizon_days=PROMO_HORIZON_DAYS,
        )

        # Pick AI's preferred discount tier by unconstrained statistical utility
        best_tier = max(tier_evals, key=lambda t: t["ai_utility_score"])
        baseline_tier = tier_evals[0]

        bundle_partner = select_best_bundle_partner(
            product_id=str(sku["product_id"]),
            affinity_df=affinity_df,
            global_safety_buffer=global_safety_buffer,
        )

        # Build strictly data-grounded plain-English AI rationale
        bundle_clause = ""
        if bundle_partner is not None:
            bundle_clause = (
                f" Basket affinity pairs it with {bundle_partner['partner_name']} "
                f"(lift {bundle_partner['lift']:.2f}x, confidence {bundle_partner['confidence'] * 100:.1f}%, "
                f"support {bundle_partner['support'] * 100:.1f}%)."
            )

        if best_tier["discount_pct"] > 0:
            ai_reason = (
                f"AI proposes {best_tier['discount_pct']}% off ({format_inr(sku['selling_price'], 0)} -> "
                f"{format_inr(best_tier['post_discount_price'], 2)}) based on {sku['price_elasticity']:.2f} "
                f"price elasticity and {combined_demand_mult:.2f}x regional/festival demand lift. "
                f"Projected 7-day demand rises from {baseline_7d_units:.1f} to {best_tier['projected_7d_units']:.1f} units "
                f"(+{best_tier['unit_lift_pct']:.1f}%), with {days_of_cover:.1f} days of stock cover and "
                f"estimated profit delta of {format_inr(best_tier['profit_lift_inr'], 0)}."
                f"{bundle_clause}"
            )
        else:
            ai_reason = (
                f"AI recommends holding full MRP at {format_inr(sku['selling_price'], 0)} (0% discount) "
                f"with {baseline_7d_units:.1f} projected 7-day units at {baseline_tier['unit_margin_pct']:.1f}% margin "
                f"and {days_of_cover:.1f} days of stock cover, avoiding unnecessary margin dilution."
                f"{bundle_clause}"
            )

        scored_items.append({
            "product_id": str(sku["product_id"]),
            "product_name": str(sku["product_name"]),
            "category": category,
            "aisle_zone": str(sku["aisle_zone"]),
            "region": region,
            "customer_segment": segment,
            "festival_season": str(sku["festival_season"]),
            "cost_price": float(sku["cost_price"]),
            "selling_price": float(sku["selling_price"]),
            "stock_qty": stock_qty,
            "sku_safety_buffer": int(sku["safety_buffer"]),
            "base_daily_demand": base_daily_demand,
            "combined_demand_multiplier": combined_demand_mult,
            "effective_daily_demand": effective_daily_demand,
            "baseline_7d_units": baseline_7d_units,
            "days_of_cover": days_of_cover,
            "inventory_posture": inventory_posture,
            "price_elasticity": float(sku["price_elasticity"]),
            "has_data_anomaly": bool(sku.get("has_data_anomaly", False)),
            "data_anomaly_notes": str(sku.get("data_anomaly_notes", "")),
            "ai_recommended_discount_pct": int(best_tier["discount_pct"]),
            "ai_post_price": float(best_tier["post_discount_price"]),
            "ai_unit_margin_inr": float(best_tier["unit_margin_inr"]),
            "ai_unit_margin_pct": float(best_tier["unit_margin_pct"]),
            "ai_projected_7d_units": float(best_tier["projected_7d_units"]),
            "ai_projected_7d_profit_inr": float(best_tier["projected_7d_profit_inr"]),
            "ai_profit_lift_inr": float(best_tier["profit_lift_inr"]),
            "baseline_7d_profit_inr": float(baseline_tier["projected_7d_profit_inr"]),
            "ai_reason": ai_reason,
            "bundle_partner": bundle_partner,
            "tier_evaluations": tier_evals,
        })

    return scored_items
