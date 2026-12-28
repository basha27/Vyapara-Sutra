"""VyaparSutra Deterministic Business & Inventory Guardrail Engine.

Enforces hard, auditable retail safety policies on top of AI statistical proposals:
  - Hard Cost Floor: ``final_price >= cost_price`` for every APPROVED offer.
  - Minimum Profit Margin % Floor: ``final_margin_pct >= min_margin_pct``.
  - Pre-Promo Safety Stock: ``stock_qty >= effective_safety_buffer``.
  - Post-Promo Stockout Prevention: ``stock_qty - projected_7d_units >= effective_safety_buffer``.
  - Data Hygiene Gate: flags corrupted/repaired rows (``DATA_ANOMALY``) and blocks zero-stock SKUs.

Produces structured decisions (``APPROVED``, ``ADJUST_OFFER``, ``BLOCKED``),
risk flags (``MARGIN_BREACH``, ``STOCKOUT_RISK``, ``LOW_STOCK``, ``DATA_ANOMALY``),
actionable counter-offers with exact ₹ margin impact, and programmatic invariant checks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ai_scoring import format_inr, safe_divide

STATUS_APPROVED = "APPROVED"
STATUS_ADJUST = "ADJUST_OFFER"
STATUS_BLOCKED = "BLOCKED"

RISK_MARGIN_BREACH = "MARGIN_BREACH"
RISK_STOCKOUT = "STOCKOUT_RISK"
RISK_LOW_STOCK = "LOW_STOCK"
RISK_DATA_ANOMALY = "DATA_ANOMALY"


def clamp_policy_controls(
    min_margin_pct: float,
    safety_stock_buffer: int,
    festival_spike_multiplier: float,
) -> Tuple[float, int, float]:
    """Safely clamp user-supplied sidebar controls into valid operational bounds."""
    clamped_margin = round(float(np.clip(float(min_margin_pct), 0.0, 50.0)), 1)
    clamped_buffer = int(np.clip(int(round(float(safety_stock_buffer))), 0, 200))
    clamped_spike = round(float(np.clip(float(festival_spike_multiplier), 0.5, 3.0)), 2)
    return clamped_margin, clamped_buffer, clamped_spike


def _is_tier_guardrail_compliant(
    tier: Dict[str, Any],
    cost_price: float,
    stock_qty: int,
    effective_safety_buffer: int,
    min_margin_pct: float,
) -> bool:
    """Return True strictly when a discount tier satisfies ALL hard business guardrails."""
    if stock_qty <= 0:
        return False
    if stock_qty < effective_safety_buffer:
        return False
    if float(tier["post_discount_price"]) < float(cost_price) - 1e-9:
        return False
    if float(tier["unit_margin_pct"]) < float(min_margin_pct) - 1e-6:
        return False
    post_promo_remaining = float(stock_qty) - float(tier["projected_7d_units"])
    if post_promo_remaining < float(effective_safety_buffer) - 1e-6:
        return False
    return True


def _build_bundle_counter_offer(
    item: Dict[str, Any],
    min_margin_pct: float,
) -> Tuple[bool, str, float]:
    """Check if pairing the SKU at 0% direct discount with a well-stocked affinity partner is viable."""
    partner = item.get("bundle_partner")
    if not partner or not partner.get("partner_well_stocked", False):
        return False, "", 0.0

    # Propose a 5% discount strictly on the well-stocked high-margin partner, keeping this SKU at full MRP
    sku_price = float(item["selling_price"])
    sku_cost = float(item["cost_price"])
    p_price = float(partner["partner_price"])
    p_cost = float(partner["partner_cost"])

    discounted_p_price = round(p_price * 0.95, 2)
    if discounted_p_price < p_cost:
        discounted_p_price = p_price

    combo_price = round(sku_price + discounted_p_price, 2)
    combo_cost = round(sku_cost + p_cost, 2)
    combo_margin_inr = round(combo_price - combo_cost, 2)
    combo_margin_pct = round(safe_divide(combo_margin_inr, combo_price) * 100.0, 1)

    if combo_price < combo_cost or combo_margin_pct < min_margin_pct:
        return False, "", combo_margin_pct

    bundle_msg = (
        f"Switch to an Affinity Combo Bundle: hold {item['product_name']} at full MRP "
        f"({format_inr(sku_price, 0)}) and pair with well-stocked {partner['partner_name']} "
        f"(lift {partner['lift']:.2f}x) at 5% partner combo savings — combo price {format_inr(combo_price, 0)} "
        f"delivers {format_inr(combo_margin_inr, 0)} profit ({combo_margin_pct:.1f}% blended margin)."
    )
    return True, bundle_msg, combo_margin_pct


def evaluate_guardrails_for_item(
    item: Dict[str, Any],
    min_margin_pct: float,
    global_safety_buffer: int,
) -> Dict[str, Any]:
    """Apply deterministic business and inventory guardrails to a single AI-scored SKU."""
    cost_price = float(item["cost_price"])
    selling_price = float(item["selling_price"])
    stock_qty = int(item["stock_qty"])
    sku_buffer = int(item["sku_safety_buffer"])
    effective_buffer = max(sku_buffer, int(global_safety_buffer))

    ai_discount = int(item["ai_recommended_discount_pct"])
    ai_price = float(item["ai_post_price"])
    ai_margin_inr = float(item["ai_unit_margin_inr"])
    ai_margin_pct = float(item["ai_unit_margin_pct"])
    ai_units = float(item["ai_projected_7d_units"])
    ai_profit = float(item["ai_projected_7d_profit_inr"])
    baseline_profit = float(item["baseline_7d_profit_inr"])

    tier_evals: List[Dict[str, Any]] = item["tier_evaluations"]
    tier_by_pct = {int(t["discount_pct"]): t for t in tier_evals}
    ai_tier = tier_by_pct.get(ai_discount, tier_evals[0])

    risk_flags: List[str] = []
    breach_details: List[str] = []

    # 1. Data hygiene check
    if bool(item.get("has_data_anomaly", False)):
        risk_flags.append(RISK_DATA_ANOMALY)
        breach_details.append(f"Source data auto-repaired ({item.get('data_anomaly_notes', 'sanitized')}).")

    # 2. Pre-promo safety stock check
    if stock_qty <= 0 or stock_qty < effective_buffer:
        risk_flags.append(RISK_LOW_STOCK)
        breach_details.append(
            f"Current stock ({stock_qty} units) is below the required safety buffer ({effective_buffer} units)."
        )

    # 3. Post-promo stockout risk check
    ai_post_stock = round(float(stock_qty) - ai_units, 1)
    if ai_post_stock < float(effective_buffer) - 1e-6 or ai_units > float(stock_qty):
        risk_flags.append(RISK_STOCKOUT)
        breach_details.append(
            f"AI {ai_discount}% promo projects {ai_units:.1f} units over 7 days, leaving "
            f"{max(0.0, ai_post_stock):.1f} units vs. {effective_buffer}-unit safety floor."
        )

    # 4. Cost floor & minimum margin check
    if ai_price < cost_price - 1e-9:
        risk_flags.append(RISK_MARGIN_BREACH)
        loss_per_unit = round(cost_price - ai_price, 2)
        breach_details.append(
            f"Loss-making offer: AI {ai_discount}% discount drops price to {format_inr(ai_price, 2)}, "
            f"which is {format_inr(loss_per_unit, 2)}/unit BELOW cost ({format_inr(cost_price, 2)})."
        )
    elif ai_margin_pct < min_margin_pct - 1e-6:
        risk_flags.append(RISK_MARGIN_BREACH)
        breach_details.append(
            f"Margin floor breach: AI {ai_discount}% discount yields {ai_margin_pct:.1f}% margin "
            f"({format_inr(ai_margin_inr, 2)}/unit), below the {min_margin_pct:.1f}% minimum policy."
        )

    # Deduplicate flags while preserving deterministic order
    risk_flags = list(dict.fromkeys(risk_flags))

    # --- Decision Resolution ---
    # Case A: Hard block on zero stock or stock already below safety buffer
    if stock_qty <= 0 or stock_qty < effective_buffer:
        restock_needed = max(1, int(np.ceil(effective_buffer + float(item["baseline_7d_units"]) - stock_qty)))
        base_tier = tier_by_pct[0]
        decision = STATUS_BLOCKED
        final_tier = base_tier
        offer_type = "HOLD_NO_PROMO"
        counter_offer = (
            f"Block promotion immediately. Replenish at least {restock_needed} units to restore "
            f"the {effective_buffer}-unit safety buffer plus 7-day baseline cover before promoting."
        )
        guardrail_reason = " ".join(breach_details) + f" {counter_offer}"
        margin_impact_vs_ai = round(float(base_tier["unit_margin_inr"]) - ai_margin_inr, 2)

    # Case B: Data anomaly on otherwise stocked SKU -> cap conservatively at <= 5% until ERP cost verified
    elif RISK_DATA_ANOMALY in risk_flags:
        safe_conservative_tiers = [
            t for t in tier_evals
            if int(t["discount_pct"]) <= 5
            and _is_tier_guardrail_compliant(t, cost_price, stock_qty, effective_buffer, min_margin_pct)
        ]
        if safe_conservative_tiers:
            best_safe = max(safe_conservative_tiers, key=lambda t: (t["discount_pct"], t["projected_7d_profit_inr"]))
            decision = STATUS_ADJUST
            final_tier = best_safe
            offer_type = "CONSERVATIVE_CAP"
            margin_impact_vs_ai = round(float(best_safe["unit_margin_inr"]) - ai_margin_inr, 2)
            counter_offer = (
                f"Cap offer at {best_safe['discount_pct']}% off ({format_inr(best_safe['post_discount_price'], 2)}, "
                f"{best_safe['unit_margin_pct']:.1f}% margin) until ERP master cost/demand is verified; "
                f"protects {format_inr(max(0.0, margin_impact_vs_ai), 2)}/unit vs. AI proposal."
            )
            guardrail_reason = " ".join(breach_details) + f" {counter_offer}"
        else:
            decision = STATUS_BLOCKED
            final_tier = tier_by_pct[0]
            offer_type = "HOLD_NO_PROMO"
            margin_impact_vs_ai = round(float(final_tier["unit_margin_inr"]) - ai_margin_inr, 2)
            counter_offer = (
                "Block promotion until ERP inventory/cost record is audited and safe margin/stock headroom is confirmed."
            )
            guardrail_reason = " ".join(breach_details) + f" {counter_offer}"

    # Case C: Clean SKU whose AI proposal satisfies EVERY hard guardrail -> APPROVED
    elif _is_tier_guardrail_compliant(ai_tier, cost_price, stock_qty, effective_buffer, min_margin_pct):
        decision = STATUS_APPROVED
        final_tier = ai_tier
        offer_type = "DIRECT_DISCOUNT" if ai_discount > 0 else "MRP_HOLD"
        margin_impact_vs_ai = 0.0
        post_rem = round(float(stock_qty) - float(ai_tier["projected_7d_units"]), 1)
        counter_offer = (
            f"Approved as proposed: {ai_discount}% off at {format_inr(ai_price, 2)} "
            f"({ai_margin_pct:.1f}% margin, {post_rem:.0f} units remaining above {effective_buffer}-unit buffer)."
        )
        guardrail_reason = (
            f"Passes all hard guardrails: price {format_inr(ai_price, 2)} >= cost {format_inr(cost_price, 2)}, "
            f"margin {ai_margin_pct:.1f}% >= {min_margin_pct:.1f}% floor, and post-promo stock "
            f"({post_rem:.1f} units) remains safely above the {effective_buffer}-unit buffer."
        )

    # Case D: AI proposal breached margin or post-promo stockout -> Search for safe ADJUST_OFFER or BLOCKED
    else:
        safe_discounted = [
            t for t in tier_evals
            if int(t["discount_pct"]) > 0
            and int(t["discount_pct"]) < ai_discount
            and _is_tier_guardrail_compliant(t, cost_price, stock_qty, effective_buffer, min_margin_pct)
        ]
        if safe_discounted:
            # Prefer highest projected 7-day profit among compliant discounted tiers
            best_safe = max(safe_discounted, key=lambda t: (t["projected_7d_profit_inr"], -t["discount_pct"]))
            decision = STATUS_ADJUST
            final_tier = best_safe
            offer_type = "SAFER_DISCOUNT"
            margin_impact_vs_ai = round(float(best_safe["unit_margin_inr"]) - ai_margin_inr, 2)
            profit_saved = round(float(best_safe["projected_7d_profit_inr"]) - ai_profit, 0)
            counter_offer = (
                f"Reduce discount from {ai_discount}% to {best_safe['discount_pct']}% "
                f"({format_inr(best_safe['post_discount_price'], 2)}, {best_safe['unit_margin_pct']:.1f}% margin). "
                f"Recovers +{format_inr(margin_impact_vs_ai, 2)}/unit margin "
                f"({format_inr(profit_saved, 0)} 7-day profit delta vs. AI proposal) while protecting stock."
            )
            guardrail_reason = " ".join(breach_details) + f" {counter_offer}"
        else:
            # Check if 0% direct discount is compliant with stock & cost floor for an Affinity Bundle alternative
            base_tier = tier_by_pct[0]
            base_post_stock = float(stock_qty) - float(base_tier["projected_7d_units"])
            base_stock_ok = base_post_stock >= float(effective_buffer) - 1e-6
            base_cost_ok = float(base_tier["post_discount_price"]) >= cost_price - 1e-9
            base_margin_ok = float(base_tier["unit_margin_pct"]) >= min_margin_pct - 1e-6

            bundle_ok, bundle_msg, _ = _build_bundle_counter_offer(item, min_margin_pct)

            if base_stock_ok and base_cost_ok and base_margin_ok and bundle_ok:
                decision = STATUS_ADJUST
                final_tier = base_tier
                offer_type = "AFFINITY_BUNDLE"
                margin_impact_vs_ai = round(float(base_tier["unit_margin_inr"]) - ai_margin_inr, 2)
                counter_offer = (
                    f"{bundle_msg} Protects +{format_inr(margin_impact_vs_ai, 2)}/unit margin on {item['product_name']}."
                )
                guardrail_reason = " ".join(breach_details) + f" {counter_offer}"
            else:
                decision = STATUS_BLOCKED
                final_tier = base_tier
                offer_type = "HOLD_NO_PROMO"
                margin_impact_vs_ai = round(float(base_tier["unit_margin_inr"]) - ai_margin_inr, 2)
                if not base_margin_ok:
                    counter_offer = (
                        f"Block direct discount: even at 0% MRP ({format_inr(selling_price, 2)}), "
                        f"standalone margin ({base_tier['unit_margin_pct']:.1f}%) is below the {min_margin_pct:.1f}% policy. "
                        f"Negotiate supplier cost below {format_inr(selling_price * (1 - min_margin_pct / 100.0), 2)} "
                        f"or only feature as a full-MRP companion inside a high-margin basket."
                    )
                else:
                    restock_needed = max(
                        1, int(np.ceil(effective_buffer + float(base_tier["projected_7d_units"]) - stock_qty))
                    )
                    counter_offer = (
                        f"Block promotion: even 0% baseline festival demand ({base_tier['projected_7d_units']:.1f} units/7d) "
                        f"breaches the {effective_buffer}-unit safety buffer. Restock {restock_needed}+ units first."
                    )
                guardrail_reason = " ".join(breach_details) + f" {counter_offer}"

    final_discount = int(final_tier["discount_pct"])
    final_price = float(final_tier["post_discount_price"])
    final_margin_inr = float(final_tier["unit_margin_inr"])
    final_margin_pct = float(final_tier["unit_margin_pct"])
    final_units = float(final_tier["projected_7d_units"])
    final_profit = float(final_tier["projected_7d_profit_inr"])
    final_profit_lift = round(final_profit - baseline_profit, 2)
    post_promo_stock_remaining = round(max(0.0, float(stock_qty) - final_units), 1)

    result = dict(item)
    result.update({
        "effective_safety_buffer": effective_buffer,
        "guardrail_status": decision,
        "offer_type": offer_type,
        "risk_flags": risk_flags,
        "final_discount_pct": final_discount,
        "final_price": final_price,
        "final_unit_margin_inr": final_margin_inr,
        "final_unit_margin_pct": final_margin_pct,
        "final_projected_7d_units": final_units,
        "final_projected_7d_profit_inr": final_profit,
        "final_profit_lift_inr": final_profit_lift,
        "post_promo_stock_remaining": post_promo_stock_remaining,
        "margin_impact_vs_ai_inr": margin_impact_vs_ai,
        "counter_offer": counter_offer,
        "guardrail_reason": guardrail_reason,
    })
    return result


def evaluate_catalog_guardrails(
    scored_items: List[Dict[str, Any]],
    min_margin_pct: float,
    global_safety_buffer: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate deterministic guardrails across all scored SKUs and run invariant checks."""
    evaluated = [
        evaluate_guardrails_for_item(
            item=item,
            min_margin_pct=min_margin_pct,
            global_safety_buffer=global_safety_buffer,
        )
        for item in scored_items
    ]
    invariants = verify_guardrail_invariants(
        evaluated_items=evaluated,
        min_margin_pct=min_margin_pct,
        strict=True,
    )
    return evaluated, invariants


def verify_guardrail_invariants(
    evaluated_items: List[Dict[str, Any]],
    min_margin_pct: float,
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Verify hard business & safety invariants across all guardrail decisions.

    When ``strict=True``, raises ``AssertionError`` if any invariant is violated.
    Returns structured audit results for display in the Data & Security Audit tab.
    """
    approved = [x for x in evaluated_items if x["guardrail_status"] == STATUS_APPROVED]
    non_approved = [x for x in evaluated_items if x["guardrail_status"] != STATUS_APPROVED]

    inv_cost_floor = all(
        float(x["final_price"]) >= float(x["cost_price"]) - 1e-9 for x in approved
    )
    inv_margin_floor = all(
        float(x["final_unit_margin_pct"]) >= float(min_margin_pct) - 1e-6 for x in approved
    )
    inv_pre_stock = all(
        int(x["stock_qty"]) >= int(x["effective_safety_buffer"]) for x in approved
    )
    inv_post_stock = all(
        (float(x["stock_qty"]) - float(x["final_projected_7d_units"]))
        >= float(x["effective_safety_buffer"]) - 1e-6
        for x in approved
    )
    inv_nonzero_stock = all(int(x["stock_qty"]) > 0 for x in approved)
    inv_traceability = all(
        len(x["risk_flags"]) > 0 and bool(str(x["guardrail_reason"]).strip())
        for x in non_approved
    )

    checks: List[Dict[str, Any]] = [
        {
            "invariant": "Hard Cost Floor (Price >= Cost)",
            "passed": inv_cost_floor,
            "checked_count": len(approved),
            "details": f"Verified across {len(approved)} APPROVED offers: zero loss-making promotions.",
        },
        {
            "invariant": f"Minimum Margin Floor (>= {min_margin_pct:.1f}%)",
            "passed": inv_margin_floor,
            "checked_count": len(approved),
            "details": f"Every APPROVED offer maintains unit margin >= {min_margin_pct:.1f}%.",
        },
        {
            "invariant": "Pre-Promo Safety Stock Guard",
            "passed": inv_pre_stock,
            "checked_count": len(approved),
            "details": "Every APPROVED offer starts with stock >= effective safety buffer.",
        },
        {
            "invariant": "Post-Promo Stockout Prevention",
            "passed": inv_post_stock,
            "checked_count": len(approved),
            "details": "Every APPROVED offer keeps projected 7-day ending stock >= safety buffer.",
        },
        {
            "invariant": "Zero-Stock Promotion Block",
            "passed": inv_nonzero_stock,
            "checked_count": len(approved),
            "details": "Zero-stock or negative-clamped SKUs are strictly excluded from APPROVED offers.",
        },
        {
            "invariant": "Risk Flag & Reason Traceability",
            "passed": inv_traceability,
            "checked_count": len(non_approved),
            "details": f"All {len(non_approved)} ADJUST_OFFER / BLOCKED items carry structured risk codes & explanations.",
        },
    ]

    if strict:
        for chk in checks:
            assert chk["passed"], f"VyaparSutra Guardrail Invariant Violation: {chk['invariant']}"

    return checks


def compute_portfolio_kpis(evaluated_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute top-level showroom KPI metrics from guardrail-evaluated SKUs."""
    total = len(evaluated_items)
    approved = [x for x in evaluated_items if x["guardrail_status"] == STATUS_APPROVED]
    adjusted = [x for x in evaluated_items if x["guardrail_status"] == STATUS_ADJUST]
    blocked = [x for x in evaluated_items if x["guardrail_status"] == STATUS_BLOCKED]

    # Projected net profit lift across safe executable offers (APPROVED + safe ADJUST_OFFER)
    executable = approved + adjusted
    projected_net_profit_lift = round(
        sum(float(x["final_profit_lift_inr"]) for x in executable), 2
    )
    projected_total_7d_profit = round(
        sum(float(x["final_projected_7d_profit_inr"]) for x in executable), 2
    )

    # Stock Safety Score (0–100): measures % of catalog with healthy stock above buffer + guardrail protection
    if total == 0:
        stock_safety_score = 100.0
    else:
        scores: List[float] = []
        for x in evaluated_items:
            buf = max(int(x["effective_safety_buffer"]), 1)
            if x["guardrail_status"] == STATUS_BLOCKED and x["stock_qty"] < buf:
                # Guardrail caught it (partial safety credit for blocking promo, penalized for low actual inventory)
                scores.append(55.0 if x["stock_qty"] > 0 else 40.0)
            else:
                headroom_ratio = safe_divide(float(x["post_promo_stock_remaining"]), float(buf), default=0.0)
                scores.append(float(np.clip(70.0 + min(headroom_ratio, 2.0) * 15.0, 50.0, 100.0)))
        stock_safety_score = round(float(np.mean(scores)), 1)

    return {
        "total_skus": total,
        "approved_count": len(approved),
        "adjusted_count": len(adjusted),
        "blocked_count": len(blocked),
        "blocked_or_adjusted_count": len(adjusted) + len(blocked),
        "projected_net_profit_lift_inr": projected_net_profit_lift,
        "projected_total_7d_profit_inr": projected_total_7d_profit,
        "stock_safety_score": stock_safety_score,
    }
