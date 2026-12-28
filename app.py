"""VyaparSutra (व्यापारसूत्र) — AI-Driven Personalized Promotion & Inventory Alignment Planner.

A high-craft Indian retail showroom & merchandising floor web application built with
Streamlit, pairing statistical basket-affinity & price-elasticity AI with deterministic
margin and safety-stock guardrails.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from ai_scoring import compute_basket_affinity, format_inr, score_catalog
from data_loader import (
    AISLE_ZONES,
    REGIONS,
    SEGMENTS,
    load_indian_retail_data,
    mask_customer_id,
)
from guardrails import (
    STATUS_ADJUST,
    STATUS_APPROVED,
    STATUS_BLOCKED,
    clamp_policy_controls,
    compute_portfolio_kpis,
    evaluate_catalog_guardrails,
    evaluate_guardrails_for_item,
)

AISLE_TO_CATEGORY: Dict[str, str] = {
    "Spices & Masala Mandap": "Ground Spices",
    "Staples & Grain Bazaar": "Premium Grains",
    "Cooking Oils & Ghee Vault": "Edible Oils",
    "Chai, Coffee & Morning Pantry": "Tea & Coffee",
    "Festive Sweets & Dry Fruits": "Dry Fruits & Gifting",
    "Home & Personal Care": "Personal Care",
}

st.set_page_config(
    page_title="VyaparSutra | Indian Retail Promotion & Inventory Planner",
    page_icon="🪔",
    layout="wide",
    initial_sidebar_state="expanded",
)


def esc(value: Any) -> str:
    """Safely HTML-escape any dynamic value before rendering inside HTML templates."""
    return html.escape(str(value if value is not None else ""), quote=True)


def inject_showroom_css() -> None:
    """Inject traditional-meets-modern Indian retail showroom styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700&family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-parchment: #FAF6F0;
            --bg-sandalwood: #F3ECE0;
            --card-alabaster: #FFFFFF;
            --ink-teak: #231A14;
            --ink-muted: #5A4636;
            --brass: #C87D1E;
            --marigold: #D98A1C;
            --indigo: #1E3A5F;
            --border-warm: #E6D8C3;
            --emerald-text: #166534;
            --emerald-bg: #DCFCE7;
            --emerald-border: #86EFAC;
            --amber-text: #9A3412;
            --amber-bg: #FEF3C7;
            --amber-border: #FCD34D;
            --crimson-text: #991B1B;
            --crimson-bg: #FEE2E2;
            --crimson-border: #FCA5A5;
        }

        /* Global Canvas */
        .stApp {
            background-color: var(--bg-parchment);
            color: var(--ink-teak);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp p, .stApp li, .stApp label, .stApp span {
            color: var(--ink-teak);
        }

        /* Sidebar Showroom Console */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sandalwood);
            border-right: 1px solid var(--border-warm);
        }

        section[data-testid="stSidebar"] * {
            color: var(--ink-teak);
        }

        /* Traditional Geometric / Rangoli Border Accent */
        .rangoli-strip {
            height: 7px;
            width: 100%;
            border-radius: 6px 6px 0 0;
            background:
                repeating-linear-gradient(
                    135deg,
                    #C87D1E 0px,
                    #C87D1E 10px,
                    #1E3A5F 10px,
                    #1E3A5F 18px,
                    #F5E6CC 18px,
                    #F5E6CC 22px,
                    #D98A1C 22px,
                    #D98A1C 30px
                );
        }

        .rangoli-divider {
            height: 4px;
            width: 100%;
            margin: 14px 0 18px 0;
            border-radius: 4px;
            background:
                repeating-linear-gradient(
                    90deg,
                    #C87D1E 0px,
                    #C87D1E 14px,
                    transparent 14px,
                    transparent 18px,
                    #1E3A5F 18px,
                    #1E3A5F 26px,
                    transparent 26px,
                    transparent 30px
                );
            opacity: 0.72;
        }

        /* Hero Banner */
        .showroom-hero {
            background: linear-gradient(135deg, #FFFFFF 0%, #FFFDF8 68%, #FBF2E3 100%);
            border: 1px solid var(--border-warm);
            border-radius: 14px;
            overflow: hidden;
            box-shadow: 0 6px 22px rgba(35, 26, 20, 0.06);
            margin-bottom: 18px;
        }

        .showroom-hero-body {
            padding: 20px 26px 18px 26px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
        }

        .brand-title {
            font-family: 'Playfair Display', 'Cinzel', Georgia, serif;
            font-size: 2.05rem;
            font-weight: 700;
            color: var(--ink-teak);
            letter-spacing: 0.01em;
            margin: 0;
            line-height: 1.15;
        }

        .brand-devanagari {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--brass);
            margin-left: 8px;
        }

        .brand-subtitle {
            font-size: 0.94rem;
            color: var(--ink-muted);
            margin-top: 5px;
            font-weight: 500;
        }

        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }

        .showroom-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid #DFC59A;
            background: #FDF4E3;
            color: #7C4A0B;
        }

        .showroom-badge-indigo {
            border-color: #B8CBE0;
            background: #EDF3FA;
            color: #1E3A5F;
        }

        /* KPI Display Cards */
        .kpi-card {
            background: var(--card-alabaster);
            border: 1px solid var(--border-warm);
            border-top: 3.5px solid var(--brass);
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 3px 12px rgba(35, 26, 20, 0.05);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            height: 100%;
        }

        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(35, 26, 20, 0.09);
        }

        .kpi-card-emerald { border-top-color: #15803D; }
        .kpi-card-amber { border-top-color: #C2410C; }
        .kpi-card-indigo { border-top-color: #1E3A5F; }

        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ink-muted);
            margin-bottom: 6px;
        }

        .kpi-value {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--ink-teak);
            line-height: 1.15;
        }

        .kpi-sub {
            font-size: 0.80rem;
            color: var(--ink-muted);
            margin-top: 6px;
        }

        /* Decision & Merchandising Cards */
        .merch-card {
            background: var(--card-alabaster);
            border: 1px solid var(--border-warm);
            border-radius: 13px;
            padding: 18px 20px 14px 20px;
            margin-bottom: 10px;
            box-shadow: 0 3px 14px rgba(35, 26, 20, 0.05);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            position: relative;
        }

        .merch-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 22px rgba(35, 26, 20, 0.08);
        }

        .merch-card-APPROVED { border-left: 5px solid #166534; }
        .merch-card-ADJUST_OFFER { border-left: 5px solid #C87D1E; }
        .merch-card-BLOCKED { border-left: 5px solid #991B1B; }

        .merch-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 12px;
        }

        .merch-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.18rem;
            font-weight: 700;
            color: var(--ink-teak);
            margin: 0 0 5px 0;
        }

        .tag-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            align-items: center;
        }

        .aisle-tag {
            display: inline-block;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            background: #EDF3FA;
            color: #1E3A5F;
            border: 1px solid #C3D5E8;
        }

        .meta-tag {
            display: inline-block;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 600;
            background: #F6EFE4;
            color: #5A4636;
            border: 1px solid #E5D6BF;
        }

        .sku-code {
            font-family: monospace;
            font-size: 0.73rem;
            font-weight: 600;
            color: #6B5744;
            background: #F4EFE7;
            padding: 2px 7px;
            border-radius: 5px;
        }

        /* Status Pills */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .pill-APPROVED {
            background: var(--emerald-bg);
            color: var(--emerald-text);
            border: 1px solid var(--emerald-border);
        }

        .pill-ADJUST_OFFER {
            background: var(--amber-bg);
            color: var(--amber-text);
            border: 1px solid var(--amber-border);
        }

        .pill-BLOCKED {
            background: var(--crimson-bg);
            color: var(--crimson-text);
            border: 1px solid var(--crimson-border);
        }

        .risk-pill {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 5px;
            font-size: 0.69rem;
            font-weight: 700;
            background: #FFF1F2;
            color: #9F1239;
            border: 1px solid #FECDD3;
            letter-spacing: 0.03em;
        }

        .risk-pill-warn {
            background: #FFFBEB;
            color: #92400E;
            border: 1px solid #FDE68A;
        }

        /* Visual Metric Strip inside Card */
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(5, minmax(110px, 1fr));
            gap: 10px;
            background: #FCF9F4;
            border: 1px solid #EFE4D3;
            border-radius: 10px;
            padding: 11px 14px;
            margin-bottom: 12px;
        }

        @media (max-width: 900px) {
            .metric-strip {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        .ms-cell-label {
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #7A634E;
            margin-bottom: 2px;
        }

        .ms-cell-val {
            font-size: 0.98rem;
            font-weight: 700;
            color: var(--ink-teak);
        }

        .ms-cell-sub {
            font-size: 0.74rem;
            color: #6B5744;
        }

        /* Visual Stock Fill Bar */
        .stock-bar-track {
            width: 100%;
            height: 6px;
            background: #EAE0D0;
            border-radius: 99px;
            overflow: hidden;
            margin-top: 5px;
        }

        .stock-bar-fill {
            height: 100%;
            border-radius: 99px;
        }

        /* Rationale & Bundle Strip */
        .reason-grid {
            display: grid;
            grid-template-columns: 1.55fr 1fr;
            gap: 12px;
        }

        @media (max-width: 900px) {
            .reason-grid {
                grid-template-columns: 1fr;
            }
        }

        .reason-box {
            background: #FAF6EF;
            border: 1px solid #E8DBC6;
            border-radius: 9px;
            padding: 10px 13px;
            font-size: 0.83rem;
            line-height: 1.45;
            color: #2E221A;
        }

        .bundle-box {
            background: #F4F7FB;
            border: 1px solid #CFDDF0;
            border-radius: 9px;
            padding: 10px 13px;
            font-size: 0.82rem;
            line-height: 1.42;
            color: #1E3A5F;
        }

        .box-heading {
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
            color: #7C4A0B;
        }

        .bundle-heading {
            color: #1E3A5F;
        }

        /* Storefront Customer Deal Card */
        .store-card {
            background: #FFFFFF;
            border: 1px solid var(--border-warm);
            border-top: 4px solid var(--marigold);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 4px 16px rgba(35, 26, 20, 0.06);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .store-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 24px rgba(35, 26, 20, 0.10);
        }

        .deal-badge {
            display: inline-block;
            background: linear-gradient(135deg, #C87D1E, #D98A1C);
            color: #FFFFFF !important;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }

        .deal-price-row {
            display: flex;
            align-items: baseline;
            gap: 10px;
            margin: 10px 0 6px 0;
        }

        .deal-price-now {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: var(--ink-teak);
        }

        .deal-price-mrp {
            font-size: 0.95rem;
            color: #8A7460;
            text-decoration: line-through;
        }

        .deal-savings {
            font-size: 0.80rem;
            font-weight: 700;
            color: #166534;
            background: #DCFCE7;
            padding: 2px 8px;
            border-radius: 6px;
        }

        /* Sidebar Policy Summary Card */
        .sidebar-policy-card {
            background: #FFFFFF;
            border: 1px solid #E2D2B8;
            border-top: 3px solid #C87D1E;
            border-radius: 10px;
            padding: 12px 14px;
            margin-top: 12px;
            font-size: 0.82rem;
            line-height: 1.5;
        }

        /* Audit Cards */
        .arch-card {
            background: #FFFFFF;
            border: 1px solid var(--border-warm);
            border-top: 3px solid var(--indigo);
            border-radius: 11px;
            padding: 14px 16px;
            height: 100%;
        }

        .arch-title {
            font-family: monospace;
            font-size: 0.92rem;
            font-weight: 700;
            color: #1E3A5F;
            margin-bottom: 6px;
        }

        /* Tabs Styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #F3ECE0;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #E5D6BF;
        }

        .stTabs [data-baseweb="tab"] {
            height: 42px;
            border-radius: 8px;
            padding: 0 18px;
            font-weight: 600;
            color: #5A4636;
            background-color: transparent;
        }

        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #231A14 !important;
            border: 1px solid #DFC59A !important;
            box-shadow: 0 2px 6px rgba(35, 26, 20, 0.06);
        }

        /* Crisp Buttons */
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            border: 1px solid #D9C6A8;
            background-color: #FFFFFF;
            color: #231A14;
            transition: all 0.15s ease;
        }

        .stButton > button:hover {
            border-color: #C87D1E;
            background-color: #FDF7EC;
            color: #231A14;
        }

        .stButton > button[kind="primary"] {
            background-color: #1E3A5F;
            color: #FFFFFF !important;
            border-color: #1E3A5F;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #162C49;
            border-color: #162C49;
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=900, show_spinner=False)
def get_cached_retail_bundle() -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Load and cache the sanitized Indian retail dataset and basket affinity table."""
    catalog_df, transactions_df, data_audit = load_indian_retail_data(timeout_seconds=4.0)
    affinity_df = compute_basket_affinity(transactions_df, catalog_df, min_co_occurrence=3)
    return catalog_df, transactions_df, data_audit, affinity_df


def init_session_state(evaluated_items: List[Dict[str, Any]]) -> None:
    """Initialize campaign decisions in session state with guardrail-safe defaults."""
    if "campaign_decisions" not in st.session_state:
        st.session_state["campaign_decisions"] = {}

    decisions: Dict[str, str] = st.session_state["campaign_decisions"]
    for item in evaluated_items:
        pid = item["product_id"]
        # Enforce hard guardrail: if a previously approved item becomes BLOCKED due to tighter
        # sidebar sliders, immediately revoke its Approved state to Hold!
        if item["guardrail_status"] == STATUS_BLOCKED and decisions.get(pid) == "Approved":
            decisions[pid] = "Hold"
        elif pid not in decisions:
            if item["guardrail_status"] == STATUS_APPROVED and item["final_discount_pct"] > 0:
                decisions[pid] = "Approved"
            else:
                decisions[pid] = "Hold"


def render_header(data_audit: Dict[str, Any], selected_region: str, selected_segment: str) -> None:
    """Render the traditional-modern showroom header banner."""
    source_badge = (
        "Live CSV Enriched"
        if data_audit.get("live_fetch_status") == "SUCCESS"
        else "Fail-Safe Indian Dataset"
    )
    st.markdown(
        f"""
        <div class="showroom-hero">
            <div class="rangoli-strip"></div>
            <div class="showroom-hero-body">
                <div>
                    <div class="brand-title">
                        VyaparSutra <span class="brand-devanagari">व्यापारसूत्र</span>
                    </div>
                    <div class="brand-subtitle">
                        AI-Driven Personalized Promotion &amp; Inventory Alignment Planner &bull; Modern Bharatiya Merchandising Floor
                    </div>
                </div>
                <div class="hero-badges">
                    <span class="showroom-badge">₹ INR Retail Showroom</span>
                    <span class="showroom-badge showroom-badge-indigo">{esc(selected_region)}</span>
                    <span class="showroom-badge showroom-badge-indigo">{esc(selected_segment)}</span>
                    <span class="showroom-badge">{esc(source_badge)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, str, float, int, float]:
    """Render sidebar controls with safe clamping and an active policy summary card."""
    with st.sidebar:
        st.markdown(
            """
            <div style="margin-bottom: 10px;">
                <div style="font-family: 'Playfair Display', Georgia, serif; font-size: 1.3rem; font-weight: 700; color: #231A14;">
                    🪔 Showroom Controls
                </div>
                <div style="font-size: 0.78rem; color: #5A4636;">
                    Tune regional demand &amp; hard business guardrails
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_region = st.selectbox(
            "Indian Retail Region",
            options=["All India"] + REGIONS,
            index=0,
            help="Filter showroom catalog & customer storefront by Indian retail market.",
        )

        selected_segment = st.selectbox(
            "Shopper Segment",
            options=["All Segments"] + SEGMENTS,
            index=0,
            help="Target specific Indian shopper behavior cohorts.",
        )

        st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)
        st.markdown("**Deterministic Guardrail Policy**")

        raw_min_margin = st.slider(
            "Minimum Profit Margin (%)",
            min_value=0.0,
            max_value=35.0,
            value=12.0,
            step=1.0,
            help="Hard floor: no APPROVED offer may drop below this unit profit margin % or below cost price.",
        )

        raw_safety_buffer = st.slider(
            "Safety Stock Buffer (Units)",
            min_value=0,
            max_value=120,
            value=30,
            step=5,
            help="Minimum units that must remain on shelf before and after a 7-day promotion.",
        )

        raw_festival_spike = st.slider(
            "Festival / Demand Spike Multiplier",
            min_value=0.80,
            max_value=2.50,
            value=1.25,
            step=0.05,
            help="Simulates Diwali, Sankranti/Pongal, Durga Puja, or weekend rush demand waves.",
        )

        min_margin_pct, safety_buffer, festival_spike = clamp_policy_controls(
            raw_min_margin, raw_safety_buffer, raw_festival_spike
        )

        st.markdown(
            f"""
            <div class="sidebar-policy-card">
                <div style="font-weight: 700; color: #7C4A0B; margin-bottom: 4px; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em;">
                    Active Enforced Invariants
                </div>
                <div>&bull; <strong>Cost Floor:</strong> Deal Price &ge; Unit Cost</div>
                <div>&bull; <strong>Margin Floor:</strong> &ge; {min_margin_pct:.1f}% unit margin</div>
                <div>&bull; <strong>Safety Buffer:</strong> &ge; {safety_buffer} units post-promo</div>
                <div>&bull; <strong>Demand Wave:</strong> {festival_spike:.2f}x seasonal surge</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh Live Retail Feed", use_container_width=True):
            get_cached_retail_bundle.clear()
            st.rerun()

    return selected_region, selected_segment, min_margin_pct, safety_buffer, festival_spike


def _render_owner_kpis(kpis: Dict[str, Any]) -> None:
    """Render the 4 showroom KPI cards in Tab 1."""
    total = max(kpis["total_skus"], 1)
    approved_pct = round((kpis["approved_count"] / total) * 100.0)
    lift_val = kpis["projected_net_profit_lift_inr"]
    lift_prefix = "+" if lift_val > 0 else ""

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-emerald">
                <div class="kpi-label">Approved Promos</div>
                <div class="kpi-value">{kpis['approved_count']} <span style="font-size:1rem;color:#5A4636;">/ {kpis['total_skus']}</span></div>
                <div class="kpi-sub">{approved_pct}% of active floor passed all guardrails</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-amber">
                <div class="kpi-label">Blocked / Adjusted Offers</div>
                <div class="kpi-value">{kpis['blocked_or_adjusted_count']}</div>
                <div class="kpi-sub">{kpis['adjusted_count']} Adjusted Safe &bull; {kpis['blocked_count']} Blocked</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Projected 7d Net Profit Lift</div>
                <div class="kpi-value">{lift_prefix}{esc(format_inr(lift_val, 0))}</div>
                <div class="kpi-sub">Total 7d safe profit: {esc(format_inr(kpis['projected_total_7d_profit_inr'], 0))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        score = kpis["stock_safety_score"]
        bar_color = "#15803D" if score >= 80 else ("#C87D1E" if score >= 65 else "#991B1B")
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-indigo">
                <div class="kpi-label">Stock Safety Score</div>
                <div class="kpi-value">{score:.1f}<span style="font-size:1rem;color:#5A4636;">/100</span></div>
                <div class="stock-bar-track">
                    <div class="stock-bar-fill" style="width:{min(max(score, 0), 100):.0f}%;background:{bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_decision_card(item: Dict[str, Any]) -> None:
    """Render a scannable showroom merchandising decision card with action controls."""
    pid = item["product_id"]
    status = item["guardrail_status"]
    user_action = st.session_state["campaign_decisions"].get(pid, "Hold")

    status_label_map = {
        STATUS_APPROVED: "APPROVED",
        STATUS_ADJUST: "ADJUST_OFFER",
        STATUS_BLOCKED: "BLOCKED",
    }
    status_label = status_label_map.get(status, status)

    risk_html = ""
    for flag in item["risk_flags"]:
        pill_cls = "risk-pill-warn" if flag == "DATA_ANOMALY" else ""
        risk_html += f'<span class="risk-pill {pill_cls}">{esc(flag)}</span> '

    # Visual stock bar fill ratio relative to 3x safety buffer
    eff_buf = max(int(item["effective_safety_buffer"]), 1)
    stock_fill_pct = min(100.0, (float(item["stock_qty"]) / float(eff_buf * 3)) * 100.0)
    if item["stock_qty"] < eff_buf:
        stock_bar_color = "#DC2626"
    elif item["post_promo_stock_remaining"] < eff_buf:
        stock_bar_color = "#D97706"
    else:
        stock_bar_color = "#16A34A"

    # Offer comparison display
    if status == STATUS_APPROVED:
        offer_val = f"{item['final_discount_pct']}% Off &rarr; {esc(format_inr(item['final_price'], 2))}"
        offer_sub = "Matches AI optimal tier"
    elif status == STATUS_ADJUST:
        offer_val = f"{item['final_discount_pct']}% Off &rarr; {esc(format_inr(item['final_price'], 2))}"
        offer_sub = f"Adjusted from AI {item['ai_recommended_discount_pct']}% ({esc(format_inr(item['ai_post_price'], 2))})"
    else:
        offer_val = f"0% Hold ({esc(format_inr(item['selling_price'], 0))})"
        offer_sub = f"Blocked AI {item['ai_recommended_discount_pct']}% ({esc(format_inr(item['ai_post_price'], 2))})"

    profit_lift = item["final_profit_lift_inr"]
    lift_sign = "+" if profit_lift > 0 else ""

    # Rationale heading
    if status == STATUS_APPROVED:
        why_heading = "Why Recommended (AI + Guardrail Verified)"
        why_body = f"{item['ai_reason']} {item['guardrail_reason']}"
    elif status == STATUS_ADJUST:
        why_heading = "Why Adjusted (Guardrail Counter-Offer)"
        why_body = item["guardrail_reason"]
    else:
        why_heading = "Why Blocked (Hard Guardrail Protection)"
        why_body = item["guardrail_reason"]

    # Bundle suggestion box
    partner = item.get("bundle_partner")
    if partner:
        p_stock_note = (
            f"Well-stocked ({partner['partner_stock_qty']} units)"
            if partner["partner_well_stocked"]
            else f"Tight stock ({partner['partner_stock_qty']} units)"
        )
        bundle_html = (
            f"<div class='bundle-box'>"
            f"<div class='box-heading bundle-heading'>Affinity Bundle Pairing</div>"
            f"<strong>{esc(partner['partner_name'])}</strong><br/>"
            f"Lift <strong>{partner['lift']:.2f}x</strong> &bull; "
            f"Confidence <strong>{partner['confidence'] * 100:.1f}%</strong> &bull; "
            f"Support <strong>{partner['support'] * 100:.1f}%</strong><br/>"
            f"<span style='font-size:0.75rem;color:#3B5B82;'>Partner MRP {esc(format_inr(partner['partner_price'], 0))} &bull; {esc(p_stock_note)}</span>"
            f"</div>"
        )
    else:
        bundle_html = (
            "<div class='bundle-box'>"
            "<div class='box-heading bundle-heading'>Affinity Bundle Pairing</div>"
            "No statistically significant co-purchase pair above minimum basket threshold."
            "</div>"
        )

    plan_badge_color = (
        "#166534" if user_action == "Approved" else ("#991B1B" if user_action == "Rejected" else "#5A4636")
    )

    st.markdown(
        f"""
        <div class="merch-card merch-card-{esc(status)}">
            <div class="merch-header">
                <div>
                    <div class="merch-title">{esc(item['product_name'])}</div>
                    <div class="tag-row">
                        <span class="sku-code">{esc(pid)}</span>
                        <span class="aisle-tag">{esc(item['aisle_zone'])}</span>
                        <span class="meta-tag">{esc(item['region'])}</span>
                        <span class="meta-tag">{esc(item['customer_segment'])}</span>
                        <span class="meta-tag">{esc(item['festival_season'])}</span>
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="margin-bottom:6px;">
                        <span class="status-pill pill-{esc(status)}">{esc(status_label)}</span>
                    </div>
                    <div>{risk_html}</div>
                    <div style="font-size:0.73rem;margin-top:4px;font-weight:700;color:{plan_badge_color};">
                        Campaign Status: {esc(user_action)}
                    </div>
                </div>
            </div>
            <div class="metric-strip">
                <div>
                    <div class="ms-cell-label">MRP / Cost</div>
                    <div class="ms-cell-val">{esc(format_inr(item['selling_price'], 0))} / {esc(format_inr(item['cost_price'], 0))}</div>
                    <div class="ms-cell-sub">Elasticity: {item['price_elasticity']:.2f}</div>
                </div>
                <div>
                    <div class="ms-cell-label">Guardrail Offer</div>
                    <div class="ms-cell-val">{offer_val}</div>
                    <div class="ms-cell-sub">{offer_sub}</div>
                </div>
                <div>
                    <div class="ms-cell-label">Final Unit Margin</div>
                    <div class="ms-cell-val">{item['final_unit_margin_pct']:.1f}% ({esc(format_inr(item['final_unit_margin_inr'], 2))})</div>
                    <div class="ms-cell-sub">AI raw: {item['ai_unit_margin_pct']:.1f}%</div>
                </div>
                <div>
                    <div class="ms-cell-label">Stock vs. Buffer</div>
                    <div class="ms-cell-val">{item['stock_qty']} / {item['effective_safety_buffer']} units</div>
                    <div class="ms-cell-sub">7d demand: {item['final_projected_7d_units']:.1f} &bull; {esc(item['inventory_posture'])}</div>
                    <div class="stock-bar-track">
                        <div class="stock-bar-fill" style="width:{stock_fill_pct:.0f}%;background:{stock_bar_color};"></div>
                    </div>
                </div>
                <div>
                    <div class="ms-cell-label">7d Profit Impact</div>
                    <div class="ms-cell-val">{lift_sign}{esc(format_inr(profit_lift, 0))}</div>
                    <div class="ms-cell-sub">7d total: {esc(format_inr(item['final_projected_7d_profit_inr'], 0))}</div>
                </div>
            </div>
            <div class="reason-grid">
                <div class="reason-box">
                    <div class="box-heading">{esc(why_heading)}</div>
                    {esc(why_body)}
                </div>
                {bundle_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action controls row + Tier inspection expander
    btn_col1, btn_col2, btn_col3, exp_col = st.columns([1.25, 0.9, 0.9, 2.95])
    with btn_col1:
        if status == STATUS_BLOCKED:
            st.button(
                "Blocked by Guardrail",
                key=f"approve_{pid}",
                disabled=True,
                use_container_width=True,
                help="Hard guardrails prevent approving offers that breach cost/margin or safety stock.",
            )
        else:
            approve_label = "Approve Offer" if status == STATUS_APPROVED else "Approve Safe Offer"
            btn_type = "primary" if user_action == "Approved" else "secondary"
            if st.button(approve_label, key=f"approve_{pid}", type=btn_type, use_container_width=True):
                st.session_state["campaign_decisions"][pid] = "Approved"
                st.rerun()
    with btn_col2:
        hold_type = "primary" if user_action == "Hold" else "secondary"
        if st.button("Hold", key=f"hold_{pid}", type=hold_type, use_container_width=True):
            st.session_state["campaign_decisions"][pid] = "Hold"
            st.rerun()
    with btn_col3:
        rej_type = "primary" if user_action == "Rejected" else "secondary"
        if st.button("Reject", key=f"reject_{pid}", type=rej_type, use_container_width=True):
            st.session_state["campaign_decisions"][pid] = "Rejected"
            st.rerun()
    with exp_col:
        with st.expander("Inspect All 6 Discount Tiers (0%–25%) & Elasticity Math"):
            tier_df = pd.DataFrame(item["tier_evaluations"])
            display_tiers = pd.DataFrame({
                "Discount %": tier_df["discount_pct"].apply(lambda d: f"{d}%"),
                "Deal Price (₹)": tier_df["post_discount_price"].apply(lambda p: format_inr(p, 2)),
                "Unit Margin (₹)": tier_df["unit_margin_inr"].apply(lambda m: format_inr(m, 2)),
                "Margin %": tier_df["unit_margin_pct"].apply(lambda m: f"{m:.1f}%"),
                "Elasticity Lift": tier_df["unit_lift_pct"].apply(lambda u: f"+{u:.1f}%"),
                "Proj. 7d Units": tier_df["projected_7d_units"].round(1),
                "7d Profit (₹)": tier_df["projected_7d_profit_inr"].apply(lambda p: format_inr(p, 0)),
                "Profit Delta (₹)": tier_df["profit_lift_inr"].apply(
                    lambda p: f"{'+' if p > 0 else ''}{format_inr(p, 0)}"
                ),
            })
            st.dataframe(display_tiers, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)


def _render_custom_sku_simulator(
    selected_region: str,
    selected_segment: str,
    min_margin_pct: float,
    safety_buffer: int,
    festival_spike: float,
    affinity_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Render the interactive Custom Warehouse SKU Simulator at the top of Tab 1."""
    if "custom_sku_in_plan" not in st.session_state:
        st.session_state["custom_sku_in_plan"] = False

    st.markdown(
        """
        <div class="kpi-card" style="margin-bottom:14px;padding:18px 20px 10px 20px;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:4px;">
                <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.3rem;font-weight:700;color:#231A14;">
                    📦 Custom Warehouse SKU Simulator
                </div>
                <span class="showroom-badge">Live Sandbox &bull; 6-Tier Elasticity &amp; Hard Guardrails</span>
            </div>
            <div style="font-size:0.82rem;color:#5A4636;">
                Test any custom warehouse product against live regional/festival demand surge and your active sidebar margin &amp; safety-stock guardrails.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns([2.1, 1.5, 1.0, 1.0, 1.0, 1.0])
    with c1:
        raw_name = st.text_input(
            "Product Name",
            value="Salem Haldi Turmeric Powder (500g)",
            max_chars=80,
            key="sim_product_name",
        )
    with c2:
        default_aisle_idx = (
            AISLE_ZONES.index("Spices & Masala Mandap")
            if "Spices & Masala Mandap" in AISLE_ZONES
            else 0
        )
        sim_aisle = st.selectbox(
            "Showroom Aisle Zone",
            options=AISLE_ZONES,
            index=default_aisle_idx,
            key="sim_aisle_zone",
        )
    with c3:
        sim_cost = float(
            st.number_input(
                "Unit Cost (₹)",
                min_value=0.0,
                value=75.0,
                step=1.0,
                key="sim_cost_price",
            )
        )
    with c4:
        sim_mrp = float(
            st.number_input(
                "Selling MRP (₹)",
                min_value=0.01,
                value=100.0,
                step=1.0,
                key="sim_selling_price",
            )
        )
    with c5:
        sim_stock = int(
            st.number_input(
                "Stock Qty",
                min_value=0,
                value=200,
                step=1,
                key="sim_stock_qty",
            )
        )
    with c6:
        sim_demand = float(
            st.number_input(
                "Demand / Day",
                min_value=0.0,
                value=12.0,
                step=0.5,
                key="sim_daily_demand",
            )
        )

    safe_name = raw_name.strip() if raw_name and raw_name.strip() else "Custom Warehouse SKU"
    safe_cost = max(0.0, round(sim_cost, 2))
    safe_mrp = max(0.01, round(sim_mrp, 2))
    safe_stock = max(0, int(sim_stock))
    safe_demand = max(0.0, round(sim_demand, 2))

    active_region = (
        "South (Vijayawada / Bengaluru)" if selected_region == "All India" else selected_region
    )
    active_segment = (
        "Value Family Shoppers" if selected_segment == "All Segments" else selected_segment
    )

    custom_df = pd.DataFrame([
        {
            "product_id": "CUST-WH-001",
            "product_name": safe_name,
            "category": AISLE_TO_CATEGORY.get(sim_aisle, "Ground Spices"),
            "aisle_zone": sim_aisle,
            "region": active_region,
            "customer_segment": active_segment,
            "festival_season": "Custom Warehouse Simulation",
            "cost_price": safe_cost,
            "selling_price": safe_mrp,
            "stock_qty": safe_stock,
            "safety_buffer": int(safety_buffer),
            "daily_demand": safe_demand,
            "price_elasticity": 3.05,
            "basket_co_items": "",
            "promo_pressure": 0.08,
            "has_data_anomaly": False,
            "data_anomaly_notes": "",
        }
    ])

    scored_custom = score_catalog(
        catalog_df=custom_df,
        affinity_df=affinity_df,
        selected_region="All India",
        selected_segment="All Segments",
        festival_spike_multiplier=festival_spike,
        global_safety_buffer=safety_buffer,
    )[0]
    sim = evaluate_guardrails_for_item(
        item=scored_custom,
        min_margin_pct=min_margin_pct,
        global_safety_buffer=safety_buffer,
    )

    status = sim["guardrail_status"]
    if status == STATUS_BLOCKED:
        st.session_state["custom_sku_in_plan"] = False

    risk_html = (
        " ".join(f'<span class="risk-pill">{esc(flag)}</span>' for flag in sim["risk_flags"])
        if sim["risk_flags"]
        else '<span class="status-pill pill-APPROVED" style="font-size:0.68rem;padding:2px 8px;">ALL GUARDRAILS CLEAR</span>'
    )

    promo_qty_text = (
        "0 units (Blocked)"
        if status == STATUS_BLOCKED
        else f"{sim['final_projected_7d_units']:.1f} units"
    )
    safe_kept_text = (
        f"{sim['stock_qty']} units held on shelf"
        if status == STATUS_BLOCKED
        else f"{sim['post_promo_stock_remaining']:.1f} units kept (&ge; {sim['effective_safety_buffer']} buf)"
    )

    if status == STATUS_BLOCKED:
        offer_headline = f"0% Hold ({esc(format_inr(sim['selling_price'], 2))})"
        offer_sub = f"Blocked AI {sim['ai_recommended_discount_pct']}% ({esc(format_inr(sim['ai_post_price'], 2))})"
        proj_7d_profit_str = format_inr(0, 0)
        proj_7d_sub = "No promo profit (blocked)"
    else:
        offer_headline = f"{sim['final_discount_pct']}% Off &rarr; {esc(format_inr(sim['final_price'], 2))}"
        offer_sub = (
            "Optimal elasticity tier"
            if status == STATUS_APPROVED and sim["final_discount_pct"] > 0
            else (
                "Full MRP maximizes profit"
                if status == STATUS_APPROVED
                else f"Adjusted from AI {sim['ai_recommended_discount_pct']}% ({esc(format_inr(sim['ai_post_price'], 2))})"
            )
        )
        proj_7d_profit_str = format_inr(sim["final_projected_7d_profit_inr"], 0)
        proj_7d_sub = f"Base 7d demand: {sim['baseline_7d_units']:.1f} units"

    margin_color = "#991B1B" if sim["final_unit_margin_inr"] < 0 else "#166534"

    st.markdown(
        f"""
        <div class="merch-card merch-card-{esc(status)}" style="margin-top:8px;">
            <div class="merch-header">
                <div class="tag-row">
                    <span class="sku-code">CUST-WH-001</span>
                    <span style="font-family:'Playfair Display',Georgia,serif;font-size:1.08rem;font-weight:700;color:#231A14;">{esc(sim['product_name'])}</span>
                    <span class="aisle-tag">{esc(sim['aisle_zone'])}</span>
                    <span class="meta-tag">{esc(sim['region'])}</span>
                </div>
                <div class="tag-row">
                    <span class="status-pill pill-{esc(status)}">{esc(status)}</span>
                    {risk_html}
                </div>
            </div>
            <div class="metric-strip" style="grid-template-columns: repeat(4, minmax(130px, 1fr));">
                <div>
                    <div class="ms-cell-label">Recommended Offer</div>
                    <div class="ms-cell-val">{offer_headline}</div>
                    <div class="ms-cell-sub">{offer_sub}</div>
                </div>
                <div>
                    <div class="ms-cell-label">7d Promo Qty vs. Safe Stock</div>
                    <div class="ms-cell-val">{esc(promo_qty_text)}</div>
                    <div class="ms-cell-sub">{safe_kept_text}</div>
                </div>
                <div>
                    <div class="ms-cell-label">Net Profit per Unit</div>
                    <div class="ms-cell-val" style="color:{margin_color};">{esc(format_inr(sim['final_unit_margin_inr'], 2))} ({sim['final_unit_margin_pct']:.1f}%)</div>
                    <div class="ms-cell-sub">Cost {esc(format_inr(sim['cost_price'], 2))} vs. MRP {esc(format_inr(sim['selling_price'], 2))}</div>
                </div>
                <div>
                    <div class="ms-cell-label">Total Projected 7d Profit</div>
                    <div class="ms-cell-val">{esc(proj_7d_profit_str)}</div>
                    <div class="ms-cell-sub">{esc(proj_7d_sub)}</div>
                </div>
            </div>
            <div class="reason-box">
                <div class="box-heading">Guardrail Rationale</div>
                {esc(sim['guardrail_reason'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim_b1, sim_b2 = st.columns([1.8, 3.2])
    with sim_b1:
        if status == STATUS_BLOCKED:
            st.button(
                "Blocked by Guardrail (Cannot Add)",
                key="custom_sku_plan_btn",
                disabled=True,
                use_container_width=True,
            )
        else:
            in_plan = bool(st.session_state.get("custom_sku_in_plan", False))
            label = (
                "✓ In Approved Campaign Plan (Remove)"
                if in_plan
                else "+ Add Custom SKU to Approved Campaign Plan"
            )
            if st.button(
                label,
                key="custom_sku_plan_btn",
                type="primary" if not in_plan else "secondary",
                use_container_width=True,
            ):
                st.session_state["custom_sku_in_plan"] = not in_plan
                st.rerun()
    with sim_b2:
        with st.expander("Inspect Custom SKU 6-Tier Elasticity Breakdown (0%–25%)"):
            tier_df = pd.DataFrame(sim["tier_evaluations"])
            display_tiers = pd.DataFrame({
                "Discount %": tier_df["discount_pct"].apply(lambda d: f"{d}%"),
                "Deal Price (₹)": tier_df["post_discount_price"].apply(lambda p: format_inr(p, 2)),
                "Net Profit/Unit (₹)": tier_df["unit_margin_inr"].apply(lambda m: format_inr(m, 2)),
                "Margin %": tier_df["unit_margin_pct"].apply(lambda m: f"{m:.1f}%"),
                "Elasticity Lift": tier_df["unit_lift_pct"].apply(lambda u: f"+{u:.1f}%"),
                "Proj. 7d Units": tier_df["projected_7d_units"].round(1),
                "Proj. 7d Profit (₹)": tier_df["projected_7d_profit_inr"].apply(lambda p: format_inr(p, 0)),
            })
            st.dataframe(display_tiers, use_container_width=True, hide_index=True)

    return sim


def render_shop_owner_tab(
    evaluated_items: List[Dict[str, Any]],
    kpis: Dict[str, Any],
    selected_region: str,
    selected_segment: str,
    min_margin_pct: float,
    safety_buffer: int,
    festival_spike: float,
    affinity_df: pd.DataFrame,
) -> None:
    """Render Tab 1 — Shop Owner Planner."""
    custom_sim_item = _render_custom_sku_simulator(
        selected_region=selected_region,
        selected_segment=selected_segment,
        min_margin_pct=min_margin_pct,
        safety_buffer=safety_buffer,
        festival_spike=festival_spike,
        affinity_df=affinity_df,
    )
    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)
    _render_owner_kpis(kpis)
    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)

    # Filter bar
    f1, f2, f3 = st.columns([1.2, 1.4, 1.6])
    with f1:
        status_filter = st.multiselect(
            "Filter by Guardrail Status",
            options=[STATUS_APPROVED, STATUS_ADJUST, STATUS_BLOCKED],
            default=[STATUS_APPROVED, STATUS_ADJUST, STATUS_BLOCKED],
        )
    with f2:
        available_aisles = sorted({item["aisle_zone"] for item in evaluated_items})
        aisle_filter = st.selectbox(
            "Filter by Showroom Aisle Zone",
            options=["All Aisle Zones"] + available_aisles,
            index=0,
        )
    with f3:
        search_query = st.text_input(
            "Search SKU or Product Name",
            placeholder="e.g., Sunflower Oil, Basmati, Sugar, Tea...",
        ).strip().lower()

    filtered = [
        item for item in evaluated_items
        if item["guardrail_status"] in status_filter
        and (aisle_filter == "All Aisle Zones" or item["aisle_zone"] == aisle_filter)
        and (
            not search_query
            or search_query in item["product_name"].lower()
            or search_query in item["product_id"].lower()
            or search_query in item["category"].lower()
        )
    ]

    # Sort so actionable items (BLOCKED / ADJUST_OFFER / High-lift APPROVED) are easy to scan
    order_rank = {STATUS_APPROVED: 0, STATUS_ADJUST: 1, STATUS_BLOCKED: 2}
    filtered.sort(key=lambda x: (order_rank.get(x["guardrail_status"], 9), -x["final_profit_lift_inr"]))

    st.markdown(
        f"**Showing {len(filtered)} of {len(evaluated_items)} showroom SKUs** "
        f"(click **Approve / Hold / Reject** on any card to update your live campaign plan below)."
    )

    if not filtered:
        st.info("No SKUs match the current region, segment, and aisle filters. Broaden your selection to view recommendations.")
    else:
        for item in filtered:
            _render_decision_card(item)

    # --- Live Approved Campaign Plan & CSV Export ---
    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.45rem;font-weight:700;color:#231A14;margin-bottom:4px;">
            📋 Live Approved Campaign Plan
        </div>
        <div style="font-size:0.84rem;color:#5A4636;margin-bottom:12px;">
            Only guardrail-compliant offers can be approved into the live campaign export.
        </div>
        """,
        unsafe_allow_html=True,
    )

    qa1, qa2, _ = st.columns([1.4, 1.0, 2.6])
    with qa1:
        if st.button("Select All Guardrail-Approved", use_container_width=True):
            for item in evaluated_items:
                if item["guardrail_status"] == STATUS_APPROVED:
                    st.session_state["campaign_decisions"][item["product_id"]] = "Approved"
            st.rerun()
    with qa2:
        if st.button("Reset All to Hold", use_container_width=True):
            for item in evaluated_items:
                st.session_state["campaign_decisions"][item["product_id"]] = "Hold"
            st.session_state["custom_sku_in_plan"] = False
            st.rerun()

    decisions = st.session_state["campaign_decisions"]
    approved_plan_items = [
        item for item in evaluated_items
        if decisions.get(item["product_id"]) == "Approved"
        and item["guardrail_status"] != STATUS_BLOCKED
    ]
    if (
        st.session_state.get("custom_sku_in_plan", False)
        and custom_sim_item["guardrail_status"] != STATUS_BLOCKED
    ):
        approved_plan_items.insert(0, custom_sim_item)

    if not approved_plan_items:
        st.warning("Your Approved Campaign Plan is currently empty. Approve one or more safe offers above to build an exportable plan.")
    else:
        plan_rows = []
        for item in approved_plan_items:
            partner = item.get("bundle_partner")
            plan_rows.append({
                "SKU ID": item["product_id"],
                "Product Name": item["product_name"],
                "Aisle Zone": item["aisle_zone"],
                "Region": item["region"],
                "Segment": item["customer_segment"],
                "Guardrail Status": item["guardrail_status"],
                "MRP (₹)": item["selling_price"],
                "Final Discount (%)": item["final_discount_pct"],
                "Promo Price (₹)": item["final_price"],
                "Unit Margin (%)": item["final_unit_margin_pct"],
                "Stock Qty": item["stock_qty"],
                "Proj. 7d Units": item["final_projected_7d_units"],
                "Proj. 7d Profit (₹)": item["final_projected_7d_profit_inr"],
                "Profit Lift vs Base (₹)": item["final_profit_lift_inr"],
                "Bundle Partner": partner["partner_name"] if partner else "None",
            })

        plan_df = pd.DataFrame(plan_rows)
        p_col1, p_col2, p_col3 = st.columns(3)
        p_col1.metric("Approved SKUs in Plan", len(plan_df))
        p_col2.metric("Projected 7d Plan Profit", format_inr(plan_df["Proj. 7d Profit (₹)"].sum(), 0))
        p_col3.metric("Projected 7d Profit Lift", format_inr(plan_df["Profit Lift vs Base (₹)"].sum(), 0))

        st.dataframe(plan_df, use_container_width=True, hide_index=True)

        csv_bytes = plan_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Download Approved Campaign Plan (CSV)",
            data=csv_bytes,
            file_name="vyaparsutra_approved_campaign_plan.csv",
            mime="text/csv",
            type="primary",
        )


def render_customer_storefront_tab(
    evaluated_items: List[Dict[str, Any]],
    selected_region: str,
    selected_segment: str,
) -> None:
    """Render Tab 2 — Customer Storefront Preview showing only safe, well-stocked deals."""
    live_deals = [
        item for item in evaluated_items
        if item["guardrail_status"] in (STATUS_APPROVED, STATUS_ADJUST)
        and item["stock_qty"] >= item["effective_safety_buffer"]
    ]
    suppressed = [
        item for item in evaluated_items
        if item["guardrail_status"] == STATUS_BLOCKED
    ]

    st.markdown(
        f"""
        <div class="showroom-hero" style="margin-bottom:16px;">
            <div class="rangoli-strip"></div>
            <div class="showroom-hero-body" style="padding:18px 24px;">
                <div>
                    <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.5rem;font-weight:700;color:#231A14;">
                        🛍️ VyaparSutra Bazaar — Live Shopper Storefront Preview
                    </div>
                    <div style="font-size:0.88rem;color:#5A4636;margin-top:4px;">
                        Personalized offers for <strong>{esc(selected_segment)}</strong> in <strong>{esc(selected_region)}</strong> &bull;
                        Every featured deal is verified in-stock &amp; margin-safe.
                    </div>
                </div>
                <div class="hero-badges">
                    <span class="status-pill pill-APPROVED">{len(live_deals)} Live Verified Deals</span>
                    <span class="status-pill pill-BLOCKED">{len(suppressed)} Stockout / Risky Deals Suppressed</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not live_deals:
        st.info(
            "No active promotional deals qualify under the current strict margin and safety-stock settings "
            "for this region/segment. Try adjusting the sidebar sliders to preview eligible offers."
        )
    else:
        # Sort highest discount & overstocked deals first for compelling shopper merchandising
        sorted_deals = sorted(
            live_deals,
            key=lambda x: (x["final_discount_pct"], x["final_profit_lift_inr"]),
            reverse=True,
        )

        cols = st.columns(2)
        for idx, item in enumerate(sorted_deals):
            with cols[idx % 2]:
                disc = int(item["final_discount_pct"])
                mrp = float(item["selling_price"])
                deal_p = float(item["final_price"])
                savings = round(max(0.0, mrp - deal_p), 2)

                if disc > 0:
                    badge_text = f"SAVE {disc}% • {format_inr(savings, 0)} OFF"
                    price_html = (
                        f"<div class='deal-price-row'>"
                        f"<span class='deal-price-now'>{esc(format_inr(deal_p, 2))}</span>"
                        f"<span class='deal-price-mrp'>{esc(format_inr(mrp, 0))}</span>"
                        f"<span class='deal-savings'>You save {esc(format_inr(savings, 2))}</span>"
                        f"</div>"
                    )
                else:
                    badge_text = "FESTIVE COMBO ELIGIBLE"
                    price_html = (
                        f"<div class='deal-price-row'>"
                        f"<span class='deal-price-now'>{esc(format_inr(mrp, 0))}</span>"
                        f"<span class='deal-savings'>Assured Fair MRP</span>"
                        f"</div>"
                    )

                partner = item.get("bundle_partner")
                if partner and partner.get("partner_well_stocked"):
                    combo_html = (
                        f"<div style='margin-top:10px;padding:9px 11px;border-radius:8px;background:#F4F7FB;border:1px solid #D3E1F2;font-size:0.80rem;color:#1E3A5F;'>"
                        f"<strong>Pairs Well With:</strong> {esc(partner['partner_name'])} "
                        f"({esc(format_inr(partner['partner_price'], 0))}) &bull; "
                        f"Bought together by <strong>{partner['confidence'] * 100:.0f}%</strong> of similar shoppers."
                        f"</div>"
                    )
                else:
                    combo_html = ""

                st.markdown(
                    f"""
                    <div class="store-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
                            <span class="aisle-tag">{esc(item['aisle_zone'])}</span>
                            <span class="deal-badge">{esc(badge_text)}</span>
                        </div>
                        <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.15rem;font-weight:700;color:#231A14;">
                            {esc(item['product_name'])}
                        </div>
                        <div style="font-size:0.78rem;color:#6B5744;margin-top:2px;">
                            {esc(item['festival_season'])} &bull; {esc(item['region'])}
                        </div>
                        {price_html}
                        <div style="display:flex;align-items:center;gap:8px;margin-top:6px;flex-wrap:wrap;">
                            <span class="status-pill pill-APPROVED" style="font-size:0.70rem;padding:2px 9px;">In Stock &amp; Ready</span>
                            <span style="font-size:0.76rem;color:#5A4636;">Fulfillment assured ({item['stock_qty']} units on floor)</span>
                        </div>
                        {combo_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)
    with st.expander(f"Storefront Protection Audit — {len(suppressed)} Blocked Items Kept Out of Shopper Promos"):
        if not suppressed:
            st.success("All items in this view met stock and margin thresholds.")
        else:
            st.caption(
                "These items were automatically withheld from promotional banners to prevent frustrating "
                "stockouts or below-cost loss leaders."
            )
            sup_rows = [
                {
                    "SKU ID": x["product_id"],
                    "Product": x["product_name"],
                    "Stock / Buffer": f"{x['stock_qty']} / {x['effective_safety_buffer']}",
                    "Risk Flags": ", ".join(x["risk_flags"]),
                    "Why Held Back": x["counter_offer"],
                }
                for x in suppressed
            ]
            st.dataframe(pd.DataFrame(sup_rows), use_container_width=True, hide_index=True)


def render_audit_tab(
    data_audit: Dict[str, Any],
    invariants: List[Dict[str, Any]],
    affinity_df: pd.DataFrame,
) -> None:
    """Render Tab 3 — Data & Security Audit."""
    passed_invariants = sum(1 for inv in invariants if inv["passed"])
    total_invariants = len(invariants)

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        status_txt = "LIVE ENRICHED" if data_audit["live_fetch_status"] == "SUCCESS" else "FAIL-SAFE LOCAL"
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-indigo">
                <div class="kpi-label">Data Ingestion Mode</div>
                <div class="kpi-value" style="font-size:1.35rem;">{esc(status_txt)}</div>
                <div class="kpi-sub">{data_audit['total_catalog_records']} SKUs &bull; {data_audit['total_unique_baskets']} baskets</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-amber">
                <div class="kpi-label">Sanitized / Repaired Rows</div>
                <div class="kpi-value">{data_audit['cleaned_repaired_rows']}</div>
                <div class="kpi-sub">Corrupted stock, cost &amp; demand clamped</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">SHA-256 Masked Shoppers</div>
                <div class="kpi-value">{data_audit['masked_customer_id_count']}</div>
                <div class="kpi-sub">Zero raw PII retained in memory or UI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a4:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-emerald">
                <div class="kpi-label">Guardrail Invariants</div>
                <div class="kpi-value">{passed_invariants} / {total_invariants}</div>
                <div class="kpi-sub">All hard business assertions verified</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)

    # Guardrail Invariants + SHA-256 Masking Proof side-by-side
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("#### Deterministic Guardrail Invariants")
        inv_rows = [
            {
                "Status": "PASS" if chk["passed"] else "FAIL",
                "Invariant": chk["invariant"],
                "Checked": chk["checked_count"],
                "Verification Details": chk["details"],
            }
            for chk in invariants
        ]
        st.dataframe(pd.DataFrame(inv_rows), use_container_width=True, hide_index=True)

    with right_col:
        st.markdown("#### SHA-256 One-Way Customer ID Masking")
        st.caption(
            "Every customer identifier is hashed via `hashlib.sha256` into `CUST_<10-char-hex>` "
            "during ingestion so zero raw PII ever reaches analytics or UI layers."
        )
        mask_df = pd.DataFrame(data_audit.get("masking_samples", []))
        if not mask_df.empty:
            st.dataframe(mask_df, use_container_width=True, hide_index=True)

        test_input = st.text_input(
            "Verify Deterministic SHA-256 Masker (test with any dummy ID)",
            value="DEMO-SHOPPER-VJA-042",
        )
        if test_input:
            st.code(f"Input (never stored) -> Masked Output: {mask_customer_id(test_input)}", language="text")

    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)

    # Data Hygiene & Anomaly Audit Log
    h_col1, h_col2 = st.columns([1.0, 1.8])
    with h_col1:
        st.markdown("#### Data Hygiene Breakdown")
        breakdown = data_audit.get("anomaly_breakdown", {})
        bd_df = pd.DataFrame([
            {"Hygiene Rule": "Negative / Missing Stock Clamped to 0", "Count": breakdown.get("negative_stock_clamped", 0)},
            {"Hygiene Rule": "Missing / Negative Cost Imputed", "Count": breakdown.get("missing_or_negative_cost_repaired", 0)},
            {"Hygiene Rule": "Invalid Daily Demand Clamped", "Count": breakdown.get("invalid_demand_clamped", 0)},
            {"Hygiene Rule": "Missing Safety Buffer Imputed", "Count": breakdown.get("missing_buffer_imputed", 0)},
            {"Hygiene Rule": "Invalid Selling Price Repaired", "Count": breakdown.get("invalid_price_repaired", 0)},
        ])
        st.dataframe(bd_df, use_container_width=True, hide_index=True)
        st.caption(f"Source: {data_audit['source_type']} | Loaded: {data_audit['loaded_at_ist']}")

    with h_col2:
        st.markdown("#### Ingestion & Preprocessing Audit Log")
        log_df = pd.DataFrame(data_audit.get("audit_log", []))
        if not log_df.empty:
            st.dataframe(log_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)

    # Top Market-Basket Affinity Pairs Table
    st.markdown("#### Top Verified Basket Affinity Rules (Support, Confidence & Lift)")
    if not affinity_df.empty:
        top_aff = affinity_df.head(10).copy()
        aff_display = pd.DataFrame({
            "Anchor Item": top_aff["antecedent_name"],
            "Paired Item": top_aff["consequent_name"],
            "Co-Orders": top_aff["co_occurrence_count"],
            "Support": top_aff["support"].apply(lambda s: f"{s * 100:.1f}%"),
            "Confidence": top_aff["confidence"].apply(lambda c: f"{c * 100:.1f}%"),
            "Lift": top_aff["lift"].apply(lambda l: f"{l:.2f}x"),
            "Partner Stock": top_aff["consequent_stock_qty"],
        })
        st.dataframe(aff_display, use_container_width=True, hide_index=True)

    st.markdown('<div class="rangoli-divider"></div>', unsafe_allow_html=True)

    # Modular Architecture Summary
    st.markdown("#### Modular Architecture & Cybersecurity Controls")
    m1, m2, m3, m4 = st.columns(4)
    modules = [
        (
            "data_loader.py",
            "4s-timeout live CSV ingestion with fail-safe Indian retail dataset, anomaly sanitization, and one-way SHA-256 customer masking.",
        ),
        (
            "ai_scoring.py",
            "Computes order-level Support/Confidence/Lift, regional & festival demand lift, and 0%–25% elasticity simulations with zero-division guards.",
        ),
        (
            "guardrails.py",
            "Deterministic Cost Floor, Min Margin %, and Safety Stock engine producing APPROVED / ADJUST_OFFER / BLOCKED decisions and 6 runtime invariants.",
        ),
        (
            "app.py",
            "Showroom-styled multi-tab Streamlit UI with strict HTML escaping (XSS defense), clamped controls, zero secrets, and CSV campaign export.",
        ),
    ]
    for col, (mod_name, desc) in zip((m1, m2, m3, m4), modules):
        with col:
            st.markdown(
                f"""
                <div class="arch-card">
                    <div class="arch-title">{esc(mod_name)}</div>
                    <div style="font-size:0.81rem;color:#5A4636;line-height:1.45;">{esc(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    """Application entry point with clear error boundaries."""
    inject_showroom_css()

    try:
        catalog_df, _, data_audit, affinity_df = get_cached_retail_bundle()
    except Exception as exc:  # noqa: BLE001 — clean top-level error boundary
        st.error(f"VyaparSutra encountered an initialization error: {type(exc).__name__}. Please refresh the page.")
        return

    selected_region, selected_segment, min_margin_pct, safety_buffer, festival_spike = render_sidebar()
    render_header(data_audit, selected_region, selected_segment)

    try:
        scored_items = score_catalog(
            catalog_df=catalog_df,
            affinity_df=affinity_df,
            selected_region=selected_region,
            selected_segment=selected_segment,
            festival_spike_multiplier=festival_spike,
            global_safety_buffer=safety_buffer,
        )
        evaluated_items, invariants = evaluate_catalog_guardrails(
            scored_items=scored_items,
            min_margin_pct=min_margin_pct,
            global_safety_buffer=safety_buffer,
        )
        kpis = compute_portfolio_kpis(evaluated_items)
    except Exception as exc:  # noqa: BLE001 — clean runtime scoring boundary
        st.error(f"Unable to compute promotion alignment plan ({type(exc).__name__}). Verify policy sliders and retry.")
        return

    init_session_state(evaluated_items)

    tab_owner, tab_storefront, tab_audit = st.tabs([
        "🏪 Shop Owner Planner",
        "🛍️ Customer Storefront Preview",
        "🛡️ Data & Security Audit",
    ])

    with tab_owner:
        render_shop_owner_tab(
            evaluated_items=evaluated_items,
            kpis=kpis,
            selected_region=selected_region,
            selected_segment=selected_segment,
            min_margin_pct=min_margin_pct,
            safety_buffer=safety_buffer,
            festival_spike=festival_spike,
            affinity_df=affinity_df,
        )

    with tab_storefront:
        render_customer_storefront_tab(evaluated_items, selected_region, selected_segment)

    with tab_audit:
        render_audit_tab(data_audit, invariants, affinity_df)


if __name__ == "__main__":
    main()
