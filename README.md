# VyaparSutra (व्यापारसूत्र)

**AI-Driven Personalized Promotion & Inventory Alignment Planner for Indian Retail**

👉 **Live Interactive App:** [https://vyaparsutra.netlify.app](https://vyaparsutra.netlify.app)

VyaparSutra is a modular, guardrail-first Python + Streamlit web application (with a live interactive web showroom deployed on Netlify) tailored for Indian retail (`₹ INR`, Indian regions, shopper cohorts, and festival demand waves).

## Key Capabilities

- **Showroom UI & Indian Retail Context:** Warm parchment & alabaster merchandising cards, brass/marigold and royal indigo accents, rangoli-inspired geometric trims, and Indian `₹` currency formatting (`₹1,24,500`).
- **📦 Custom Warehouse SKU Simulator:** Live interactive sandbox at the top of Tab 1 where shop owners or reviewers enter any product, unit cost, MRP, stock qty, and daily demand to test real-time 6-tier elasticity, deterministic guardrails, and add safe custom offers directly into the Approved Campaign Plan & CSV export.
- **Live Data + Fail-Safe Indian Retail Catalog (`data_loader.py`):** Attempts 4-second-timeout live public retail CSV ingestion with automatic fallback to a curated 19-SKU Indian retail catalog + 320 masked baskets, including realistic edge cases (low-stock festival oil, loss-making sugar/dal discounts, overstocked slow-movers, high-affinity pantry pairs, and corrupted/negative source rows).
- **One-Way SHA-256 Privacy & Hygiene:** Masks every customer identifier into `CUST_<10-char-hash>` across 100 shoppers so zero raw PII enters analytics or UI layers, while clamping/imputing corrupted stock, cost, demand, and safety buffer records with full audit logs.
- **Statistical AI Scoring (`ai_scoring.py`):** Computes order-level basket affinity (**Support**, **Confidence**, **Lift**), regional + segment + festival demand lift, and price-elasticity simulations across `0%`–`25%` discount tiers.
- **Deterministic Business Guardrails (`guardrails.py`):** Hard-enforces **Cost Floor**, **Minimum Profit Margin %**, **Pre-Promo Safety Stock**, and **Post-Promo Stockout Prevention** (`APPROVED`, `ADJUST_OFFER`, `BLOCKED`) with actionable counter-offers and 6 verified runtime invariants.
- **Dual Perspectives (`app.py`):**
  1. **Shop Owner Planner:** Custom Warehouse SKU Simulator, 4 showroom KPIs, decision cards, 6-tier elasticity inspector, Approve/Hold/Reject workflow, and Approved Campaign Plan CSV export.
  2. **Customer Storefront Preview:** Live shopper deal view surfacing only well-stocked, margin-safe offers while suppressing stockout/loss-making teasers.
  3. **Data & Security Audit:** Live SHA-256 verification, hygiene logs, 6/6 guardrail invariants with evaluated counts, and top basket affinity rules.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Live on Streamlit Community Cloud

1. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select this repository (`basha27/Vyapara-Sutra`), branch `main`, and main file path `app.py`.
4. Click **Deploy!**
