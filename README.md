# Revenue & Retention Predictor

This is an early-warning software system that spots when groups of customers are about to stop using a product and automatically tries to win them back before they leave.

Here is how it works step by step:

* **Tracks Lost Money:** It keeps an eye on two major financial risks: the yearly sales a company might lose (Annual GMV at risk) and the marketing money wasted on bringing in customers who quickly leave (wasted CAC).
* **Maps User Behavior:** Instead of looking at customers one by one, it maps out connections between users and their app/website visits (using a "Bipartite Co-Interaction Graph").
* **Spots Group Drop-offs:** By looking at that map, it notices when a whole cluster of similar users starts logging in less or behaving differently at the exact same time (synchronized group churn)—for example, if a software bug or a competitor's promo is driving away an entire group of users at once.
* **Triggers Automatic Saves:** As soon as it detects this pattern, it alerts the business and automatically sends out retention perks (like targeted discounts, helpful emails, or special offers) to keep those customers from leaving.

Demo link : revenue-retention-predictor.streamlit.app

Proof-of-concept Streamlit app that flags member clubs at risk of **off-platform defection** (the "WhatsApp group bypass") and **solo-newcomer churn** ("closed-clique exclusion"), quantifies the money at stake, and simulates automated retention interventions. 
100% CPU, deterministic (`seed=42`), synthetic data only. No external APIs.

## App Screenshots

### 1. Executive Overview & Financial Exposure
High-level KPI cards quantifying **Annual GMV at Risk** (₹12.2 Lakhs), **Wasted Newcomer CAC** (₹2.7 Lakhs), and **Projected GMV Recovered** across monitored hubs.
![Overview KPI Dashboard](Screenshot-01-overview-kpi-dashboard.png)

### 2. Flagged Clubs Triage & Risk Diagnosis
Ranked list of at-risk clubs with automated natural-language diagnoses separating **Off-Platform Defection Risk** from **Solo Newcomer Churn Risk**, paired with one-click inspection and retention triggers.
![Flagged Clubs Triage Table](Screenshot-02-flagged-clubs-triage-table.png)

### 3. Club Member Co-Attendance Network (Popup)
Interactive concentric zone graph mapping **Inner Circle**, **Regulars**, **Found a Friend**, and **Stranded Newcomers**—highlighting hollow red nodes where core members have gone quiet over the last 14 days.
![Member Network Graph Popup](Screenshot-03-member-network-graph-popup.png)

### 4. Automated Network Signal & Recommended Auto-Fix
Drill-down diagnostics below the network graph summarizing veteran clique density, solo Day-14 return rates, and recommended automated interventions (such as bundled *Misfits Crew Passes*).
![Network Diagnosis and Auto-Fix](Screenshot-04-network-diagnosis-and-autofix.png)

### 5. Retention & GMV Recovery Simulator
Interactive cohort retention curves (Sessions 1 to 6) comparing baseline drop-off cliffs against simulated automated interventions at adjustable conversion rates.
![Retention and GMV Recovery Simulator](Screenshot-05-retention-gmv-recovery-simulator.png)

### 6. Technical Appendix: Model Performance & Graph Features
Hold-out ROC-AUC scores (`0.923` Defection / `0.945` Newcomer Churn), feature importance rankings (`cadence_decay_rate`, `veteran_newcomer_bridge_ratio`), and underlying club-level graph metrics.
![Technical Appendix ROC and Features](Screenshot-06-technical-appendix-roc-features.png)

## Screens

| Tab | What it shows |
|---|---|
| 📊 Overview | 2x2 KPI cards, Hub / Timeframe filters, and the ranked, filterable, scrollable list of flagged clubs. **Inspect Member Network** opens the club's network in a popup. |
| 📈 Retention & GMV Recovery | Baseline vs with-intervention retention curves (Session 1 to 6), intervention conversion slider (15% to 100%, default 65%) and the projected GMV recovered. |
| 🛠️ Technical Appendix | Graph features, ROC-AUC, feature importances and the intervention audit log. |

**Reading the network popup:** 
Every circle is a user (mock profiles - hover for name, age, sessions, last booking and spend)
(filled = booked in the last 14 days / hollow = has gone quiet)

Layered circle zones: 
- blue = core group members (inner circle)
- dark green = regular members
- light green = recurring new users
- grey = isolated new users

## What This System Predicts & Measures

Instead of relying on lagging monthly churn reports, this engine shifts retention from reactive reporting to proactive revenue protection across four core dimensions:

* **Predicts Synchronized Defection ("Off-Platform Leakage"):** Identifies tight-knit user clusters (7–9 members) that build high co-attendance density over Sessions 1–4 and suddenly flatline together—separating coordinated group departures from isolated vacations or scheduling conflicts.
* **Predicts Newcomer Exclusion ("Early Cohort Churn"):** Flags closed, high-density veteran cores where solo first-timers fail to integrate, catching structural community bottlenecks before acquisition spend is burned.
* **Measures Financial Exposure (GMV at Risk & Wasted CAC):** Translates network health directly into CFO-ready unit economics—quantifying **Annual GMV at Risk** from recurring group defections and **Wasted CAC** (at ₹450/user) from unretained D14 newcomers.
* **Simulates Intervention ROI (GMV Recovered):** Models the financial upside of automated retention nudges across Sessions 2–6, allowing growth teams to stress-test conversion assumptions (15%–100%) before deploying discount budgets.

---

## Production Path & Planned Roadmap

While this proof-of-concept runs on deterministic synthetic data (`seed=42`) to validate graph-feature separability, moving to a live production environment follows a phased rollout:

### Phase 1: Live Data & Scoring Pipeline
* **Real Bookings Ingestion:** Replace synthetic event generators with a read-only ETL connector (e.g., PostgreSQL / Snowflake / BigQuery) ingesting historical `User ↔ Session_ID` attendance logs, ticket prices, and timestamps.
* **Nightly Batch Scoring:** Schedule automated nightly runs (via Airflow or GitHub Actions) to recompute rolling 14-day vs. 28-day cadence decay, clique density, and out-of-fold risk probabilities.
* **Historical Back-Testing:** Calibrate model thresholds against 6–12 months of actual platform booking history to replace synthetic noise parameters with empirical precision/recall curves.

### Phase 2: Automated Action Queue & CRM Integration
* **Webhook & CRM Triggers:** Wire high-risk flags directly into WhatsApp Business API, Clevertap, or Braze to trigger automated squad re-engagement offers at the Session 4–5 cliff.
* **Host / Community Leader Alerts:** Surface "Newcomer Exclusion" warnings directly to club hosts prior to upcoming sessions so they can actively pair solo first-timers with welcoming regulars.

### Phase 3: Planned Modeling Improvements
* **Temporal Graph Neural Networks (T-GNN):** Upgrade static rolling-window graph features to temporal link-prediction models to capture subtle shifts in booking lead times and cross-club migration.
* **Multi-Touch Attribution & Uplift Modeling:** Track post-nudge attendance to measure true incremental lift (A/B holdout groups) rather than assumed conversion rates.
* **Dynamic CAC & Margin Weighting:** Pull live channel-specific CAC and net take-rate margins per hub rather than using static blended averages.

## Quick start (3 steps)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify, then launch
python verify.py && streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push these files to the root of a GitHub repo (`app.py` and `requirements.txt` must sit at the root).
2. On share.streamlit.io choose **New app**, select the repo and branch, set **Main file path** to `app.py`.
3. Set the custom subdomain to `revenue-retention-predictor` to get `revenue-retention-predictor.streamlit.app`.
4. No secrets or environment variables are needed. First load takes a few seconds while data, graphs and models are cached.

## Files

| File | Purpose |
|---|---|
| `data_gen.py` | 240 clubs (42 featured), ~6,000 users, 90-day session-level bookings across 3 archetypes |
| `graph_features.py` | Per-club weighted co-attendance graphs + 7 graph metrics, recomputed per timeframe |
| `model.py` | Two GradientBoostingClassifiers, 0-100 risk scores, diagnosis, auto-fix, 3-bullet summary |
| `app.py` | Executive dashboard (filters, KPI cards, ranked clubs, network graph, simulator, CTO appendix) |
| `verify.py` | Checks data, graph features, ROC-AUC > 0.75, archetype detection and an app smoke test |

## Notes and assumptions

- **Synthetic data.** Clubs are simulated with a 16-session burn-in before the 90-day window, so they start in steady state; `session_num` is a lifetime count. Labels are noisy (Gaussian noise plus 8% random flips).
  ROC-AUC therefore shows the graph features can recover the simulated behaviours. It is **not** real-world accuracy; the next step is a back-test on Misfits' booking history.
- **Archetypes as built.** Defection: 7-9 friends join together, co-attend Sessions 1-4, then stop (real Session 4 to 5 cliff and a sharp last-14-day drop). Exclusion: tight veteran core, <15% of solo newcomers return. Healthy: >60% return.
- **Cards share one basis: annual and risk-weighted.** GMV at risk = largest regular group x 85% attendance x price x 52 weeks x defection score. Wasted CAC = annualised D14-churn run-rate x ₹450 CAC x newcomer-churn score.
- **Cadence decay** compares the last 14 days with the preceding 28 days. **Clique density** is the share of veteran pairs with 2+ shared sessions.
- **30-day view:** only ~2-3 solo first-timers per club have a measurable Day-14 outcome, so retention is flagged as small-sample; use 60/90 days for stable figures.
- "GMV Recovered" annualises extra retained sessions (Sessions 2-6) in flagged clubs, assuming steady acquisition; it is an illustration, not a forecast.
- Scores in the UI are out-of-fold probabilities; ROC-AUC is measured on a stratified 20% hold-out of the 240 clubs.
