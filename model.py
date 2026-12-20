"""Risk models: two GradientBoostingClassifiers scoring each club 0-100.

* off_platform_defection_score  - likelihood the regular group is about to bypass the platform
* newcomer_churn_score          - likelihood solo first-timers are being frozen out and churning

Only graph-derived behavioural features are used. Archetype, latent parameters and label
columns are never part of X. Displayed scores are out-of-fold (5-fold CV) probabilities, so no
club is ever scored by a model that saw its own label.

Caveat: labels come from synthetic latent parameters (plus noise), so ROC-AUC measures how well the
graph features recover those behaviours in simulated data. It is NOT evidence of real-world accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

BADGE_DEFECT = "🔴 Off-Platform Defection Risk"
BADGE_NEWCOMER = "🔵 Solo Newcomer Churn Risk"
BADGE_HEALTHY = "🟢 Healthy Retention"

FEATURE_COLS = [
    "clique_density",
    "veteran_newcomer_bridge_ratio",
    "cadence_decay_rate",
    "avg_regular_group_size",
    "largest_regular_group_size",
    "solo_d14_retention_rate",
    "veteran_count",
]
FLAG_THRESHOLD = 50.0


def _make_model() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=42
    )


def _fit_and_score(X: pd.DataFrame, y: pd.Series):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = _make_model().fit(X_tr, y_tr)
    auc = float(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(_make_model(), X, y, cv=cv, method="predict_proba")[:, 1]
    importances = dict(
        sorted(
            ((c, float(v)) for c, v in zip(FEATURE_COLS, model.feature_importances_)),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    return auc, np.round(oof * 100.0, 1), importances, len(y_tr), len(y_te)


def _diagnosis(r: pd.Series) -> tuple[str, str, str]:
    if r.primary_risk_badge == BADGE_DEFECT:
        diag = (
            f"A tight group of about {int(r.largest_regular_group_size)} regulars has met 3+ times; "
            f"{int(r.quiet_veteran_count)} of {int(r.veteran_count)} veterans have not booked in 14 days and attendance is "
            f"{max(r.cadence_decay_rate, 0):.0%} below its prior 4-week level - "
            "the pattern of a group moving to a private WhatsApp chat and booking venues directly."
        )
        fix = (
            "Auto-offer the regular group a Misfits Crew Pass (bundled multi-session booking with "
            "venue and host perks) and route their recurring bookings through in-app group checkout."
        )
    elif r.primary_risk_badge == BADGE_NEWCOMER:
        sample = "" if r.retention_reliable else f" (small sample: {int(r.solo_cohort_size)} first-timers)"
        diag = (
            f"Only {r.solo_d14_retention_rate:.0%} of solo first-timers come back within 14 days{sample} while "
            f"a core of {int(r.veteran_count)} veterans stays tight - newcomers are being frozen out."
        )
        fix = (
            "Assign a Buddy Host to every solo first-timer, switch Session 1 to an icebreaker format, "
            "and auto-send a Day-3 'your seat is saved' invite to Session 2."
        )
    else:
        diag = (
            f"{r.solo_d14_retention_rate:.0%} of solo newcomers return and {r.veteran_newcomer_bridge_ratio:.0%} "
            "bond with regulars; attendance is stable. No leakage pattern detected."
        )
        fix = "No action needed. Keep monitoring and reuse this club's format as an onboarding template."
    return diag, fix


def _summary(r: pd.Series) -> list[str]:
    b1 = (
        f"Core group: {int(r.veteran_count)} veterans (3+ visits); {r.clique_density:.0%} of veteran pairs are "
        f"strongly tied, and the largest regular group has about {int(r.largest_regular_group_size)} people."
    )
    b2 = (
        f"Newcomers: {int(r.newcomer_count)} joined in this window, {r.veteran_newcomer_bridge_ratio:.0%} "
        f"have bonded with a regular; solo Day-14 return rate is {r.solo_d14_retention_rate:.0%}"
        + ("." if r.retention_reliable else f" (small sample, n={int(r.solo_cohort_size)}).")
    )
    if r.primary_risk_badge == BADGE_DEFECT:
        b3 = f"Signal: {int(r.quiet_veteran_count)} regulars have gone quiet and attendance fell {max(r.cadence_decay_rate, 0):.0%} vs the prior 4 weeks - the group is likely booking off-platform."
    elif r.primary_risk_badge == BADGE_NEWCOMER:
        b3 = "Signal: first-timers sit on the perimeter of the network and rarely link to the core - they leave after Session 1."
    else:
        b3 = "Signal: newcomers connect into the core and cadence is steady - no intervention needed."
    return [b1, b2, b3]


def train_and_score_clubs(features_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train both models and return (scored_features_df, metrics_dict)."""
    df = features_df.copy().reset_index(drop=True)
    X = df[FEATURE_COLS].fillna(0.0).astype(float)

    auc_d, score_d, imp_d, n_tr, n_te = _fit_and_score(X, df["label_off_platform_defection"])
    auc_n, score_n, imp_n, _, _ = _fit_and_score(X, df["label_newcomer_churn"])

    df["off_platform_defection_score"] = score_d
    df["newcomer_churn_score"] = score_n
    df["primary_risk_score"] = df[["off_platform_defection_score", "newcomer_churn_score"]].max(axis=1)

    is_def = df["off_platform_defection_score"] >= df["newcomer_churn_score"]
    flagged = df["primary_risk_score"] >= FLAG_THRESHOLD
    df["primary_risk_badge"] = np.where(
        ~flagged, BADGE_HEALTHY, np.where(is_def, BADGE_DEFECT, BADGE_NEWCOMER)
    )

    # both are annualised and risk-weighted by the matching model score
    df["expected_gmv_at_risk_inr"] = df["annual_gmv_at_risk_inr"] * df["off_platform_defection_score"] / 100.0
    df["expected_cac_waste_inr"] = df["wasted_cac_inr"] * df["newcomer_churn_score"] / 100.0
    # headline rupees per club = the risk that matches its badge, so the dashboard cards equal the sum of the list
    df["revenue_at_risk_inr"] = np.where(
        df["primary_risk_badge"] == BADGE_DEFECT,
        df["expected_gmv_at_risk_inr"],
        np.where(df["primary_risk_badge"] == BADGE_NEWCOMER, df["expected_cac_waste_inr"], 0.0),
    )

    texts = df.apply(_diagnosis, axis=1)
    df["plain_english_diagnosis"] = [t[0] for t in texts]
    df["recommended_auto_fix"] = [t[1] for t in texts]
    df["network_summary"] = df.apply(_summary, axis=1)

    metrics = dict(
        roc_auc_defection=auc_d,
        roc_auc_newcomer=auc_n,
        feature_importance_defection=dict(list(imp_d.items())[:5]),
        feature_importance_newcomer=dict(list(imp_n.items())[:5]),
        n_train=int(n_tr),
        n_test=int(n_te),
        positive_rate_defection=float(df["label_off_platform_defection"].mean()),
        positive_rate_newcomer=float(df["label_newcomer_churn"].mean()),
    )
    return df, metrics
