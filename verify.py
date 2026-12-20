"""Automated verification for the Misfits Revenue & Retention Predictor.

Run:  python verify.py
Exits with code 0 only if every check passes.
"""
from __future__ import annotations

import os
import py_compile
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

from data_gen import generate_misfits_data  # noqa: E402
from graph_features import extract_club_graph_features  # noqa: E402
from model import BADGE_DEFECT, BADGE_HEALTHY, BADGE_NEWCOMER, FEATURE_COLS, train_and_score_clubs  # noqa: E402

results: list[tuple[bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    results.append((bool(cond), name))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    # ---------------------------------------------------------------- 1. file compile / imports
    for f in ["data_gen.py", "graph_features.py", "model.py", "app.py", "verify.py"]:
        try:
            py_compile.compile(f, doraise=True)
            ok = True
        except py_compile.PyCompileError as exc:
            ok = False
            print(exc)
        check(f"{f} compiles", ok)
    for f in ["requirements.txt", "README.md"]:
        check(f"{f} exists", os.path.exists(f))

    # ---------------------------------------------------------------- 2. data generation
    clubs, bookings, users = generate_misfits_data(42)
    arch = clubs.set_index("club_id")["archetype"]
    bookings = bookings.assign(arch=bookings.club_id.map(arch))
    check("240 clubs", len(clubs) == 240, str(len(clubs)))
    check("42 featured Gurugram clubs", int(clubs.is_featured_gurugram.sum()) == 42)
    check("~6,000 users", 5000 <= len(users) <= 7000, str(len(users)))
    check("all 4 hubs among featured clubs", clubs[clubs.is_featured_gurugram].hub.nunique() == 4)
    check(
        "bookings schema",
        list(bookings.columns[:7])
        == ["booking_id", "club_id", "user_id", "session_num", "days_ago", "price_inr", "is_solo_newcomer"],
    )
    check("days_ago within 1-90", bookings.days_ago.between(1, 90).all())
    check("prices within ₹150-₹500", bookings.price_inr.between(150, 500).all())
    share = clubs.archetype.value_counts(normalize=True)
    check(
        "archetype mix ~30/30/40",
        abs(share["off_platform_defection"] - 0.30) < 0.01
        and abs(share["newcomer_exclusion"] - 0.30) < 0.01
        and abs(share["healthy_integrated"] - 0.40) < 0.01,
    )
    c2, b2, _ = generate_misfits_data(42)
    check("deterministic (seed 42)", clubs.equals(c2) and bookings.drop(columns="arch").equals(b2))
    check(
        "session_num is consecutive per user and solo flag only on session 1",
        bool((bookings.groupby("user_id").session_num.apply(lambda s: s.is_monotonic_increasing)).all())
        and bool((bookings[bookings.is_solo_newcomer].session_num == 1).all()),
    )

    # steady state: no cold-start ramp (last-3 vs first-3 session attendance)
    per_event = bookings.groupby(["arch", "club_id", "days_ago"]).size().groupby(["arch", "days_ago"]).mean()
    for a in ("healthy_integrated", "newcomer_exclusion"):
        ev = per_event[a]
        ratio = ev.loc[[3, 10, 17]].mean() / ev.loc[[87, 80, 73]].mean()
        check(f"{a}: no cold-start ramp", 0.8 <= ratio <= 1.25, f"last3/first3 = {ratio:.2f}")

    # label realism: noisy, not deterministic functions of archetype
    lab = clubs.groupby("archetype")[["label_off_platform_defection", "label_newcomer_churn"]].mean()
    check(
        "labels are noisy (neither perfectly aligned nor perfectly absent)",
        0.80 < lab.loc["off_platform_defection", "label_off_platform_defection"] < 0.98
        and 0.80 < lab.loc["newcomer_exclusion", "label_newcomer_churn"] < 0.98
        and lab.loc["healthy_integrated"].max() > 0.0,
        lab.round(2).to_dict("index").__repr__(),
    )

    # ---------------------------------------------------------------- 3. archetype behaviour in raw bookings
    clique = users[users.role == "clique_member"]
    n_clique = clique.groupby("club_id").size()
    defect_ids = clubs[clubs.archetype == "off_platform_defection"].club_id
    check("defection clubs: 7-9 clique members each", len(n_clique) == len(defect_ids) and n_clique.between(7, 9).all())
    cb = bookings[bookings.user_id.isin(clique.user_id)]
    s14 = cb[cb.session_num <= 4]
    in_first4 = s14.days_ago.isin([38, 31, 24, 17]).mean()
    per_member_first4 = len(s14) / (len(clique) * 4)
    last14 = cb[cb.days_ago <= 14]
    last14_rate = len(last14) / (len(clique) * 2)
    check(
        "defection clique co-attends session_num 1-4 (>=90% attendance)",
        in_first4 > 0.90 and per_member_first4 >= 0.90,
        f"on-schedule {in_first4:.2f}, attendance {per_member_first4:.2f}",
    )
    check("defection clique collapses in last 14 days (<=35% attendance)", last14_rate <= 0.35, f"{last14_rate:.2f}")

    core = users[(users.role == "core_regular") & users.club_id.isin(clubs[clubs.archetype == "newcomer_exclusion"].club_id)]
    cbk = bookings[bookings.user_id.isin(core.user_id) & (bookings.days_ago > 14)]
    vet_rate = len(cbk) / (len(core) * 11)
    check("exclusion clubs: veteran repeat rate > 80%", vet_rate > 0.80, f"{vet_rate:.3f}")

    s1 = bookings[bookings.session_num == 1][["user_id", "days_ago", "arch"]].rename(columns={"days_ago": "d1"})
    ms = bookings.groupby("user_id").session_num.max().rename("ms")
    cohort = s1.merge(ms, on="user_id")
    cohort = cohort[cohort.d1 >= 38]
    curve = {a: [(g.ms >= k).mean() for k in range(1, 7)] for a, g in cohort.groupby("arch")}
    d, e, h = curve["off_platform_defection"], curve["newcomer_exclusion"], curve["healthy_integrated"]
    check("exclusion: <15% of newcomers return for Session 2", e[1] < 0.15, f"{e[1]:.2f}")
    check("healthy: >60% newcomers return for Session 2", h[1] > 0.60, f"{h[1]:.2f}")
    check("defection: real cliff after Session 4 (S5/S4 < 0.6) but no early drop", d[4] / d[3] < 0.6 and d[1] > 0.75,
          f"S2={d[1]:.2f}, S5/S4={d[4] / d[3]:.2f}")

    # ---------------------------------------------------------------- 4. graph features 30 vs 90
    f90, g90 = extract_club_graph_features(clubs, bookings.drop(columns="arch"), 90)
    f30, g30 = extract_club_graph_features(clubs, bookings.drop(columns="arch"), 30)
    check("graphs built for all 240 clubs (30d & 90d)", len(g90) == 240 and len(g30) == 240)
    nodes90 = sum(g.number_of_nodes() for g in g90.values())
    nodes30 = sum(g.number_of_nodes() for g in g30.values())
    check("timeframe changes graphs (30d has fewer nodes than 90d)", nodes30 < nodes90, f"{nodes30} < {nodes90}")
    check(
        "timeframe changes metrics",
        not np.allclose(f30["solo_d14_retention_rate"], f90["solo_d14_retention_rate"])
        and not np.allclose(f30["solo_cohort_size"], f90["solo_cohort_size"]),
    )
    required = [
        "clique_density", "veteran_newcomer_bridge_ratio", "cadence_decay_rate", "avg_regular_group_size",
        "solo_d14_retention_rate", "annual_gmv_at_risk_inr", "wasted_cac_inr",
    ]
    check("required graph feature columns present", all(c in f90.columns for c in required))
    check("no NaN in graph features", not f90[required].isna().any().any() and not f30[required].isna().any().any())
    check("ratios within bounds", f90.veteran_newcomer_bridge_ratio.between(0, 1).all() and f90.clique_density.between(0, 1).all())
    any_graph = next(g for g in g90.values() if g.number_of_edges() > 0)
    check(
        "node attrs + edge weights valid",
        all(("sessions_attended" in dd and dd["is_veteran"] == (dd["sessions_attended"] >= 3)) for _, dd in any_graph.nodes(data=True))
        and all(dd["weight"] >= 1 for _, _, dd in any_graph.edges(data=True)),
    )
    ex90 = f90[f90.archetype == "newcomer_exclusion"]
    he90 = f90[f90.archetype == "healthy_integrated"]
    de90 = f90[f90.archetype == "off_platform_defection"]
    check("exclusion clubs: solo D14 return < 15%", ex90.solo_d14_retention_rate.mean() < 0.15, f"{ex90.solo_d14_retention_rate.mean():.3f}")
    check("healthy clubs: solo D14 return > 60%", he90.solo_d14_retention_rate.mean() > 0.60, f"{he90.solo_d14_retention_rate.mean():.3f}")
    check(
        "cadence decay: defection clubs sharp, healthy flat",
        de90.cadence_decay_rate.mean() > 0.30 and abs(he90.cadence_decay_rate.mean()) < 0.15,
        f"defection {de90.cadence_decay_rate.mean():.2f}, healthy {he90.cadence_decay_rate.mean():.2f}",
    )
    check(
        "defection clubs: largest regular group is 7-12 people",
        7 <= de90.largest_regular_group_size.median() <= 12,
        f"median {de90.largest_regular_group_size.median():.0f}",
    )
    cac_ratio = f30.wasted_cac_inr.sum() / f90.wasted_cac_inr.sum()
    gmv_ratio = f30.annual_gmv_at_risk_inr.sum() / f90.annual_gmv_at_risk_inr.sum()
    check("annualised CAC and GMV are on a comparable basis across timeframes", 0.5 <= cac_ratio <= 2.0 and 0.6 <= gmv_ratio <= 1.4,
          f"CAC 30d/90d={cac_ratio:.2f}, GMV 30d/90d={gmv_ratio:.2f}")
    check(
        "small-sample flag: reliable at 90d, mostly unreliable at 30d",
        f90.retention_reliable.mean() > 0.9 and f30.retention_reliable.mean() < 0.5,
        f"90d {f90.retention_reliable.mean():.2f}, 30d {f30.retention_reliable.mean():.2f}",
    )

    # showcase clubs: executive view should show clear-cut cases
    feat = clubs[clubs.is_featured_gurugram]
    check("featured mix 13/13/16", feat.archetype.value_counts().to_dict() == {"healthy_integrated": 16, "off_platform_defection": 13, "newcomer_exclusion": 13})
    bridge = f90.groupby("archetype").veteran_newcomer_bridge_ratio.mean()
    check("bridge ratio: exclusion isolated, healthy integrated", bridge["newcomer_exclusion"] < 0.15 and bridge["healthy_integrated"] > bridge["newcomer_exclusion"] + 0.2,
          bridge.round(2).to_dict().__repr__())
    check("defection clubs show quiet veterans", f90[f90.archetype == "off_platform_defection"].quiet_veteran_count.mean() >= 5,
          f"{f90[f90.archetype == 'off_platform_defection'].quiet_veteran_count.mean():.1f}")

    # ---------------------------------------------------------------- 5. models
    for days in (90, 60, 30):
        feats, _ = extract_club_graph_features(clubs, bookings.drop(columns="arch"), days)
        scored, m = train_and_score_clubs(feats)
        check(
            f"ROC-AUC > 0.75 on both models @ {days}d",
            m["roc_auc_defection"] > 0.75 and m["roc_auc_newcomer"] > 0.75,
            f"defection={m['roc_auc_defection']:.3f}, newcomer={m['roc_auc_newcomer']:.3f}",
        )
        check(
            f"scores within 0-100 and text fields filled @ {days}d",
            scored[["off_platform_defection_score", "newcomer_churn_score"]].stack().between(0, 100).all()
            and scored.plain_english_diagnosis.str.len().min() > 0
            and scored.recommended_auto_fix.str.len().min() > 0
            and scored.network_summary.map(len).eq(3).all(),
        )
        if days == 90:
            check("feature importances returned", len(m["feature_importance_defection"]) > 0 and len(m["feature_importance_newcomer"]) > 0)
            check("no label/archetype leakage into X", not set(FEATURE_COLS) & {"archetype", "label_off_platform_defection", "label_newcomer_churn"}
                  and not any(c.startswith("latent_") for c in FEATURE_COLS))
            expected = {
                "off_platform_defection": BADGE_DEFECT,
                "newcomer_exclusion": BADGE_NEWCOMER,
                "healthy_integrated": BADGE_HEALTHY,
            }
            for a, badge in expected.items():
                sub = scored[scored.archetype == a]
                acc = float((sub.primary_risk_badge == badge).mean())
                check(f"detects archetype {a} (badge accuracy >= 75%)", acc >= 0.75, f"{acc:.0%}")
            fs = scored[scored.is_featured_gurugram]
            for a, badge in expected.items():
                acc = float((fs[fs.archetype == a].primary_risk_badge == badge).mean())
                check(f"featured showcase: {a} badge accuracy >= 80%", acc >= 0.80, f"{acc:.0%}")
            top5 = fs[fs.primary_risk_badge != BADGE_HEALTHY].sort_values("revenue_at_risk_inr", ascending=False).head(5)
            check("top-5 ranked featured clubs are true positives", top5.archetype.ne("healthy_integrated").all(), str(top5.archetype.tolist()))
            dg = scored[scored.primary_risk_badge == BADGE_DEFECT].plain_english_diagnosis.str.extract(r"about (\d+) regulars")[0].astype(float)
            check("defection diagnoses cite a realistic group size (7-13 for >=85%)", dg.between(7, 13).mean() >= 0.85, f"median {dg.median():.0f}")

    # ---------------------------------------------------------------- 6. Streamlit app smoke test
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        print("[SKIP] streamlit not installed - app smoke test skipped (pip install -r requirements.txt)")
    else:
        at = AppTest.from_file("app.py", default_timeout=300).run()
        check("app runs without exceptions", not at.exception, str([e.value for e in at.exception]))

        def lakhs(label):
            m = [x for x in at.metric if x.label.startswith(label)][0]
            return float(m.value.replace("₹", "").replace(" Lakhs", "").replace(",", ""))

        tab_labels = [t.label for t in at.tabs]
        check("3 tabs: Overview / Retention & GMV Recovery / Technical Appendix", len(tab_labels) == 3, str(tab_labels))
        check("simulator slider default 65, range 15-100", at.slider(key="sim_conv").value == 65 and at.slider(key="sim_conv").max == 100)
        check("city dropdown offers Gurugram + Bengaluru", len(at.selectbox(key="city_filter").options) == 2)
        gmv_risk, cac_risk, recovered = lakhs("Annual GMV"), lakhs("Wasted Newcomer"), lakhs("Projected")
        import re
        shown = [t.value for t in at.caption if " at risk" in t.value and "Lakhs" in t.value]
        def tot(kind):
            return sum(float(re.search(r"₹([\d,.]+) Lakhs " + kind + " at risk", t).group(1).replace(",", "")) for t in shown if f"Lakhs {kind} at risk" in t)
        check("Zone 1 cards reconcile with the ranked list rows (±0.3L rounding)",
              abs(tot("GMV") - gmv_risk) < 0.3 and abs(tot("CAC") - cac_risk) < 0.3,
              f"cards {gmv_risk}/{cac_risk} vs list {tot('GMV'):.1f}/{tot('CAC'):.1f}")
        check("Zone 1 cards positive and recovered <= total at risk", 0 < recovered <= gmv_risk + cac_risk,
              f"GMV risk ₹{gmv_risk}L, CAC ₹{cac_risk}L, recovered ₹{recovered}L @65%")
        at.slider(key="sim_conv").set_value(100).run()
        rec100 = lakhs("Projected")
        check("max rescue rate (100%) > default value and still <= total at risk", recovered < rec100 <= gmv_risk + cac_risk,
              f"₹{rec100}L @100%")
        at.toggle(key="sim_enabled").set_value(False).run()
        check("toggle off zeroes recovered GMV", lakhs("Projected") == 0.0)
        at.toggle(key="sim_enabled").set_value(True).run()
        at.slider(key="sim_conv").set_value(65).run()
        at.selectbox(key="timeframe_filter").select("Last 30 Days").run()
        check("app OK after timeframe change", not at.exception)
        at.selectbox(key="hub_filter").select("Sector 29").run()
        check("app OK after hub change", not at.exception)
        inspect = [bt for bt in at.button if bt.key and bt.key.startswith("inspect_")]
        trigger = [bt for bt in at.button if bt.key and bt.key.startswith("trigger_")]
        check("flagged rows render buttons", len(inspect) > 0 and len(trigger) > 0, f"{len(inspect)} rows")
        if inspect and trigger:
            last_inspect = inspect[-1]
            club = last_inspect.key.replace("inspect_", "")
            last_inspect.click().run()
            check("inspect selects club", at.session_state["selected_club"] == club and not at.exception)
            [bt for bt in at.button if bt.key == f"trigger_{club}"][0].click().run()
            check(
                "trigger persists action + audit log",
                club in at.session_state["actions"] and len(at.session_state["audit_log"]) == 1 and not at.exception,
            )
        at.selectbox(key="hub_filter").select("All Hubs").run()
        check("app OK after resetting filters", not at.exception)

        # popup opens without errors for every badge type (incl. healthy clubs, via the Risk type filter)
        for label in (BADGE_DEFECT, BADGE_NEWCOMER, BADGE_HEALTHY):
            at.selectbox(key="badge_filter").select(label).run()
            btns = [bt for bt in at.button if bt.key and bt.key.startswith("inspect_")]
            ok_rows = len(btns) > 0
            if ok_rows:
                btns[0].click().run()
            check(f"network popup opens cleanly for {label}", ok_rows and not at.exception,
                  f"{len(btns)} rows" + (f", {[e.value for e in at.exception]}" if at.exception else ""))
        at.selectbox(key="badge_filter").select("All flagged").run()

    failed = [n for ok, n in results if not ok]
    print("\n" + "=" * 60)
    if failed:
        print(f"{len(failed)} CHECK(S) FAILED:")
        for n in failed:
            print("  -", n)
        return 1
    print(f"ALL {len(results)} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
