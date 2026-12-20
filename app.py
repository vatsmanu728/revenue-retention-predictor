"""Misfits Revenue & Retention Predictor - Streamlit executive view (proof of concept).

Screen 1  Overview: KPI cards, filters, ranked flagged clubs (network opens in a popup)
Screen 2  Retention & GMV Recovery simulator
Screen 3  Technical appendix: graph features, model ROC-AUC, intervention audit log
"""
from __future__ import annotations

import datetime as dt

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_gen import HUBS, generate_misfits_data
from graph_features import CAC_INR, classify_members, extract_club_graph_features
from model import BADGE_DEFECT, BADGE_HEALTHY, BADGE_NEWCOMER, FEATURE_COLS, train_and_score_clubs

st.set_page_config(page_title="Misfits Revenue & Retention Predictor", page_icon="🧩", layout="wide")

CITIES = ["Gurugram", "Bengaluru (coming soon)"]
TIMEFRAMES = {"Last 90 Days": 90, "Last 60 Days": 60, "Last 30 Days": 30}
MATURE_S1_DAYS_AGO = 38  # users whose Session 1 was >= 38 days ago can be observed through Session 6
N_SESSIONS = 6

# network zones, outermost = least belonging: (key, label, inner radius, outer radius, colour)
ZONES = [
    ("core", "Inner circle", 0.0, 2.2, "#1F3A5F"),
    ("regular", "Regulars", 2.2, 3.4, "#2E7D32"),
    ("bonded", "Found a friend", 3.4, 4.6, "#C0CA33"),
    ("isolated", "Stranded newcomers", 4.6, 5.8, "#6B7B8C"),
]
ZONE_CHIP = {"core": "🟦", "regular": "🟩", "bonded": "🟨", "isolated": "⬜"}
QUIET_COLOUR = "#D62828"  # red is reserved for risk: people who have gone quiet, and the stranded ring
TEXT_ON_FILL = {"bonded": "#33400A"}  # dark initials on the light yellow-green fill
ROLE_TEXT = {
    "core": "Regular · inner circle",
    "regular": "Regular · outside the inner circle",
    "bonded": "Newcomer · found a friend among the regulars",
    "isolated": "Newcomer · stranded (no bond with regulars)",
}
SIGNAL_TAG = {
    BADGE_DEFECT: BADGE_DEFECT,
    BADGE_NEWCOMER: BADGE_NEWCOMER,
    BADGE_HEALTHY: BADGE_HEALTHY,
}


# --------------------------------------------------------------------------- helpers
def inr_lakhs(x: float) -> str:
    return f"₹{x / 100000:,.1f} Lakhs"


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# --------------------------------------------------------------------------- cached data
@st.cache_data(show_spinner="Generating Gurugram club data...")
def get_data():
    return generate_misfits_data(42)


@st.cache_resource(show_spinner="Building member co-attendance graphs...")
def get_graph_features(timeframe_days: int):
    clubs_df, bookings_df, _ = get_data()
    return extract_club_graph_features(clubs_df, bookings_df, timeframe_days)


@st.cache_data(show_spinner="Training risk models...")
def get_scored(timeframe_days: int):
    features_df, _ = get_graph_features(timeframe_days)
    return train_and_score_clubs(features_df)


@st.cache_data(show_spinner=False)
def get_retention_cohort():
    """Mature cohort: users whose Session 1 is old enough to observe Sessions 1-6."""
    _, bookings_df, _ = get_data()
    s1 = bookings_df.loc[bookings_df["session_num"] == 1, ["user_id", "club_id", "days_ago"]]
    s1 = s1.rename(columns={"days_ago": "s1_days_ago"})
    max_s = bookings_df.groupby("user_id")["session_num"].max().rename("max_session").reset_index()
    cohort = s1.merge(max_s, on="user_id")
    cohort = cohort[cohort["s1_days_ago"] >= MATURE_S1_DAYS_AGO].reset_index(drop=True)
    span_days = float(cohort["s1_days_ago"].max() - cohort["s1_days_ago"].min() + 7)
    return cohort, span_days


@st.cache_data(show_spinner=False)
def get_member_profiles(club_id: str, timeframe_days: int) -> pd.DataFrame:
    """Per-member mock profile for hover cards: name, age, sessions, last booking, spend in the window."""
    _, bookings_df, users_df = get_data()
    cb = bookings_df[(bookings_df["club_id"] == club_id) & (bookings_df["days_ago"] <= timeframe_days)]
    agg = cb.groupby("user_id").agg(
        window_sessions=("booking_id", "count"), last_seen=("days_ago", "min"), spend=("price_inr", "sum")
    )
    prof = users_df.set_index("user_id")[["name", "age"]]
    return agg.join(prof)


# --------------------------------------------------------------------------- session state
def init_state():
    st.session_state.setdefault("sim_enabled", True)
    st.session_state.setdefault("sim_conv", 65)
    st.session_state.setdefault("actions", {})
    st.session_state.setdefault("audit_log", [])
    st.session_state.setdefault("selected_club", None)
    st.session_state.setdefault("inspect_request", None)


def _inspect_club(club_id: str):
    st.session_state["selected_club"] = club_id
    st.session_state["inspect_request"] = club_id


def _trigger_action(club_id: str, club_name: str, hub: str, badge: str, fix: str):
    if club_id in st.session_state["actions"]:
        return
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state["actions"][club_id] = stamp
    st.session_state["audit_log"].append(
        {"Time": stamp, "Club": club_name, "Hub": hub, "Risk": badge, "Action": fix, "Status": "Queued (simulated)"}
    )


# --------------------------------------------------------------------------- simulator
def _reach(max_sessions: np.ndarray) -> np.ndarray:
    if len(max_sessions) == 0:
        return np.zeros(N_SESSIONS)
    return np.array([(max_sessions >= k).mean() for k in range(1, N_SESSIONS + 1)])


def _apply_intervention(r: np.ndarray, conv: float) -> np.ndarray:
    """Lift the continuation rate after Session 1 and after Session 4 by rescuing `conv` of drop-offs."""
    cont = [1.0] + [r[k] / r[k - 1] if r[k - 1] > 0 else 0.0 for k in range(1, N_SESSIONS)]
    for idx in (1, 4):  # continuation into Session 2 and Session 5
        cont[idx] = cont[idx] + conv * (1.0 - cont[idx])
    out = [r[0]]
    for k in range(1, N_SESSIONS):
        out.append(out[-1] * cont[k])
    return np.array(out)


def run_simulation(cohort, span_days, club_ids, flagged_ids, price_map, conv: float, enabled: bool) -> dict:
    c = cohort[cohort["club_id"].isin(club_ids)]
    is_flag = c["club_id"].isin(flagged_ids)
    ms_f = c.loc[is_flag, "max_session"].to_numpy()
    ms_h = c.loc[~is_flag, "max_session"].to_numpy()
    r_f, r_h = _reach(ms_f), _reach(ms_h)
    n_f, n_h = len(ms_f), len(ms_h)
    n = max(n_f + n_h, 1)
    baseline = (n_f * r_f + n_h * r_h) / n
    r_f_new = _apply_intervention(r_f, conv) if (enabled and n_f) else r_f
    with_int = (n_f * r_f_new + n_h * r_h) / n
    extra_per_user = float((r_f_new - r_f)[1:].sum())
    avg_price = float(c.loc[is_flag, "club_id"].map(price_map).mean()) if n_f else 0.0
    annual_sessions = extra_per_user * n_f * 365.0 / span_days
    recovered = annual_sessions * avg_price if enabled else 0.0
    return dict(
        baseline=baseline,
        with_int=with_int,
        recovered=float(recovered),
        extra_sessions_per_user=extra_per_user,
        annual_extra_sessions=float(annual_sessions),
        flagged_users=n_f,
        healthy_users=n_h,
        avg_price=avg_price,
    )


# --------------------------------------------------------------------------- charts
def _zone_positions(n: int, r_in: float, r_out: float, margin: float) -> list[tuple[float, float]]:
    """Evenly spread n points inside an annulus (golden-ratio spiral), keeping a gap at 12 o'clock for the zone label."""
    lo, hi = r_in + (margin if r_in > 0 else 0.0), r_out - margin
    pts = []
    for i in range(n):
        r = float(np.sqrt(lo**2 + (hi**2 - lo**2) * (i + 0.5) / max(n, 1)))
        frac = (i * 0.6180339887) % 1.0
        ang = np.radians(90 + 24 + frac * (360 - 48))
        pts.append((r * float(np.cos(ang)), r * float(np.sin(ang))))
    return pts


def likely_organiser(G: nx.Graph, groups: dict[str, str]):
    """Most connected inner-circle member (most distinct co-attendees): the person to win over first."""
    core = [n for n, z in groups.items() if z == "core"]
    if not core:
        return None
    return max(core, key=lambda n: (len(list(G.neighbors(n))), G.degree(n, weight="weight"), n))


def build_network_figure(
    G: nx.Graph, groups: dict[str, str], profiles: pd.DataFrame, compact: bool = False,
    callout: tuple[str, str] | None = None,
) -> go.Figure:
    fig = go.Figure()
    if G.number_of_nodes() == 0:
        fig.add_annotation(text="No bookings in this window", showarrow=False)
        return fig

    # layered circles (Euler-style zones) behind the people
    for key, label, r_in, r_out, colour in reversed(ZONES):
        edge = _rgba(QUIET_COLOUR, 0.7) if key == "isolated" else _rgba(colour, 0.6)
        fig.add_shape(
            type="circle", x0=-r_out, y0=-r_out, x1=r_out, y1=r_out, layer="below",
            fillcolor=_rgba(colour, 0.09), line=dict(color=edge, width=1.5, dash="dash" if key == "isolated" else "dot"),
        )
    for key, label, r_in, r_out, colour in ZONES:
        fig.add_annotation(
            x=0, y=r_out - 0.32, text=f"<b>{label.upper()}</b>", showarrow=False,
            font=dict(size=6 if compact else 9, color=QUIET_COLOUR if key == "isolated" else colour),
        )

    # place people: most active first (closest to the centre of their zone)
    pos: dict[str, tuple[float, float]] = {}
    by_zone: dict[str, list[str]] = {z[0]: [] for z in ZONES}
    for n, z in groups.items():
        by_zone[z].append(n)
    for key, label, r_in, r_out, colour in ZONES:
        members = sorted(by_zone[key], key=lambda n: (-G.nodes[n]["sessions_attended"], n))
        for n, p in zip(members, _zone_positions(len(members), r_in, r_out, 0.42)):
            pos[n] = p

    # bonds: each bonded newcomer to the regular they have attended with most
    xs, ys = [], []
    for n in by_zone["bonded"]:
        nbrs = [(G[n][v]["weight"], v) for v in G.neighbors(n) if groups.get(v) in ("core", "regular")]
        if nbrs:
            v = max(nbrs)[1]
            xs += [pos[n][0], pos[v][0], None]
            ys += [pos[n][1], pos[v][1], None]
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=1.5, color="rgba(120,120,120,0.45)"),
                                 hoverinfo="skip", showlegend=False))

    organiser = likely_organiser(G, groups)

    # people: fill = active, hollow red = gone quiet (zone colour says WHO they are, the marker says HOW they are doing)
    for key, label, r_in, r_out, colour in ZONES:
        nodes = sorted(by_zone[key], key=lambda n: (-G.nodes[n]["sessions_attended"], n))
        if not nodes:
            continue
        fills, lines, txt_cols, texts, hovers = [], [], [], [], []
        for n in nodes:
            pr = profiles.loc[n] if n in profiles.index else None
            name = pr["name"] if pr is not None else n
            last = G.nodes[n]["last_seen_days_ago"]
            quiet = last > 14
            initials = "".join(w[0] for w in str(name).replace(".", "").split()[:2]).upper()
            fills.append("white" if quiet else colour)
            lines.append(QUIET_COLOUR if quiet else colour)
            txt_cols.append(QUIET_COLOUR if quiet else TEXT_ON_FILL.get(key, "white"))
            texts.append("" if compact else initials)
            hovers.append(
                f"<b>{name}</b> · age {int(pr['age']) if pr is not None else '-'}<br>"
                f"{ROLE_TEXT[key]}<br>"
                f"Sessions at this club: {G.nodes[n]['sessions_attended']}<br>"
                f"Last booked: {last} days ago{' (gone quiet)' if quiet else ''}<br>"
                f"Spend in this window: ₹{int(pr['spend']) if pr is not None else 0:,}"
                + ("<br>⭐ Most connected member (likely organiser)" if n == organiser else "")
            )
        size = (17 if key == "core" else 14) if compact else (38 if key == "core" else 33)
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                mode="markers" if compact else "markers+text", text=texts, textposition="middle center",
                textfont=dict(size=11, color=txt_cols),
                marker=dict(size=size, color=fills, line=dict(width=1.5 if compact else 2.5, color=lines)),
                hovertext=hovers, hoverinfo="text", showlegend=False,
            )
        )
    if organiser is not None:
        fig.add_trace(
            go.Scatter(
                x=[pos[organiser][0] + (0.28 if compact else 0.5)], y=[pos[organiser][1] + (0.28 if compact else 0.5)],
                mode="markers", marker=dict(symbol="star", size=10 if compact else 17, color="#F2B01E",
                                            line=dict(width=1, color="white")),
                hovertext=["⭐ Most connected member (likely organiser)"], hoverinfo="text", showlegend=False,
            )
        )

    if callout and not compact:
        zone, text = callout
        if zone == "core":  # point at the inner circle from the top-left corner
            tx, ty, ax, ay = -1.56, 1.56, -4.3, 5.5
        else:  # point at the stranded ring from the top-right corner
            tx, ty, ax, ay = 4.1, 4.1, 3.9, 5.6
        fig.add_annotation(
            x=tx, y=ty, ax=ax, ay=ay, axref="x", ayref="y", text=f"<b>{text}</b>", showarrow=True,
            arrowhead=2, arrowwidth=2, arrowcolor=QUIET_COLOUR, font=dict(size=12, color=QUIET_COLOUR),
            bgcolor="rgba(255,255,255,0.92)", bordercolor=QUIET_COLOUR, borderwidth=1, borderpad=4,
        )

    fig.update_layout(
        height=330 if compact else 540, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[-6.0, 6.0]),
        yaxis=dict(visible=False, range=[-6.0, 6.0], scaleanchor="x"),
        hoverlabel=dict(align="left"),
    )
    return fig


def build_retention_figure(sim: dict, enabled: bool) -> go.Figure:
    x = [f"Session {k}" for k in range(1, N_SESSIONS + 1)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x, y=sim["baseline"] * 100, mode="lines+markers", name="Baseline",
                   line=dict(color="#E63946", width=3))
    )
    if enabled:
        fig.add_trace(
            go.Scatter(x=x, y=sim["with_int"] * 100, mode="lines+markers", name="With Automated Interventions",
                       line=dict(color="#2A9D8F", width=3), fill="tonexty", fillcolor="rgba(42,157,143,0.12)")
        )
    fig.add_annotation(x="Session 2", y=sim["baseline"][1] * 100, text="Drop-off after Session 1", showarrow=True, ay=-45)
    fig.add_annotation(x="Session 5", y=sim["baseline"][4] * 100, text="Drop-off after Session 4", showarrow=True, ay=-45)
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis=dict(title="Users still attending (%)", range=[0, 105]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


# --------------------------------------------------------------------------- network popup
def pick_reference(scored: pd.DataFrame, row: pd.Series):
    """A club to compare against: a healthy one for an at-risk club, the worst flagged one for a healthy club."""
    pool = scored[scored["is_featured_gurugram"] & (scored["club_id"] != row["club_id"])]
    if row["primary_risk_badge"] == BADGE_HEALTHY:
        cand = pool[pool["primary_risk_badge"] != BADGE_HEALTHY].sort_values("revenue_at_risk_inr", ascending=False)
    else:
        cand = pool[pool["primary_risk_badge"] == BADGE_HEALTHY]
        cand = cand.assign(_d=(cand["veteran_count"] - row["veteran_count"]).abs()).sort_values(["_d", "club_id"])
    return cand.iloc[0] if len(cand) else None


def _verdict(row, counts, quiet_core, n_new):
    """One-line headline: (streamlit level, text)."""
    if row.primary_risk_badge == BADGE_DEFECT:
        core_n = max(counts["core"], 1)
        return "error", (
            f"⚠️ **{quiet_core} of {core_n}** inner-circle members haven't booked in 14 days - "
            "the group looks like it is moving off-platform."
        )
    if row.primary_risk_badge == BADGE_NEWCOMER:
        return "warning", (
            f"⚠️ Only **{counts['bonded']} of {n_new}** newcomers found a friend among the regulars - "
            f"**{counts['isolated']}** are stranded and likely to leave after Session 1."
        )
    small = "" if row.retention_reliable else f" (small sample, n={int(row.solo_cohort_size)})"
    return "success", (
        f"✅ **{row.solo_d14_retention_rate:.0%}** of solo first-timers come back within 14 days{small} and attendance "
        "is steady - no leakage pattern."
    )


@st.dialog("Club Member Network (who shows up with whom)", width="large")
def show_network_dialog(club_id: str, days: int):
    scored, _ = get_scored(days)
    _, graphs = get_graph_features(days)
    row = scored.loc[scored["club_id"] == club_id].iloc[0]
    G = graphs[club_id]
    groups = classify_members(G)
    profiles = get_member_profiles(club_id, days)
    counts = {z[0]: sum(1 for v in groups.values() if v == z[0]) for z in ZONES}
    n_new = counts["bonded"] + counts["isolated"]
    quiet_core = sum(1 for n, z in groups.items() if z == "core" and G.nodes[n]["last_seen_days_ago"] > 14)

    st.markdown(f"### {row.club_name}")
    st.caption(f"{row.hub} · {row.category} · ₹{int(row.price_inr)}/session · {row.primary_risk_badge}")
    st.markdown("*Closer to the centre = more tied into the friend group. Hollow red = stopped showing up.*")
    level, text = _verdict(row, counts, quiet_core, n_new)
    getattr(st, level)(text)
    callout = None
    if row.primary_risk_badge == BADGE_DEFECT and quiet_core:
        callout = ("core", f"{quiet_core} of {max(counts['core'], 1)} stopped coming")
    elif row.primary_risk_badge == BADGE_NEWCOMER and counts["isolated"]:
        callout = ("isolated", f"{counts['isolated']} newcomers stuck out here")

    ref = pick_reference(scored, row)
    ref_label = "an at-risk" if row.primary_risk_badge == BADGE_HEALTHY else "a healthy"
    tab_this, tab_cmp = st.tabs(["This club", f"Compare with {ref_label} club"])

    with tab_this:
        st.markdown("  ·  ".join(f"{ZONE_CHIP[z[0]]} **{z[1]}** {counts[z[0]]}" for z in ZONES))
        st.plotly_chart(build_network_figure(G, groups, profiles, callout=callout), width="stretch")
        st.caption(
            "Each circle is a person (hover for details) · **filled** = booked in the last 14 days · "
            "**hollow red** = stopped showing up · ⭐ = most connected member (likely organiser)"
        )

    with tab_cmp:
        if ref is None:
            st.info("No comparison club available in this view.")
        else:
            c_left, c_right = st.columns(2)
            for col, r, title in ((c_left, row, "This club"), (c_right, ref, "Comparison")):
                Gr = graphs[r["club_id"]]
                gr = classify_members(Gr)
                with col:
                    st.markdown(f"**{title}: {r['club_name']}**")
                    st.caption(r["primary_risk_badge"])
                    st.plotly_chart(
                        build_network_figure(Gr, gr, get_member_profiles(r["club_id"], days), compact=True),
                        width="stretch", key=f"cmp_{title}_{r['club_id']}",
                    )
                    cn = {z[0]: sum(1 for v in gr.values() if v == z[0]) for z in ZONES}
                    st.caption(
                        f"{cn['core']} inner circle · {cn['regular']} regulars · **{cn['bonded']} found a friend** · "
                        f"**{cn['isolated']} stranded**"
                    )
            st.caption(
                "What to compare: how many inner-circle circles are hollow (leaving) and how many newcomers are stranded on the outer ring. "
                "The risk score also uses attendance trends and Day-14 return rates, so hollow circles alone don't make a club at risk."
            )

    st.markdown("#### 👥 Inner circle")
    st.markdown(
        f"**{int(row.veteran_count)}** veterans (3+ visits) · **{row.clique_density:.0%}** of veteran pairs are strongly "
        f"tied · largest regular group has about **{int(row.largest_regular_group_size)}** people"
    )
    st.markdown("#### 🌱 Newcomers")
    solo = f"**{row.solo_d14_retention_rate:.0%}**" + ("" if row.retention_reliable else f" (small sample, n={int(row.solo_cohort_size)})")
    st.markdown(
        f"**{n_new}** newcomers in this view · **{counts['bonded']}** found a friend among the regulars, "
        f"**{counts['isolated']}** are stranded · solo Day-14 return rate {solo}"
    )
    st.markdown("#### 📡 Signal")
    st.markdown(f"**{SIGNAL_TAG[row.primary_risk_badge]}**")
    if row.primary_risk_badge == BADGE_DEFECT:
        st.markdown(
            f"**{int(row.quiet_veteran_count)}** regulars have gone quiet and attendance fell "
            f"**{max(row.cadence_decay_rate, 0):.0%}** vs the prior 4 weeks - the group is likely booking off-platform."
        )
    elif row.primary_risk_badge == BADGE_NEWCOMER:
        st.markdown(
            "First-timers sit outside the regulars' circle and rarely bond with them - most leave after Session 1."
        )
    else:
        st.markdown("Newcomers connect into the regulars and attendance is steady - no intervention needed.")
    st.markdown("#### 🛠️ Recommended auto-fix")
    st.info(row.recommended_auto_fix)


# --------------------------------------------------------------------------- app
def main():
    init_state()

    t1, t2 = st.columns([5, 2], vertical_alignment="bottom")
    t1.title("Misfits Revenue & Retention Predictor")
    city = t2.selectbox("City", CITIES, key="city_filter")
    st.caption(
        "Proof of concept on synthetic data · graph-based early warning for off-platform defection "
        "and solo-newcomer churn"
    )
    if city != CITIES[0]:
        st.info(
            "Bengaluru is not live in this proof of concept. The pipeline is city-agnostic: onboarding a city "
            "means pointing it at that city's club, booking and member data."
        )
        st.stop()
    city_name = city

    tab_overview, tab_sim, tab_tech = st.tabs(
        ["📊 Overview", "📈 Retention & GMV Recovery", "🛠️ Technical Appendix"]
    )

    # ------------------------------------------------------------ Screen 1: Overview
    with tab_overview:
        cards = st.container()
        filters = st.container()

        with filters:
            f1, f2 = st.columns(2)
            hub = f1.selectbox(f"{city_name} Hub", ["All Hubs"] + HUBS, key="hub_filter")
            tf_label = f2.selectbox("Timeframe", list(TIMEFRAMES), key="timeframe_filter")
        days = TIMEFRAMES[tf_label]

        scored, metrics = get_scored(days)
        monitored = scored[scored["is_featured_gurugram"]]
        if hub != "All Hubs":
            monitored = monitored[monitored["hub"] == hub]
        flagged = monitored[monitored["primary_risk_badge"] != BADGE_HEALTHY].sort_values(
            "revenue_at_risk_inr", ascending=False
        )

        cohort, span_days = get_retention_cohort()
        price_map = scored.set_index("club_id")["price_inr"]
        sim = run_simulation(
            cohort, span_days, monitored["club_id"], flagged["club_id"], price_map,
            st.session_state["sim_conv"] / 100.0, st.session_state["sim_enabled"],
        )

        with cards:
            r1a, r1b = st.columns(2)
            r2a, r2b = st.columns(2)
            r1a.metric(
                "Annual GMV at Risk (Off-Platform Defection)",
                inr_lakhs(flagged.loc[flagged["primary_risk_badge"] == BADGE_DEFECT, "revenue_at_risk_inr"].sum()),
                help="Sum over clubs flagged 🔴: annual GMV of the largest regular group (members x ₹/session x 52 weeks "
                "x 85% attendance) x the club's defection score. Equals the 🔴 rows in the list below.",
            )
            r1b.metric(
                "Wasted Newcomer CAC (D14 Churn)",
                inr_lakhs(flagged.loc[flagged["primary_risk_badge"] == BADGE_NEWCOMER, "revenue_at_risk_inr"].sum()),
                help=f"Sum over clubs flagged 🔵: annualised run-rate of solo first-timers who did not return within "
                f"14 days x ₹{CAC_INR} assumed CAC x the club's newcomer-churn score. Equals the 🔵 rows below.",
            )
            r2a.metric(f"Active {city_name} Clubs Monitored", f"{len(monitored)}", delta=f"{len(flagged)} flagged", delta_color="off")
            r2b.metric(
                "Projected GMV Recovered",
                inr_lakhs(sim["recovered"]),
                delta=f"{st.session_state['sim_conv']}% rescue rate" if st.session_state["sim_enabled"] else "Simulation off",
                delta_color="off",
                help="Annualised GMV from extra sessions retained by automated interventions (see the Retention & GMV Recovery tab).",
            )
            if days == 30:
                st.caption(
                    "ℹ️ In the 30-day view only about 2-3 solo first-timers per club have a measurable Day-14 outcome, so "
                    "retention rates are small-sample. Use 60/90 days for stable figures."
                )

        st.subheader("Flagged Clubs by Revenue at Risk")
        st.caption("Tip: choose 🟢 Healthy Retention under Risk type to open a healthy club for comparison.")
        st.caption(f"{len(flagged)} of {len(monitored)} monitored clubs flagged · {tf_label}")

        q1, q2, q3 = st.columns([2, 3, 2])
        badge_filter = q1.selectbox("Risk type", ["All flagged", BADGE_DEFECT, BADGE_NEWCOMER, BADGE_HEALTHY], key="badge_filter")
        search = q2.text_input("Search club", placeholder="e.g. Badminton, Sector 29", key="club_search")
        sort_by = q3.selectbox("Sort by", ["Revenue at risk", "Risk score"], key="sort_by")

        view = monitored if badge_filter == BADGE_HEALTHY else flagged
        if badge_filter != "All flagged":
            view = view[view["primary_risk_badge"] == badge_filter]
        if search.strip():
            view = view[view["club_name"].str.contains(search.strip(), case=False, regex=False)]
        view = view.sort_values("revenue_at_risk_inr" if sort_by == "Revenue at risk" else "primary_risk_score", ascending=False)

        widths = [2.3, 2.7, 1.3, 5]
        h = st.columns(widths)
        for col, title in zip(h, ["Actions", "Club · Badge", "Risk Score", "Risk Diagnosis"]):
            col.markdown(f"**{title}**")
        with st.container(height=520, border=True):
            for r in view.itertuples(index=False):
                c1, c2, c3, c4 = st.columns(widths)
                with c1:
                    st.button(
                        "🔍 Inspect Member Network", key=f"inspect_{r.club_id}", on_click=_inspect_club,
                        args=(r.club_id,), width="stretch", type="primary",
                    )
                    if r.primary_risk_badge == BADGE_HEALTHY:
                        st.caption("No action needed")
                    elif r.club_id in st.session_state["actions"]:
                        st.markdown("✅ **Action Triggered**")
                    else:
                        st.button(
                            "⚡ Trigger Retention Action", key=f"trigger_{r.club_id}", on_click=_trigger_action,
                            args=(r.club_id, r.club_name, r.hub, r.primary_risk_badge, r.recommended_auto_fix),
                            width="stretch",
                        )
                with c2:
                    st.markdown(f"**{r.club_name}**")
                    st.caption(r.primary_risk_badge)
                with c3:
                    st.markdown(f"### {r.primary_risk_score:.0f}")
                    if r.primary_risk_badge == BADGE_HEALTHY:
                        st.caption("No revenue at risk")
                    else:
                        kind = "GMV" if r.primary_risk_badge == BADGE_DEFECT else "CAC"
                        st.caption(f"{inr_lakhs(r.revenue_at_risk_inr)} {kind} at risk")
                with c4:
                    st.caption(r.plain_english_diagnosis)
                st.divider()
            if view.empty:
                st.success("No clubs match these filters.")

        request = st.session_state.pop("inspect_request", None)
        if request:
            show_network_dialog(request, days)

    # ------------------------------------------------------------ Screen 2: Retention & GMV Recovery
    with tab_sim:
        st.subheader("Retention & GMV Recovery Simulator")
        t_a, t_b = st.columns(2)
        t_a.toggle("Simulate Automated Retention Interventions", key="sim_enabled")
        t_b.slider(
            "Intervention conversion rate (share of drop-offs rescued)",
            min_value=15, max_value=100, step=5, format="%d%%", key="sim_conv",
            disabled=not st.session_state["sim_enabled"],
        )
        k1, k2, k3 = st.columns(3)
        k1.metric("Projected GMV Recovered (annualised)", inr_lakhs(sim["recovered"]))
        k2.metric("Extra sessions per flagged-club user", f"{sim['extra_sessions_per_user']:.2f}" if st.session_state["sim_enabled"] else "0.00")
        k3.metric("Flagged-club users in cohort", f"{sim['flagged_users']:,}")
        st.plotly_chart(build_retention_figure(sim, st.session_state["sim_enabled"]), width="stretch")
        st.caption(
            "Curves use the mature cohort of users in the monitored clubs (Session 1 at least 38 days ago) so Sessions 1-6 "
            "are fully observed. Interventions rescue a share of drop-offs after Session 1 and after Session 4 in flagged "
            "clubs. Recovered GMV annualises the extra retained sessions (Sessions 2-6 only, assuming steady acquisition)."
        )

    # ------------------------------------------------------------ Screen 3: Technical appendix
    with tab_tech:
        st.subheader("Technical Appendix: Graph Features, Model ROC-AUC & Intervention Audit Log")
        a1, a2, a3 = st.columns(3)
        a1.metric("ROC-AUC · Off-Platform Defection", f"{metrics['roc_auc_defection']:.3f}")
        a2.metric("ROC-AUC · Newcomer Churn", f"{metrics['roc_auc_newcomer']:.3f}")
        a3.metric("Train / Test clubs", f"{metrics['n_train']} / {metrics['n_test']}")
        st.caption(
            "Two GradientBoostingClassifiers, stratified 80/20 split (random_state=42) over all 240 clubs. Displayed scores "
            "are 5-fold out-of-fold probabilities. Archetype and label columns are never used as features. "
            "**Important:** the data and labels are synthetic (noisy labels, 8% random flips), so these AUCs show the graph "
            "features can recover the simulated behaviours; they are not evidence of real-world accuracy. Next step: "
            "back-test on Misfits' real booking history."
        )
        fi = go.Figure()
        fi.add_bar(name="Defection model", y=list(metrics["feature_importance_defection"]),
                   x=list(metrics["feature_importance_defection"].values()), orientation="h")
        fi.add_bar(name="Newcomer model", y=list(metrics["feature_importance_newcomer"]),
                   x=list(metrics["feature_importance_newcomer"].values()), orientation="h")
        fi.update_layout(height=320, barmode="group", margin=dict(l=0, r=0, t=10, b=0),
                         yaxis=dict(autorange="reversed"), xaxis_title="Feature importance")
        st.plotly_chart(fi, width="stretch")

        st.markdown("**Graph features for monitored clubs**")
        cols = ["club_name", "hub", *FEATURE_COLS, "off_platform_defection_score", "newcomer_churn_score",
                "annual_gmv_at_risk_inr", "wasted_cac_inr", "solo_cohort_size"]
        st.dataframe(monitored[cols].sort_values("off_platform_defection_score", ascending=False),
                     width="stretch", hide_index=True)

        st.markdown("**Simulator assumptions**")
        st.write(
            f"Flagged cohort users: {sim['flagged_users']} · extra sessions per rescued-cohort user (S1-S6): "
            f"{sim['extra_sessions_per_user']:.2f} · annualised extra sessions: {sim['annual_extra_sessions']:,.0f} · "
            f"avg price ₹{sim['avg_price']:.0f}/session."
        )

        st.markdown("**Intervention audit log**")
        if st.session_state["audit_log"]:
            st.dataframe(pd.DataFrame(st.session_state["audit_log"]), width="stretch", hide_index=True)
        else:
            st.caption("No retention actions triggered yet. Use 'Trigger Retention Action' on the Overview tab.")


main()
