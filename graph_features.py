"""Co-attendance graph features per club.

For every club we build a weighted networkx graph:
  * nodes  = user_id, attributes: sessions_attended (lifetime session count reached within the
             selected window, i.e. max session_num) and is_veteran (sessions_attended >= 3)
  * edges  = users who attended the same session; weight = number of shared sessions in the window
Changing ``timeframe_days`` filters bookings first, so every metric is recomputed for that window.

Metric definitions
  clique_density                 share of veteran pairs joined by a strong tie (>= 2 shared sessions)
  veteran_newcomer_bridge_ratio  share of club newcomers (Session 1 inside the window, > 14 days ago) who
                                 have a strong tie to >= 1 veteran, whether or not they became veterans
                                 themselves (0 = total isolation, 1 = integrated; 0.5 = neutral if none)
  quiet_veteran_count            veterans with no booking in the last 14 days (display only)
  cadence_decay_rate             1 - attendance/session in the last 14 days vs the preceding 28 days
  avg_regular_group_size         mean size of strong-tie communities (>= 3 veterans)
  largest_regular_group_size     size of the biggest such community (the group that could defect)
  solo_d14_retention_rate        share of solo first-timers (Session 1 > 14 days ago) back within 14 days
  annual_gmv_at_risk_inr         largest group x 85% attendance x price x 52 weeks
  wasted_cac_inr                 ANNUALISED CAC burned on solo first-timers who did not return (run-rate of the window)
"""
from __future__ import annotations

from itertools import combinations

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
import numpy as np
import pandas as pd

CAC_INR = 450  # assumed blended acquisition cost per new solo user (INR)
SESSIONS_PER_YEAR = 52  # weekly cadence
REGULAR_ATTENDANCE_RATE = 0.85  # typical share of weekly sessions a regular attends
VETERAN_MIN_SESSIONS = 3
D14_DAYS = 14

MIN_RELIABLE_COHORT = 5  # solo cohorts smaller than this are flagged as small-sample
PRIOR_WINDOW_DAYS = 42  # cadence baseline = sessions 15..42 days ago

METRIC_COLS = [
    "clique_density",
    "veteran_newcomer_bridge_ratio",
    "cadence_decay_rate",
    "avg_regular_group_size",
    "largest_regular_group_size",
    "solo_d14_retention_rate",
    "annual_gmv_at_risk_inr",
    "wasted_cac_inr",
]


def _veteran_communities(G: nx.Graph, vets: list) -> tuple[nx.Graph, list[set]]:
    """Strong-tie (>= 2 shared sessions) graph among veterans and its communities of 3+, largest first."""
    strong = nx.Graph()
    strong.add_nodes_from(vets)
    strong.add_edges_from((u, v) for u, v, d in G.subgraph(vets).edges(data=True) if d["weight"] >= 2)
    comms: list[set] = []
    if strong.number_of_edges() > 0:
        comms = sorted(
            (set(c) for c in greedy_modularity_communities(strong) if len(c) >= 3), key=len, reverse=True
        )
    return strong, comms


def classify_members(G: nx.Graph) -> dict[str, str]:
    """Label every member: core (largest regular group), regular (other veterans),
    bonded (non-veteran with a strong tie to a veteran) or isolated."""
    vets = [n for n, d in G.nodes(data=True) if d["is_veteran"]]
    vset = set(vets)
    _, comms = _veteran_communities(G, vets)
    core = comms[0] if comms else set()
    out: dict[str, str] = {}
    for n in G.nodes:
        if n in core:
            out[n] = "core"
        elif n in vset:
            out[n] = "regular"
        elif any(G[n][v]["weight"] >= 2 for v in G.neighbors(n) if v in vset):
            out[n] = "bonded"
        else:
            out[n] = "isolated"
    return out


def _build_graph(cb: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    sessions = cb.groupby("user_id")["session_num"].max()
    last_seen = cb.groupby("user_id")["days_ago"].min()
    for uid, s in sessions.items():
        G.add_node(
            uid,
            sessions_attended=int(s),
            is_veteran=bool(s >= VETERAN_MIN_SESSIONS),
            last_seen_days_ago=int(last_seen[uid]),
        )
    for _, attendees in cb.groupby("days_ago")["user_id"]:
        for a, b in combinations(sorted(set(attendees)), 2):
            if G.has_edge(a, b):
                G[a][b]["weight"] += 1
            else:
                G.add_edge(a, b, weight=1)
    return G


def _club_metrics(G: nx.Graph, cb: pd.DataFrame, price: float) -> dict:
    n_events = int(cb["days_ago"].nunique())
    vets = [n for n, d in G.nodes(data=True) if d["is_veteran"]]
    vset = set(vets)

    # strong-tie graph among veterans (>= 2 shared sessions) and its communities
    strong, comms = _veteran_communities(G, vets)
    pairs = len(vets) * (len(vets) - 1) / 2
    density = float(strong.number_of_edges() / pairs) if pairs else 0.0
    sizes = [len(c) for c in comms]
    avg_group = float(np.mean(sizes)) if sizes else 0.0
    largest_group = int(sizes[0]) if sizes else 0

    # bridge ratio: of newcomers who joined inside the window (and had >14 days to integrate), the share with a
    # strong tie (>= 2 shared sessions) to a veteran. Newcomers who graduate to veteran still count as newcomers.
    first = cb.loc[cb["session_num"] == 1].set_index("user_id")["days_ago"]
    mature_new = [u for u, d in first.items() if d > D14_DAYS]
    if mature_new:
        bridged = sum(
            1 for n in mature_new if any(G[n][v]["weight"] >= 2 for v in G.neighbors(n) if v in vset)
        )
        bridge = bridged / len(mature_new)
    else:
        bridge = 0.5
    quiet_vets = sum(1 for n in vets if G.nodes[n]["last_seen_days_ago"] > 14)

    # cadence decay: last 14 days vs the preceding 28 days (days 15..42), per-session attendance
    att = cb.groupby("days_ago").size()
    recent = att[att.index <= 14]
    prior = att[(att.index > 14) & (att.index <= PRIOR_WINDOW_DAYS)]
    if len(recent) and len(prior) and prior.mean() > 0:
        decay = float(np.clip(1.0 - recent.mean() / prior.mean(), -1.0, 1.0))
    else:
        decay = 0.0

    # solo Day-14 retention: solo first-timers (session 1 more than 14 days ago) back within 14 days
    s1 = cb.loc[cb["is_solo_newcomer"], ["user_id", "days_ago"]].set_index("user_id")["days_ago"]
    s1 = s1[s1 > D14_DAYS]
    s2 = cb.loc[cb["session_num"] == 2, ["user_id", "days_ago"]].set_index("user_id")["days_ago"]
    joined = s1.to_frame("d1").join(s2.rename("d2"))
    returned = joined["d2"].notna() & ((joined["d1"] - joined["d2"]) <= D14_DAYS)
    cohort = int(len(joined))
    retention = float(returned.mean()) if cohort else 0.5
    churned = cohort - int(returned.sum())
    cohort_sessions = int(cb.loc[cb["days_ago"] > D14_DAYS, "days_ago"].nunique())
    annualiser = 365.0 / (max(cohort_sessions, 1) * 7.0)  # sessions are weekly

    return dict(
        clique_density=round(density, 4),
        veteran_newcomer_bridge_ratio=round(float(bridge), 4),
        cadence_decay_rate=round(decay, 4),
        avg_regular_group_size=round(avg_group, 3),
        largest_regular_group_size=largest_group,
        solo_d14_retention_rate=round(retention, 4),
        annual_gmv_at_risk_inr=float(largest_group * REGULAR_ATTENDANCE_RATE * price * SESSIONS_PER_YEAR),
        wasted_cac_inr=float(churned * CAC_INR * annualiser),
        wasted_cac_window_inr=float(churned * CAC_INR),
        veteran_count=len(vets),
        newcomer_count=int(len(first)),
        quiet_veteran_count=int(quiet_vets),
        solo_cohort_size=cohort,
        retention_reliable=bool(cohort >= MIN_RELIABLE_COHORT),
        n_sessions_in_window=n_events,
    )


def extract_club_graph_features(
    clubs_df: pd.DataFrame, bookings_df: pd.DataFrame, timeframe_days: int = 90
) -> tuple[pd.DataFrame, dict[str, nx.Graph]]:
    """Compute per-club graph features for bookings within the last ``timeframe_days`` days."""
    window = bookings_df[bookings_df["days_ago"] <= timeframe_days]
    by_club = {cid: g for cid, g in window.groupby("club_id")}
    graphs: dict[str, nx.Graph] = {}
    rows = []
    for club in clubs_df.itertuples(index=False):
        cb = by_club.get(club.club_id)
        if cb is None or cb.empty:
            graphs[club.club_id] = nx.Graph()
            rows.append(
                dict(
                    club_id=club.club_id,
                    clique_density=0.0,
                    veteran_newcomer_bridge_ratio=0.5,
                    cadence_decay_rate=0.0,
                    avg_regular_group_size=0.0,
                    largest_regular_group_size=0,
                    solo_d14_retention_rate=0.5,
                    annual_gmv_at_risk_inr=0.0,
                    wasted_cac_inr=0.0,
                    wasted_cac_window_inr=0.0,
                    veteran_count=0,
                    newcomer_count=0,
                    quiet_veteran_count=0,
                    solo_cohort_size=0,
                    retention_reliable=False,
                    n_sessions_in_window=0,
                )
            )
            continue
        G = _build_graph(cb)
        graphs[club.club_id] = G
        rows.append(dict(club_id=club.club_id, **_club_metrics(G, cb, float(club.price_inr))))

    features = clubs_df.merge(pd.DataFrame(rows), on="club_id", how="left")
    return features, graphs
