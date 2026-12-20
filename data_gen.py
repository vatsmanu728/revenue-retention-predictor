"""Deterministic synthetic data for the Misfits Revenue & Retention Predictor.

Generates 240 clubs (42 featured for the Gurugram executive view) and ~6,000 users over
a 90-day window, as session-by-session booking rows across three behavioural archetypes:

* off_platform_defection (~30%): a group of 7-9 friends joins together and co-attends
  session_num 1-4 (days_ago 38..17); after Session 4 they stop booking (the "WhatsApp group
  bypass"), so attendance collapses over the last 14 days.
* newcomer_exclusion (~30%): a tight core of veterans keeps coming (>80% repeat) but <15% of
  solo first-timers return for Session 2 ("closed-clique exclusion").
* healthy_integrated (~40%): veterans and newcomers mix; >60% solo Day-14 retention.

Clubs are simulated with a 16-session burn-in BEFORE the 90-day window (those sessions are
not emitted), so clubs are in steady state at day 90 instead of ramping up from empty.
``session_num`` is therefore a lifetime count: users new to a club inside the window start at 1.

Ground-truth labels come from latent behavioural parameters + Gaussian noise + a random flip
rate, so they are noisy proxies, not a deterministic function of the archetype. Archetype,
latent and label columns are never used as model features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HUBS = ["Galleria / DLF Phase 4", "DLF Phase 3", "Sector 29", "Golf Course Road"]

# category -> (min price, max price) in INR per session
CATEGORIES = {
    "Board Games": (150, 300),
    "Badminton": (250, 450),
    "Football": (300, 500),
    "Book Club": (150, 250),
    "Social Deduction": (200, 350),
}

N_CLUBS = 240
# One weekly session per club: 13 sessions inside the window (days_ago 87, 80, ... 3).
EVENT_DAYS_AGO = list(range(87, 0, -7))
N_WINDOW_EVENTS = len(EVENT_DAYS_AGO)
PRE_EVENTS = 16  # burn-in sessions before the window (not emitted)
EXIT_HAZARD = 0.12  # per-session chance a returning newcomer permanently leaves the club
CLIQUE_START_WINDOW_EVENT = 7  # defection group's Session 1 = window event 7 (days_ago 38)

ARCHETYPE_COUNTS = {
    "off_platform_defection": 72,  # 30%
    "newcomer_exclusion": 72,  # 30%
    "healthy_integrated": 96,  # 40%
}
FEATURED_PER_ARCHETYPE = {
    "off_platform_defection": 13,
    "newcomer_exclusion": 13,
    "healthy_integrated": 16,
}  # = 42 featured clubs

_PARAMS = {
    # defect: latent defection strength, ret: latent newcomer return rate,
    # core: always-on regulars, rate: newcomers per session, cont: returning-newcomer attendance prob.
    "off_platform_defection": dict(defect=(0.80, 0.97), ret=(0.45, 0.65), core=(2, 3), rate=0.8, cont=0.40),
    "newcomer_exclusion": dict(defect=(0.00, 0.25), ret=(0.04, 0.14), core=(6, 9), rate=1.2, cont=0.45),
    "healthy_integrated": dict(defect=(0.00, 0.25), ret=(0.62, 0.85), core=(4, 6), rate=1.1, cont=0.70),
}

LABEL_NOISE_FLIP_PROB = 0.08

FIRST_NAMES = [
    "Aarav", "Vihaan", "Aditya", "Arjun", "Rohan", "Kabir", "Ishaan", "Karan", "Rahul", "Siddharth",
    "Ananya", "Diya", "Isha", "Kavya", "Meera", "Naina", "Priya", "Riya", "Saanvi", "Tara",
    "Neha", "Aisha", "Nikhil", "Varun", "Mihir", "Zoya", "Aryan", "Sneha", "Yash", "Pooja",
]
LAST_INITIALS = list("ABCDGJKMNPRSTV")


def _simulate_club(rng: np.random.Generator, archetype: str, defect: float, ret: float, p: dict):
    """Simulate one club; returns users with the full-timeline event indices they attended."""
    n_total = PRE_EVENTS + N_WINDOW_EVENTS
    is_defect_club = archetype == "off_platform_defection"
    users: list[dict] = []

    def days_ago(t: int):
        return EVENT_DAYS_AGO[t - PRE_EVENTS] if t >= PRE_EVENTS else None

    # --- Core regulars: attend steadily across burn-in + window --------------------------
    for _ in range(int(rng.integers(p["core"][0], p["core"][1] + 1))):
        base_p = float(rng.uniform(0.82, 0.95))
        events = []
        for t in range(n_total):
            d = days_ago(t)
            prob = base_p
            if not is_defect_club and d is not None and d <= 14:
                prob = base_p * (1.0 - defect)  # mild late-window softness in normal clubs
            if rng.random() < prob:
                events.append(t)
        users.append(dict(role="core_regular", arrival="group", events=events))

    # --- Off-platform defection group: joins together, 4 tight sessions, then leaves ------
    if is_defect_club:
        t0 = PRE_EVENTS + CLIQUE_START_WINDOW_EVENT
        for _ in range(int(rng.integers(7, 10))):
            base_p = float(rng.uniform(0.82, 0.95))
            events = []
            for t in range(t0, n_total):
                prob = 0.97 if len(events) < 4 else base_p * (1.0 - defect)
                if rng.random() < prob:
                    events.append(t)
            users.append(dict(role="clique_member", arrival="group", events=events))

    # --- Newcomers: arrive every session (burn-in included), may return, may churn out ----
    for t in range(n_total):
        for _ in range(int(rng.poisson(p["rate"]))):
            solo = rng.random() < 0.88
            ret_eff = ret if solo else min(0.95, ret + 0.20)
            events = [t]
            if rng.random() < ret_eff:  # returns within 14 days (next or next-but-one session)
                nxt = t + (1 if rng.random() < 0.7 else 2)
                if nxt < n_total:
                    events.append(nxt)
                    for t2 in range(nxt + 1, n_total):
                        if rng.random() < EXIT_HAZARD:
                            break
                        if rng.random() < p["cont"]:
                            events.append(t2)
            users.append(dict(role="newcomer", arrival="solo" if solo else "group", events=events))
    return users


def generate_misfits_data(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (clubs_df, bookings_df, users_df). Fully deterministic for a given seed."""
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    archetypes = np.array([a for a, n in ARCHETYPE_COUNTS.items() for _ in range(n)])
    rng.shuffle(archetypes)
    hubs = np.array([HUBS[i % len(HUBS)] for i in range(N_CLUBS)])
    rng.shuffle(hubs)

    club_rows, booking_rows, user_rows = [], [], []
    booking_id, user_counter = 0, 0

    for i in range(N_CLUBS):
        club_id = f"C{i + 1:03d}"
        arch = str(archetypes[i])
        p = _PARAMS[arch]
        category = str(rng.choice(list(CATEGORIES)))
        lo, hi = CATEGORIES[category]
        price = int(np.clip(round(rng.uniform(lo, hi) / 50) * 50, 150, 500))
        defect = float(rng.uniform(*p["defect"]))
        ret = float(rng.uniform(*p["ret"]))

        # Ground-truth labels from latent parameters + noise + random flips
        label_def = int(defect + rng.normal(0, 0.10) > 0.50)
        label_new = int(ret + rng.normal(0, 0.05) < 0.30)
        if rng.random() < LABEL_NOISE_FLIP_PROB:
            label_def ^= 1
        if rng.random() < LABEL_NOISE_FLIP_PROB:
            label_new ^= 1

        club_rows.append(
            dict(
                club_id=club_id,
                club_name=f"{category} · {hubs[i].split(' / ')[0]} #{i + 1}",
                hub=str(hubs[i]),
                category=category,
                price_inr=price,
                archetype=arch,
                is_featured_gurugram=False,  # set below (curated showcase)
                latent_defection_strength=round(defect, 4),
                latent_newcomer_return_rate=round(ret, 4),
                label_off_platform_defection=label_def,
                label_newcomer_churn=label_new,
            )
        )

        for u in _simulate_club(rng, arch, defect, ret, p):
            window = [(n, t) for n, t in enumerate(u["events"], start=1) if t >= PRE_EVENTS]
            if not window:
                continue  # never attended inside the 90-day window
            user_counter += 1
            user_id = f"U{user_counter:05d}"
            for n, t in window:
                booking_id += 1
                booking_rows.append(
                    (
                        f"B{booking_id:06d}",
                        club_id,
                        user_id,
                        n,  # lifetime session number at this club
                        EVENT_DAYS_AGO[t - PRE_EVENTS],
                        price,
                        bool(n == 1 and u["arrival"] == "solo"),
                    )
                )
            user_rows.append(
                dict(
                    user_id=user_id,
                    club_id=club_id,
                    hub=str(hubs[i]),
                    role=u["role"],
                    arrival_type=u["arrival"],
                    sessions_before_window=window[0][0] - 1,
                    window_sessions=len(window),
                    first_window_days_ago=EVENT_DAYS_AGO[window[0][1] - PRE_EVENTS],
                )
            )

    clubs_df = pd.DataFrame(club_rows)

    # Executive showcase: 42 featured clubs per the archetype mix (13/13/16), drawn from clubs whose
    # ground-truth labels are unambiguous, so the CEO/CTO demo shows clear-cut cases. (Display
    # selection only: all 240 clubs are still used to train and evaluate the models.)
    clean = {
        "off_platform_defection": (clubs_df.label_off_platform_defection == 1),
        "newcomer_exclusion": (clubs_df.label_newcomer_churn == 1),
        "healthy_integrated": (clubs_df.label_off_platform_defection == 0) & (clubs_df.label_newcomer_churn == 0),
    }
    for arch, k in FEATURED_PER_ARCHETYPE.items():
        idx = np.where((clubs_df.archetype == arch) & clean[arch])[0]
        clubs_df.loc[rng.choice(idx, size=k, replace=False), "is_featured_gurugram"] = True
    bookings_df = pd.DataFrame(
        booking_rows,
        columns=["booking_id", "club_id", "user_id", "session_num", "days_ago", "price_inr", "is_solo_newcomer"],
    )
    users_df = pd.DataFrame(user_rows)

    # Mock member profiles for hover cards (separate RNG: does not disturb the data above)
    prof_rng = np.random.default_rng(seed + 1000)
    n_users = len(users_df)
    users_df["name"] = [
        f"{a} {b}." for a, b in zip(prof_rng.choice(FIRST_NAMES, n_users), prof_rng.choice(LAST_INITIALS, n_users))
    ]
    users_df["age"] = prof_rng.integers(21, 39, size=n_users)
    users_df["lifetime_sessions"] = users_df["sessions_before_window"] + users_df["window_sessions"]
    return clubs_df, bookings_df, users_df


if __name__ == "__main__":
    c, b, u = generate_misfits_data()
    print(f"clubs={len(c)} featured={int(c.is_featured_gurugram.sum())} users={len(u)} bookings={len(b)}")
