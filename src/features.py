"""Gör om matcher till 'faktorer' som AI:n kan lära sig av.

Viktigt: varje faktor räknas BARA med information som fanns före matchen.
Annars fuskar modellen i testerna och ser bättre ut än den är.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from config import DERBIES, ELO_HOME, ELO_K

DERBY_SET = {frozenset(d) for d in DERBIES}

# (platser till CL/uppflyttning, platser till Europa/playoff, antal som åker ur)
LEAGUE_LINES = {
    "E0": (4, 6, 3), "SP1": (4, 6, 3), "I1": (4, 6, 3), "D1": (4, 6, 2), "F1": (3, 5, 2),
    "N1": (2, 4, 2), "P1": (2, 4, 2), "E1": (2, 6, 3), "SWE": (1, 3, 2),
}


def implied(oh, od, oa):
    """Gör om odds till sannolikheter och tar bort spelbolagets marginal."""
    if not all(np.isfinite([oh, od, oa])) or min(oh, od, oa) <= 1:
        return (np.nan, np.nan, np.nan)
    p = np.array([1 / oh, 1 / od, 1 / oa])
    return tuple(p / p.sum())


def _mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


class TableState:
    def __init__(self):
        self.pts = defaultdict(int)
        self.gd = defaultdict(int)
        self.gf = defaultdict(int)
        self.played = defaultdict(int)
        self.teams: set[str] = set()

    def position(self, team):
        order = sorted(self.teams, key=lambda t: (-self.pts[t], -self.gd[t], -self.gf[t], t))
        return order.index(team) + 1, order

    def update(self, h, a, hg, ag):
        self.teams.update([h, a])
        self.played[h] += 1
        self.played[a] += 1
        self.gf[h] += hg
        self.gf[a] += ag
        self.gd[h] += hg - ag
        self.gd[a] += ag - hg
        if hg > ag:
            self.pts[h] += 3
        elif hg < ag:
            self.pts[a] += 3
        else:
            self.pts[h] += 1
            self.pts[a] += 1


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """matches = historik + kommande matcher (kommande har tomma resultat)."""
    m = matches.sort_values(["date", "league"]).reset_index(drop=True)

    # Antal lag per liga/säsong (för att veta hur många omgångar som är kvar)
    n_teams = (pd.concat([m[["league", "season", "home"]].rename(columns={"home": "t"}),
                          m[["league", "season", "away"]].rename(columns={"away": "t"})])
               .groupby(["league", "season"])["t"].nunique().to_dict())

    # Schema per lag (för "nästa match" och vila)
    sched = defaultdict(list)
    sched_pos = {}
    for i, r in m.iterrows():
        for t in (r.home, r.away):
            sched_pos[(t, i)] = len(sched[t])
            sched[t].append((r.date, i))

    elo: dict[str, float] = {}
    league_of: dict[str, str] = {}
    hist = defaultdict(lambda: deque(maxlen=12))           # senaste matcherna per lag
    venue_hist = defaultdict(lambda: deque(maxlen=6))      # (lag, 'H'/'A')
    mkt_hist = defaultdict(lambda: deque(maxlen=6))        # lagets egna vinstsannolikheter enl. odds
    h2h = defaultdict(lambda: deque(maxlen=6))
    tables: dict[tuple, TableState] = defaultdict(TableState)
    seasons_in_league = defaultdict(set)
    ref_cards = defaultdict(lambda: deque(maxlen=40))
    # Vad marknaden "brukar" ge en hemmavinst vid en viss Elo-skillnad
    bin_sum = defaultdict(float)
    bin_n = defaultdict(int)

    rows = []
    for i, r in m.iterrows():
        h, a, lg, ss = r.home, r.away, r.league, r.season
        played = pd.notna(r.hg) and pd.notna(r.ag)
        for t in (h, a):
            if t not in elo:
                # Nya lag (oftast nykomlingar) börjar nära ligans svagaste
                same = [elo[x] for x in elo if league_of.get(x) == lg]
                elo[t] = float(np.percentile(same, 15)) if len(same) > 5 else 1500.0
            league_of[t] = lg

        f = {"idx": i}
        eh, ea = elo[h], elo[a]
        f["elo_h"], f["elo_a"], f["elo_diff"] = eh, ea, eh + ELO_HOME - ea
        f["elo_p_home"] = 1 / (1 + 10 ** (-(f["elo_diff"]) / 400))

        # Odds -> sannolikheter
        ph, pd_, pa = implied(r.odds_h, r.odds_d, r.odds_a)
        f["mkt_h"], f["mkt_d"], f["mkt_a"] = ph, pd_, pa
        b = int(np.clip(f["elo_diff"] // 25, -24, 24))
        exp_h = bin_sum[(b, "h")] / bin_n[(b, "h")] if bin_n[(b, "h")] >= 30 else np.nan
        exp_a = bin_sum[(b, "a")] / bin_n[(b, "a")] if bin_n[(b, "a")] >= 30 else np.nan
        # Negativt = oddset är HÖGRE än vad det brukar vara för den här styrkeskillnaden
        f["odds_anom_h"] = ph - exp_h if np.isfinite(ph) else np.nan
        f["odds_anom_a"] = pa - exp_a if np.isfinite(pa) else np.nan
        f["team_mkt_drift_h"] = ph - _mean(mkt_hist[h]) if np.isfinite(ph) else np.nan
        f["team_mkt_drift_a"] = pa - _mean(mkt_hist[a]) if np.isfinite(pa) else np.nan
        f["fav_is_home"] = float(ph > pa) if np.isfinite(ph) else np.nan

        # Form
        for side, t, ven in (("h", h, "H"), ("a", a, "A")):
            hs = list(hist[t])
            last6 = hs[-6:]
            last3 = hs[-3:]
            f[f"{side}_n"] = len(hs)
            f[f"{side}_ppg6"] = _mean([x["pts"] for x in last6])
            f[f"{side}_ppg3"] = _mean([x["pts"] for x in last3])
            f[f"{side}_gf6"] = _mean([x["gf"] for x in last6])
            f[f"{side}_ga6"] = _mean([x["ga"] for x in last6])
            f[f"{side}_sotf6"] = _mean([x["stf"] for x in last6])
            f[f"{side}_sota6"] = _mean([x["sta"] for x in last6])
            f[f"{side}_cf6"] = _mean([x["cf"] for x in last6])
            f[f"{side}_ca6"] = _mean([x["ca"] for x in last6])
            f[f"{side}_cards6"] = _mean([x["cards"] for x in last6])
            f[f"{side}_oppcards6"] = _mean([x["ocards"] for x in last6])
            # Tur i avsluten: fler mål än skotten på mål motiverar -> brukar svalna
            f[f"{side}_finish_luck"] = _mean([x["gf"] - 0.31 * x["stf"] for x in hs[-8:]])
            f[f"{side}_def_luck"] = _mean([0.31 * x["sta"] - x["ga"] for x in hs[-8:]])
            # Resultat mot förväntan enligt odds (lag som "överpresterar" mot marknaden)
            f[f"{side}_vs_mkt8"] = _mean([x["pts"] - x["xpts"] for x in hs[-8:]])
            vh = list(venue_hist[(t, ven)])
            f[f"{side}_venue_ppg"] = _mean([x["pts"] for x in vh])
            streak = 0
            if hs and hs[-1]["pts"] != 1:
                sign = 1 if hs[-1]["pts"] == 3 else -1
                for x in reversed(hs):
                    if x["pts"] != hs[-1]["pts"]:
                        break
                    streak += sign
            f[f"{side}_streak"] = streak
            unbeaten = 0
            for x in reversed(hs):
                if x["pts"] == 0:
                    break
                unbeaten += 1
            f[f"{side}_unbeaten"] = unbeaten

            # Vila, trötthet och nästa match
            dates = sched[t]
            pos = sched_pos[(t, i)]
            prev_d = dates[pos - 1][0] if pos > 0 else None
            next_d, next_j = dates[pos + 1] if pos + 1 < len(dates) else (None, None)
            f[f"{side}_rest"] = (r.date - prev_d).days if prev_d is not None else np.nan
            f[f"{side}_games14"] = sum(1 for d, _ in dates[max(0, pos - 6):pos] if (r.date - d).days <= 14)
            f[f"{side}_days_next"] = (next_d - r.date).days if next_d is not None else np.nan
            if next_j is not None:
                nr = m.loc[next_j]
                opp = nr.away if nr.home == t else nr.home
                f[f"{side}_next_opp_elo"] = elo.get(opp, np.nan) - elo[t]
            else:
                f[f"{side}_next_opp_elo"] = np.nan

            # Tabell och motivation
            tb = tables[(lg, ss)]
            tb.teams.update([h, a])
            n = max(n_teams.get((lg, ss), 20), len(tb.teams))
            total_games = 2 * (n - 1)
            pl = tb.played[t]
            left = max(total_games - pl, 0)
            top, eur, rel = LEAGUE_LINES.get(lg, (4, 6, 3))
            posn, order = tb.position(t)
            pts = tb.pts[t]

            def pts_at(p):
                return tb.pts[order[p - 1]] if len(order) >= p else 0

            f[f"{side}_pos"] = posn
            f[f"{side}_pts"] = pts
            f[f"{side}_left"] = left
            f[f"{side}_season_frac"] = pl / total_games if total_games else np.nan
            f[f"{side}_gap_top"] = pts_at(1) - pts if posn > 1 else pts - pts_at(2)
            f[f"{side}_gap_cl"] = pts - pts_at(top + 1) if posn <= top else pts - pts_at(top)
            f[f"{side}_gap_eur"] = pts - pts_at(eur + 1) if posn <= eur else pts - pts_at(eur)
            safe_line = n - rel  # sista säkra plats
            f[f"{side}_gap_drop"] = pts - pts_at(safe_line + 1) if posn <= safe_line else pts - pts_at(safe_line)
            reach = 2.0 * left  # realistiskt antal poäng man kan ta in
            title = posn <= 3 and (pts_at(1) - pts) <= reach and pl >= 3
            europe = (posn <= eur and f[f"{side}_gap_eur"] <= reach) or (posn > eur and -f[f"{side}_gap_eur"] <= reach)
            drop = f[f"{side}_gap_drop"] <= reach
            f[f"{side}_mot_title"] = float(title)
            f[f"{side}_mot_europe"] = float(europe)
            f[f"{side}_mot_drop"] = float(drop)
            f[f"{side}_nothing"] = float(left <= 8 and not title and not europe and not drop)
            f[f"{side}_promoted"] = float(len(seasons_in_league[(t, lg)]) == 0 or
                                          (ss - 1) not in seasons_in_league[(t, lg)])

        f["derby"] = float(frozenset((h, a)) in DERBY_SET)
        hh = list(h2h[frozenset((h, a))])
        f["h2h_home_pts"] = _mean([x[1] if x[0] == h else x[2] for x in hh])
        f["h2h_goals"] = _mean([x[3] for x in hh])
        ref = r.referee if isinstance(r.referee, str) and r.referee not in ("nan", "None", "") else None
        f["ref_cards"] = _mean(ref_cards[ref]) if ref else np.nan
        f["ref_n"] = len(ref_cards[ref]) if ref else 0
        f["month"] = r.date.month
        f["weekday"] = r.date.weekday()
        rows.append(f)

        if not played:
            continue

        # ---------- Uppdatera tillståndet EFTER matchen ----------
        hg, ag = int(r.hg), int(r.ag)
        res = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        exp = 1 / (1 + 10 ** (-(eh + ELO_HOME - ea) / 400))
        mult = np.log(abs(hg - ag) + 1) + 1 if hg != ag else 1
        delta = ELO_K * mult * (res - exp)
        elo[h] += delta
        elo[a] -= delta
        if np.isfinite(ph):
            bin_sum[(b, "h")] += ph
            bin_n[(b, "h")] += 1
            bin_sum[(b, "a")] += pa
            bin_n[(b, "a")] += 1
            mkt_hist[h].append(ph)
            mkt_hist[a].append(pa)
        hp = 3 if hg > ag else 1 if hg == ag else 0
        apnt = 3 if ag > hg else 1 if hg == ag else 0
        xph = 3 * ph + pd_ if np.isfinite(ph) else np.nan
        xpa = 3 * pa + pd_ if np.isfinite(pa) else np.nan
        hyc = (r.hy if pd.notna(r.hy) else np.nan) + (r.hr if pd.notna(r.hr) else 0)
        ayc = (r.ay if pd.notna(r.ay) else np.nan) + (r.ar if pd.notna(r.ar) else 0)
        hist[h].append(dict(pts=hp, gf=hg, ga=ag, stf=r.hst, sta=r.ast, cf=r.hc, ca=r.ac,
                            cards=hyc, ocards=ayc, xpts=xph))
        hist[a].append(dict(pts=apnt, gf=ag, ga=hg, stf=r.ast, sta=r.hst, cf=r.ac, ca=r.hc,
                            cards=ayc, ocards=hyc, xpts=xpa))
        venue_hist[(h, "H")].append(dict(pts=hp))
        venue_hist[(a, "A")].append(dict(pts=apnt))
        h2h[frozenset((h, a))].append((h, hp, apnt, hg + ag))
        tables[(lg, ss)].update(h, a, hg, ag)
        seasons_in_league[(h, lg)].add(ss)
        seasons_in_league[(a, lg)].add(ss)
        if ref and np.isfinite(hyc + ayc):
            ref_cards[ref].append(hyc + ayc)

    feats = pd.DataFrame(rows).set_index("idx")
    out = pd.concat([m, feats], axis=1)
    # Mål att förutsäga
    out["result"] = np.select([out.hg > out.ag, out.hg == out.ag, out.hg < out.ag], [0, 1, 2], default=-1)
    out.loc[out.hg.isna(), "result"] = -1
    out["goals"] = out.hg + out.ag
    out["corners"] = out.hc + out.ac
    out["cards"] = out.hy.fillna(np.nan) + out.ay + out.hr.fillna(0) + out.ar.fillna(0)
    return out


FEATURES = [c for c in [
    "elo_h", "elo_a", "elo_diff", "elo_p_home", "mkt_h", "mkt_d", "mkt_a",
    "odds_anom_h", "odds_anom_a", "team_mkt_drift_h", "team_mkt_drift_a", "fav_is_home",
    "derby", "h2h_home_pts", "h2h_goals", "ref_cards", "month", "weekday",
] + [f"{s}_{k}" for s in ("h", "a") for k in (
    "ppg6", "ppg3", "gf6", "ga6", "sotf6", "sota6", "cf6", "ca6", "cards6", "oppcards6",
    "finish_luck", "def_luck", "vs_mkt8", "venue_ppg", "streak", "unbeaten", "rest", "games14",
    "days_next", "next_opp_elo", "pos", "gap_top", "gap_cl", "gap_eur", "gap_drop", "left",
    "season_frac", "mot_title", "mot_europe", "mot_drop", "nothing", "promoted")]]
