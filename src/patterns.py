"""Mönsterjägaren. Letar efter 'luckor' där oddsen brukar ha fel.

Den största fällan i betting: man hittar ett mönster som bara var slump.
Därför testas varje mönster i två steg:
  1. Hitta  : på de äldre säsongerna (ca 60 %).
  2. Bevisa : på de nyare säsongerna som mönstret aldrig sett (ca 40 %).
Ett mönster räknas bara som riktigt om det håller i BÅDA.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def fav_view(df: pd.DataFrame) -> pd.DataFrame:
    """Vänd varje match så att vi ser den från favoritens håll."""
    d = df[(df.result >= 0) & df.mkt_h.notna()].copy()
    home_fav = d.mkt_h >= d.mkt_a
    v = pd.DataFrame(index=d.index)
    v["league"], v["season"] = d.league, d.season
    v["fav"] = np.where(home_fav, d.home, d.away)
    v["dog"] = np.where(home_fav, d.away, d.home)
    v["fav_home"] = home_fav.astype(float)
    v["fav_p"] = np.where(home_fav, d.mkt_h, d.mkt_a)
    v["draw_p"] = d.mkt_d
    v["dog_p"] = np.where(home_fav, d.mkt_a, d.mkt_h)
    v["fav_odds"] = np.where(home_fav, d.odds_h, d.odds_a)
    v["draw_odds"] = d.odds_d
    v["dog_odds"] = np.where(home_fav, d.odds_a, d.odds_h)
    # Ungefärligt odds på "favoriten vinner inte" (X2/1X). Spelbolagens riktiga dubbelchans kan avvika lite.
    v["notfav_odds"] = 1 / (1 / v.draw_odds + 1 / v.dog_odds) * 0.97
    v["fav_won"] = np.where(home_fav, d.result == 0, d.result == 2)
    v["draw"] = d.result == 1
    v["dog_won"] = np.where(home_fav, d.result == 2, d.result == 0)
    v["notfav"] = ~v.fav_won
    v["elo_gap"] = np.where(home_fav, d.elo_diff, -d.elo_diff)
    v["fav_anom"] = np.where(home_fav, d.odds_anom_h, d.odds_anom_a)
    v["fav_drift"] = np.where(home_fav, d.team_mkt_drift_h, d.team_mkt_drift_a)
    for k in ("pos", "nothing", "mot_drop", "mot_title", "mot_europe", "streak", "finish_luck", "def_luck",
              "rest", "days_next", "next_opp_elo", "games14", "promoted", "vs_mkt8", "season_frac", "ppg3"):
        v[f"fav_{k}"] = np.where(home_fav, d[f"h_{k}"], d[f"a_{k}"])
        v[f"dog_{k}"] = np.where(home_fav, d[f"a_{k}"], d[f"h_{k}"])
    v["derby"] = d.derby
    v["goals"], v["odds_o25"], v["odds_u25"] = d.goals, d.odds_o25, d.odds_u25
    v["over25"] = d.goals > 2.5
    v["ref_cards"], v["cards"] = d.ref_cards, d.cards
    return v


BETS = {
    "fav_won": ("Favoriten vinner", "fav_odds", "fav_p"),
    "draw": ("Oavgjort", "draw_odds", "draw_p"),
    "dog_won": ("Skrällen vinner", "dog_odds", "dog_p"),
    "notfav": ("Favoriten vinner inte (X2/1X, ungefärligt odds)", "notfav_odds", None),
    "over25": ("Över 2,5 mål", "odds_o25", None),
}

# Färdiga teorier att testa. Lägg gärna till egna!
HYPOTHESES = {
    "Din teori: topplag mot mycket sämre lag, men favoritens odds är högre än vanligt":
        lambda v: (v.elo_gap > 150) & (v.fav_pos <= 4) & (v.fav_anom < -0.05),
    "Kontroll: topplag mot mycket sämre lag, odds som vanligt":
        lambda v: (v.elo_gap > 150) & (v.fav_pos <= 4) & (v.fav_anom.abs() <= 0.03),
    "Stor favorit vars odds har stigit jämfört med lagets senaste matcher":
        lambda v: (v.fav_p > 0.55) & (v.fav_drift < -0.12),
    "Favorit med tuff match inom 3 dagar (risk för rotation)":
        lambda v: (v.fav_days_next <= 3) & (v.fav_next_opp_elo > 0),
    "Favorit har inget att spela för, skrällen kämpar mot nedflyttning":
        lambda v: (v.fav_nothing == 1) & (v.dog_mot_drop == 1),
    "Favorit borta i derby":
        lambda v: (v.derby == 1) & (v.fav_home == 0),
    "Favorit i derby":
        lambda v: v.derby == 1,
    "Favorit på 5+ raka vinster (kan vara överskattad)":
        lambda v: v.fav_streak >= 5,
    "Favorit som gjort många fler mål än skotten motiverar (tur)":
        lambda v: v.fav_finish_luck > 0.6,
    "Skrällen har haft otur i avsluten senaste matcherna":
        lambda v: v.dog_finish_luck < -0.6,
    "Favorit trött (3+ matcher på 14 dagar) mot utvilad skräll":
        lambda v: (v.fav_games14 >= 3) & (v.dog_rest >= 6),
    "Nykomling hemma som skräll tidigt på säsongen":
        lambda v: (v.dog_promoted == 1) & (v.fav_home == 0) & (v.fav_season_frac < 0.3),
    "Skräll i nedflyttningsstrid, sista tredjedelen av säsongen":
        lambda v: (v.dog_mot_drop == 1) & (v.dog_season_frac > 0.66),
    "Båda lagen har inget att spela för":
        lambda v: (v.fav_nothing == 1) & (v.dog_nothing == 1),
    "Favorit som presterat sämre än oddsen förutsagt (8 matcher)":
        lambda v: v.fav_vs_mkt8 < -0.6,
    "Favorit som presterat bättre än oddsen förutsagt (8 matcher)":
        lambda v: v.fav_vs_mkt8 > 0.6,
}

ORDER = ["Håller i test", "Lovande men osäkert", "Höll inte i test", "För lite data"]


def _stats(sub: pd.DataFrame, outcome: str):
    _, odds_col, p_col = BETS[outcome]
    s = sub[sub[odds_col].notna() & (sub[odds_col] > 1)]
    n = len(s)
    if n == 0:
        return None
    hits = int(s[outcome].sum())
    expected = float(s[p_col].mean()) if p_col else float((1 / s[odds_col]).mean())
    roi = float(np.where(s[outcome], s[odds_col] - 1, -1).mean())
    p = binomtest(hits, n, min(max(expected, 1e-4), 0.9999)).pvalue
    return {"n": n, "hit": hits / n, "expected": expected, "roi": roi, "p": float(p)}


def _evaluate(name, cond, v, disc_mask, outcomes=None):
    res = []
    try:
        mask = cond(v).fillna(False).astype(bool)
    except Exception:
        return res
    for o in outcomes or BETS:
        a = _stats(v[mask & disc_mask], o)
        b = _stats(v[mask & ~disc_mask], o)
        if not a or a["n"] < 30:
            continue
        if not b or b["n"] < 30:
            verdict = "För lite data"
        elif a["roi"] > 0 and b["roi"] > 0 and b["hit"] > b["expected"] and b["p"] < 0.2 and b["n"] >= 50:
            verdict = "Håller i test"
        elif a["roi"] > 0 and b["roi"] > 0:
            verdict = "Lovande men osäkert"
        else:
            verdict = "Höll inte i test"
        res.append({"pattern": name, "bet": BETS[o][0], "found": a, "test": b, "verdict": verdict})
    return res


def run(df: pd.DataFrame) -> dict:
    v = fav_view(df)
    if v.empty:
        return {}
    seasons = sorted(v.season.unique())
    cut = seasons[int(len(seasons) * 0.6)] if len(seasons) > 2 else seasons[-1]
    disc = v.season < cut

    hyp = []
    for name, cond in HYPOTHESES.items():
        hyp += _evaluate(name, cond, v, disc)

    # Automatisk sökning: varje faktor delas i fem lika stora grupper, och kombinationer av två flaggor
    auto = []
    numeric = ["elo_gap", "fav_anom", "fav_drift", "fav_p", "fav_streak", "fav_finish_luck", "dog_finish_luck",
               "fav_rest", "dog_rest", "fav_days_next", "fav_vs_mkt8", "dog_vs_mkt8", "fav_ppg3", "dog_ppg3",
               "fav_season_frac", "fav_pos", "dog_pos"]
    for col in numeric:
        x = v[col]
        if x.notna().sum() < 500:
            continue
        qs = np.unique(np.nanquantile(x[disc], [0, .2, .4, .6, .8, 1]))
        for lo, hi in zip(qs[:-1], qs[1:]):
            name = f"{col} mellan {lo:.2f} och {hi:.2f}"
            auto += _evaluate(name, lambda d, c=col, l=lo, h=hi: d[c].between(l, h), v, disc,
                              ["fav_won", "draw", "dog_won"])
    flags = {"derby": v.derby == 1, "fav borta": v.fav_home == 0, "fav inget att spela för": v.fav_nothing == 1,
             "skräll i bottenstrid": v.dog_mot_drop == 1, "fav i titelstrid": v.fav_mot_title == 1,
             "fav match inom 3 dgr": v.fav_days_next <= 3, "skräll nykomling": v.dog_promoted == 1,
             "fav odds högre än vanligt": v.fav_anom < -0.04, "fav odds lägre än vanligt": v.fav_anom > 0.04}
    for (n1, m1), (n2, m2) in itertools.combinations(flags.items(), 2):
        auto += _evaluate(f"{n1} + {n2}", lambda d, a=m1, b=m2: a & b, v, disc,
                          ["fav_won", "draw", "dog_won", "notfav"])

    # Många mönster testas -> några ser bra ut av ren slump. Därför hårt krav (p < 0.01) när de hittas.
    promising = [r for r in auto if r["found"]["roi"] > 0.05 and r["found"]["p"] < 0.01 and r["found"]["n"] >= 100]
    promising.sort(key=lambda r: (ORDER.index(r["verdict"]), -((r["test"] or {}).get("roi", -9))))

    # Domare och kort (ingen kortodds i datan, så vi jämför med snittet)
    refs = []
    rc = df[(df.result >= 0) & df.referee.notna() & df.cards.notna()]
    if len(rc):
        avg = rc.cards.mean()
        g = rc.groupby("referee").cards.agg(["mean", "count"])
        g = g[g["count"] >= 40].sort_values("mean", ascending=False)
        refs = [{"referee": k, "cards": round(float(r["mean"]), 2), "matches": int(r["count"]),
                 "vs_avg": round(float(r["mean"] - avg), 2)} for k, r in g.iterrows()]

    return {
        "split_season": int(cut),
        "seasons": [int(seasons[0]), int(seasons[-1])],
        "hypotheses": hyp,
        "auto": promising[:60],
        "auto_tested": len(auto),
        "auto_promising": len(promising),
        "auto_holding": sum(r["verdict"] == "Håller i test" for r in promising),
        "referees_most": refs[:15],
        "referees_least": refs[-10:][::-1],
    }
