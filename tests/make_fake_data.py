"""Skapar påhittad men realistisk data så att hela kedjan kan testas utan internet.
Används bara för test. Riktig data hämtas av src/fetch.py."""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(1)


def season_matches(code, season, teams, strength, refs):
    n = len(teams)
    rounds = []
    order = list(teams)
    for _ in range(n - 1):  # rundgång
        pairs = [(order[i], order[n - 1 - i]) for i in range(n // 2)]
        rounds.append(pairs)
        order = [order[0]] + [order[-1]] + order[1:-1]
    rounds += [[(b, a) for a, b in r] for r in rounds]
    start = pd.Timestamp(f"{season}-08-12")
    rows = []
    for k, r in enumerate(rounds):
        d = start + pd.Timedelta(days=7 * k + (21 if k > 18 else 0))
        for h, a in r:
            lh = np.exp(0.25 + strength[h] - strength[a] * 0.9)
            la = np.exp(0.0 + strength[a] - strength[h] * 0.9)
            p = np.array([lh / (lh + la) * 0.75, 0.25, la / (lh + la) * 0.75])
            p = p / p.sum()
            noise = rng.normal(0, 0.03, 3)
            q = np.clip(p + noise, 0.03, 0.95)
            q = q / q.sum()
            odds = 1 / (q * 1.05)
            hg, ag = rng.poisson(lh), rng.poisson(la)
            hst, ast = hg + rng.poisson(3), ag + rng.poisson(2.5)
            rows.append(dict(league=code, season=season, date=d, home=h, away=a, hg=hg, ag=ag,
                             hs=hst + rng.poisson(6), as_=ast + rng.poisson(5), hst=hst, ast=ast,
                             hc=rng.poisson(5.5), ac=rng.poisson(4.5), hy=rng.poisson(1.8),
                             ay=rng.poisson(2.1), hr=rng.binomial(1, .05), ar=rng.binomial(1, .06),
                             referee=rng.choice(refs), odds_h=odds[0], odds_d=odds[1], odds_a=odds[2],
                             close_h=odds[0] * rng.uniform(.95, 1.05), close_d=odds[1],
                             close_a=odds[2] * rng.uniform(.95, 1.05),
                             odds_o25=1.9, odds_u25=1.95))
    return rows


def main():
    rows = []
    for code, base in [("E0", ["Arsenal", "Tottenham", "Chelsea", "Man City", "Man United", "Liverpool", "Everton"]),
                       ("SP1", ["Real Madrid", "Barcelona", "Ath Madrid", "Sevilla", "Betis"])]:
        teams = base + [f"{code}_Lag{i}" for i in range(20 - len(base))]
        strength = {t: rng.normal(0, 0.35) for t in teams}
        refs = [f"Domare {i}" for i in range(12)]
        for s in range(2016, 2027):
            sm = season_matches(code, s, teams, strength, refs)
            for t in teams:
                strength[t] += rng.normal(0, 0.1)
            rows += sm
    df = pd.DataFrame(rows)
    today = pd.Timestamp(date.today())
    played = df[df.date < today]
    fut = df[(df.date >= today)].copy()
    fut = fut[fut.date < today + pd.Timedelta(days=14)]
    for c in ["hg", "ag", "hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar"]:
        fut[c] = np.nan
    (ROOT / "data").mkdir(exist_ok=True)
    played.to_csv(ROOT / "data/history.csv", index=False)
    fut.to_csv(ROOT / "data/fixtures.csv", index=False)
    pd.DataFrame({"Club": ["Arsenal", "Real Madrid", "Bayern"], "Country": ["ENG", "ESP", "GER"],
                  "Elo": [1950, 1980, 1990]}).to_csv(ROOT / "data/clubelo_ratings.csv", index=False)
    pd.DataFrame({"Date": [today + pd.Timedelta(days=3)], "Country": ["EUR"], "Home": ["Arsenal"],
                  "Away": ["Bayern"], "p_home": [0.42], "p_draw": [0.25], "p_away": [0.33]}
                 ).to_csv(ROOT / "data/clubelo_fixtures.csv", index=False)
    (ROOT / "data/injuries.json").write_text(json.dumps({"Arsenal": [{"player": "Testspelare", "type": "Missing Fixture", "reason": "Knee Injury"}]}))
    print(len(played), "spelade,", len(fut), "kommande")


if __name__ == "__main__":
    main()
