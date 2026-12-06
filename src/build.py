"""Kör allt: data -> faktorer -> träning/test -> mönster -> JSON till mobilsidan.

    python src/fetch.py   # hämtar data (behövs internet)
    python src/build.py   # tränar och bygger docs/data/*.json
"""
from __future__ import annotations

import difflib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import EXTRA_LEAGUES, MAIN_LEAGUES, OUT, ROOT, VALUE_EDGE
from features import build_features
import model as M
import patterns as P

DATA = ROOT / "data"
LEAGUE_NAMES = {**MAIN_LEAGUES, **EXTRA_LEAGUES}
ALIASES = {
    "Atletico": "Ath Madrid", "Bilbao": "Ath Bilbao", "Bayern": "Bayern Munich", "Gladbach": "M'gladbach",
    "Sporting": "Sp Lisbon", "PSV": "PSV Eindhoven", "Koeln": "FC Koln", "Frankfurt": "Ein Frankfurt",
    "Malmoe": "Malmo FF", "Goeteborg": "IFK Goteborg", "Djurgaarden": "Djurgarden", "Haecken": "Hacken",
    "Forest": "Nott'm Forest", "Sociedad": "Sociedad", "Celta": "Celta", "Paris SG": "Paris SG",
    "Leverkusen": "Leverkusen", "Mainz": "Mainz", "Stuttgart": "Stuttgart", "Norrkoeping": "Norrkoping",
    "Elfsborg": "Elfsborg", "Feyenoord": "Feyenoord", "Benfica": "Benfica", "Porto": "Porto",
}


def _f(x, nd=3):
    try:
        x = float(x)
        return None if not np.isfinite(x) else round(x, nd)
    except (TypeError, ValueError):
        return None


def name_matcher(known: list[str]):
    cache = {}

    def match(name: str):
        if name in cache:
            return cache[name]
        res = None
        if name in known:
            res = name
        elif name in ALIASES and ALIASES[name] in known:
            res = ALIASES[name]
        else:
            c = difflib.get_close_matches(name, known, n=1, cutoff=0.8)
            res = c[0] if c else None
        cache[name] = res
        return res
    return match


def form_strings(hist: pd.DataFrame) -> dict:
    out = {}
    for t in pd.unique(pd.concat([hist.home, hist.away])):
        g = hist[(hist.home == t) | (hist.away == t)].tail(5)
        s = ""
        for _, r in g.iterrows():
            gf, ga = (r.hg, r.ag) if r.home == t else (r.ag, r.hg)
            s += "V" if gf > ga else "O" if gf == ga else "F"
        out[t] = s
    return out


def insights(r, inj, cup_near, ref_avg) -> list[str]:
    """Små detaljer som de flesta missar, i klartext."""
    tips = []
    home_fav = r.mkt_h >= r.mkt_a if pd.notna(r.mkt_h) else r.elo_diff > 0
    fav, dog = (r.home, r.away) if home_fav else (r.away, r.home)
    fs, ds = ("h", "a") if home_fav else ("a", "h")
    anom = r[f"odds_anom_{fs}"]
    gap = r.elo_diff if home_fav else -r.elo_diff
    if pd.notna(anom) and anom < -0.05 and gap > 100:
        tips.append(f"⚠️ Oddset på {fav} är högre än det brukar vara vid den här styrkeskillnaden "
                    f"({anom*100:+.0f} %-enheter). Marknaden kan veta något: skador, rotation eller dålig form.")
    if pd.notna(anom) and anom > 0.06:
        tips.append(f"Oddset på {fav} är lägre än vanligt – mycket pengar på favoriten.")
    if r.derby == 1:
        tips.append("🔥 Derby – formen betyder mindre och det blir ofta fler kort.")
    for s, t in (("h", r.home), ("a", r.away)):
        if r[f"{s}_mot_title"] == 1 and r[f"{s}_left"] <= 12:
            tips.append(f"🏆 {t} är med i titelstriden ({int(r[f'{s}_left'])} omgångar kvar).")
        if r[f"{s}_mot_drop"] == 1 and r[f"{s}_season_frac"] > 0.5:
            tips.append(f"🆘 {t} kämpar mot nedflyttning – brukar ge extra energi.")
        if r[f"{s}_nothing"] == 1:
            tips.append(f"😴 {t} har inget kvar att spela för i tabellen.")
        if pd.notna(r[f"{s}_days_next"]) and r[f"{s}_days_next"] <= 3 and r[f"{s}_next_opp_elo"] > 0:
            tips.append(f"🔄 {t} spelar igen om {int(r[f'{s}_days_next'])} dagar mot ett starkare lag – risk för rotation.")
        if t in cup_near:
            tips.append(f"🌍 {t} har {cup_near[t]} – risk för vila av nyckelspelare.")
        if pd.notna(r[f"{s}_finish_luck"]) and r[f"{s}_finish_luck"] > 0.6:
            tips.append(f"🍀 {t} har gjort fler mål än skotten motiverar – sådant brukar svalna.")
        if pd.notna(r[f"{s}_finish_luck"]) and r[f"{s}_finish_luck"] < -0.6:
            tips.append(f"📈 {t} har haft otur i avsluten – kan vända.")
        if pd.notna(r[f"{s}_rest"]) and r[f"{s}_rest"] <= 3:
            tips.append(f"🥵 {t} har bara {int(r[f'{s}_rest'])} dagars vila.")
        if r[f"{s}_streak"] >= 5:
            tips.append(f"📈 {t} har vunnit {int(r[f'{s}_streak'])} raka.")
        if r[f"{s}_streak"] <= -4:
            tips.append(f"📉 {t} har förlorat {int(-r[f'{s}_streak'])} raka.")
        if r[f"{s}_promoted"] == 1 and r[f"{s}_season_frac"] < 0.3:
            tips.append(f"🆕 {t} är nykomling.")
        miss = inj.get(t) or []
        if miss:
            tips.append(f"🚑 {t} saknar {len(miss)} spelare: " + ", ".join(m["player"] for m in miss[:5]))
    if pd.notna(r.ref_cards) and r.ref_n >= 20 and ref_avg:
        if r.ref_cards > ref_avg + 0.8:
            tips.append(f"🟨 Domaren {r.referee} delar ut många kort ({r.ref_cards:.1f}/match, snitt {ref_avg:.1f}).")
        elif r.ref_cards < ref_avg - 0.8:
            tips.append(f"🟩 Domaren {r.referee} delar ut få kort ({r.ref_cards:.1f}/match).")
    return tips


def main():
    hist = pd.read_csv(DATA / "history.csv", parse_dates=["date"])
    fx = pd.read_csv(DATA / "fixtures.csv", parse_dates=["date"]) if (DATA / "fixtures.csv").exists() else pd.DataFrame()
    inj = json.loads((DATA / "injuries.json").read_text()) if (DATA / "injuries.json").exists() else {}
    cupfx = pd.DataFrame()
    if (DATA / "clubelo_fixtures.csv").exists():
        try:
            cupfx = pd.read_csv(DATA / "clubelo_fixtures.csv", parse_dates=["Date"])
            cupfx = cupfx[cupfx.Date >= pd.Timestamp.today().normalize()]
        except Exception as e:
            print("ClubElo-fil kunde inte läsas:", e)

    # Ta bort kommande matcher som redan finns i historiken
    if len(fx):
        key = set(zip(hist.home, hist.away, hist.season))
        fx = fx[[(h, a, s) not in key for h, a, s in zip(fx.home, fx.away, fx.season)]]
    allm = pd.concat([hist, fx], ignore_index=True)
    print(f"Bygger faktorer för {len(allm)} matcher ...")
    df = build_features(allm)

    print("Tränar och testar säsong för säsong ...")
    bt, info = M.walk_forward(df)
    report = M.backtest_report(bt)
    report["blend_weight"] = info["blend_weight"]
    side = M.train_side_models(df)
    report["side_models"] = {k: {"mae": _f(v["mae"]), "mae_naive": _f(v["mae_naive"])} for k, v in side.items()}
    report["importance"] = M.feature_importance(df)

    print("Letar mönster ...")
    pats = P.run(df)
    holding = {}
    for h in pats.get("hypotheses", []):
        if h["verdict"] in ("Håller i test", "Lovande men osäkert"):
            holding.setdefault(h["pattern"], []).append({"bet": h["bet"], "verdict": h["verdict"],
                                                         "roi": round(h["test"]["roi"], 3)})

    print("Förutsäger kommande matcher ...")
    up = M.predict_upcoming(df, info["blend_weight"], side)
    known = sorted(pd.unique(pd.concat([hist.home, hist.away])))
    match = name_matcher(known)
    forms = form_strings(hist)
    ref_avg = float(df.cards.mean()) if df.cards.notna().any() else None

    # Cupmatcher från ClubElo (CL, EL, ECL, inhemska cuper)
    cups, cup_near = [], {}
    if len(cupfx):
        league_pairs = {(h, a) for h, a in zip(up.home, up.away)} if len(up) else set()
        for _, c in cupfx.iterrows():
            h, a = match(str(c.Home)), match(str(c.Away))
            if h is None and a is None:
                continue
            if h and a and (h, a) in league_pairs:
                continue  # vanlig ligamatch
            when = c.Date
            for t, opp in ((h, c.Away), (a, c.Home)):
                if t:
                    cup_near.setdefault(t, f"cupmatch mot {opp} {when:%d/%m}")
            cups.append({
                "kind": "cup", "league": "CUP",
                "date": when.strftime("%Y-%m-%d"), "home": str(c.Home), "away": str(c.Away),
                "model": {"h": _f(c.p_home), "d": _f(c.p_draw), "a": _f(c.p_away)},
                "form_h": forms.get(h, ""), "form_a": forms.get(a, ""),
                "insights": [f"🚑 {t} saknar {len(inj[t])} spelare" for t in (h, a) if t and inj.get(t)],
                "league_name": {"CL": "Champions League", "EL": "Europa League", "ECL": "Conference League"}.get(str(c.Country), "Europacup / cup"),
                "note": "Sannolikheter från ClubElo (styrka över hela Europa)." if pd.notna(c.p_home) else "Cupmatch – visas för att se risk för rotation i ligan.",
            })

    # Bara cupmatcher nära i tid räknas som "risk för rotation"
    matches = []
    for i, r in up.iterrows():
        near = {}
        for t in (r.home, r.away):
            for cx in cups:
                if t in (match(cx["home"]), match(cx["away"])):
                    dd = abs((pd.Timestamp(cx["date"]) - r.date).days)
                    if dd <= 4:
                        near[t] = cup_near.get(t)
        odds = {"h": _f(r.odds_h, 2), "d": _f(r.odds_d, 2), "a": _f(r.odds_a, 2)}
        model = {"h": _f(r.f_h), "d": _f(r.f_d), "a": _f(r.f_a)}
        value = []
        for k, key in enumerate("hda"):
            o, p = odds[key], model[key]
            if o and p and 1.2 <= o <= 8:
                ev = p * o - 1
                if VALUE_EDGE <= ev <= 0.6:
                    value.append({"pick": "1X2"[k], "odds": o, "prob": p, "ev": round(ev, 3)})
        vrow = P.fav_view(df.loc[[i]].assign(result=0)) if pd.notna(r.mkt_h) else pd.DataFrame()
        tags = []
        if len(vrow):
            for name, cond in P.HYPOTHESES.items():
                try:
                    if bool(cond(vrow).fillna(False).iloc[0]):
                        tags.append({"name": name, "bets": holding.get(name, [])})
                except Exception:
                    pass
        matches.append({
            "kind": "league", "league": r.league, "league_name": LEAGUE_NAMES.get(r.league, r.league),
            "date": r.date.strftime("%Y-%m-%d"), "home": r.home, "away": r.away,
            "model": model, "market": {"h": _f(r.mkt_h), "d": _f(r.mkt_d), "a": _f(r.mkt_a)},
            "odds": odds, "value": value,
            "goals": {"xh": _f(r.get("x_hg"), 2), "xa": _f(r.get("x_ag"), 2),
                      "o25": _f(r.get("p_o25")), "btts": _f(r.get("p_btts"))},
            "corners": {"x": _f(r.get("x_corners"), 1), "o95": _f(r.get("p_c95"))},
            "cards": {"x": _f(r.get("x_cards"), 1), "o45": _f(r.get("p_k45"))},
            "table": {"h": [int(r.h_pos), int(r.h_pts)], "a": [int(r.a_pos), int(r.a_pts)]},
            "form_h": forms.get(r.home, ""), "form_a": forms.get(r.away, ""),
            "elo": {"h": _f(r.elo_h, 0), "a": _f(r.elo_a, 0)},
            "insights": insights(r, inj, near, ref_avg),
            "patterns": tags,
            "referee": r.referee if isinstance(r.referee, str) and r.referee != "nan" else None,
        })
    matches += cups
    matches.sort(key=lambda m: (m["date"], m["league"]))

    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = {"updated": now, "history_matches": int((df.result >= 0).sum()),
            "leagues": {k: LEAGUE_NAMES.get(k, k) for k in sorted(df.league.unique())},
            "seasons": [int(df.season.min()), int(df.season.max())],
            "injuries_enabled": bool(inj)}
    (OUT / "predictions.json").write_text(json.dumps({"meta": meta, "matches": matches}, ensure_ascii=False))
    (OUT / "backtest.json").write_text(json.dumps({"meta": meta, "report": report}, ensure_ascii=False))
    (OUT / "patterns.json").write_text(json.dumps({"meta": meta, **pats}, ensure_ascii=False, default=float))
    st = OUT / "status.json"
    status = json.loads(st.read_text()) if st.exists() else {}
    status["build"] = {"upcoming_league": int(len(up)), "cup_matches": len(cups), "fixtures_in": int(len(fx))}
    st.write_text(json.dumps(status, ensure_ascii=False, indent=1, default=str))
    print(f"Klart: {len(matches)} kommande matcher, {report.get('value_bets', 0)} testade spel i historiken.")


if __name__ == "__main__":
    sys.exit(main())
