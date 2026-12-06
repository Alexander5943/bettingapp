"""Hämtar all data. Körs automatiskt i GitHub Actions.

Källor (alla gratis):
- football-data.co.uk : resultat, skott, hörnor, kort, domare och odds sedan 2012 + kommande matcher med odds
- ClubElo              : styrka för alla klubbar i Europa + kommande matcher i CL/EL/ECL och cuper
- API-Football         : skador och avstängningar (valfritt, kräver gratis nyckel APIFOOTBALL_KEY)
"""
from __future__ import annotations

import io
import json
import os
import time
from datetime import date, datetime

import pandas as pd
import requests

from config import (APIFOOTBALL_LEAGUES, APIFOOTBALL_URL, BASE_URL, CLUBELO_FIXTURES,
                    EXTRA_LEAGUES, FIRST_SEASON, MAIN_LEAGUES, RAW)

HEADERS = {"User-Agent": "Mozilla/5.0 (bettingapp; personal research)"}
STATUS: dict = {"requests": {}}
COLS = ["league", "season", "date", "home", "away", "hg", "ag", "hs", "as_", "hst", "ast",
        "hc", "ac", "hy", "ay", "hr", "ar", "referee", "odds_h", "odds_d", "odds_a",
        "close_h", "close_d", "close_a", "odds_o25", "odds_u25"]


def current_season(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def _get(url: str, retries: int = 3, **kw) -> requests.Response | None:
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30, **kw)
            STATUS["requests"][url] = r.status_code
            if r.status_code == 200:
                r.encoding = "utf-8-sig"   # tar bort osynligt tecken (BOM) i början av filerna
                return r
            print(f"  {url} -> {r.status_code}")
        except requests.RequestException as e:
            STATUS["requests"][url] = str(e)[:200]
            print(f"  {url} -> {e}")
        time.sleep(2 * (i + 1))
    return None


def _read_csv(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), encoding_errors="ignore", on_bad_lines="skip")


def _first(df: pd.DataFrame, names: list[str]) -> pd.Series:
    """Första kolumnen som finns (filerna har bytt namn på kolumner genom åren)."""
    for n in names:
        if n in df.columns and df[n].notna().any():
            return pd.to_numeric(df[n], errors="coerce")
    return pd.Series([float("nan")] * len(df), index=df.index)


def normalise_main(df: pd.DataFrame, league: str, season: int | None) -> pd.DataFrame:
    df = df.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    out = pd.DataFrame(index=df.index)
    out["league"] = league
    out["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    out["season"] = season if season is not None else out["date"].map(
        lambda d: d.year if d.month >= 7 else d.year - 1)
    out["home"] = df["HomeTeam"].str.strip()
    out["away"] = df["AwayTeam"].str.strip()
    for new, old in [("hg", "FTHG"), ("ag", "FTAG"), ("hs", "HS"), ("as_", "AS"), ("hst", "HST"),
                     ("ast", "AST"), ("hc", "HC"), ("ac", "AC"), ("hy", "HY"), ("ay", "AY"),
                     ("hr", "HR"), ("ar", "AR")]:
        out[new] = _first(df, [old])
    out["referee"] = df["Referee"].astype(str).str.strip() if "Referee" in df.columns else None
    out["odds_h"] = _first(df, ["AvgH", "BbAvH", "B365H", "PSH"])
    out["odds_d"] = _first(df, ["AvgD", "BbAvD", "B365D", "PSD"])
    out["odds_a"] = _first(df, ["AvgA", "BbAvA", "B365A", "PSA"])
    out["close_h"] = _first(df, ["AvgCH", "PSCH", "B365CH"])
    out["close_d"] = _first(df, ["AvgCD", "PSCD", "B365CD"])
    out["close_a"] = _first(df, ["AvgCA", "PSCA", "B365CA"])
    out["odds_o25"] = _first(df, ["Avg>2.5", "BbAv>2.5", "B365>2.5"])
    out["odds_u25"] = _first(df, ["Avg<2.5", "BbAv<2.5", "B365<2.5"])
    return out[COLS]


def normalise_new(df: pd.DataFrame, league: str) -> pd.DataFrame:
    df = df.dropna(subset=["Home", "Away"]).copy()
    out = pd.DataFrame(index=df.index)
    out["league"] = league
    out["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    out["season"] = out["date"].dt.year          # Allsvenskan spelas under ett kalenderår
    out["home"] = df["Home"].str.strip()
    out["away"] = df["Away"].str.strip()
    out["hg"] = _first(df, ["HG"])
    out["ag"] = _first(df, ["AG"])
    for c in ["hs", "as_", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar"]:
        out[c] = float("nan")
    out["referee"] = None
    out["close_h"] = _first(df, ["AvgCH", "PSCH", "B365CH", "MaxCH"])
    out["close_d"] = _first(df, ["AvgCD", "PSCD", "B365CD", "MaxCD"])
    out["close_a"] = _first(df, ["AvgCA", "PSCA", "B365CA", "MaxCA"])
    out["odds_h"] = _first(df, ["AvgH", "PSH", "B365H"]).fillna(out["close_h"])
    out["odds_d"] = _first(df, ["AvgD", "PSD", "B365D"]).fillna(out["close_d"])
    out["odds_a"] = _first(df, ["AvgA", "PSA", "B365A"]).fillna(out["close_a"])
    out["odds_o25"] = float("nan")
    out["odds_u25"] = float("nan")
    return out[COLS]


def fetch_history() -> pd.DataFrame:
    """Alla spelade matcher. Gamla säsonger sparas lokalt och hämtas bara en gång."""
    RAW.mkdir(parents=True, exist_ok=True)
    cur = current_season()
    frames = []
    for code in MAIN_LEAGUES:
        for s in range(FIRST_SEASON, cur + 1):
            tag = f"{str(s)[2:]}{str(s + 1)[2:]}"
            path = RAW / f"{code}_{tag}.csv"
            if not path.exists() or s == cur:
                r = _get(f"{BASE_URL}/mmz4281/{tag}/{code}.csv")
                if r is None:
                    continue
                path.write_text(r.text, encoding="utf-8")
            try:
                frames.append(normalise_main(_read_csv(path.read_text(encoding="utf-8")), code, s))
            except Exception as e:  # trasig fil – hoppa över
                print(f"  kunde inte läsa {path.name}: {e}")
    for code in EXTRA_LEAGUES:
        path = RAW / f"{code}.csv"
        r = _get(f"{BASE_URL}/new/{code}.csv")
        if r is not None:
            path.write_text(r.text, encoding="utf-8")
        if path.exists():
            frames.append(normalise_new(_read_csv(path.read_text(encoding="utf-8")), code))
    if not frames:
        raise SystemExit("Ingen data kunde hämtas.")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["date"])
    df = df[df["season"] >= FIRST_SEASON]
    return df.sort_values("date").reset_index(drop=True)


def fetch_fixtures() -> pd.DataFrame:
    """Kommande ligamatcher med odds."""
    frames = []
    r = _get(f"{BASE_URL}/fixtures.csv")
    if r is not None:
        df = _read_csv(r.text.lstrip("\ufeff"))
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
        STATUS["fixtures_columns"] = list(df.columns)[:12]
        STATUS["fixtures_rows"] = len(df)
        STATUS["fixtures_head"] = r.text[:300]
        if "Div" in df.columns:
            df = df[df["Div"].isin(MAIN_LEAGUES)]
            for code, g in df.groupby("Div"):
                frames.append(normalise_main(g, code, None))
    r = _get(f"{BASE_URL}/new_league_fixtures.csv", retries=1) or _get(f"{BASE_URL}/new_fixtures.csv", retries=1)
    if r is not None:
        df = _read_csv(r.text.lstrip("\ufeff"))
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
        if "Country" in df.columns:
            df = df[df["Country"].str.strip() == "Sweden"]
            if len(df):
                frames.append(normalise_new(df, "SWE"))
    if not frames:
        return pd.DataFrame(columns=COLS)
    fx = pd.concat(frames, ignore_index=True)
    STATUS["fixtures_dates"] = [str(fx["date"].min()), str(fx["date"].max())] if len(fx) else []
    fx = fx[fx["date"] >= pd.Timestamp(date.today())]
    return fx.sort_values("date").reset_index(drop=True)


def fetch_clubelo() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Elo-tal för alla klubbar + alla kommande matcher (inkl. CL/EL/ECL och cuper)."""
    ratings, fixtures = pd.DataFrame(), pd.DataFrame()
    r = _get(f"https://api.clubelo.com/{date.today().isoformat()}", retries=1) or \
        _get(f"http://api.clubelo.com/{date.today().isoformat()}", retries=1)
    if r is not None:
        ratings = _read_csv(r.text)
    r = _get(CLUBELO_FIXTURES.replace("http://", "https://"), retries=1) or _get(CLUBELO_FIXTURES, retries=2)
    if r is not None:
        fx = _read_csv(r.text)
        STATUS["clubelo_columns"] = list(fx.columns)[:8]
        STATUS["clubelo_rows"] = len(fx)
        if len(fx):
            gd = [c for c in fx.columns if c.startswith("GD")]
            home_cols = [c for c in gd if c.startswith("GD>") or c.startswith("GD=") and int(c.split("=")[1]) > 0]
            away_cols = [c for c in gd if c.startswith("GD<") or c.startswith("GD=") and int(c.split("=")[1]) < 0]
            fx["p_home"] = fx[home_cols].sum(axis=1)
            fx["p_away"] = fx[away_cols].sum(axis=1)
            fx["p_draw"] = fx["GD=0"] if "GD=0" in fx.columns else 1 - fx["p_home"] - fx["p_away"]
            fixtures = fx[["Date", "Country", "Home", "Away", "p_home", "p_draw", "p_away"]].copy()
            fixtures["Date"] = pd.to_datetime(fixtures["Date"], errors="coerce")
    return ratings, fixtures


def fetch_cups_fdorg() -> pd.DataFrame:
    """Reserv för CL m.m. om ClubElo inte svarar: football-data.org (gratis nyckel FOOTBALLDATA_KEY)."""
    key = os.environ.get("FOOTBALLDATA_KEY")
    if not key:
        return pd.DataFrame()
    rows = []
    for comp in ("CL", "EL", "ECL"):  # gratisnivån har CL; EL/ECL hoppas över om de inte ingår
        try:
            r = requests.get(f"https://api.football-data.org/v4/competitions/{comp}/matches",
                             params={"status": "SCHEDULED,TIMED"}, headers={"X-Auth-Token": key}, timeout=30)
            STATUS["requests"][f"football-data.org/{comp}"] = r.status_code
            if r.status_code != 200:
                continue
            for mt in r.json().get("matches", []):
                d = pd.to_datetime(mt["utcDate"]).tz_localize(None)
                if (d - pd.Timestamp.utcnow().tz_localize(None)).days > 14:
                    continue
                rows.append({"Date": d.normalize(), "Country": comp,
                             "Home": mt["homeTeam"].get("shortName") or mt["homeTeam"]["name"],
                             "Away": mt["awayTeam"].get("shortName") or mt["awayTeam"]["name"],
                             "p_home": None, "p_draw": None, "p_away": None})
        except Exception as e:
            STATUS["requests"][f"football-data.org/{comp}"] = str(e)[:200]
        time.sleep(7)
    return pd.DataFrame(rows)


def fetch_injuries(fixtures: pd.DataFrame) -> dict:
    """Skador/avstängningar per lag inför nästa match. Kräver APIFOOTBALL_KEY, annars tomt."""
    key = os.environ.get("APIFOOTBALL_KEY")
    if not key or fixtures.empty:
        return {}
    out: dict[str, list] = {}
    season = current_season()
    for code in fixtures["league"].unique():
        lid = APIFOOTBALL_LEAGUES.get(code)
        if not lid:
            continue
        s = date.today().year if code == "SWE" else season
        try:
            r = requests.get(f"{APIFOOTBALL_URL}/injuries", params={"league": lid, "season": s},
                             headers={"x-apisports-key": key}, timeout=30)
            items = r.json().get("response", [])
        except Exception as e:
            print(f"  skador {code}: {e}")
            continue
        today = datetime.utcnow().date()
        for it in items:
            try:
                fdate = datetime.fromisoformat(it["fixture"]["date"][:10]).date()
            except Exception:
                continue
            if (fdate - today).days < 0 or (fdate - today).days > 10:
                continue
            team = it["team"]["name"]
            out.setdefault(team, []).append({
                "player": it["player"]["name"],
                "type": it["player"].get("type"),
                "reason": it["player"].get("reason"),
                "date": fdate.isoformat(),
            })
        time.sleep(7)  # gratisnivån tillåter få anrop per minut
    return out


if __name__ == "__main__":
    hist = fetch_history()
    print(f"Historik: {len(hist)} matcher")
    fx = fetch_fixtures()
    print(f"Kommande ligamatcher: {len(fx)}")
    ratings, cupfx = fetch_clubelo()
    print(f"ClubElo: {len(ratings)} lag, {len(cupfx)} kommande matcher")
    if cupfx.empty:
        cupfx = fetch_cups_fdorg()
        print(f"football-data.org: {len(cupfx)} cupmatcher")
    inj = fetch_injuries(fx)
    hist.to_csv(RAW.parent / "history.csv", index=False)
    fx.to_csv(RAW.parent / "fixtures.csv", index=False)
    ratings.to_csv(RAW.parent / "clubelo_ratings.csv", index=False)
    cupfx.to_csv(RAW.parent / "clubelo_fixtures.csv", index=False)
    (RAW.parent / "injuries.json").write_text(json.dumps(inj, ensure_ascii=False, indent=1))
    STATUS.update({"history": len(hist), "fixtures": len(fx), "clubelo_teams": len(ratings),
                   "clubelo_fixtures": len(cupfx), "injury_teams": len(inj),
                   "time": datetime.utcnow().isoformat(timespec="minutes")})
    out = RAW.parent.parent / "docs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "status.json").write_text(json.dumps(STATUS, ensure_ascii=False, indent=1, default=str))
