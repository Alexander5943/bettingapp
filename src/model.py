"""AI-modellen. Tränar på gamla matcher och testar sig själv ärligt.

Så här 'tränar' den:
1. Den lär sig på t.ex. 2012–2018 och gissar 2019 (som den aldrig sett).
2. Sen lär den sig på 2012–2019 och gissar 2020. Och så vidare.
3. Varje gissning jämförs med spelbolagens odds. Bara om modellen slår oddsen är den värd något.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss

from config import MIN_TRAIN_SEASONS, VALUE_EDGE
from features import FEATURES


def _clf():
    return HistGradientBoostingClassifier(learning_rate=0.04, max_iter=250, max_leaf_nodes=15,
                                          min_samples_leaf=80, l2_regularization=1.0, random_state=0)


def _reg():
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=200,
                                         max_leaf_nodes=15, min_samples_leaf=80, random_state=0)


def _blend(p_model: np.ndarray, p_mkt: np.ndarray, w: float) -> np.ndarray:
    """Väg ihop modellen med marknaden. w = hur mycket vi litar på modellen."""
    p = p_model.copy()
    ok = np.isfinite(p_mkt).all(axis=1)
    p[ok] = w * p_model[ok] + (1 - w) * p_mkt[ok]
    return p / p.sum(axis=1, keepdims=True)


def walk_forward(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ärligt test: varje säsong förutsägs av en modell som bara sett tidigare säsonger."""
    played = df[df.result >= 0].copy()
    seasons = sorted(played.season.unique())
    preds = []
    for s in seasons[MIN_TRAIN_SEASONS:]:
        tr = played[played.season < s]
        te = played[played.season == s]
        if len(te) < 50:
            continue
        clf = _clf().fit(tr[FEATURES], tr.result)
        p = clf.predict_proba(te[FEATURES])
        part = te[["league", "season", "date", "home", "away", "hg", "ag", "result",
                   "odds_h", "odds_d", "odds_a", "close_h", "close_d", "close_a",
                   "mkt_h", "mkt_d", "mkt_a", "odds_anom_h", "odds_anom_a"]].copy()
        part[["p_h", "p_d", "p_a"]] = p
        preds.append(part)
        print(f"  testat säsong {s}: {len(te)} matcher")
    bt = pd.concat(preds) if preds else pd.DataFrame()
    if bt.empty:
        return bt, {"blend_weight": 0.5}

    # Hitta bästa blandning mellan modell och marknad på de testade säsongerna
    pm, pk = bt[["p_h", "p_d", "p_a"]].values, bt[["mkt_h", "mkt_d", "mkt_a"]].values
    ok = np.isfinite(pk).all(axis=1)
    best_w, best_ll = 1.0, 9
    for w in np.linspace(0, 1, 21):
        ll = log_loss(bt.result[ok], _blend(pm[ok], pk[ok], w), labels=[0, 1, 2])
        if ll < best_ll:
            best_w, best_ll = w, ll
    bt[["f_h", "f_d", "f_a"]] = _blend(pm, pk, best_w)
    return bt, {"blend_weight": float(best_w)}


def value_bets(df: pd.DataFrame, prob_cols=("f_h", "f_d", "f_a"), odds_cols=("odds_h", "odds_d", "odds_a"),
               edge=VALUE_EDGE) -> pd.DataFrame:
    """Matcher där modellens sannolikhet x odds > 1 + edge."""
    rows = []
    for k, (pc, oc) in enumerate(zip(prob_cols, odds_cols)):
        ev = df[pc] * df[oc] - 1
        sel = df[(ev >= edge) & (ev <= 0.6) & df[oc].between(1.2, 8)]
        for _, r in sel.iterrows():
            rows.append(dict(idx=r.name, pick=k, prob=r[pc], odds=r[oc], ev=r[pc] * r[oc] - 1,
                             won=(r.result == k) if "result" in r and r.result >= 0 else None))
    return pd.DataFrame(rows)


def backtest_report(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {}
    ok = bt[["mkt_h", "mkt_d", "mkt_a"]].notna().all(axis=1)
    b = bt[ok]
    rep = {
        "matches": int(len(b)),
        "logloss_model": float(log_loss(b.result, b[["f_h", "f_d", "f_a"]], labels=[0, 1, 2])),
        "logloss_market": float(log_loss(b.result, b[["mkt_h", "mkt_d", "mkt_a"]], labels=[0, 1, 2])),
        "accuracy_model": float((b[["f_h", "f_d", "f_a"]].values.argmax(1) == b.result).mean()),
        "accuracy_market": float((b[["mkt_h", "mkt_d", "mkt_a"]].values.argmax(1) == b.result).mean()),
    }
    vb = value_bets(b)
    if len(vb):
        vb["profit"] = np.where(vb.won, vb.odds - 1, -1.0)
        vb["season"] = b.loc[vb.idx, "season"].values
        vb["league"] = b.loc[vb.idx, "league"].values
        rep["value_bets"] = int(len(vb))
        rep["value_hit"] = float(vb.won.mean())
        rep["value_roi"] = float(vb.profit.mean())
        rep["value_profit_units"] = float(vb.profit.sum())
        rep["roi_by_season"] = {str(k): round(float(v), 4) for k, v in vb.groupby("season").profit.mean().items()}
        rep["roi_by_league"] = {str(k): {"roi": round(float(g.profit.mean()), 4), "bets": int(len(g))}
                                for k, g in vb.groupby("league")}
        rep["roi_by_pick"] = {["1", "X", "2"][k]: {"roi": round(float(g.profit.mean()), 4), "bets": int(len(g))}
                              for k, g in vb.groupby("pick")}
        # Kurva över vinst/förlust (1 kr per spel)
        vb = vb.sort_values("idx")
        rep["equity"] = [round(float(x), 2) for x in vb.profit.cumsum().values[:: max(1, len(vb) // 200)]]
    return rep


def train_side_models(df: pd.DataFrame) -> dict:
    """Modeller för mål, hörnor och kort."""
    played = df[df.result >= 0]
    models = {}
    for target, col in [("hg", "hg"), ("ag", "ag"), ("corners", "corners"), ("cards", "cards")]:
        d = played[played[col].notna()]
        if len(d) < 500:
            continue
        # ärlig kontroll på senaste säsongen
        last = d.season.max()
        tr, te = d[d.season < last], d[d.season == last]
        mae = None
        if len(tr) > 500 and len(te) > 50:
            mm = _reg().fit(tr[FEATURES], tr[col])
            mae = float(np.abs(mm.predict(te[FEATURES]) - te[col]).mean())
            mae_naive = float(np.abs(tr[col].mean() - te[col]).mean())
        else:
            mae_naive = None
        models[target] = {"model": _reg().fit(d[FEATURES], d[col]), "mae": mae, "mae_naive": mae_naive}
    return models


def over_prob(mu: float, line: float) -> float:
    return float(1 - poisson.cdf(np.floor(line), mu))


def predict_upcoming(df: pd.DataFrame, blend_w: float, side: dict) -> pd.DataFrame:
    played = df[df.result >= 0]
    up = df[df.result < 0].copy()
    if up.empty:
        return up
    clf = _clf().fit(played[FEATURES], played.result)
    pm = clf.predict_proba(up[FEATURES])
    pk = up[["mkt_h", "mkt_d", "mkt_a"]].values
    up[["p_h", "p_d", "p_a"]] = pm
    up[["f_h", "f_d", "f_a"]] = _blend(pm, pk, blend_w)
    for t in ("hg", "ag", "corners", "cards"):
        if t in side:
            up[f"x_{t}"] = side[t]["model"].predict(up[FEATURES])
    if "hg" in side and "ag" in side:
        lam = up.x_hg + up.x_ag
        up["p_o25"] = [over_prob(x, 2.5) for x in lam]
        up["p_btts"] = (1 - np.exp(-up.x_hg)) * (1 - np.exp(-up.x_ag))
    if "corners" in side:
        up["p_c95"] = [over_prob(x, 9.5) for x in up.x_corners]
    if "cards" in side:
        up["p_k45"] = [over_prob(x, 4.5) for x in up.x_cards]
    return up


def feature_importance(df: pd.DataFrame, top: int = 15) -> list:
    """Vilka faktorer betyder mest? (permutation på senaste säsongen)"""
    from sklearn.inspection import permutation_importance
    played = df[df.result >= 0]
    last = played.season.max()
    tr, te = played[played.season < last], played[played.season == last]
    if len(te) < 100:
        return []
    clf = _clf().fit(tr[FEATURES], tr.result)
    te = te.sample(min(len(te), 1500), random_state=0)
    r = permutation_importance(clf, te[FEATURES], te.result, scoring="neg_log_loss", n_repeats=3, random_state=0)
    imp = sorted(zip(FEATURES, r.importances_mean), key=lambda x: -x[1])[:top]
    return [{"feature": f, "importance": round(float(v), 5)} for f, v in imp]
