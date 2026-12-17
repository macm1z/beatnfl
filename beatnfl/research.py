"""Research area: games and player props. Information only — nothing here places,
recommends sizing for, or automates a wager.

Every prop/line pulled is stored with the book's timestamp and the model's frozen
prediction, so grade_props() can later show how the model did against real lines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import storage
from .errors import StepError
from .models import games as gm
from .names import norm_name
from .sources import nflverse as nv
from .sources import odds

CORE_PROP_MARKETS = ["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions",
                     "player_anytime_td"]


TOTAL_SD = 13.8   # spread of final game totals around the expected total (NFL, recent seasons)


def _phi(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def _odds_txt(v) -> str:
    try:
        v = int(round(float(v)))
    except (TypeError, ValueError):
        return ""
    return f"+{v}" if v > 0 else str(v)


def _line_txt(team: str, handicap: float) -> str:
    if pd.isna(handicap):
        return ""
    return f"{team} PK" if abs(handicap) < 0.05 else f"{team} {handicap:+g}"


def _kick_utc(g: pd.DataFrame) -> pd.Series:
    """Kickoff of each schedule row as a UTC timestamp (schedule times are US Eastern)."""
    k = pd.to_datetime(g.gameday.astype(str) + " " + g.gametime.fillna("13:00").astype(str), errors="coerce")
    return k.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def started(kick_utc, now=None) -> pd.Series:
    """True where the game has kicked off (props and lines for it are no longer bettable pre-game)."""
    now = now or pd.Timestamp.now(tz="UTC")
    k = pd.to_datetime(pd.Series(kick_utc), utc=True, errors="coerce")
    return (k <= now).fillna(False)


def games_data(season: int, week: int, raw_lines: pd.DataFrame | None = None, offline=False) -> pd.DataFrame:
    """One row per game: market lines/prices (Odds API median of books, else the nflverse schedule),
    the market's no-vig probabilities, and the model's numbers."""
    sched = nv.schedules(offline=offline)
    g = gm.run(sched)
    g = g[(g.season == season) & (g.week == week)].copy()
    sc = sched.set_index("game_id")
    for c in ("gameday", "gametime", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds",
              "over_odds", "under_odds"):
        g[c] = g.game_id.map(sc[c]) if c in sc else np.nan
    g["src"] = "schedule"
    m = odds.market_summary(raw_lines) if raw_lines is not None else pd.DataFrame()
    if not m.empty:
        g = g.merge(m, on=["home", "away"], how="left")
        live = g.spread_nv.notna() | g.total.notna() | g.p_home_win.notna()
        g.loc[live, "src"] = "odds_api"
    for c in ("spread_nv", "home_spread_price", "away_spread_price", "p_home_cover", "ml_home", "ml_away", "p_home_win",
              "total", "over_price", "under_price", "p_over"):
        if c not in g:
            g[c] = np.nan
    # fall back to the schedule's (nflverse) lines and prices where the Odds API had nothing
    g["spread_nv"] = g.spread_nv.fillna(g.spread_line)
    g["total"] = g.total.fillna(g.total_line)
    g["home_spread_price"] = g.home_spread_price.fillna(g.home_spread_odds)
    g["away_spread_price"] = g.away_spread_price.fillna(g.away_spread_odds)
    g["ml_home"], g["ml_away"] = g.ml_home.fillna(g.home_moneyline), g.ml_away.fillna(g.away_moneyline)
    g["over_price"], g["under_price"] = g.over_price.fillna(g.over_odds), g.under_price.fillna(g.under_odds)

    def nv2(a, b):
        p = odds.no_vig(odds.implied_prob(a), odds.implied_prob(b))
        return np.nan if p is None else p
    g["p_home_cover"] = g.p_home_cover.fillna(pd.Series([nv2(a, b) for a, b in zip(g.home_spread_price, g.away_spread_price)], index=g.index))
    g["p_home_win"] = g.p_home_win.fillna(pd.Series([nv2(a, b) for a, b in zip(g.ml_home, g.ml_away)], index=g.index))
    g["p_over"] = g.p_over.fillna(pd.Series([nv2(a, b) for a, b in zip(g.over_price, g.under_price)], index=g.index))
    g["kick_utc"] = _kick_utc(g)
    g["blend_spread"] = g.spread_nv + gm.BLEND_W * (g.model_spread - g.spread_nv)
    g["blend_total"] = g.total + gm.BLEND_W * (g.model_total - g.total)
    return g.reset_index(drop=True)


def games_table(season: int, week: int, raw_lines: pd.DataFrame | None = None, offline=False) -> pd.DataFrame:
    """Readable summary, one row per game, both teams' lines shown."""
    g = games_data(season, week, raw_lines, offline)

    def fav(home, away, m):
        if pd.isna(m):
            return ""
        return "Pick'em" if abs(m) < 0.05 else f"{home if m > 0 else away} -{abs(m):.1f}"
    kick = pd.to_datetime(g.gameday.astype(str) + " " + g.gametime.astype(str), errors="coerce")
    return pd.DataFrame({
        "Game": g.away + " @ " + g.home,
        "Kickoff (ET)": [k.strftime("%a %-I:%M %p") if pd.notna(k) else "" for k in kick],
        "Spread": [f"{_line_txt(a, s)} · {_line_txt(h, -s)}" if pd.notna(s) else "no line yet"
                   for a, h, s in zip(g.away, g.home, g.spread_nv)],
        "Moneyline": [f"{a} {_odds_txt(ma)} · {h} {_odds_txt(mh)}" if pd.notna(ma) and pd.notna(mh) else ""
                      for a, h, ma, mh in zip(g.away, g.home, g.ml_away, g.ml_home)],
        "Total": g.total,
        "Model spread": [fav(h, a, m) for h, a, m in zip(g.home, g.away, g.model_spread)],
        "Model total": g.model_total.round(1),
        "_src": g.src,
        "_kick": g.kick_utc,
    })


def game_probs(season: int, week: int, raw_lines: pd.DataFrame | None = None, offline=False) -> pd.DataFrame:
    """One row per side of every spread, moneyline and total: the market's no-vig chance and the model's.

    The model's chance starts from the market's and moves by how far the (market-weighted) model
    number sits from the line, so a difference here is the model's disagreement only — not an
    artefact of a simple normal curve mis-pricing favourites."""
    g = games_data(season, week, raw_lines, offline)
    rows = []
    for r in g.itertuples():
        game = f"{r.away} @ {r.home}"
        if pd.notna(r.spread_nv) and pd.notna(r.p_home_cover):
            d = gm.cover_prob(r.blend_spread, r.spread_nv) - 0.5
            ph = float(np.clip(r.p_home_cover + d, 0.01, 0.99))
            rows += [(game, "Spread", _line_txt(r.home, -r.spread_nv), r.home_spread_price, r.p_home_cover, ph),
                     (game, "Spread", _line_txt(r.away, r.spread_nv), r.away_spread_price, 1 - r.p_home_cover, 1 - ph)]
        if pd.notna(r.p_home_win):
            sd = 13.4
            d = _phi(r.blend_spread / sd) - _phi(r.spread_nv / sd) if pd.notna(r.spread_nv) else 0.0
            ph = float(np.clip(r.p_home_win + d, 0.01, 0.99))
            rows += [(game, "Moneyline", f"{r.home} win", r.ml_home, r.p_home_win, ph),
                     (game, "Moneyline", f"{r.away} win", r.ml_away, 1 - r.p_home_win, 1 - ph)]
        if pd.notna(r.total) and pd.notna(r.p_over):
            d = _phi((r.blend_total - r.total) / TOTAL_SD) - 0.5
            po = float(np.clip(r.p_over + d, 0.01, 0.99))
            rows += [(game, "Total", f"Over {r.total:g}", r.over_price, r.p_over, po),
                     (game, "Total", f"Under {r.total:g}", r.under_price, 1 - r.p_over, 1 - po)]
    out = pd.DataFrame(rows, columns=["Game", "Bet type", "Side", "Odds", "Market %", "Model %"])
    out["_kick"] = out.Game.map(dict(zip(g.away + " @ " + g.home, g.kick_utc)))
    out["Odds"] = pd.to_numeric(out.Odds, errors="coerce")
    out["Market %"] = (pd.to_numeric(out["Market %"]) * 100).round(1)
    out["Model %"] = (pd.to_numeric(out["Model %"]) * 100).round(1)
    out["Difference"] = (out["Model %"] - out["Market %"]).round(1)
    return out


def game_best(gp: pd.DataFrame, raw: pd.DataFrame | None, books: list | None = None) -> pd.DataFrame:
    """Best price for each row of game_probs across your sportsbooks, at the same line: Best odds, Best book,
    and a betslip link to that book."""
    out = pd.DataFrame({"Best odds": np.nan, "Best book": "", "Best slip": None}, index=gp.index)
    if raw is None or raw.empty or gp.empty:
        return out
    r = raw[raw.book.isin(books)] if books else raw
    if "link" not in r:
        r = r.assign(link=None)
    mk = {"Spread": "spreads", "Moneyline": "h2h", "Total": "totals"}
    r = r.assign(Game=r.away + " @ " + r.home)
    for i, game, bt, sd in zip(gp.index, gp.Game, gp["Bet type"], gp.Side):
        parts = str(sd).split()
        x = r[(r.Game == game) & (r.market == mk.get(bt)) & (r.side.astype(str) == parts[0])]
        note = ""
        if bt in ("Spread", "Total") and len(parts) > 1 and not x.empty:
            want = 0.0 if parts[1] == "PK" else float(parts[1]) if parts[1].lstrip("+-").replace(".", "").isdigit() else None
            exact = x[(x.line - want).abs() < 1e-9] if want is not None else x.iloc[0:0]
            if exact.empty and x.line.notna().any():          # shown line is an average — use the most-quoted one
                ln = x.line.mode().iloc[0]
                exact = x[x.line == ln]
                note = f" (at {ln:+g})" if bt == "Spread" else f" (at {ln:g})"
            x = exact
        p, bk, lk = _best(x, "price", "link", books)
        out.loc[i, ["Best odds", "Best book", "Best slip"]] = [p, (book_name(bk) + note) if bk else "", odds.bet_link(lk)]
    return out


def game_slips(gp: pd.DataFrame, raw_book: pd.DataFrame | None) -> list:
    """Bet-slip link for each row of game_probs from one sportsbook's lines (None where it gives none)."""
    if raw_book is None or raw_book.empty or "link" not in raw_book or gp.empty:
        return [None] * len(gp)
    mk = {"Spread": "spreads", "Moneyline": "h2h", "Total": "totals"}
    idx = {}
    for r in raw_book.itertuples():
        idx.setdefault((f"{r.away} @ {r.home}", r.market, str(r.side)), r.link)
    out = []
    for game, bt, sd in zip(gp.Game, gp["Bet type"], gp.Side):
        side = str(sd).split()[0]                          # "BUF -5.5" / "BUF win" / "Over 47.5"
        out.append(odds.bet_link(idx.get((game, mk.get(bt), side))))
    return out


def match_props(props: pd.DataFrame, fc: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Attach model forecasts to prop quotes (player names matched within the two teams). A forecast is only used
    if it was made for THIS game — its opponent is the other team in the sportsbook's game. (v2.9.3: Monday night of
    week 13 was priced with week-12 forecasts, made against week 12's opponents; names alone matched.)"""
    if props.empty:
        return props
    f = fc[fc.team.isin([home, away])]
    if "opp" in f.columns:
        want = f.team.map({home: away, away: home})
        f = f[f.opp.isna() | (f.opp == want)]
    f = f.assign(nn=lambda d: d.name.map(norm_name))
    f = f.drop_duplicates("nn", keep=False).set_index("nn")
    props = props.copy()
    props["nn"] = props.player.map(norm_name)
    props["model_pred"] = np.nan
    props["model_name"] = ""
    for i, r in props.iterrows():
        if r.nn in f.index:
            col = f"p_{r.stat}"
            props.at[i, "model_name"] = f.at[r.nn, "name"]
            if col in f.columns:
                props.at[i, "model_pred"] = f.at[r.nn, col]
    return props


def add_fp_chance(b: pd.DataFrame, fp: pd.DataFrame | None, pm) -> pd.DataFrame:
    """FantasyPros' projected stat → its chance of the Over (through the model's own error ranges), and the lean
    chance: the average of the model's and FantasyPros' (the model's alone where FantasyPros has no number).
    Tested Nov 26 on 2025 + 2026 real lines: the 10+ point rule on this average returned +3.2% (2025) / +15.1%
    (2026), +10.1% ± 3.5 together, against −0.7% / +10.1% for the model alone."""
    b = b.copy()
    b["fp_pred"], b["fp_p_over"] = np.nan, np.nan
    if fp is not None and not fp.empty and "name" in fp:
        f = fp[fp.pos != "DST"].assign(nn=lambda d: d.name.map(norm_name)).drop_duplicates("nn", keep=False).set_index("nn")
        nn = b.player.map(norm_name)
        for i in b.index:
            col = f"fp_{b.at[i, 'stat']}"
            if b.at[i, "stat"] == "any_td" or nn[i] not in f.index or col not in f.columns:
                continue
            v = f.at[nn[i], col]
            if pd.notna(v):
                b.at[i, "fp_pred"] = float(v)
                b.at[i, "fp_p_over"] = pm.prob_over(b.at[i, "stat"], float(v), b.at[i, "line"])
    b["fp_p_over"] = pd.to_numeric(b.fp_p_over, errors="coerce")
    b["lean_p_over"] = np.where(b.fp_p_over.notna(), (b.model_p_over + b.fp_p_over) / 2, b.model_p_over)
    return b


def week_events(evs: list[dict], season: int, week: int, sched: pd.DataFrame | None = None,
                offline=False) -> tuple[list[dict], int]:
    """Keep only the sportsbook events that are games of `season` `week`: same home and away team, kickoff within
    3 days of the scheduled day. The Odds API lists whatever is coming up next, whatever week was asked for.
    Returns (kept events, number dropped). If the schedule can't be read or lacks the week, nothing is dropped."""
    if sched is None:
        try:
            sched = nv.schedules(offline=offline)
        except StepError:
            return evs, 0
    wk = sched[(sched.season == season) & (sched.week == week)]
    if wk.empty:
        return evs, 0
    keep = []
    for e in evs:
        h = odds.FULL_TO_ABBR.get(e.get("home_team"), e.get("home_team"))
        a = odds.FULL_TO_ABBR.get(e.get("away_team"), e.get("away_team"))
        g = wk[(wk.home_team == h) & (wk.away_team == a)]
        if g.empty:
            continue
        ct = pd.to_datetime(e.get("commence_time"), utc=True, errors="coerce")
        day = pd.to_datetime(str(g.gameday.iloc[0]), errors="coerce")
        if pd.notna(ct) and pd.notna(day) and abs((ct.tz_localize(None).normalize() - day).days) > 3:
            continue
        keep.append(e)
    return keep, len(evs) - len(keep)


def props_board(key: str, season: int, week: int, fc: pd.DataFrame, pm, markets=None, event_ids=None,
                offline=False, progress=lambda m: None, fp: pd.DataFrame | None = None,
                fresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """One row per player/market/book with model vs market. Costs ~len(markets) credits per game."""
    evs = odds.events(key, offline=offline)
    if event_ids:
        evs = [e for e in evs if e["id"] in event_ids]
    evs, other = week_events(evs, season, week, offline=offline)
    if not evs and other:
        raise StepError("Props", f"None of the {other} games the books list right now are in {season} week {week}.",
                        "The books only list upcoming games. Pricing them with another week's forecasts gives wrong "
                        "chances (this happened with Monday night of week 13: picks forecast for week 12).",
                        "Set the week back to the current week (Props tab → ✓ current week) and try again.")
    markets = markets or CORE_PROP_MARKETS
    rows, info = [], {"games": 0, "credits_est": 0, "other_week_games": other}
    for e in evs:
        h = odds.FULL_TO_ABBR.get(e["home_team"], e["home_team"])
        a = odds.FULL_TO_ABBR.get(e["away_team"], e["away_team"])
        if not ((fc.team == h).any() or (fc.team == a).any()):
            continue
        progress(f"Props: {a} @ {h}")
        # fresh=True (Props → Load props): new prices and betslip links every time — books re-issue a bet's ID
        # when they move its line, so old links open an empty slip. 5 minutes guards against double clicks.
        p = odds.props(key, e["id"], markets, offline=offline, max_age_h=(5 / 60 if fresh else 3))
        info["games"] += 1
        info["credits_est"] += len(markets)
        if p.empty:
            continue
        storage.save_prop_prices(p)  # both sides, every pull — closing prices are read from these
        p = match_props(p, fc, h, a)
        p["game"] = f"{a} @ {h}"
        p["commence"] = e.get("commence_time", "")
        rows.append(p)
    if not rows:
        raise StepError("Props", "No prop markets were returned for this week's games yet.",
                        "Books usually post most player props 2–4 days before kickoff.", "Try again closer to the games.")
    P = pd.concat(rows, ignore_index=True)
    # pair over/under per book+player+market+line
    ov = P[P.side == "Over"]
    if "link" not in P:
        P["link"] = None
    un = P[P.side == "Under"][["book", "market", "player", "line", "price", "link"]].rename(
        columns={"price": "under_price", "link": "under_link"})
    yes = P[(P.market == "player_anytime_td") & (P.side.isin(["Yes", "Over"]))]
    b = ov.merge(un, on=["book", "market", "player", "line"], how="left")
    b["book_p_over"] = [odds.no_vig(odds.implied_prob(o), odds.implied_prob(u)) if pd.notna(u) else odds.implied_prob(o)
                        for o, u in zip(b.price, b.under_price)]
    b["model_p_over"] = [pm.prob_over(s, pr, ln) if s != "any_td" else pr
                         for s, pr, ln in zip(b.stat, b.model_pred, b.line)]
    # the most likely outcome after correcting the forecast with its past errors — agrees with Model %
    b["model_median"] = [(pm.quantiles(s, pr, (0.5,))[0] if s != "any_td" and pd.notna(pr) else np.nan)
                         for s, pr in zip(b.stat, b.model_pred)]
    if not yes.empty and "player_anytime_td" in markets:
        y = yes.assign(book_p_over=yes.price.map(odds.implied_prob), model_p_over=yes.model_pred, line=0.5, under_price=np.nan,
                       under_link=None)
        b = pd.concat([b[b.market != "player_anytime_td"], y], ignore_index=True)
    b = add_fp_chance(b, fp, pm)
    b["edge"] = (b.lean_p_over - b.book_p_over).round(3)
    b["fair_p_over"] = np.where(b.stat == "any_td", np.nan, fair_prob(b.model_p_over, b.book_p_over, fp_p=b.fp_p_over))
    b["model_lean"] = np.where(b.edge > 0, "Over", np.where(b.edge < 0, "Under", ""))
    storage.save_quotes(b.rename(columns={}), "prop", season, week, model_version=getattr(pm, "version", ""))
    cols = ["game", "player", "stat", "book", "line", "price", "under_price", "model_pred", "model_median", "book_p_over",
            "model_p_over", "fp_pred", "fp_p_over", "lean_p_over", "fair_p_over", "edge", "model_lean", "source_ts", "event_id", "commence", "market", "link", "under_link"]
    return b[cols].sort_values(["game", "player", "stat", "book"]).reset_index(drop=True), info


def grade_props(offline=False) -> dict:
    """Prospective grading of every stored prop quote whose game is final.

    Only quotes retrieved before kickoff with a frozen model probability count.
    Reports Brier score for the model vs the book's no-vig probability and the hit
    rate of the side the model leaned to. Paper results only."""
    q = storage.quotes("prop")
    if q.empty:
        return {"n": 0, "note": "No prop quotes stored yet — open the Props board on game weeks to start building history."}
    q = q[q.model_p_over.notna()]
    seasons = sorted(set(q.season.astype(int)))
    st = nv.weekly_stats(seasons, offline=offline)
    from .models.features import tidy_stats
    t = tidy_stats(st).assign(nn=lambda d: d.name.map(norm_name))
    q = q.assign(nn=q.player.map(norm_name))
    m = q.merge(t[["season", "week", "nn", "pass_yds", "pass_att", "pass_cmp", "pass_td", "rush_yds", "rush_att", "rec",
                   "rec_yds", "any_td"]], on=["season", "week", "nn"], how="inner")
    if m.empty:
        return {"n": 0, "note": "Stored quotes have no final results yet."}
    m["actual"] = [getattr(r, r.stat) if r.stat in m.columns else np.nan for r in m.itertuples()]
    m = m[m.actual.notna()]
    m["over"] = (m.actual > m.line).astype(float)
    m = m.drop_duplicates(["season", "week", "nn", "stat", "book", "line"])
    from .sources.odds import implied_prob
    m["book_p"] = m.price.map(implied_prob)
    lean_over = m.model_p_over > m.book_p
    hit = np.where(lean_over, m.over == 1, m.over == 0)
    return {"n": len(m), "weeks": int(m.groupby(["season", "week"]).ngroups),
            "brier_model": round(float(((m.model_p_over - m.over) ** 2).mean()), 4),
            "brier_book": round(float(((m.book_p - m.over) ** 2).mean()), 4),
            "lean_hit_rate": round(float(hit.mean()), 3),
            "note": "Book probability here is the single-side implied price (includes vig) when the opposite side was not stored."}


def matchups(season: int, week: int, offline=False, progress=lambda m: None) -> pd.DataFrame:
    """Team efficiency going into the week (prior games only, recent games weighted more),
    offense vs the opponent's defense. From free NFL play-by-play (nflverse)."""
    from .models.features import team_metric_priors
    sched = nv.schedules(offline=offline)
    wk = sched[(sched.season == season) & (sched.week == week) & (sched.game_type == "REG")]
    if wk.empty:
        raise StepError("Matchups", f"No games for {season} week {week}.", "", "Pick another week.")
    tm = nv.team_metrics(range(season - 1, season + 1), offline=offline, progress=progress)
    have = set(tm[(tm.season == season) & (tm.week == week)].team)
    fut = pd.DataFrame([{"team": t, "season": season, "week": week}
                        for t in (set(wk.home_team) | set(wk.away_team)) - have])
    pr = team_metric_priors(pd.concat([tm, fut], ignore_index=True))
    pr = pr[(pr.season == season) & (pr.week == week)].drop_duplicates("team").set_index("team")
    rows = []
    for g in wk.itertuples():
        for t, o, side in ((g.away_team, g.home_team, "@"), (g.home_team, g.away_team, "vs")):
            if t not in pr.index or o not in pr.index:
                continue
            a, d = pr.loc[t], pr.loc[o]
            rows.append({
                "Team": t, "Opp": f"{side} {o}",
                "Off EPA/play": a.e_off_epa, "Opp def EPA allowed": d.e_def_epa,
                "Pass edge": a.e_off_pass_epa + d.e_def_pass_epa, "Run edge": a.e_off_rush_epa + d.e_def_rush_epa,
                "Success rate": a.e_off_sr, "Explosive %": a.e_off_explosive * 100,
                "Pass rate over exp. %": a.e_off_proe, "Red zone TD %": a.e_off_rz_rate * 100,
                "Sack rate %": a.e_off_sack_rate * 100, "Opp sack rate %": d.e_def_sack_rate * 100,
                "Plays/game": a.e_off_plays,
            })
    return pd.DataFrame(rows).round(3)


# ------------------------------------------------------------------ simplified props view
BOOK_NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars",
              "fanatics": "Fanatics", "espnbet": "ESPN BET", "betrivers": "BetRivers", "ballybet": "Bally Bet",
              "hardrockbet": "Hard Rock", "betonlineag": "BetOnline", "bovada": "Bovada", "mybookieag": "MyBookie",
              "lowvig": "LowVig", "betus": "BetUS", "fliff": "Fliff", "pointsbetus": "PointsBet", "wynnbet": "WynnBET",
              "unibet_us": "Unibet", "superbook": "SuperBook", "betparx": "betPARX", "espnbet_us": "ESPN BET"}
STAT_NAMES = {"pass_yds": "Pass yds", "pass_att": "Pass att", "pass_cmp": "Completions", "pass_td": "Pass TDs",
              "rush_yds": "Rush yds", "rush_att": "Rush att", "rec": "Receptions", "rec_yds": "Rec yds", "any_td": "Anytime TD"}
CONSENSUS = "All books (consensus)"
# Calibration (weeks 6–9 of 2026, 1,131 graded props, one per player-stat-week): the model's direction is right but
# its probabilities run too far from 50% (says 24% → 34% happened; says 64% → 49%). Mixing it with the market's
# no-vig price in log-odds, 40% model / 60% market, scored better than either alone (Brier .2451 vs market .2472,
# model .2495; .2462 when each week was held out). "Fair %" uses this; the Lean still comes from the model-vs-market
# gap, which ranks props the same way. The model's Under tilt is not a bias: Overs hit 46.2%, the model said 45.6%,
# the market 49.6%.
# Week 10 recheck (weeks 6–10, 1,659 props): 30% and 40% tie (Brier .2447 vs .2446; market alone .2478), and the 2024
# full-season backtest put the model's share at about 28% — so 30%, the value both agree on.
MODEL_WEIGHT = 0.30
# FantasyPros test (Nov 26; 2025 full season, 2,454 props, + 2026 weeks 6–11, 2,194 props; FantasyPros' stat lines turned
# into chances with the model's own error ranges): FantasyPros alone was as accurate as the market (Brier .2508 vs .2500
# in 2025, .2476 = .2476 in 2026) and added information beyond the market in BOTH seasons (z 2.75, 4.18); the model
# did in 2026 (z 4.0) but not 2025 (z 0.8). Mixing 10% model / 30% FantasyPros / 60% market beat the 30% model mix in
# both (2025 .2494 vs .2504, 2026 .2451 vs .2455). So with FantasyPros numbers, Fair % uses that mix.
FAIR_W_MODEL, FAIR_W_FP = 0.10, 0.30


def fair_prob(model_p, market_p, w: float = MODEL_WEIGHT, fp_p=None):
    """Calibrated chance mixed in log-odds: model + market (30/70), or model + FantasyPros + market (10/30/60)
    where FantasyPros' chance is known. Works on scalars or arrays."""
    clip = lambda x: np.clip(np.asarray(x, dtype=float), 0.02, 0.98)
    lg = lambda x: np.log(x / (1 - x))
    mp, bp = clip(model_p), clip(market_p)
    z = w * lg(mp) + (1 - w) * lg(bp)
    if fp_p is not None:
        fr = np.asarray(fp_p, dtype=float)
        has = ~np.isnan(fr)
        if has.any():
            z3 = FAIR_W_MODEL * lg(mp) + FAIR_W_FP * lg(clip(np.where(has, fr, 0.5))) + (1 - FAIR_W_MODEL - FAIR_W_FP) * lg(bp)
            z = np.where(has, z3, z)
    out = 1 / (1 + np.exp(-z))
    return float(out) if np.ndim(out) == 0 else out


LEAN_MIN, LEAN_STRONG = 8.0, 15.0    # props: model vs market gap (points) for a lean / a ★ (see MIN_DIFF notes)
# Games: the game model has not beaten closing lines (2023–25 backtest, and weeks 6–7 of 2026: its margin and
# total misses were larger than the market's, and its 3+ point disagreements went 1 of 8 against the spread),
# so no side is recommended and no bet slip is offered. Set a number (e.g. 4.0) to show slips again.
GAME_LEAN = None
# Books licensed in the US states BeatNFL users bet in (offshore books left out). Settings → "My sportsbooks".
DEFAULT_BOOKS = ["draftkings", "fanduel", "betmgm", "williamhill_us", "fanatics", "espnbet", "betrivers",
                 "hardrockbet", "ballybet", "betparx"]


def _best(rows: pd.DataFrame, price_col: str, link_col: str, order: list | None = None):
    """(price, book, link) of the best price in rows — highest payout. Ties: a book that gives a betslip link,
    then the one listed first in `order` (your My sportsbooks order). (nan, '', None) when none.
    `book` names every book tied at that price, joined with ' = ' (the first is the one the slip opens)."""
    r = (rows[rows[price_col].notna()] if price_col in rows else rows.iloc[0:0]).reset_index(drop=True)
    if r.empty:
        return np.nan, "", None
    has = r[link_col].map(lambda v: isinstance(v, str)) if link_col in r else pd.Series(False, index=r.index)
    rank = {b: i for i, b in enumerate(order or [])}
    r = r.assign(_d=r[price_col].map(_dec).round(6), _l=has, _o=r.book.map(lambda b: rank.get(b, len(rank))))
    top = r[r._d == r._d.max()].sort_values(["_l", "_o"], ascending=[False, True])   # a slip first, then your order
    first = top.iloc[0]
    tied = [first.book] + [b for b in dict.fromkeys(top.sort_values("_o").book) if b != first.book]
    return float(first[price_col]), " = ".join(tied), (first[link_col] if link_col in r else None)


def book_name(key: str) -> str:
    if isinstance(key, str) and " = " in key:                 # several books tied at the best price
        return " = ".join(book_name(k) for k in key.split(" = "))
    return BOOK_NAMES.get(key, str(key).replace("_", " ").title())


def _odds(v) -> str:
    try:
        v = int(round(float(v)))
    except (TypeError, ValueError):
        return ""
    return f"+{v}" if v > 0 else str(v)


def _side_pct(p_over, sides) -> np.ndarray:
    """Chance for the side shown in the row (the Under's chance on Under leans; the Over/Yes otherwise), in %."""
    p = pd.to_numeric(pd.Series(np.asarray(p_over, dtype=float)), errors="coerce").values
    return np.round(np.where(np.asarray(sides) == "Under", 1 - p, p) * 100, 1)


def props_view(b: pd.DataFrame, game: str | None = None, book: str = CONSENSUS, sort: str = "Best bets",
               books: list | None = None, include_started: bool = False) -> pd.DataFrame:
    """One readable row per player/prop (consensus across books) or per book.

    Over/under props: book % is no-vig (over and under prices paired).
    Anytime TD: books quote only "Yes", so book % includes the book's margin — it runs high.
    A TD prop is flagged only when the model is above the book (a 'No' lean would mostly be the margin)."""
    if b is None or b.empty:
        return pd.DataFrame()
    d = b.copy()
    if "model_median" not in d:
        d["model_median"] = d.model_pred.where(d.stat != "any_td")
    if not include_started and "commence" in d:
        d = d[~started(d.commence).values]           # games that kicked off: their pre-game props are gone
    if game and game != "All games":
        d = d[d.game == game]
    d["Book"] = d.book.map(book_name)
    if book != CONSENSUS:
        d = d[d.Book == book]
    if d.empty:
        return pd.DataFrame()
    for c in ("link", "under_link"):
        if c not in d:
            d[c] = None
    td = d.stat == "any_td"
    if book == CONSENSUS:
        # best price for each side among your sportsbooks, at the most-quoted line; slips open that book
        mine = d[d.book.isin(books)] if books else d
        best = []
        for (gm_, pl_, st_), x in mine.groupby(["game", "player", "stat"]):
            ln = x.line.mode().iloc[0] if x.line.notna().any() else np.nan
            x = x[x.line == ln] if pd.notna(ln) else x
            po, bo, lo = _best(x, "price", "link", books)
            pu, bu, lu = _best(x, "under_price", "under_link", books)
            best.append({"game": gm_, "player": pl_, "stat": st_, "best_line": ln, "best_over": po, "over_book": bo,
                         "link": lo, "best_under": pu, "under_book": bu, "under_link": lu})
        slips = pd.DataFrame(best, columns=["game", "player", "stat", "best_line", "best_over", "over_book", "link",
                                            "best_under", "under_book", "under_link"]).set_index(["game", "player", "stat"])
        g = d.groupby(["game", "player", "stat"], as_index=False).agg(
            line=("line", "median"), price=("price", "median"), under_price=("under_price", "median"),
            model_pred=("model_pred", "first"),
            model_median=("model_median", "first"),
            model_p_over=("model_p_over", "first"), book_p_over=("book_p_over", "median"), books=("book", "nunique"),
            **({"fp_p_over": ("fp_p_over", "first"), "lean_p_over": ("lean_p_over", "first")} if "lean_p_over" in b else {}))
        g["Book"] = g.books.map(lambda n: f"{n} book" + ("s" if n != 1 else ""))
        g = g.merge(slips.reset_index(), on=["game", "player", "stat"], how="left")
        d, td = g, g.stat == "any_td"
    if "lean_p_over" not in d:
        d["lean_p_over"], d["fp_p_over"] = d.model_p_over, np.nan
    diff = (d.lean_p_over - d.book_p_over) * 100
    strong, lean = diff.abs() >= LEAN_STRONG, diff.abs() >= LEAN_MIN

    def label(i):
        if pd.isna(diff[i]):
            return "no forecast"
        if td[i]:
            return ("Yes ★" if diff[i] >= LEAN_STRONG else "Yes") if diff[i] >= LEAN_MIN else "—"
        if not lean[i]:
            return "—"
        side = "Over" if diff[i] > 0 else "Under"
        return side + (" ★" if strong[i] else "")
    # the recommended side only: its best price (all-books view) or this book's price, and its betslip
    cons = "best_over" in d
    sides, bet_txt, bet_odds, bet_book, bet_slip = [], [], [], [], []
    bet_ln = {}
    for i in d.index:
        lab = label(i)
        side = "Yes" if lab.startswith("Yes") else "Over" if lab.startswith("Over") else "Under" if lab.startswith("Under") else ""
        sides.append(side)
        if not side:
            bet_txt.append(""); bet_odds.append(np.nan); bet_book.append(""); bet_slip.append(None)
            continue
        over = side in ("Over", "Yes")
        ln = d.at[i, "best_line"] if cons and pd.notna(d.at[i, "best_line"]) else d.at[i, "line"]
        bet_txt.append("Yes — anytime TD" if side == "Yes" else f"{side} {ln:g}")
        bet_ln[i] = ln
        if cons:
            bet_odds.append(d.at[i, "best_over" if over else "best_under"])
            bk = d.at[i, "over_book" if over else "under_book"]
            bet_book.append(book_name(bk) if isinstance(bk, str) and bk else "")
        else:
            bet_odds.append(d.at[i, "price" if over else "under_price"])
            bet_book.append(d.at[i, "Book"])
        bet_slip.append(odds.bet_link(d.at[i, "link" if over else "under_link"]))
    fair_over = pd.Series([np.nan if s == "any_td" else float(fair_prob(m, b_, fp_p=f_)) if pd.notna(m) and pd.notna(b_) else np.nan
                           for s, m, b_, f_ in zip(d.stat, d.model_p_over, d.book_p_over, d.fp_p_over)], index=d.index)
    out = pd.DataFrame({
        "Game": d.game.values,
        "Player": d.player.values,
        "Prop": [("Anytime TD*" if s == "any_td" else f"{STAT_NAMES.get(s, s)} {l:g}") for s, l in zip(d.stat, d.line)],
        "Book": d.Book.values,
        "Side": [sd if sd else "Over" for sd in sides],
        "Odds": [np.round(u) if sd == "Under" and pd.notna(u) else np.round(o) if pd.notna(o) else np.nan
                 for sd, o, u in zip(sides, pd.to_numeric(d.price, errors="coerce"),
                                     pd.to_numeric(d.under_price, errors="coerce") if "under_price" in d else [np.nan] * len(d))],
        "Model median": [(np.nan if s == "any_td" else m) for s, m in zip(d.stat, d.model_median)],
        "Model %": _side_pct(d.model_p_over, sides),
        "FP %": _side_pct(d.fp_p_over, sides),
        "Book %": _side_pct(d.book_p_over, sides),
        "Fair %": _side_pct(fair_over, sides),
        "Edge": diff.abs().round(1).values,
        "Lean": [label(i) for i in d.index],
        "Bet": bet_txt,
        "Bet odds": bet_odds,
        "Best book": bet_book,
        "Bet slip": bet_slip,
        "_key": [f"{a}|{b_}|{c}" for a, b_, c in zip(d.game, d.player, d.stat)],
        "_side": sides,
        "_diff": diff.abs().values, "_book": d.Book.values,
        "_nbooks": (d.books.values if "books" in d else np.ones(len(d))),
        "_line_moved": [bool(i in bet_ln and pd.notna(bet_ln[i]) and pd.notna(l) and abs(bet_ln[i] - l) > 1e-9)
                        for i, l in zip(d.index, d.line)],
    })
    # expected return of the recommended side at its bet price, if Fair % is right (not for anytime TD)
    fair_side = np.where(out._side.isin(["Over", "Under"]), out["Fair %"] / 100, np.nan)   # already the bet side
    decs = pd.Series([_dec(o) if pd.notna(o) else np.nan for o in out["Bet odds"]], index=out.index)
    out.insert(out.columns.get_loc("Bet odds") + 1, "Exp. return %", np.round((fair_side * decs - 1) * 100, 1))
    if sort == "Best bets":
        out = best_bets_order(out)
    elif sort == "Sportsbook":
        out = out.sort_values(["_book", "Game", "Player"])
    elif sort == "Player":
        out = out.sort_values(["Player", "Prop", "_book"])
    else:
        out = out.sort_values("_diff", ascending=False, na_position="last")
    return out.drop(columns=["_diff", "_book"]).reset_index(drop=True)


BEST_MAX_GAP = 35.0   # past this the model is more often missing news than right
BEST_MIN_BOOKS = 4


def best_bets_order(v: pd.DataFrame) -> pd.DataFrame:
    """Best bets first: leans (8+ pts, either side) that pass every check — gap under 35 pts, quoted by 4+ books,
    a price to bet, and every other projection agreeing (when the Agree column is there) — ranked by expected
    return; then the leans that miss a check, then everything else. Adds a ✓ column naming any check missed."""
    if v.empty:
        return v
    side = v["_side"].isin(["Over", "Under"])
    gap = v["_diff"] if "_diff" in v else v["Edge"]
    nb = v["_nbooks"] if "_nbooks" in v else pd.Series(BEST_MIN_BOOKS, index=v.index)
    miss = []
    for i in v.index:
        m = []
        if not side[i]:
            miss.append(None); continue
        if gap[i] > BEST_MAX_GAP:
            m.append("gap 35+")
        if nb[i] < BEST_MIN_BOOKS:
            m.append(f"{int(nb[i])} book" + ("s" if nb[i] != 1 else ""))
        if pd.isna(v.at[i, "Bet odds"]):
            m.append("no price")
        if "_line_moved" in v and v.at[i, "_line_moved"]:
            m.append("line differs")             # Fair % and the return are for the consensus line, not the bet's
        if "Agree" in v and isinstance(v.at[i, "Agree"], str) and " of " in v.at[i, "Agree"]:
            a, n = v.at[i, "Agree"].split(" of ")
            if a != n:
                m.append("not all agree")
        miss.append(m)
    tier = [2 if m is None else (0 if not m else 1) for m in miss]
    chk = ["" if m is None else ("✓" if not m else "✗ " + ", ".join(m)) for m in miss]
    v = v.assign(_tier=tier, _er=v["Exp. return %"].fillna(-999))
    if "Checks" in v:
        v["Checks"] = chk
    else:
        v.insert(v.columns.get_loc("Lean") + 1, "Checks", chk)
    return v.sort_values(["_tier", "_er", "_diff" if "_diff" in v else "Edge"],
                         ascending=[True, False, False]).drop(columns=["_tier", "_er"])


# ------------------------------------------------------------------ FantasyPros stat lines in forecasts
def blend_fp_stats(fc: pd.DataFrame, fp: pd.DataFrame, weights: dict) -> tuple[pd.DataFrame, int]:
    """Mix FantasyPros' projected stats into the model's stat forecasts, by the tested share per stat
    (Evidence → FantasyPros vs Sleeper vs model). Players FantasyPros doesn't list keep the model's number.
    Returns (forecasts, players blended)."""
    if fc is None or fc.empty or fp is None or fp.empty or not weights:
        return fc, 0
    from .names import match_key
    f = fc.copy()
    f["_key"] = [match_key(n, p, t) for n, p, t in zip(f.name, f.position, f.team)]
    src = fp.drop_duplicates("key").set_index("key")
    hit = f._key.isin(src.index)
    for stat, w in weights.items():
        col, fcol = f"p_{stat}", f"fp_{stat}"
        if not w or col not in f or fcol not in src:
            continue
        v = pd.to_numeric(f.loc[hit, "_key"].map(src[fcol]), errors="coerce")
        ok = v.notna() & f.loc[hit, col].notna()
        idx = v[ok].index
        f.loc[idx, col] = (1 - w) * f.loc[idx, col] + w * v[ok]
    f["fp_blended"] = hit
    return f.drop(columns="_key"), int(hit.sum())


# ------------------------------------------------------------------ midweek picks + closing-line grading
# The rule being tested forward. 2025 backtest on real lines (one prop per player-game, 2,472 props):
# no edge overall; the only hint was Unders where the model sits 10+ points below the market
# (53.8% won, ROI +2.1% ± 4.6 — not proven). Picks therefore log that rule so it builds evidence.
# Updated after weeks 6–7 of 2026 (461 graded leans with both sides' real prices): leans of 4–8 points were
# break-even or worse (Unders −4%), 8+ points won (+16% ± 5), 15+ points most (Unders +29% ± 9, Overs +36% ± 13);
# Overs at 10+ did as well as Unders. 2025 (older model, full season) showed the same order: 4+ −1.4%,
# 8+ +0.2%, 10+ +2.6%. So: a lean starts at 8 points, ★ at 15, and the picks rule logs both sides at 10+
# (FantasyPros must agree) — tracked by side so the Overs addition is judged on its own.
# Week 9 check (weeks 6–9, best price across books): Unders 10+ won 61.9%, ROI +18.7% ± 5.4 (wk 9 +23%); Overs 10+
# +5.3% ± 10 — unproven but not losing, so both stay. Logged picks (FantasyPros agreeing): 166-77, +29% ± 6.
# Lines barely move after picks are logged (unchanged 58%, toward 28%, away 14%), so the record isn't yet
# confirmed by the closing line — keep tracking.
# 2024 full season on real lines (2,273 props, model trained before 2024): model alone Brier .2540 vs market .2497,
# but it adds information beyond the market (logistic coef .28, z 2.9 — the same ~30–40% model share as MODEL_WEIGHT).
# Picks rule: 4+ −0.6%, 8+ +1.4% ± 3.3, 10+ +1.9% ± 3.9, 15+ +6.9% ± 6.0; Overs ≥ Unders; lines moved toward 39% /
# away 39%. Same order as 2025 (10+ +2.6%). So bigger gaps are better, but the long-run edge is a few percent — the
# 2026 +29% is mostly a good run. By stat (10+): pass yds +21.5% (2025 +8.5%), rush +3.4% (+5.5%), rec yds −10%
# (−1.2%; 2026 live +25%) — mixed, so no stat is dropped yet.
# Week 10: picks 32-35 one per prop (−14% ± 11; Overs +11%, Unders −30%), the model's chances worse than the market's
# (Brier .2664 vs .2497). Season 2026: 198-113, +19.5% ± 5.2 — still consistent with a small real edge plus a hot start.
# v2.8 (Nov 26 test, best price): the 10+ rule on the model alone −0.7% ± 3.5 (2025) / +10.1% ± 3.4 (2026); with
# "FantasyPros agrees" +0.9% / +11.5%; on FantasyPros alone +8.0% ± 5.8 / +9.4% ± 5.2; on the average of model and
# FantasyPros +3.2% ± 5.3 / +15.1% ± 4.7 (+10.1% ± 3.5 together; 15+ +16.8% / +26.7%). The rule now uses the average.
# Dec 4 recheck with all 18 weeks of 2025 (3,015 props) + 2026 weeks 6–12 (2,862): average 10+ +6.2% ± 4.8 / +12.7% ± 4.2,
# +10.0% ± 3.1 together (model alone −0.6% / +8.3%). 15+ on the average was flat in 2025 (n=81), so ★ isn't a bet-size cue.
# Fair 10% model / 30% FantasyPros stayed the best mix in both seasons.
# Dec 4, four seasons (2023–26, 9,908 props): average 10+ +5.6 / +9.5 / +6.2 / +12.7% (+9.2% ± 2.6, every season up);
# model alone +5.0% ± 1.9 (2025 negative); FantasyPros alone +3.3% (2023 −10%); old "FantasyPros agrees" +7.9% ± 2.2
# on 40% more bets. Fair 10/30 had the best or tied-best Brier in all four seasons.
MIN_DIFF = 10.0
PICK_SIDES = ("Under", "Over")


def _dec(american) -> float:
    a = float(american)
    return 1 + (a / 100 if a > 0 else 100 / -a)


def midweek_picks(board: pd.DataFrame, fp: pd.DataFrame | None = None, min_diff: float = MIN_DIFF,
                  need_fp: bool = True, sides=PICK_SIDES, books: list | None = None) -> pd.DataFrame:
    """Props where the model differs from the market by min_diff+ points and (when FantasyPros numbers
    are available) FantasyPros points the same way. One row per prop with the best price across books.
    Information only — a research list to track against the closing line, not betting advice."""
    if board is None or board.empty:
        return pd.DataFrame()
    b = board.copy()
    fpi = None
    if fp is not None and not fp.empty:
        f = fp[fp.pos != "DST"].assign(nn=lambda d: d.name.map(norm_name)).drop_duplicates("nn", keep=False)
        fpi = f.set_index("nn")
    rows = []
    for (game, player, stat, line), g in b.groupby(["game", "player", "stat", "line"], dropna=False):
        mp = g.model_p_over.iloc[0]
        lp = g.lean_p_over.iloc[0] if "lean_p_over" in g else mp
        fpp = g.fp_p_over.iloc[0] if "fp_p_over" in g else np.nan
        bp = float(g.book_p_over.median())
        if pd.isna(mp) or pd.isna(bp):
            continue
        diff = (lp - bp) * 100              # model and FantasyPros averaged where FantasyPros has a number
        td = stat == "any_td"
        if abs(diff) < min_diff or (td and diff < 0):
            continue                       # a TD "No" lean is mostly the book's one-sided margin
        side = ("Yes" if td else "Over") if diff > 0 else "Under"
        if sides and side not in sides:
            continue
        # FantasyPros direction
        fp_val, agrees = np.nan, None
        if fpi is not None:
            nn = norm_name(player)
            col = f"fp_{stat}"
            if nn in fpi.index and col in fpi.columns and pd.notna(fpi.at[nn, col]):
                fp_val = float(fpi.at[nn, col])
                ref = bp if td else line
                agrees = (fp_val > ref) if side in ("Over", "Yes") else (fp_val < ref)
        if need_fp and fpi is not None and not agrees and pd.isna(fpp):
            continue                       # (with FantasyPros' chance in the average, it already votes)
        # best price for the side across your books at this exact line
        gb = g[g.book.isin(books)] if books else g
        if gb.empty:
            continue
        g = gb
        prices = g.price if side in ("Over", "Yes") else g.under_price
        ok = prices.notna()
        if not ok.any():
            continue
        rank = {bk_: i_ for i_, bk_ in enumerate(books or [])}
        cand = pd.DataFrame({"d": prices[ok].map(_dec).round(6), "o": g.book[ok].map(lambda x: rank.get(x, len(rank)))})
        best_i = cand.sort_values(["d", "o"], ascending=[False, True]).index[0]     # ties → your first-listed book
        price = float(prices[best_i])
        lk_col = "link" if side in ("Over", "Yes") else "under_link"
        slip = g[lk_col][best_i] if lk_col in g else None
        m_side = bp if side in ("Over", "Yes") else 1 - bp
        mo_side = lp if side in ("Over", "Yes") else 1 - lp     # BeatNFL's chance (model + FantasyPros), the lean's own
        fair = np.nan if td else float(fair_prob(mp, bp, fp_p=fpp))
        fair_side = np.nan if td else (fair if side == "Over" else 1 - fair)
        dec = _dec(price)
        rows.append({"game": game, "event_id": g.event_id.iloc[0] if "event_id" in g else "",
                     "commence": g.commence.iloc[0] if "commence" in g else "", "player": player, "stat": stat,
                     "market": g.market.iloc[0] if "market" in g else "", "line": line, "side": side,
                     "book": g.book[best_i], "price": price, "market_p": round(m_side, 4), "model_p": round(mo_side, 4),
                     "fp_proj": fp_val, "model_median": g.model_median.iloc[0] if "model_median" in g else np.nan,
                     "fp_agrees": agrees, "edge_market": round((m_side * dec - 1) * 100, 1),
                     "edge_model": round((mo_side * dec - 1) * 100, 1), "diff": round(abs(diff), 1),
                     "fair_p": round(fair_side, 4) if pd.notna(fair_side) else np.nan,
                     "edge_fair": round((fair_side * dec - 1) * 100, 1) if pd.notna(fair_side) else np.nan,
                     "source": "model+FantasyPros" if agrees else "model", "link": slip})
    out = pd.DataFrame(rows)
    return out.sort_values("diff", ascending=False).reset_index(drop=True) if not out.empty else out


def picks_view(p: pd.DataFrame) -> pd.DataFrame:
    """Readable midweek list."""
    if p is None or p.empty:
        return pd.DataFrame()
    kick = pd.to_datetime(p.commence, utc=True, errors="coerce").dt.tz_convert("America/New_York")
    return pd.DataFrame({
        "Game": p.game, "Kickoff (ET)": [k.strftime("%a %-I:%M %p") if pd.notna(k) else "" for k in kick],
        "Player": p.player,
        "Prop": [("Anytime TD" if s == "any_td" else f"{STAT_NAMES.get(s, s)} {l:g}") for s, l in zip(p.stat, p.line)],
        "Side": p.side, "Best odds": p.price.round(), "Book": p.book.map(book_name),
        "Market %": (p.market_p * 100).round(1), "BeatNFL %": (p.model_p * 100).round(1),
        "Fair %": (p.fair_p * 100).round(1) if "fair_p" in p else np.nan,
        "Expected return %": p.edge_fair if "edge_fair" in p else np.nan,
        "FantasyPros": p.fp_proj.round(2) if "fp_proj" in p else np.nan,
        "Model median": p.model_median.round(1) if "model_median" in p else np.nan,
        "Edge at best price %": p.edge_market,
        "Bet slip": [odds.bet_link(x) for x in p.link] if "link" in p else None,
    })


def capture_close(key: str, within_h: float = 4.0, offline=False, progress=lambda m: None) -> dict:
    """Pull current prices for logged picks whose games start within `within_h` hours (the closing prices).
    Costs one Odds API credit per market per game, only for games/markets with picks."""
    pk = storage.picks()
    if pk.empty:
        return {"games": 0, "credits": 0}
    now = pd.Timestamp.now(tz="UTC")
    k = pd.to_datetime(pk.commence, utc=True, errors="coerce")
    due = pk[(k > now) & (k <= now + pd.Timedelta(hours=within_h))]
    credits = 0
    for ev, g in due.groupby("event_id"):
        mk = sorted(set(g.market.dropna()))
        if not ev or not mk:
            continue
        progress(f"Closing prices: {g.game.iloc[0]}")
        p = odds.props(key, ev, mk, offline=offline)
        storage.save_prop_prices(p)
        credits += len(mk)
    return {"games": int(due.event_id.nunique()), "credits": credits}


def _close_prob(prices: pd.DataFrame, r) -> float:
    """Market's no-vig chance for the pick's side from the last prices seen before kickoff."""
    if prices.empty:
        return np.nan
    q = prices[(prices.event_id == r.event_id) & (prices.player == r.player) & (prices.market == r.market)]
    if r.stat != "any_td":
        q = q[np.isclose(q.line.astype(float), float(r.line))]
    q = q[pd.to_datetime(q.retrieved_utc, utc=True) < pd.to_datetime(r.commence, utc=True)]
    if q.empty:
        return np.nan
    last = q.sort_values("retrieved_utc").groupby(["book", "side"]).tail(1)
    if r.stat == "any_td":
        y = last[last.side == "Yes"].price.map(odds.implied_prob)
        return float(y.median()) if len(y) else np.nan
    pv = last.pivot_table(index="book", columns="side", values="price", aggfunc="last")
    if not {"Over", "Under"} <= set(pv.columns):
        return np.nan
    po = [odds.no_vig(odds.implied_prob(o), odds.implied_prob(u)) for o, u in zip(pv.Over, pv.Under) if pd.notna(o) and pd.notna(u)]
    if not po:
        return np.nan
    p_over = float(np.median(po))
    return p_over if r.side in ("Over", "Yes") else 1 - p_over


def grade_picks(offline=False) -> tuple[pd.DataFrame, dict]:
    """Every logged pick: result once the game is final, and closing-line value (CLV) — whether the
    logged price beat the market's last pre-kickoff price. CLV is the fast, honest test of an edge."""
    pk = storage.picks()
    if pk.empty:
        return pd.DataFrame(), {"n": 0}
    prices = storage.prop_prices(sorted(set(pk.event_id.dropna())))
    started = pd.to_datetime(pk.commence, utc=True, errors="coerce") <= pd.Timestamp.now(tz="UTC")
    # the close is only known once the game has started; before that the latest price is not a close
    pk["close_p"] = [_close_prob(prices, r) if go else np.nan for r, go in zip(pk.itertuples(), started)]
    pk["taken_p"] = pk.price.map(odds.implied_prob)
    pk["clv"] = ((pk.close_p - pk.taken_p) * 100).round(1)   # + = your price was better than the close
    # CLV above counts the book's margin against you (a −110 price that never moves scores about −2.4). Line
    # movement compares like with like — the market's no-vig chance when logged vs at kickoff: + = moved your way.
    pk["line_move"] = ((pk.close_p - pk.market_p) * 100).round(1) if "market_p" in pk else np.nan
    # results
    seasons = sorted(set(pk.season.astype(int)))
    try:
        from .models.features import tidy_stats
        t = tidy_stats(nv.weekly_stats(seasons, offline=offline)).assign(nn=lambda d: d.name.map(norm_name))
    except StepError:
        t = pd.DataFrame()
    pk["nn"] = pk.player.map(norm_name)
    res = []
    for r in pk.itertuples():
        hit = t[(t.season == r.season) & (t.week == r.week) & (t.nn == r.nn)] if not t.empty else t
        if hit.empty or r.stat not in hit:
            res.append((np.nan, ""))
            continue
        a = float(hit[r.stat].iloc[0])
        if r.stat == "any_td":
            won = a > 0
            res.append((a, "won" if won else "lost"))
            continue
        if a == r.line:
            res.append((a, "push"))
        else:
            res.append((a, "won" if (a > r.line) == (r.side == "Over") else "lost"))
    pk["actual"], pk["result"] = [x[0] for x in res], [x[1] for x in res]
    pk["units"] = [(_dec(p) - 1) if rs == "won" else (-1.0 if rs == "lost" else 0.0) for p, rs in zip(pk.price, pk.result)]
    done = pk[pk.result != ""]
    cl = pk[pk.clv.notna()]
    # one per prop: the same player/stat at several lines (alternate lines) is one decision, not several
    one = done.sort_values("created_utc").drop_duplicates(["season", "week", "player", "stat"]) if len(done) else done
    summary = {"n": len(pk), "graded": len(done),
               "props": len(one), "props_won": int((one.result == "won").sum()) if len(one) else 0,
               "props_roi": round(float(one.units.mean() * 100), 1) if len(one) else None,
               "props_roi_se": round(float(one.units.std(ddof=1) / np.sqrt(len(one)) * 100), 1) if len(one) > 1 else None,
               "by_side": {sd: {"props": len(x), "won": int((x.result == "won").sum()),
                                "roi": round(float(x.units.mean() * 100), 1)} for sd, x in one.groupby("side")} if len(one) else {},
               "by_source": {src: {"props": len(x), "won": int((x.result == "won").sum()),
                                   "roi": round(float(x.units.mean() * 100), 1),
                                   "clv": round(float(pk[pk.source == src].clv.mean()), 2) if pk[pk.source == src].clv.notna().any() else None}
                             for src, x in one.groupby(one.source.fillna("model"))} if len(one) else {}, "won": int((done.result == "won").sum()),
               "lost": int((done.result == "lost").sum()), "push": int((done.result == "push").sum()),
               "units": round(float(done.units.sum()), 2), "roi": round(float(done.units.mean() * 100), 1) if len(done) else None,
               "clv_n": len(cl), "clv_avg": round(float(cl.clv.mean()), 2) if len(cl) else None,
               "beat_close": round(float((cl.clv > 0).mean() * 100), 1) if len(cl) else None,
               "move_avg": round(float(cl.line_move.mean()), 2) if len(cl) and cl.line_move.notna().any() else None,
               "moved_toward": round(float((cl.line_move > 0).mean() * 100), 1) if len(cl) else None,
               "moved_away": round(float((cl.line_move < 0).mean() * 100), 1) if len(cl) else None}
    return pk.drop(columns=["nn"]), summary


def build_midweek(settings, season: int | None = None, week: int | None = None, markets=None, offline=False,
                  progress=lambda m: None) -> tuple[pd.DataFrame, dict]:
    """The whole midweek routine: forecasts (+ FantasyPros stat mix if tested), props from every book,
    flagged picks, logged with their best price. Used by the Picks tab and the scheduled Mac check."""
    from .models import train
    from .sources import sleeper
    if not settings.odds_api_key:
        raise StepError("Midweek picks", "No Odds API key set.", "Props come from The Odds API.",
                        "Paste your Odds API key in Settings.")
    sched = nv.schedules(offline=offline)
    if season is None or week is None:
        season, week = nv.upcoming_week(sched)
    progress("Forecasting players…")
    pm, dm, meta = train.get_models(offline=offline)
    try:
        spp, _ = sleeper.players(offline=offline)
    except StepError:
        spp = None
    lines = None
    try:
        lines = odds.consensus(odds.game_lines(settings.odds_api_key, offline=offline))
    except StepError:
        pass
    fc, _ = train.forecast_week(season, week, spp, pm, lines, offline=offline)
    fp, fp_note = None, "no FantasyPros key — model only"
    if settings.fantasypros_api_key:
        try:
            from .sources import fantasypros
            fp, _ = fantasypros.projections(settings.fantasypros_api_key, season, week, offline=offline)
            fp_note = "model + FantasyPros averaged"
            if settings.stat_weights:
                fc, _ = blend_fp_stats(fc, fp, settings.stat_weights)
        except StepError as e:
            fp_note = "FantasyPros unavailable (" + e.what + ") — model only"
    progress("Pulling props from every book…")
    board, info = props_board(settings.odds_api_key, season, week, fc, pm, markets or CORE_PROP_MARKETS,
                              offline=offline, progress=progress, fp=fp)
    picks = midweek_picks(board, fp, books=getattr(settings, "my_books", None) or None)
    if not picks.empty:
        picks = picks.assign(season=season, week=week)
        info["new"] = storage.save_picks(picks)
    else:
        info["new"] = 0
    # off-market prices at your books — logged for closing-line value, and summarized for the alert
    om = off_market(board[~started(board.commence).values] if "commence" in board else board,
                    getattr(settings, "my_books", None) or None)
    info["off_market"] = len(om)
    info["off_market_top"] = [f"{r.player} {r.side} {r.line:g} {STAT_NAMES.get(r.stat, r.stat).lower()} "
                              f"{_odds(r.price)} {book_name(r.book)} (+{r.ev * 100:.0f}%)" for r in om.head(3).itertuples()]
    if not om.empty:
        info["off_market_new"] = log_off_market(om, season, week)
    info.update({"season": season, "week": week, "fp_note": fp_note, "n": len(picks)})
    return picks, info


# ------------------------------------------------------------------ props edge engine: off-market prices
OFF_MARKET_EV = 0.03      # flag a price worth 3%+ more than the market's own fair chance


def off_market(board: pd.DataFrame, books: list | None = None, min_ev: float = OFF_MARKET_EV, min_books: int = 4,
               bankroll: float = 0.0, kelly: float = 0.25, max_stake: float = 0.02) -> pd.DataFrame:
    """Line shopping without any model: for each prop line quoted by several books, the market's fair chance is
    the median of the OTHER books' no-vig chances; a book whose price beats that fair chance by `min_ev` or more
    is out of line. This is the classic, measurable edge (closing-line value shows whether it holds).
    Stake = quarter-Kelly on that edge, capped at `max_stake` of the bankroll (0 = don't show stakes)."""
    if board is None or board.empty:
        return pd.DataFrame()
    b = board[(board.stat != "any_td") & board.price.notna() & board.under_price.notna() & board.line.notna()].copy()
    if b.empty:
        return pd.DataFrame()
    b["p_nv"] = [odds.no_vig(odds.implied_prob(o), odds.implied_prob(u)) for o, u in zip(b.price, b.under_price)]
    rows = []
    for (game, player, stat, line), g in b.groupby(["game", "player", "stat", "line"]):
        g = g.dropna(subset=["p_nv"]).drop_duplicates("book")
        if len(g) < min_books:
            continue
        for r in g.itertuples():
            if books and r.book not in books:
                continue
            fair = float(g[g.book != r.book].p_nv.median())
            for side, price, p, link in (("Over", r.price, fair, getattr(r, "link", None)),
                                         ("Under", r.under_price, 1 - fair, getattr(r, "under_link", None))):
                dec = _dec(price)
                ev = p * dec - 1
                if ev < min_ev:
                    continue
                k = max(0.0, (p * dec - 1) / (dec - 1)) * kelly
                rows.append({"game": game, "player": player, "stat": stat, "line": line, "side": side, "book": r.book,
                             "price": price, "fair_p": round(p, 4), "ev": round(ev, 4), "books": len(g),
                             "stake": round(min(k, max_stake) * bankroll, 2) if bankroll else np.nan,
                             "link": link, "event_id": getattr(r, "event_id", ""), "commence": getattr(r, "commence", ""),
                             "market": getattr(r, "market", ""), "model_p_over": getattr(r, "model_p_over", np.nan)})
    out = pd.DataFrame(rows)
    return out.sort_values("ev", ascending=False).reset_index(drop=True) if not out.empty else out


def off_market_view(o: pd.DataFrame) -> pd.DataFrame:
    if o is None or o.empty:
        return pd.DataFrame()
    model_side = [((m if sd == "Over" else 1 - m) * 100) if pd.notna(m) else np.nan for m, sd in zip(o.model_p_over, o.side)]
    return pd.DataFrame({
        "Game": o.game, "Player": o.player,
        "Bet": [f"{sd} {l:g} {STAT_NAMES.get(s, s).lower()}" for sd, l, s in zip(o.side, o.line, o.stat)],
        "Book": o.book.map(book_name), "Odds": o.price.round(), "Fair %": (o.fair_p * 100).round(1),
        "Edge %": (o.ev * 100).round(1), "Books": o.books, "Model %": np.round(model_side, 1),
        "Stake $": o.stake, "Slip": [odds.bet_link(x) for x in o.link]})


def log_off_market(o: pd.DataFrame, season: int, week: int) -> int:
    """Log off-market prices as picks (source 'off-market') so closing-line value grades them."""
    if o is None or o.empty:
        return 0
    p = o.assign(season=season, week=week, market_p=o.fair_p, model_p=np.nan, fp_proj=np.nan, model_median=np.nan,
                 source="off-market")
    return storage.save_picks(p)
