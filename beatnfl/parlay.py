"""Parlay builder — combine legs from Props and Games, price the parlay at each of your sportsbooks.

A parlay pays the product of its legs' decimal odds, and only at one book, so every leg has to be
offered there at the same line. For each of your books this shows whether all legs are available,
the combined odds and payout, and the chances:
  · market chance = product of each leg's no-vig market chance (the fair price of the parlay)
  · model chance  = product of BeatNFL's chances for each leg
Both assume the legs are independent. Legs from the SAME game are related (a QB's yards and his
receiver's yards rise together), and books price same-game parlays with their own correlation model,
so the combined odds here are only a guide for those — the book's betslip shows the real price.
Every leg's betslip link is listed for the chosen book: open them one after another and they collect in
the book's betslip, where you pick "Parlay" and place it yourself. Information only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .research import STAT_NAMES, _dec, book_name
from .sources import odds


def american(dec: float) -> float:
    if not dec or np.isnan(dec) or dec <= 1:
        return np.nan
    return round((dec - 1) * 100) if dec >= 2 else round(-100 / (dec - 1))


def _closest_per_book(x: pd.DataFrame, want) -> pd.DataFrame:
    """One row per book: its line closest to `want` (books often hang a half point apart)."""
    if x.empty or pd.isna(want) or "line" not in x or x.line.isna().all():
        return x.drop_duplicates("book")
    return (x.assign(_gap=(x.line - want).abs()).sort_values(["book", "_gap"]).drop_duplicates("book")
             .drop(columns="_gap"))


def prop_leg(board: pd.DataFrame, key: str, side: str = "Over") -> dict | None:
    """A player-prop leg from the props board (key = 'game|player|stat'). Both sides' prices are kept so the
    side can be switched later."""
    game, player, stat = key.split("|", 2)
    g = board[(board.game == game) & (board.player == player) & (board.stat == stat)]
    if g.empty:
        return None
    ln = g.line.mode().iloc[0] if g.line.notna().any() else np.nan
    x = g[g.line == ln] if pd.notna(ln) else g                       # chances are for the most-quoted line
    quotes = [{"book": r.book, "line": r.line, "over": r.price, "under": getattr(r, "under_price", np.nan),
               "over_link": getattr(r, "link", None), "under_link": getattr(r, "under_link", None)}
              for r in _closest_per_book(g, ln).itertuples()]                  # every book, at its nearest line
    td = stat == "any_td"
    kick = x.commence.iloc[0] if "commence" in x else None
    return {"kind": "prop", "id": f"prop|{key}", "game": game, "player": player, "stat": stat, "line": ln, "kick": kick,
            "side": "Yes" if td else (side if side in ("Over", "Under") else "Over"),
            # BeatNFL's chance: model and FantasyPros averaged (the same number the lean comes from)
            "model_p_over": (float(x.lean_p_over.iloc[0]) if "lean_p_over" in x and pd.notna(x.lean_p_over.iloc[0])
                             else float(x.model_p_over.iloc[0]) if pd.notna(x.model_p_over.iloc[0]) else np.nan),
            "market_p_over": float(x.book_p_over.median()) if x.book_p_over.notna().any() else np.nan,
            "quotes": quotes}


def game_leg(row: dict, raw: pd.DataFrame | None) -> dict:
    """A spread / moneyline / total leg from one row of the Games chances table."""
    mk = {"Spread": "spreads", "Moneyline": "h2h", "Total": "totals"}[row["Bet type"]]
    parts = str(row["Side"]).split()
    quotes = []
    if raw is not None and not raw.empty:
        r = raw.assign(Game=raw.away + " @ " + raw.home)
        x = r[(r.Game == row["Game"]) & (r.market == mk) & (r.side.astype(str) == parts[0])]
        want = np.nan
        if mk != "h2h" and len(parts) > 1:
            want = 0.0 if parts[1] == "PK" else pd.to_numeric(parts[1], errors="coerce")
            if pd.isna(want) and x.line.notna().any():
                want = x.line.mode().iloc[0]
        x = _closest_per_book(x, want)
        quotes = [{"book": q.book, "line": q.line, "over": q.price, "under": np.nan,
                   "over_link": getattr(q, "link", None), "under_link": None} for q in x.itertuples()]
    return {"kind": "game", "id": f"game|{row['Game']}|{row['Bet type']}|{row['Side']}", "game": row["Game"],
            "line": want if mk != "h2h" else np.nan,
            "kick": str(row.get("_kick")) if row.get("_kick") is not None else None,
            "label": f"{row['Side']} ({row['Bet type'].lower()})", "side": "Bet",
            "model_p_over": row["Model %"] / 100 if pd.notna(row.get("Model %")) else np.nan,
            "market_p_over": row["Market %"] / 100 if pd.notna(row.get("Market %")) else np.nan, "quotes": quotes}


def _taking_over(leg: dict) -> bool:
    return leg["side"] in ("Over", "Yes", "Bet")


def leg_label(leg: dict) -> str:
    if leg["kind"] == "game":
        return leg["label"]
    if leg["stat"] == "any_td":
        return f"{leg['player']} anytime TD"
    return f"{leg['player']} {leg['side']} {leg['line']:g} {STAT_NAMES.get(leg['stat'], leg['stat']).lower()}"


def leg_probs(leg: dict) -> tuple[float, float]:
    """(model chance, market chance) of the leg's chosen side."""
    m, k = leg["model_p_over"], leg["market_p_over"]
    if _taking_over(leg):
        return m, k
    return (1 - m if pd.notna(m) else np.nan), (1 - k if pd.notna(k) else np.nan)


def _line_moved(lg: dict, q: dict | None) -> bool:
    ln = lg.get("line")
    return bool(q) and pd.notna(ln) and pd.notna(q.get("line")) and abs(float(q["line"]) - float(ln)) > 1e-9


def _short(lg: dict) -> str:
    return lg["player"] if lg["kind"] == "prop" else lg["label"].split(" (")[0].split()[0]


def legs_table(legs: list[dict]) -> pd.DataFrame:
    rows = []
    for lg in legs:
        m, k = leg_probs(lg)
        rows.append({"Leg": leg_label(lg), "Game": lg["game"], "Side": lg["side"], "BeatNFL %": round(100 * m, 1) if pd.notna(m) else np.nan,
                     "Market %": round(100 * k, 1) if pd.notna(k) else np.nan,
                     "Books": len({q["book"] for q in lg["quotes"] if pd.notna(q["over" if _taking_over(lg) else "under"])})})
    return pd.DataFrame(rows)


def price(legs: list[dict], books: list | None = None) -> pd.DataFrame:
    """One row per sportsbook: does it offer every leg, combined odds, payout on $10 and the chances."""
    if not legs:
        return pd.DataFrame()
    pm = np.prod([leg_probs(lg)[0] for lg in legs])
    pk = np.prod([leg_probs(lg)[1] for lg in legs])
    all_books = sorted({q["book"] for lg in legs for q in lg["quotes"]})
    if books:
        all_books = [b for b in all_books if b in books]
    rows = []
    rank = {b: i for i, b in enumerate(books or [])}
    for bk in all_books:
        decs, missing, moved = [], [], []
        for lg in legs:
            q = next((q for q in lg["quotes"] if q["book"] == bk), None)
            p = q and q["over" if _taking_over(lg) else "under"]
            decs.append(_dec(p) if p is not None and pd.notna(p) else np.nan)
            if np.isnan(decs[-1]):
                missing.append(leg_label(lg))
            elif _line_moved(lg, q):
                moved.append(f"{_short(lg)} at {q['line']:g}")
        have = int(np.sum(~np.isnan(decs)))
        dec = float(np.prod(decs)) if have == len(legs) else np.nan
        rows.append({"book": bk, "Best": "", "Sportsbook": book_name(bk), "Legs offered": f"{have} of {len(legs)}",
                     "Not offered": "; ".join(missing), "Different line": "; ".join(moved),
                     "Parlay odds": american(dec), "Pays on $10": round(10 * dec, 2) if dec == dec else np.nan,
                     "Market chance %": round(100 * pk, 1) if pk == pk else np.nan,
                     "BeatNFL chance %": round(100 * pm, 1) if pm == pm else np.nan,
                     "Value vs market %": round(100 * (pk * dec - 1), 1) if dec == dec and pk == pk else np.nan,
                     "Value vs BeatNFL %": round(100 * (pm * dec - 1), 1) if dec == dec and pm == pm else np.nan,
                     "_dec": round(dec, 6) if dec == dec else np.nan, "_o": rank.get(bk, len(rank))})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["_dec", "_o"], ascending=[False, True], na_position="last").reset_index(drop=True)
    if out._dec.notna().any():
        top = out._dec.max()
        n_top = int((out._dec == top).sum())
        out.loc[out._dec == top, "Best"] = "★ best" if n_top == 1 else "★ tied best"
    return out.drop(columns=["_dec", "_o"])


def slips(legs: list[dict], book: str) -> pd.DataFrame:
    """Each leg's betslip link at one book (None where the book gives no link or doesn't offer the leg)."""
    rows = []
    for lg in legs:
        q = next((q for q in lg["quotes"] if q["book"] == book), None)
        over = _taking_over(lg)
        p = q and q["over" if over else "under"]
        rows.append({"Leg": leg_label(lg) + (f" — this book: {q['line']:g}" if _line_moved(lg, q) else ""),
                     "Odds": p if p is not None and pd.notna(p) else np.nan,
                     "Slip": odds.bet_link(q and q["over_link" if over else "under_link"])})
    out = pd.DataFrame(rows)
    if len(out) and out.Odds.notna().all():
        dec = float(np.prod([_dec(x) for x in out.Odds]))
        out = pd.concat([out, pd.DataFrame([{"Leg": f"PARLAY — all {len(out)} legs (pays ${10 * dec:.2f} on $10)",
                                             "Odds": american(dec), "Slip": combined_link(book, list(out.Slip))}])],
                        ignore_index=True)
    return out


def combined_link(book: str, links: list) -> str | None:
    """One betslip link carrying every leg, where the book's link format allows several bets (DraftKings: outcomes
    joined with '+'; FanDuel: comma-separated market and selection ids; Fanatics: a list of legs). None otherwise,
    or when any leg has no link. Single-bet links at some books replace the betslip instead of adding to it."""
    import json
    from urllib.parse import urlparse, parse_qs, quote
    if not links or any(not isinstance(u, str) or not u for u in links):
        return None
    try:
        qs = [parse_qs(urlparse(u).query) for u in links]
        if book == "draftkings" and all("outcomes" in q for q in qs):
            return "https://sportsbook.draftkings.com/?outcomes=" + "+".join(quote(q["outcomes"][0], safe="") for q in qs)
        if book == "fanduel" and all("marketId" in q and "selectionId" in q for q in qs):
            base = links[0].split("?")[0]
            return (f"{base}?marketId={','.join(q['marketId'][0] for q in qs)}"
                    f"&selectionId={','.join(q['selectionId'][0] for q in qs)}")
        if book == "fanatics" and all("deep_link_sub1" in q for q in qs):
            legs = [leg for q in qs for leg in json.loads(q["deep_link_sub1"][0]).get("legs", [])]
            base = links[0].split("deep_link_sub1=")[0]
            return base + "deep_link_sub1=" + quote(json.dumps({"legs": legs}, separators=(",", ":")), safe="")
    except (ValueError, KeyError, IndexError):
        return None
    return None


def best(pr: pd.DataFrame) -> dict | None:
    """The top-paying book that offers every leg: {book, name, odds, pays10}; None if no single book does."""
    full = pr[pr["Parlay odds"].notna()] if pr is not None and not pr.empty else pd.DataFrame()
    if full.empty:
        return None
    r = full.iloc[0]
    return {"book": r.book, "name": r.Sportsbook, "odds": r["Parlay odds"], "pays10": r["Pays on $10"],
            "tied": [x for x in full[full["Pays on $10"] == r["Pays on $10"]].Sportsbook.tolist()]}


def same_game(legs: list[dict]) -> list[str]:
    """Games with more than one leg (their combined odds here ignore correlation)."""
    s = pd.Series([lg["game"] for lg in legs])
    return sorted(s[s.duplicated()].unique().tolist())


def started_legs(legs: list[dict], now=None) -> list[str]:
    """Labels of legs whose game has already kicked off."""
    from .research import started
    ks = [lg.get("kick") for lg in legs]
    flags = started(ks, now) if ks else []
    return [leg_label(lg) for lg, f in zip(legs, flags) if f]


# ------------------------------------------------------------------ suggested parlays
def _side_price(q: dict, side: str):
    p = q.get("over" if side in ("Over", "Yes") else "under")
    return p if p is not None and pd.notna(p) else None


MAX_GAP = 35.0   # leans this far from the market are more often a model blind spot (role change, news) — left out


def suggest(board: pd.DataFrame, books: list | None = None, sizes=(2,), top: int = 10, pool: int = 24,
            max_uses: int = 3, include_started: bool = False, now=None, max_gap: float = MAX_GAP,
            min_gap: float | None = None, min_books: int = 4) -> pd.DataFrame:
    """2–3 leg parlays from this week's prop leans (model vs market 8+ points), one leg per game.

    Each leg's chance is Fair % (model and market mixed, see research.fair_prob); legs are treated as
    independent, which is why legs from the same game are never combined. Every leg must be offered at the
    same line at one of your books; the parlay is priced at the book that pays most. Ranked by expected
    return at Fair %. Information only — parlays multiply the book's margin, and the singles edge behind
    these legs is a few percent at best (2024–25 backtests)."""
    from itertools import combinations
    from .research import MIN_DIFF, fair_prob, started
    min_gap = MIN_DIFF if min_gap is None else min_gap      # legs must meet the Picks rule (10+ pts; +9% over 2023–26)
    if board is None or board.empty:
        return pd.DataFrame()
    b = board[board.stat != "any_td"]
    if not include_started and "commence" in b:
        b = b[~started(b.commence, now).values]
    if b.empty:
        return pd.DataFrame()
    cands = []
    for (game, player, stat), g in b.groupby(["game", "player", "stat"]):
        ln = g.line.mode().iloc[0] if g.line.notna().any() else np.nan
        x = g[g.line == ln] if pd.notna(ln) else g
        mp, bp = x.model_p_over.iloc[0], x.book_p_over.median()
        lp = x.lean_p_over.iloc[0] if "lean_p_over" in x else mp
        fpp = x.fp_p_over.iloc[0] if "fp_p_over" in x else np.nan
        if pd.isna(mp) or pd.isna(bp):
            continue
        diff = (lp - bp) * 100
        if abs(diff) < min_gap or abs(diff) > max_gap or x.book.nunique() < min_books:
            continue
        side = "Over" if diff > 0 else "Under"
        f = float(fair_prob(mp, bp, fp_p=fpp))
        fair = f if side == "Over" else 1 - f
        prices = {r.book: (r.price if side == "Over" else getattr(r, "under_price", np.nan)) for r in x.itertuples()}
        prices = {k: v for k, v in prices.items() if pd.notna(v) and (not books or k in books)}
        if not prices:
            continue
        cands.append({"key": f"{game}|{player}|{stat}", "game": game, "player": player, "stat": stat, "line": ln,
                      "side": side, "fair": fair, "mkt": bp if side == "Over" else 1 - bp, "diff": abs(diff),
                      "prices": prices})
    if len(cands) < min(sizes):
        return pd.DataFrame()
    # strongest leans first; cap the pool so the combinations stay quick
    cands = sorted(cands, key=lambda c: -c["fair"] * max(_dec(p) for p in c["prices"].values()))[:pool]
    rank = {bk: i for i, bk in enumerate(books or [])}
    rows = []
    for k in sizes:
        for combo in combinations(cands, k):
            if len({c["game"] for c in combo}) < k:
                continue                                    # one leg per game
            common = set.intersection(*(set(c["prices"]) for c in combo))
            if not common:
                continue
            decs = {bk: float(np.prod([_dec(c["prices"][bk]) for c in combo])) for bk in common}
            bk = sorted(decs, key=lambda x: (-round(decs[x], 6), rank.get(x, len(rank))))[0]
            dec = decs[bk]
            p = float(np.prod([c["fair"] for c in combo]))
            pk = float(np.prod([c["mkt"] for c in combo]))
            ev = p * dec - 1
            if ev <= 0:
                continue
            rows.append({"Legs": k, "Parlay": " + ".join(
                f"{c['player']} {c['side']} {c['line']:g} {STAT_NAMES.get(c['stat'], c['stat']).lower()}" for c in combo),
                "Book": book_name(bk), "Odds": american(dec), "Pays on $10": round(10 * dec, 2),
                "Win chance %": round(100 * p, 1), "Market chance %": round(100 * pk, 1),
                "Expected return %": round(100 * ev, 1),
                "_keys": [c["key"] for c in combo], "_sides": [c["side"] for c in combo], "_book": bk})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("Expected return %", ascending=False)
    keep, uses = [], {}
    for i, r in out.iterrows():                             # variety: no leg in more than max_uses suggestions
        if all(uses.get(kk, 0) < max_uses for kk in r._keys):
            keep.append(i)
            for kk in r._keys:
                uses[kk] = uses.get(kk, 0) + 1
        if len(keep) >= top:
            break
    return out.loc[keep].reset_index(drop=True)
