"""Game-time wind from the Open-Meteo forecast (free, no key) for outdoor stadiums.

Tested on 2015–2025 box scores (outdoor games, wind as recorded at kickoff), DraftKings points against each
player's own season average, relative to calm (0–9 mph) outdoor games:

    wind        QB      WR      TE      RB
    10–14 mph  −4.5%   −4.9%   −1.5%   −1.6%     (824 QB games)
    15+ mph    −8.6%   −7.1%   −8.6%   −3.7%     (412 QB games; 20+ mph is too rare to separate)

Closing game totals in 10–19 mph wind still came in 1.5–2.3 points high, so even the betting market under-adjusts.
Projection sources may already include some of it, so half of those cuts are applied (WIND_CUT). Information only.
"""

from __future__ import annotations

import pandas as pd

from ..errors import StepError
from ..net import fetch_json

STEP = "4e. Weather"

# Home stadium: (latitude, longitude, roof). "dome" = fixed roof or covered (SoFi); "retractable" usually closed in
# bad weather, so treated as indoor; only "outdoor" games are adjusted.
STADIUMS = {
    "ARI": (33.528, -112.263, "retractable"), "ATL": (33.755, -84.401, "retractable"), "BAL": (39.278, -76.623, "outdoor"),
    "BUF": (42.774, -78.787, "outdoor"), "CAR": (35.226, -80.853, "outdoor"), "CHI": (41.862, -87.617, "outdoor"),
    "CIN": (39.095, -84.516, "outdoor"), "CLE": (41.506, -81.700, "outdoor"), "DAL": (32.748, -97.093, "retractable"),
    "DEN": (39.744, -105.020, "outdoor"), "DET": (42.340, -83.046, "dome"), "GB": (44.501, -88.062, "outdoor"),
    "HOU": (29.685, -95.411, "retractable"), "IND": (39.760, -86.164, "retractable"), "JAX": (30.324, -81.637, "outdoor"),
    "KC": (39.049, -94.484, "outdoor"), "LV": (36.091, -115.184, "dome"), "LAC": (33.953, -118.339, "dome"),
    "LAR": (33.953, -118.339, "dome"), "MIA": (25.958, -80.239, "outdoor"), "MIN": (44.974, -93.258, "dome"),
    "NE": (42.091, -71.264, "outdoor"), "NO": (29.951, -90.081, "dome"), "NYG": (40.814, -74.074, "outdoor"),
    "NYJ": (40.814, -74.074, "outdoor"), "PHI": (39.901, -75.168, "outdoor"), "PIT": (40.447, -80.016, "outdoor"),
    "SF": (37.403, -121.970, "outdoor"), "SEA": (47.595, -122.332, "outdoor"), "TB": (27.976, -82.503, "outdoor"),
    "TEN": (36.166, -86.771, "outdoor"), "WAS": (38.908, -76.864, "outdoor"),
}

# Share of DK points cut, by wind band — half of the 2015–2025 effects above.
WIND_CUT = {
    "10-14": {"QB": 0.022, "WR": 0.025, "TE": 0.008, "RB": 0.008},
    "15+": {"QB": 0.043, "WR": 0.035, "TE": 0.043, "RB": 0.018},
}


STADIUMS["LA"] = STADIUMS["LAR"]
STADIUMS["JAC"] = STADIUMS["JAX"]
STADIUMS["WSH"] = STADIUMS["WAS"]


def band(mph) -> str | None:
    if mph is None or pd.isna(mph):
        return None
    return "15+" if mph >= 15 else "10-14" if mph >= 10 else None


def game_wind(pool: pd.DataFrame, offline=False) -> pd.DataFrame:
    """One row per game: home team, kickoff, roof and forecast wind (mph) at kickoff for outdoor stadiums."""
    rows = []
    g = pool.dropna(subset=["game"]).drop_duplicates("game")
    for r in g.itertuples(index=False):
        try:
            away, home = str(r.game).split("@")[:2]
        except ValueError:
            continue
        home = home.split()[0].strip().upper()
        st = STADIUMS.get(home)
        ko = pd.to_datetime(getattr(r, "start_utc", None), utc=True, errors="coerce")
        row = {"game": r.game, "home": home, "kickoff": ko, "roof": st[2] if st else "unknown", "wind_mph": None}
        if st and st[2] == "outdoor" and pd.notna(ko):
            data, _ = fetch_json("https://api.open-meteo.com/v1/forecast",
                                 params={"latitude": st[0], "longitude": st[1], "hourly": "wind_speed_10m,precipitation",
                                         "wind_speed_unit": "mph", "timezone": "UTC",
                                         "start_date": ko.strftime("%Y-%m-%d"), "end_date": ko.strftime("%Y-%m-%d")},
                                 step=STEP, max_age_h=3, offline=offline)
            h = data.get("hourly") or {}
            times = pd.to_datetime(h.get("time", []), utc=True)
            if len(times):
                i = int(abs((times - ko.floor("h")).total_seconds()).argmin())
                row["wind_mph"] = float(h["wind_speed_10m"][i]) if h.get("wind_speed_10m") else None
                row["precip_mm"] = float(h["precipitation"][i]) if h.get("precipitation") else None
        rows.append(row)
    return pd.DataFrame(rows)


def apply(pool: pd.DataFrame, gw: pd.DataFrame) -> pd.DataFrame:
    """Cut projections (and floor/ceiling) in windy outdoor games. Adds wind_mph and proj_weather_adj."""
    p = pool.copy()
    p["wind_mph"], p["proj_weather_adj"] = pd.NA, 0.0
    if gw is None or gw.empty:
        return p
    w = gw.set_index("game").wind_mph
    p["wind_mph"] = p.game.map(w)
    for i in p.index:
        b = band(p.at[i, "wind_mph"])
        cut = WIND_CUT.get(b, {}).get(p.at[i, "pos"], 0.0) if b else 0.0
        if cut and pd.notna(p.at[i, "proj"]):
            d = round(-cut * float(p.at[i, "proj"]), 2)
            p.at[i, "proj_weather_adj"] = d
            p.at[i, "proj"] = round(float(p.at[i, "proj"]) + d, 2)
            for c in ("p_dk_floor", "p_dk_ceiling"):
                if c in p and pd.notna(p.at[i, c]):
                    p.at[i, c] = float(p.at[i, c]) * (1 - cut)
    return p


def summary(gw: pd.DataFrame) -> str:
    if gw is None or gw.empty:
        return "No games."
    windy = gw[gw.wind_mph.fillna(0) >= 10].sort_values("wind_mph", ascending=False)
    outdoor = int((gw.roof == "outdoor").sum())
    if windy.empty:
        return f"{outdoor} outdoor games checked — no wind of 10+ mph forecast at kickoff."
    return (f"Windy at kickoff (projections trimmed): "
            + ", ".join(f"{r.game} {r.wind_mph:.0f} mph" for r in windy.itertuples())
            + f" ({outdoor} outdoor games checked).")
