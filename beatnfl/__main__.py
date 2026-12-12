"""Command line.

  python -m beatnfl app          open the app in your browser (same as Start BeatNFL)
  python -m beatnfl run          whole week headless: slate → projections → 20 lineups → exports
  python -m beatnfl doctor       test every data source from this computer and explain failures
  python -m beatnfl backtest     rerun the historical tests (writes ~/BeatNFL/evidence/)
  python -m beatnfl grade        grade frozen pregame projections and stored props against results
  python -m beatnfl midweek      build and log this week's props picks list (research only)
  python -m beatnfl close        record closing prices for logged picks whose games start soon
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_run(a):
    from . import pipeline
    from .config import Settings
    from .optimizer import OptSettings
    s = Settings.load()
    r = pipeline.run_week(s, salary_file=Path(a.salary_file) if a.salary_file else None, draft_group_id=a.dg,
                          paid_file=Path(a.paid) if a.paid else None, use_model=not a.no_model, progress=print)
    print()
    for st in r.steps:
        print(st.as_text())
    if r.pool is None or r.pool.proj.notna().sum() == 0:
        sys.exit(1)
    from .optimizer import preset
    if s.contest == "multi":
        p = dict(n_lineups=s.n_lineups, max_exposure=s.max_exposure, min_unique=s.min_unique,
                 stack_min=s.stack_min, bring_back=s.bring_back, randomness=s.randomness)
    else:
        p = preset(s.contest)
    if a.n:
        p["n_lineups"] = a.n
    o = OptSettings(min_salary=s.min_salary, no_offense_vs_dst=s.no_offense_vs_dst, **p)
    out = pipeline.build_lineups(r, o, save=True, export_files=True)
    res = out["result"]
    print(f"\nLineups: requested {res.requested}, generated {len(res.lineups)} ({res.status}, {res.elapsed}s)")
    for d in res.diagnostics:
        print("  •", d)
    if out["set_id"]:
        print(f"Saved as lineup set #{out['set_id']}")
    for f in out["files"]:
        print("Wrote", f)


def cmd_doctor(a):
    from . import doctor
    ok = doctor.run(print)
    sys.exit(0 if ok else 1)


def cmd_backtest(a):
    from . import backtest
    o = backtest.run(progress=print)
    print("Evidence written to", o["path"])
    if a.sleeper:
        c = backtest.sleeper_compare(progress=print)
        print("Sleeper vs model:", json.dumps(c, indent=1))


def cmd_grade(a):
    from . import backtest, research
    g = backtest.grade_frozen()
    print("Frozen projection runs:" if not g.empty else "No pregame projection runs with final results yet.")
    if not g.empty:
        print(g.to_string(index=False))
    print("Props:", research.grade_props())
    w = backtest.suggest_weights(g)
    if w:
        print("Suggested blend weights from graded weeks:", w, "(set them in Settings)")


def cmd_midweek(a):
    from . import research, schedule, storage
    from .config import Settings
    from .errors import StepError
    try:
        picks, info = research.build_midweek(Settings.load(), progress=print)
    except StepError as e:
        print(e.as_text())
        storage.log_status("Midweek picks", "fail", e.what)
        if a.notify:
            schedule.notify("BeatNFL midweek check", "Didn't run: " + e.what)
        sys.exit(1)
    msg = (f"{info['n']} props flagged for {info['season']} week {info['week']} ({info['new']} new; {info['fp_note']})."
           if info["n"] else f"No props met the bar for week {info['week']} yet.")
    print(msg)
    if len(picks):
        print(research.picks_view(picks).head(15).to_string(index=False))
    storage.log_status("Midweek picks", "ok", msg)
    if a.notify:
        top = "; ".join(f"{r.player} {r.side} {r.line:g}" for r in picks.head(3).itertuples()) if len(picks) else ""
        om = info.get("off_market_top") or []
        schedule.notify("BeatNFL midweek check", msg + (f" Top: {top}" if top else "")
                        + (f" Off-market prices ({info['off_market']}): " + "; ".join(om) if om else "")
                        + " Open BeatNFL → Picks / Props.")


def cmd_bettingpros(a):
    """Daily: grow the BettingPros track record with spare allowance; on Wed/Sun mornings also save the board."""
    from . import bp_record, schedule, storage
    from .config import Settings
    from .errors import StepError
    s = Settings.load()
    if not s.bettingpros_api_key:
        print("No BettingPros key set — nothing to do.")
        return
    try:
        if a.snapshot:
            r0 = bp_record.snapshot_now(s.bettingpros_api_key, progress=print)
            print(f"Saved {r0['rows']} BettingPros props for {r0['season']} week {r0['week']}.")
        r = bp_record.daily(s.bettingpros_api_key, progress=print)
    except StepError as e:
        print(e.as_text())
        storage.log_status("BettingPros record", "fail", e.what)
        sys.exit(1)
    msg = (f"Archive: {r['collect']['weeks_done']} finished weeks collected ({len(r['collect']['fetched_now'])} new today, "
           f"{r['collect']['requests_left']} requests left). {r['archive']}")
    print(msg)
    print("Pre-game snapshots:", r["snapshots"])
    storage.log_status("BettingPros record", "ok", msg)


def cmd_close(a):
    from . import research, storage
    from .config import Settings
    from .errors import StepError
    s = Settings.load()
    try:
        r = research.capture_close(s.odds_api_key, within_h=a.hours, progress=print)
    except StepError as e:
        print(e.as_text())
        storage.log_status("Closing prices", "fail", e.what)
        sys.exit(1)
    msg = f"Closing prices recorded for {r['games']} game(s) ({r['credits']} Odds API credits)."
    print(msg)
    storage.log_status("Closing prices", "ok", msg)


def cmd_gamecheck(a):
    """Re-check statuses (after inactive lists post) and flag ruled-out players in this week's saved lineups."""
    from . import pipeline, schedule, storage
    from .config import Settings
    r = pipeline.run_week(Settings.load(), progress=lambda m: None)
    al = pipeline.lineup_alerts(r)
    out = al[al.status.isin(["O", "IR", "D"])] if not al.empty else al
    if not out.empty:
        ws = storage.list_lineup_sets()
        ws = ws[(ws.season == r.season) & (ws.week == r.week)]
        newest = int(ws.id.max()) if not ws.empty else int(out.set.max())
        out = out[out.set == newest]                 # your newest set — older ones (e.g. before a rebuild) aren't nagged about
    if out.empty:
        msg = "No ruled-out players in this week's saved lineups."
    else:
        names = ", ".join(f"{x.player} ({x.status}, {x.lineups} lineups)" for x in out.drop_duplicates("dk_id").itertuples())
        msg = f"Ruled out in your saved lineups: {names}. Rebuild or swap before lock."
    s = Settings.load()
    rb = None
    if not out.empty and s.auto_rebuild:
        try:
            rb = pipeline.auto_rebuild(r, s)
        except Exception as e:  # noqa: BLE001
            msg += f" Automatic rebuild failed: {e}"
    if rb and rb.get("set_id"):
        msg += (f" Rebuilt your lineup: out {', '.join(rb['out'])} → in {', '.join(rb['in'])} (projects {rb['proj']}). "
                f"New DraftKings upload file saved in BeatNFL/exports — upload it (Edit Entries) before lock.")
    elif rb and rb.get("error"):
        msg += f" Couldn't rebuild automatically: {rb['error']}"
    up = None
    if not (rb and rb.get("set_id")) and getattr(s, "auto_update", True):
        try:
            up = pipeline.auto_update(r, s)          # latest news/weather: swap in a lineup 3+ pts better
        except Exception as e:  # noqa: BLE001
            msg += f" Lineup update check failed: {e}"
    if up and up.get("set_id"):
        msg += (f" Updated your lineup with the latest projections (+{up['gain']} pts): out {', '.join(up['out'])} → in "
                f"{', '.join(up['in'])} (projects {up['proj']}). New DraftKings upload file in BeatNFL/exports — "
                "upload it (Edit Entries) before lock.")
    elif up and up.get("kept"):
        msg += f" Your lineup is still within {3.0:g} pts of the best with the latest projections — kept."
    print(msg)
    changed = (not out.empty) or bool(up and up.get("set_id"))
    storage.log_status("Game-day check", "warn" if changed else "ok", msg)
    if a.notify and changed:
        schedule.notify("BeatNFL game-day check", msg, priority="high")


def cmd_refresh(a):
    """Morning refresh: slate, injuries, projections and lines saved, so the app is current when opened."""
    from . import pipeline, schedule, storage
    from .config import Settings
    import pandas as _pd
    # Saves Odds API credits: the books' player lines only matter close to the games — skip them Mon–Thu mornings.
    dow = _pd.Timestamp.now(tz="America/New_York").dayofweek          # Mon=0 … Sun=6
    r = pipeline.run_week(Settings.load(), progress=lambda m: None, book_lines=dow >= 4)
    bad = [x for x in r.steps if x.status == "fail"]
    msg = (f"{r.season} week {r.week}: " + ("; ".join(f"{x.step} — {x.message[:120]}" for x in bad) if bad else
           f"{len(r.pool) if r.pool is not None else 0} players refreshed."))
    print(msg)
    storage.log_status("Morning refresh", "fail" if bad else "ok", msg)
    if a.notify and bad:
        schedule.notify("BeatNFL morning refresh failed", msg)


def cmd_backtest_props(a):
    from . import props_backtest as pb
    from .config import Settings
    res = pb.run(Settings.load().odds_api_key, a.season, reserve=a.reserve, progress=print)
    print(json.dumps(res, indent=1, default=str))


def cmd_update(a):
    from . import update
    from .config import Settings
    s = Settings.load()
    res = update.apply(a.repo or s.update_repo, s.github_token, progress=print)
    print(res["note"])


def cmd_app(a):
    import subprocess
    # Skip Streamlit's one-time "enter your email" prompt (leave blank = no emails).
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('[general]\nemail = ""\n')
    app = Path(__file__).resolve().parent.parent / "app.py"
    subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless=false",
                     "--browser.gatherUsageStats=false"])


def main():
    p = argparse.ArgumentParser(prog="beatnfl")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--salary-file")
    r.add_argument("--dg", help="DraftKings draft group id (default: main slate)")
    r.add_argument("--paid", help="paid projections CSV (default: newest in inbox)")
    r.add_argument("-n", type=int)
    r.add_argument("--no-model", action="store_true")
    sub.add_parser("doctor")
    b = sub.add_parser("backtest")
    b.add_argument("--sleeper", action="store_true", help="also compare against Sleeper's historical projections")
    sub.add_parser("grade")
    sub.add_parser("app")
    bp = sub.add_parser("backtest-props", help="replay the Picks rule on a past season's real prop lines (paid Odds API plan)")
    bp.add_argument("--season", type=int, default=2025)
    bp.add_argument("--reserve", type=float, default=4000, help="stop before Odds API credits fall below this")
    gc = sub.add_parser("gamecheck", help="re-check statuses and flag ruled-out players in saved lineups")
    gc.add_argument("--notify", action="store_true")
    mw = sub.add_parser("midweek")
    mw.add_argument("--notify", action="store_true")
    cl = sub.add_parser("close")
    cl.add_argument("--notify", action="store_true")
    cl.add_argument("--hours", type=float, default=4.0, help="games starting within this many hours")
    rf = sub.add_parser("refresh", help="refresh slate, injuries, projections and lines (morning job)")
    rf.add_argument("--notify", action="store_true")
    bpc = sub.add_parser("bettingpros", help="grow and re-grade the BettingPros track record (daily job)")
    bpc.add_argument("--snapshot", action="store_true", help="also save this week's board before kickoff")
    bpc.add_argument("--notify", action="store_true")
    u = sub.add_parser("update")
    u.add_argument("repo", nargs="?", help="owner/name (default: the one in Settings)")
    a = p.parse_args()
    {"run": cmd_run, "doctor": cmd_doctor, "backtest": cmd_backtest, "grade": cmd_grade, "app": cmd_app, "update": cmd_update,
     "midweek": cmd_midweek, "close": cmd_close, "backtest-props": cmd_backtest_props,
     "gamecheck": cmd_gamecheck, "bettingpros": cmd_bettingpros, "refresh": cmd_refresh}.get(
        a.cmd or "app", cmd_app)(a)


if __name__ == "__main__":
    main()
