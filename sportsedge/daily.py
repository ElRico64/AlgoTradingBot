"""The run behind the dashboard. Safe to run every 30 minutes.

First run of the day (per league):
  * append yesterday's results (ESPN) to data/history/<league>.csv
  * retrain the engine on the full history and cache it for the day
Every run:
  * pull the day's scoreboard (upcoming, live, final), grade finished picks
  * pull fresh odds (The Odds API if a key is set, else ESPN's posted lines)
    and fresh news/injuries
  * re-predict every game that has not started; games that have started keep
    the prediction they had at first pitch / puck drop / tip-off / kickoff
  * publish new picks in two tiers:
      value       70%+ AND +EV at the listed price (needs a price)
      confidence  70%+ win probability, with the worst price still worth taking
  * withdraw a pending pick if news before the start pushes it below the gate
  * write the dashboard

The ledger (data/ledger.json) records every published pick with the time and
price it was published at; grading never rewrites those fields.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import pickle
import traceback
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from .config import get_config
from .engine import LeagueEngine
from .news.impact import AvailabilityFactor
from .picks import PickPolicy, confidence_policy, spread_policy, value_line
from .stats.odds import american_to_decimal, breakeven_probability, prob_to_american
from .teams import REGISTRY
from .types import Game, GameResult, MarketOdds, NewsEvent, Pick, Prediction
from .stats.market_check import apply_to_prediction
from .version import VERSION

log = logging.getLogger(__name__)

try:
    from zoneinfo import ZoneInfo

    US_EASTERN = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    US_EASTERN = timezone(timedelta(hours=-5))

ALL_LEAGUES = ("MLB", "NHL", "NBA", "NFL")
TIERS = ("value", "confidence", "spreads")
VOID_AFTER_DAYS = 4
LOOKAHEAD_DAYS = {"NFL": 6}  # NFL plays weekly: show the whole upcoming week
TEAM_COLORS = ["#1D428A", "#C8102E", "#00471B", "#F58426", "#552583", "#007A78", "#B4975A", "#222222",
               "#0C2340", "#862633", "#005A9C", "#E03A3E", "#4F2683", "#006BB6", "#CE1141", "#00338D"]


def today_eastern() -> date:
    return datetime.now(US_EASTERN).date()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def game_day(g: Game) -> str:
    """The game's US Eastern calendar date (start times are stored as naive UTC)."""
    return g.start_time.replace(tzinfo=timezone.utc).astimezone(US_EASTERN).date().isoformat()


def _state(g: Game) -> str:
    if isinstance(g, GameResult):
        return "post"
    return ((g.extras or {}).get("status") or {}).get("state", "pre")


# --------------------------------------------------------------------------- ledger
def pick_id(tier: str, day: str, game_id: str, market: str, side: str) -> str:
    return f"{tier}:{day}:{game_id}:{market}:{side}"


def pick_label(home: str, away: str, market: str, side: str, line: Optional[float]) -> str:
    if market == "moneyline":
        return f"{home if side == 'home' else away} ML"
    if market == "spread":
        team = home if side == "home" else away
        ln = line if side == "home" else -line
        return f"{team} {ln:+g}"
    return f"{'Over' if side == 'over' else 'Under'} {line:g}"


def _code(abbr: str, names: dict | None) -> str:
    return names[abbr][0] if names and abbr in names else abbr


def grade(entry: dict, result: GameResult) -> dict:
    m, side, line = entry["market"], entry["side"], entry.get("line")
    if m == "moneyline":
        edge = result.margin if side == "home" else -result.margin
    elif m == "spread":
        edge = (result.margin + line) if side == "home" else -(result.margin + line)
    else:
        edge = (result.total - line) if side == "over" else (line - result.total)
    status = "push" if edge == 0 else ("won" if edge > 0 else "lost")
    profit = None
    if entry.get("price") is not None:
        profit = 0.0 if status == "push" else (american_to_decimal(entry["price"]) - 1 if status == "won" else -1.0)
        profit = round(profit, 4)
    entry.update(status=status, profit=profit, graded_at=_now(),
                 final=f"{entry.get('away', result.away)} {result.away_score} – "
                       f"{entry.get('home', result.home)} {result.home_score}")
    return entry


def _match_result(e: dict, results: dict[str, GameResult], by_teams: dict) -> Optional[GameResult]:
    """Find a pick's final: by game id, else by league + US date + teams (a start time
    that moved, or a result that came from another data source), choosing the
    closest start time for doubleheaders."""
    r = results.get(e["game_id"])
    if r is not None:
        return r
    cands = by_teams.get((e.get("league"), e.get("date"), e.get("home"), e.get("away")), [])
    if not cands:
        return None
    if len(cands) == 1 or not e.get("start"):
        return cands[0]
    start = datetime.fromisoformat(e["start"])
    return min(cands, key=lambda g: abs((g.start_time - start).total_seconds()))


def settle_ledger(ledger: list[dict], results: dict[str, GameResult], today: date) -> int:
    by_teams: dict = {}
    for r in results.values():
        by_teams.setdefault((r.league, game_day(r), r.home, r.away), []).append(r)
    n = 0
    for e in ledger:
        if e.get("status") != "pending" or e.get("tier") == "parlay":
            continue
        r = _match_result(e, results, by_teams)
        if r is not None:
            grade(e, r)
            n += 1
        elif (today - date.fromisoformat(e["date"])).days > VOID_AFTER_DAYS:
            e.update(status="void", profit=0.0 if e.get("price") is not None else None)
    return n


def settle_parlays(ledger: list[dict], results: dict[str, GameResult], today: date) -> None:
    """Grade each pending parlay's legs like single picks, then the parlay itself."""
    from .parlays import settle_parlay

    by_teams: dict = {}
    for r in results.values():
        by_teams.setdefault((r.league, game_day(r), r.home, r.away), []).append(r)
    for e in ledger:
        if e.get("tier") != "parlay" or e.get("status") != "pending":
            continue
        for leg in e["legs"]:
            if leg.get("status") != "pending":
                continue
            r = _match_result(leg, results, by_teams)
            if r is not None:
                grade(leg, r)
            elif (today - date.fromisoformat(leg["date"])).days > VOID_AFTER_DAYS:
                leg.update(status="void")
        settle_parlay(e)


def attach_closing(entries: list[dict], store: dict) -> int:
    """Closing-line value of graded moneyline picks: the last pre-game price (kept in the
    odds store) against the price the pick was published at, as implied probability.
    Positive = the market moved toward the pick after it was published."""
    n = 0
    for e in entries:
        if (e.get("tier") == "parlay" or e.get("market") != "moneyline" or e.get("price") is None
                or e.get("close_price") is not None or e.get("status") not in ("won", "lost", "push")):
            continue
        v = store.get(e["game_id"]) or {}
        close = v.get("home_ml" if e["side"] == "home" else "away_ml")
        if close is None:
            continue
        e["close_price"] = close
        e["clv"] = round(breakeven_probability(close) - breakeven_probability(e["price"]), 4)
        n += 1
    return n


def remember_model(store: dict, games_json: list[dict]) -> None:
    """Keep the model's and the market's probability for every priced market of the
    day's games next to their odds, so the parlay market check can learn from results."""
    for g in games_json:
        if g.get("state") != "pre" or g.get("early") or g["id"] not in store:
            continue
        store[g["id"]]["model"] = [[m["market"], m["side"], m.get("line"), m.get("p_raw", m["p"]), m["fair"]]
                                   for m in g.get("markets") or [] if m.get("fair") is not None]


def _leg_result(market: str, side: str, line, r: GameResult) -> Optional[float]:
    e = grade({"market": market, "side": side, "line": line, "price": None}, r)["status"]
    return None if e == "push" else float(e == "won")


def market_shares(data_dir: str) -> dict:
    """Market check shares per league and market, learned from every graded game the
    board priced (raw model and market probabilities are kept with the odds)."""
    from .data.csv_io import read_results
    from .stats.market_check import fit_shares

    rows = []
    for league in ALL_LEAGUES:
        store = load_odds_store(data_dir, league)
        hist_path = os.path.join(data_dir, "history", f"{league}.csv")
        if not store or not os.path.exists(hist_path):
            continue
        wanted = {gid for gid, v in store.items() if "model" in v}
        results = {r.game_id: r for r in read_results(hist_path, league) if r.game_id in wanted}
        for gid, r in results.items():
            for mk, side, line, p, fair in store[gid]["model"]:
                if side not in ("home", "over") or fair is None:
                    continue  # one side per game and market
                y = _leg_result(mk, side, line, r)
                if y is not None:
                    rows.append((league, mk, p, fair, y))
    return fit_shares(rows, leagues=ALL_LEAGUES)


def update_parlays(ledger: list[dict], games: list[dict], day: str, policy=None) -> dict:
    """Re-check today's published parlays against the latest numbers (withdraw /
    reinstate before the first leg starts), then publish new ones from games
    not used yet. Returns what the scan found, for the board."""
    from .parlays import ParlayPolicy, candidate_legs, parlay_band, parlay_entry, scan

    policy = policy or ParlayPolicy()
    index = {}
    for g in games:
        if g.get("state") == "pre":
            for m in g.get("markets") or []:
                index[(g["league"], g["id"], m["market"], m["side"], m.get("line"))] = m
    todays = [e for e in ledger if e.get("tier") == "parlay" and e.get("date") == day]
    for e in todays:
        if e["status"] not in ("pending", "withdrawn"):
            continue
        cur = [index.get((x["league"], x["game_id"], x["market"], x["side"], x.get("line"))) for x in e["legs"]]
        if any(c is None for c in cur):
            continue  # a leg has started or its line moved: the parlay stands as published
        p, lo, _ = parlay_band([{**x, "p": c["p"], "lo": c["lo"], "hi": c["hi"]} for x, c in zip(e["legs"], cur)],
                               policy.draws)
        ev = p * e["decimal"] - 1
        ok = (p >= policy.min_probability and ev >= policy.min_ev
              and (policy.min_lower_bound is None or lo >= policy.min_lower_bound))
        if not ok and e["status"] == "pending":
            e.update(status="withdrawn", withdrawn_at=_now(),
                     note=f"Withdrawn before start: chance now {p:.1%}, expected return {ev:+.1%}")
        elif ok and e["status"] == "withdrawn":
            e.update(status="pending", note="Reinstated after new information")
        e["p_now"] = round(p, 4)
    used = {x["game_id"] for e in todays for x in e["legs"]}
    legs = candidate_legs(games, day, policy)
    chosen, near = scan(legs, policy, used)
    ids = {e["id"] for e in ledger}
    for combo in chosen[:max(policy.max_per_day - len(todays), 0)]:
        entry = parlay_entry(combo, day, policy, _now())
        if entry["id"] not in ids:
            ledger.append(entry)
            ids.add(entry["id"])
    return {"candidates": len(legs), "closest": near,
            "policy": {"min_probability": policy.min_probability, "min_decimal": policy.min_decimal,
                       "min_ev": policy.min_ev, "max_legs": policy.max_legs}}


def _check_note(m) -> list[str]:
    if m.raw_probability is None or m.check_share is None:
        return []
    return [f"market check: model {m.raw_probability:.1%} vs books {m.fair_market_prob:.1%} -> {m.probability:.1%} "
            f"(keeps {m.check_share:.0%} of the model's disagreement, learned from graded games)"]


def ledger_entry(pk: Pick, tier: str, names: dict | None, min_ev: float) -> dict:
    m, g = pk.market, pk.game
    day = game_day(g)
    home, away = _code(g.home, names), _code(g.away, names)
    return {
        "id": pick_id(tier, day, g.game_id, m.market, m.side), "tier": tier, "date": day, "league": g.league,
        "game_id": g.game_id, "start": g.start_time.isoformat(), "home": home, "away": away,
        "label": pick_label(home, away, m.market, m.side, m.line), "market": m.market, "side": m.side,
        "line": m.line, "price": m.price, "p": round(m.probability, 4), "lower": round(m.lower, 4),
        "p_model": None if m.raw_probability is None else round(m.raw_probability, 4),
        "upper": round(m.upper, 4), "fair": None if m.fair_market_prob is None else round(m.fair_market_prob, 4),
        "edge": None if m.edge is None else round(m.edge, 4),
        "ev": None if m.expected_value is None else round(m.expected_value, 4),
        "value_line": round(value_line(m.probability, min_ev)),
        "stake": round(pk.stake_fraction, 4) if tier == "value" else 0.0,
        "reasons": [_relabel_note(r, names) for r in pk.reasons] + _check_note(m),
        "published_at": _now(), "status": "pending", "profit": None,
    }


# ----------------------------------------------------------------------- serialise
def _color(abbr: str) -> str:
    return TEAM_COLORS[int(hashlib.md5(abbr.encode()).hexdigest(), 16) % len(TEAM_COLORS)]


def _team(league: str, abbr: str, side: str, game: Game, names: dict | None) -> dict:
    disp = ((game.extras or {}).get("teams") or {}).get(side) or {}
    if names and abbr in names:
        code, name = names[abbr]
        return {"abbr": code, "name": name, "color": _color(code), "record": None}
    t = REGISTRY.get(league, {}).get(abbr)
    return {"abbr": abbr, "name": disp.get("name") or (t.name if t else abbr),
            "color": disp.get("color") or _color(abbr), "record": disp.get("record")}


def _relabel_note(note: str, names: dict | None) -> str:
    if not names:
        return note
    for abbr, (code, _) in names.items():
        note = note.replace(f"({abbr},", f"({code},")
    return note


def market_json(m, game: Game, policies: dict[str, PickPolicy], names: dict | None) -> dict:
    label = pick_label(_code(game.home, names), _code(game.away, names), m.market, m.side, m.line)
    return {
        "market": m.market, "side": m.side, "line": m.line, "label": label,
        "price": m.price, "p": round(m.probability, 4), "lo": round(m.lower, 4), "hi": round(m.upper, 4),
        "p_raw": round(m.raw_probability if m.raw_probability is not None else m.probability, 4),
        "check": m.check_share,
        "fair": None if m.fair_market_prob is None else round(m.fair_market_prob, 4),
        "edge": None if m.edge is None else round(m.edge, 4),
        "ev": None if m.expected_value is None else round(m.expected_value, 4),
        "breakeven": None if m.price is None else round(breakeven_probability(m.price), 4),
        "fair_price": round(prob_to_american(m.probability)),
        "value_line": round(value_line(m.probability, policies["value"].min_ev)),
        "push": round(m.push_probability, 4),
        "fails": policies["value"].failures(m),
        "conf_fails": (policies["spreads"] if m.market == "spread" and game.league == "NBA" else policies["confidence"]).failures(m),
    }


def game_json(pred: Prediction, policies: dict[str, PickPolicy], picks: dict[str, list[Pick]],
              names: dict | None, news: list[dict]) -> dict:
    g = pred.game
    markets = [market_json(m, g, policies, names) for m in pred.markets]
    best = max(markets, key=lambda x: x["p"]) if markets else None
    tier_labels = {}
    for tier, pks in picks.items():
        pk = next((p for p in pks if p.game.game_id == g.game_id), None)
        tier_labels[tier] = None if pk is None else pick_label(_code(g.home, names), _code(g.away, names),
                                                               pk.market.market, pk.market.side, pk.market.line)
    return {
        "id": g.game_id, "league": g.league, "start": g.start_time.isoformat(),
        "espn_id": (g.extras or {}).get("espn_id"),
        "home": _team(g.league, g.home, "home", g, names), "away": _team(g.league, g.away, "away", g, names),
        "p_home": round(pred.home_win_prob, 4), "lo": round(pred.home_win_lower, 4),
        "hi": round(pred.home_win_upper, 4), "exp_margin": round(pred.expected_margin, 2),
        "exp_total": round(pred.expected_total, 2),
        "components": {k: round(v, 4) for k, v in pred.components.items()},
        "adjustments": {k: round(v, 3) for k, v in pred.adjustments.items()},
        "notes": [_relabel_note(n, names) for n in pred.notes], "news": news,
        "markets": markets, "best": best, "picks": tier_labels, "predicted_at": _now(), "frozen": False,
    }


def news_json(ev: NewsEvent, names: dict | None) -> dict:
    return {"league": ev.league, "team": _code(ev.team, names), "player": ev.player, "status": ev.status,
            "event": ev.event_type, "role": ev.role, "text": ev.text[:280], "source": ev.source,
            "published": ev.published.isoformat() if ev.published else None}


# ------------------------------------------------------------------- odds store
# The last pre-game line of every game, kept in data/odds/{league}.json. ESPN
# drops the odds from finished games, so this is how results get their closing
# lines: the store is attached to the history, which feeds the market blend and
# the "beat the market" gates.

_ODDS_FIELDS = ("home_ml", "away_ml", "spread", "home_spread_price", "away_spread_price",
                "total", "over_price", "under_price", "source")


def _odds_store_path(data_dir: str, league: str) -> str:
    return os.path.join(data_dir, "odds", f"{league}.json")


def load_odds_store(data_dir: str, league: str) -> dict:
    p = _odds_store_path(data_dir, league)
    try:
        with open(p) as f:
            st = json.load(f)
        return st if isinstance(st, dict) else {}
    except (OSError, ValueError):
        return {}


def save_odds_store(data_dir: str, league: str, store: dict) -> None:
    p = _odds_store_path(data_dir, league)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(store, f, indent=0, sort_keys=True)
    os.replace(tmp, p)


def remember_odds(store: dict, games: list, odds_map: dict) -> int:
    """Record the current line of every game that has not started. Returns how many games have odds."""
    n = 0
    for g in games:
        if _state(g) != "pre":
            continue
        o = odds_map.get((g.home, g.away)) or (g.extras or {}).get("odds")
        if o is None:
            continue
        store[g.game_id] = {k: getattr(o, k) for k in _ODDS_FIELDS}
        n += 1
    return n


def attach_stored_odds(history: list, store: dict) -> int:
    """Give finished games without odds their stored pre-game line. Returns how many were filled."""
    n = 0
    for g in history:
        if g.odds is None and g.game_id in store and any(k in store[g.game_id] for k in ("home_ml", "spread", "total")):
            v = store[g.game_id]
            g.odds = MarketOdds(**{k: v[k] for k in _ODDS_FIELDS if k in v})
            n += 1
    return n


def fill_espn_odds(league: str, games: list, max_calls: int = 40) -> int:
    """Upcoming games whose scoreboard entry has no moneyline: read that game's ESPN page."""
    from .data import espn

    n = 0
    for g in games:
        if n >= max_calls or _state(g) != "pre":
            continue
        cur = (g.extras or {}).get("odds")
        eid = (g.extras or {}).get("espn_id")
        if not eid or (cur is not None and cur.has_moneyline()):
            continue
        n += 1
        try:
            o = espn.fetch_game_odds(league, eid, g.home, g.away)
        except Exception:  # odds are optional; never fail a run over them
            o = None
        if o is not None and (cur is None or o.has_moneyline()):
            g.extras["odds"] = o
    return n


# ------------------------------------------------------------------- odds budget
class OddsBudget:
    """Keeps The Odds API inside its free tier.

    Each call costs (markets x regions) credits. Calls are spread evenly over
    the month: no more than the remaining monthly credits divided by the
    remaining days, at most one call per league every ODDS_API_MIN_HOURS
    (default 3), and none once the API reports fewer credits than a call costs.
    Between calls the last fetched odds are reused, and ESPN's free lines fill
    any gaps.
    """

    def __init__(self, data_dir: str, now: Optional[datetime] = None):
        self.path = os.path.join(data_dir, ".cache", "odds-budget.json")
        self.now = now or datetime.now(timezone.utc)
        self.monthly = int(os.environ.get("ODDS_API_MONTHLY_CREDITS", "500"))
        self.min_hours = float(os.environ.get("ODDS_API_MIN_HOURS", "3"))
        self.regions = os.environ.get("ODDS_API_REGIONS", "us")
        month = self.now.strftime("%Y-%m")
        st = {}
        if os.path.exists(self.path):
            try:
                st = json.load(open(self.path))
            except (OSError, ValueError):
                st = {}
        if st.get("month") != month:
            st = {"month": month, "used": 0, "days": {}, "last": {}, "remaining": None}
        self.st = st

    @property
    def cost(self) -> int:
        return 3 * len(self.regions.split(","))

    def allow(self, league: str) -> bool:
        st, today = self.st, self.now.date().isoformat()
        import calendar

        days_in_month = calendar.monthrange(self.now.year, self.now.month)[1]
        days_left = days_in_month - self.now.day + 1
        spent_before_today = st["used"] - st["days"].get(today, 0)
        daily = (self.monthly - spent_before_today) / days_left
        if st["days"].get(today, 0) + self.cost > daily:
            return False
        if st.get("remaining") is not None and st["remaining"] < self.cost:
            return False
        last = st["last"].get(league)
        if last and (self.now - datetime.fromisoformat(last)).total_seconds() < self.min_hours * 3600:
            return False
        return True

    def allow_amount(self, key: str, cost: int, min_hours: float = 0.0) -> bool:
        """Like `allow`, for calls whose cost is known (player props: one credit per market per game)."""
        st, today = self.st, self.now.date().isoformat()
        import calendar

        days_left = calendar.monthrange(self.now.year, self.now.month)[1] - self.now.day + 1
        daily = (self.monthly - (st["used"] - st["days"].get(today, 0))) / days_left
        if st["days"].get(today, 0) + cost > daily:
            return False
        if st.get("remaining") is not None and st["remaining"] < cost:
            return False
        last = st["last"].get(key)
        if min_hours and last and (self.now - datetime.fromisoformat(last)).total_seconds() < min_hours * 3600:
            return False
        return True

    def spend(self, league: str, meta: dict) -> None:
        today = self.now.date().isoformat()
        cost = int(meta.get("x-requests-last", self.cost))
        self.st["used"] += cost
        self.st["days"][today] = self.st["days"].get(today, 0) + cost
        self.st["last"][league] = self.now.isoformat()
        if "x-requests-remaining" in meta:
            self.st["remaining"] = meta["x-requests-remaining"]
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.st, f)


def _odds_cache_path(data_dir: str, league: str) -> str:
    return os.path.join(data_dir, ".cache", f"odds-{league}.json")


def load_cached_odds(data_dir: str, league: str, day: date) -> dict:
    from dataclasses import fields

    from .types import MarketOdds

    p = _odds_cache_path(data_dir, league)
    if not os.path.exists(p):
        return {}
    try:
        st = json.load(open(p))
    except (OSError, ValueError):
        return {}
    if st.get("day") != day.isoformat():
        return {}
    names = {f.name for f in fields(MarketOdds)}
    return {tuple(k.split("|")): MarketOdds(**{a: b for a, b in v.items() if a in names}) for k, v in st["odds"].items()}


def save_cached_odds(data_dir: str, league: str, day: date, odds: dict) -> None:
    from dataclasses import asdict

    p = _odds_cache_path(data_dir, league)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump({"day": day.isoformat(), "odds": {f"{h}|{a}": asdict(o) for (h, a), o in odds.items()}}, f)


# ---------------------------------------------------------------------- the run
@dataclass
class LeagueRun:
    league: str
    status: str = "ok"
    message: str = ""
    games: list[dict] = field(default_factory=list)
    picks: list[dict] = field(default_factory=list)  # entries published or kept today
    news: list[dict] = field(default_factory=list)
    trained_games: int = 0
    calibrated: bool = False
    market_weight: Optional[float] = None
    odds_source: str = "none"
    finals: dict = field(default_factory=dict)  # finished games, for grading parlays across leagues


def _policies(policy: PickPolicy) -> dict[str, PickPolicy]:
    return {"value": policy, "confidence": confidence_policy(policy), "spreads": spread_policy(policy)}


def predict_games(engine: LeagueEngine, games: list[Game], odds_map: dict, events: list[NewsEvent],
                  factors: list[AvailabilityFactor], policy: PickPolicy, day: str, ledger: list[dict],
                  names: dict | None = None, previous: dict | None = None,
                  shares: Optional[dict] = None) -> LeagueRun:
    """Predict upcoming games, keep frozen predictions for started ones, and
    reconcile the ledger (new picks, withdrawals, reinstatements)."""
    policies = _policies(policy)
    run = LeagueRun(engine.league, trained_games=len(engine.history), calibrated=engine.calibrated)
    run.market_weight = engine.stacker.weights().get("mkt_model:market")
    previous = previous or {}
    by_id = {e["id"]: e for e in ledger}
    fresh: list[Prediction] = []
    frozen_json: list[dict] = []
    for g in games:
        state = _state(g)
        prev = previous.get(g.game_id)
        if state != "pre" and prev is not None:
            gj = dict(prev)
            gj["frozen"] = True
            frozen_json.append(_with_status(gj, g))
            continue
        odds = odds_map.get((g.home, g.away)) or (g.extras or {}).get("odds") or getattr(g, "odds", None)
        if odds is not None and run.odds_source == "none":
            run.odds_source = odds.source
        pred = engine.predict(g, odds, factors)
        apply_to_prediction(pred, engine.league, shares)  # market check (no-op without shares)
        fresh.append(pred)
    upcoming = [p for p in fresh if _state(p.game) == "pre"]
    # picks are made on game day only, when the injury news is close to final;
    # later games (the rest of the NFL week) are shown as an early look
    game_day_preds = [p for p in upcoming if game_day(p.game) <= day]
    picks = {t: pol.select(game_day_preds) for t, pol in policies.items()}
    teams_today = {g.home for g in games} | {g.away for g in games}
    news = [news_json(ev, names) for ev in events if ev.team in teams_today]
    run.news = sorted(news, key=lambda n: n["published"] or "", reverse=True)[:60]
    for pred in fresh:
        gnews = [n for n in run.news if n["team"] in (_code(pred.game.home, names), _code(pred.game.away, names))]
        gj = game_json(pred, policies, picks, names, gnews[:6])
        gj["frozen"] = _state(pred.game) != "pre"
        gj["early"] = _state(pred.game) == "pre" and game_day(pred.game) > day
        run.games.append(_with_status(gj, pred.game))
    run.games.extend(frozen_json)
    run.games.sort(key=lambda x: x["start"])

    # --- reconcile the ledger for upcoming games ---------------------------------
    # earlier versions published picks days ahead: take back those not yet on game day
    early_ids = {p.game.game_id for p in upcoming if game_day(p.game) > day}
    ledger[:] = [e for e in ledger if not (e.get("league") == engine.league and e["game_id"] in early_ids
                                            and e.get("status") in ("pending", "withdrawn"))]
    preds_by_game = {p.game.game_id: p for p in game_day_preds}
    for e in ledger:
        if e.get("league") != engine.league or e.get("status") not in ("pending", "withdrawn"):
            continue
        pred = preds_by_game.get(e["game_id"])
        if pred is None:
            continue  # started, finished or not on today's board: leave it alone
        m = next((x for x in pred.markets if x.market == e["market"] and x.side == e["side"]
                  and x.line == e["line"]), None)
        if m is None:
            continue  # the line moved; the pick stands at the line it was published at
        pol = policies[e.get("tier", "value")]
        still = [f for f in pol.failures(m) if f.startswith(("probability", "too uncertain"))]
        if still and e["status"] == "pending":
            e.update(status="withdrawn", withdrawn_at=_now(), note="Withdrawn before start: " + "; ".join(still))
        elif not still and e["status"] == "withdrawn":
            e.update(status="pending", note="Reinstated after new information", p=round(m.probability, 4))
    for tier, pks in picks.items():
        for pk in pks:
            entry = ledger_entry(pk, tier, names, policy.min_ev)
            if entry["id"] not in by_id:
                ledger.append(entry)
                by_id[entry["id"]] = entry
    ids_today = {g["id"] for g in run.games}
    run.picks = [e for e in ledger if e.get("league") == engine.league and e["game_id"] in ids_today]
    if not games:
        run.status, run.message = "idle", "No games scheduled."
    return run


def _with_status(gj: dict, g: Game) -> dict:
    ex = g.extras or {}
    st = ex.get("status") or {}
    gj["state"] = "post" if isinstance(g, GameResult) else st.get("state", "pre")
    gj["detail"] = st.get("detail") or ("Final" if gj["state"] == "post" else "")
    live = ex.get("live")
    if isinstance(g, GameResult):
        live = {"home": g.home_score, "away": g.away_score}
    gj["live"] = live
    return gj


def _saved_engines(cache_dir: str, league: str) -> list[str]:
    if not os.path.isdir(cache_dir):
        return []
    names = [n for n in os.listdir(cache_dir) if n.startswith(f"{league}-") and n.endswith(".pkl")]
    return sorted(names, reverse=True)  # file names end in the ISO date, so newest first


def _read_engine(path: str) -> Optional[LeagueEngine]:
    from .engine import ENGINE_VERSION

    try:
        with open(path, "rb") as f:
            eng = pickle.load(f)
    except Exception:  # unreadable or from incompatible code
        return None
    return eng if getattr(eng, "version", None) == ENGINE_VERSION else None


PLAYER_LEAGUES = ("NBA", "NHL", "NFL")
# box-score games needed before player values are used (the engine learns how much they matter)
MIN_PLAYER_GAMES = {"NBA": 200, "NHL": 600, "NFL": 150}
# leagues whose player values did not improve out-of-sample predictions: box scores keep
# downloading so the test can be repeated, but injuries keep the league defaults
ABSENCES_OFF = {
    "NHL": "no out-of-sample gain on 1,778 games (Nov 30, 2026): goalies +0.0001, skaters -0.0019 log-loss",
}


def _player_rows(data_dir: str, league: str) -> list[dict]:
    from .props.boxscores import load_rows

    rows = load_rows(data_dir, league)
    return rows if len({r["game_id"] for r in rows}) >= MIN_PLAYER_GAMES[league] else []


def league_absences(data_dir: str, league: str) -> dict:
    """Walk-forward absence cost of every past game in the box scores (empty without enough of them)."""
    from .models.player_value import absence_features

    if league not in PLAYER_LEAGUES or league in ABSENCES_OFF:
        return {}
    try:
        rows = _player_rows(data_dir, league)
        return absence_features(rows, league=league) if rows else {}
    except Exception as e:  # never let this stop the picks
        log.warning("%s absences unavailable: %s", league, e)
        return {}


def nba_absences(data_dir: str) -> dict:
    return league_absences(data_dir, "NBA")


def impact_registry(data_dir: str, league: str, scale: float, base=None):
    """What each player's absence costs his team now, priced from box scores and the engine's
    learned scale. Saved to data/players/<LEAGUE>_impacts.csv for inspection."""
    from .models.player_value import player_impacts
    from .models.player_value_nfl import COVERED_ROLES
    from .news.impact import PlayerImpactRegistry

    if league in ABSENCES_OFF:
        return base
    try:
        rows = _player_rows(data_dir, league)
        if not rows:
            return base
        imps = player_impacts(rows, scale=scale, league=league)
    except Exception as e:
        log.warning("%s player impacts unavailable: %s", league, e)
        return base
    reg = base or PlayerImpactRegistry()
    for x in imps:
        if base is None or base.get(league, x["player"]) is None:  # a hand-made table wins
            reg.add(league, x["player"], x["impact"], x["impact_sd"], x.get("role") or None)
    if len(imps) >= 30:  # only a full table may say "anyone missing from it has no measurable cost"
        if league == "NFL":
            reg.roles["NFL"] = set(COVERED_ROLES)
        else:
            reg.complete.add(league)
    path = os.path.join(data_dir, "players", f"{league}_impacts.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(imps[0]) if imps else ["player"])
        w.writeheader()
        w.writerows(imps)
    return reg


def nba_impact_registry(data_dir: str, scale: float, base=None):
    return impact_registry(data_dir, "NBA", scale, base)


REST_MIN_RISK = 0.03     # extra chance of sitting before a rest factor is added
WARN_MIN_RISK = 0.05     # ... and before a pick on his team carries a warning
WARN_MIN_IMPACT = 3.0    # points: stars only


def nba_rest_factors(data_dir: str, engine, games: list, events: list, reg) -> tuple[list, dict]:
    """Second night of a back-to-back: regulars not on the injury report get an availability factor
    with their data-learned extra chance of resting (models/player_value.rest_risks), and a pick on
    their team carries a warning when a star is at risk. Rest is often decided on game day, after
    the board's last update before tip-off. Returns (factors, {game_id: {team: [warnings]}})."""
    from .models.player_value import rest_risks
    from .news.impact import AvailabilityFactor, _key

    if reg is None or not games:
        return [], {}
    try:
        risks = rest_risks(_player_rows(data_dir, "NBA"))
    except Exception as e:
        log.warning("NBA rest risks unavailable: %s", e)
        return [], {}
    listed = {(ev.team, _key(ev.player)) for ev in events if ev.player}
    factors, warns = [], {}
    for g in games:
        for team in (g.home, g.away):
            rd = engine.sched.rest_days(team, g.start_time)
            if rd is None or rd >= 1.5:
                continue
            for x in risks.values():
                imp = reg.get("NBA", x["player"])
                if x["team"] != team or x["risk"] < REST_MIN_RISK or imp is None or (team, _key(x["player"])) in listed:
                    continue
                (sb, nb), (so, no) = x["b2b"], x["other"]
                factors.append(AvailabilityFactor(
                    team=team, player=x["player"], play_prob=1.0 - x["risk"], impact=imp[0], impact_sd=imp[1],
                    defensive=False,
                    label=f"{x['player']} ({team}, back-to-back) rest risk {x['risk']:.0%}: sat {sb} of {nb} "
                          f"second nights vs {so} of {no} other games; impact≈{imp[0]:.2f}"))
                if x["risk"] >= WARN_MIN_RISK and imp[0] >= WARN_MIN_IMPACT:
                    warns.setdefault(g.game_id, {}).setdefault(team, []).append(
                        f"Confirm {x['player']} plays: second night of a back-to-back, and he sat {sb} of {nb} "
                        f"of those (vs {so} of {no} other games). Rest is often announced shortly before tip-off.")
    return factors, warns


def attach_warnings(ledger: list[dict], league: str, warns: dict, upcoming_ids: set) -> None:
    """Pending picks on a team with a star at rest risk carry the warning (refreshed every update)."""
    for e in ledger:
        if e.get("league") != league or e.get("status") != "pending" or e["game_id"] not in upcoming_ids:
            continue
        team = e.get("home") if e.get("side") == "home" else e.get("away") if e.get("side") == "away" else None
        w = (warns.get(e["game_id"]) or {}).get(team) if team else None
        if w:
            e["warn"] = w
        else:
            e.pop("warn", None)


def update_player_boxscores(data_dir: str, day: date, leagues) -> dict:
    """NHL and NFL box scores (NBA's come with the props step), newest first, time-budgeted.
    Never fails the update."""
    from .props.boxscores import update_boxscores

    out = {}
    for league, secs in (("NHL", 120.0), ("NFL", 60.0)):
        if league not in leagues:
            continue
        try:
            path = os.path.join(data_dir, "history", f"{league}.csv")
            if not os.path.exists(path):
                continue
            with open(path, newline="") as f:
                days = sorted({datetime.fromisoformat(r["date"]).date() for r in csv.DictReader(f)})
            budget = float(os.environ.get(f"{league}_BOX_SECONDS", secs))
            out[league] = update_boxscores(data_dir, days, day, budget_seconds=budget, league=league)
        except Exception as e:
            log.warning("%s box scores skipped: %s", league, e)
            out[league] = {"error": type(e).__name__}
    return out


def _load_engine(league: str, data_dir: str, day: date, bootstrap_days: int,
                 progress=None) -> tuple[LeagueEngine, list[GameResult]]:
    """Today's engine, from the fastest valid route:
    1. already built today      -> load it (seconds);
    2. built on an earlier day  -> load it and learn only the new results (seconds);
    3. nothing usable saved     -> download history and train from scratch (minutes, once)."""
    from .data.csv_io import read_results, write_results
    from .data.sources import fetch_history

    cache_dir = os.path.join(data_dir, ".cache")
    cache = os.path.join(cache_dir, f"{league}-{day.isoformat()}.pkl")
    if os.path.exists(cache):
        eng = _read_engine(cache)
        if eng is not None:
            return eng, eng.history

    hist_path = os.path.join(data_dir, "history", f"{league}.csv")
    history = read_results(hist_path, league) if os.path.exists(hist_path) else []
    start = (history[-1].start_time.date() - timedelta(days=2)) if history else day - timedelta(days=bootstrap_days)
    merged = {g.game_id: g for g in history}
    merged.update({g.game_id: g for g in fetch_history(league, start, day - timedelta(days=1), progress=progress)})
    history = sorted(merged.values(), key=lambda g: g.start_time)
    attach_stored_odds(history, load_odds_store(data_dir, league))
    if not history:
        raise RuntimeError("No historical results could be downloaded. Run `python3 run.py --check` to see which "
                           "data sources your network can reach.")
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)
    write_results(hist_path, history)

    lineup = league_absences(data_dir, league)
    eng = None
    for name in _saved_engines(cache_dir, league):
        if name >= os.path.basename(cache):
            continue
        eng = _read_engine(os.path.join(cache_dir, name))
        if eng is not None:
            break
    trained = getattr(eng, "lineup_trained", 0) if eng is not None else 0
    if eng is not None and (len(lineup) > 1.5 * trained + 100 or (trained and not lineup)):
        # many more box scores than it learned from, or absences switched off: relearn the whole history
        eng = None
    if eng is not None and eng.history:
        seen = {g.game_id for g in eng.history}
        last = eng.history[-1].start_time
        new = [g for g in history if g.game_id not in seen and g.start_time > last - timedelta(hours=12)]
        if progress:
            progress(f"{league}: updating saved models with {len(new)} new results...")
        eng.lineup = lineup
        eng.observe(new)
        eng.fit_calibrators()
    else:
        if progress:
            progress(f"{league}: training on {len(history)} games (ratings, score models, pattern engine)... "
                     "this is a one-time step")
        eng = LeagueEngine(league)
        eng.lineup = lineup
        eng.fit(history)
        eng.lineup_trained = len(lineup)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = cache + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(eng, f)
    os.replace(tmp, cache)  # atomic: a crash never leaves a half-written engine
    for old in _saved_engines(cache_dir, league):
        if old != os.path.basename(cache):
            os.remove(os.path.join(cache_dir, old))
    return eng, eng.history


def run_league(league: str, data_dir: str, day: date, policy: PickPolicy, ledger: list[dict],
               odds_key: Optional[str], analyzer, bootstrap_days: int, progress=None,
               shares: Optional[dict] = None) -> LeagueRun:
    from .data.sources import fetch_day
    from .news.feeds import gather_news
    from .news.impact import PlayerImpactRegistry, build_factors

    engine, history = _load_engine(league, data_dir, day, bootstrap_days, progress)
    games: list[Game] = []
    for k in range(LOOKAHEAD_DAYS.get(league, 0) + 1):
        games.extend(fetch_day(league, day + timedelta(days=k)))
    finals = {g.game_id: g for g in history}
    finals.update({g.game_id: g for g in fetch_day(league, day - timedelta(days=1)) if isinstance(g, GameResult)})
    finals.update({g.game_id: g for g in games if isinstance(g, GameResult)})
    settle_ledger([e for e in ledger if e["league"] == league], finals, day)
    attach_closing([e for e in ledger if e["league"] == league], load_odds_store(data_dir, league))

    upcoming = [g for g in games if _state(g) == "pre"]
    odds_map, events, factors = {}, [], []
    if upcoming:
        fill_espn_odds(league, [g for g in upcoming if g.start_time - datetime.now(timezone.utc).replace(tzinfo=None) < timedelta(hours=36)])
        if odds_key:
            from .data.oddsapi import fetch_odds

            odds_map = load_cached_odds(data_dir, league, day)
            budget = OddsBudget(data_dir)
            if budget.allow(league):
                meta: dict = {}
                fresh = fetch_odds(league, odds_key, regions=budget.regions, meta=meta)
                if fresh:
                    odds_map = fresh
                    save_cached_odds(data_dir, league, day, fresh)
                budget.spend(league, meta)
        events = gather_news(league, analyzer=analyzer)
        imp_path = os.path.join(data_dir, "player_impacts.csv")
        reg = PlayerImpactRegistry.from_csv(imp_path) if os.path.exists(imp_path) else None
        if league in PLAYER_LEAGUES:
            reg = impact_registry(data_dir, league, engine.lineup_scale, reg)
        factors = build_factors(events, get_config(league), datetime.now(timezone.utc), reg)
    warns: dict = {}
    if league == "NBA" and upcoming:
        rest, warns = nba_rest_factors(data_dir, engine, [g for g in upcoming if game_day(g) <= day.isoformat()],
                                       events, reg)
        factors = list(factors) + rest
    board_path = os.path.join(data_dir, ".cache", f"board-{league}.json")
    previous = {}
    if os.path.exists(board_path):
        with open(board_path) as f:
            saved = json.load(f)
        previous = {g["id"]: g for g in saved.get("games", [])}
    run = predict_games(engine, games, odds_map, events, factors, policy, day.isoformat(), ledger,
                        previous=previous, shares=shares)
    attach_warnings(ledger, league, warns, {g.game_id for g in upcoming})
    run.finals = finals
    if odds_map:
        run.odds_source = "the-odds-api"
    store = load_odds_store(data_dir, league)
    if remember_odds(store, games, odds_map):
        remember_model(store, run.games)
        save_odds_store(data_dir, league, store)
    os.makedirs(os.path.dirname(board_path), exist_ok=True)
    with open(board_path, "w") as f:
        json.dump({"date": day.isoformat(), "games": run.games}, f)
    return run


def build_site_data(runs: list[LeagueRun], ledger: list[dict], policy: PickPolicy, day: date,
                    mode: str = "live", refresh_minutes: int = 30, parlay_scan: Optional[dict] = None,
                    props: Optional[dict] = None) -> dict:
    return {
        "parlay_scan": parlay_scan, "props": props,
        "generated_at": _now(), "date": day.isoformat(), "mode": mode, "refresh_minutes": refresh_minutes,
        "app_version": VERSION,
        "gate": {"min_probability": policy.min_probability, "min_lower_bound": policy.min_lower_bound,
                 "require_positive_ev": policy.require_positive_ev, "min_edge": policy.min_edge,
                 "min_ev": policy.min_ev, "kelly_multiplier": policy.kelly_multiplier},
        "leagues": [{"league": r.league, "status": r.status, "message": r.message, "games": len(r.games),
                     "picks": len([p for p in r.picks if p["status"] != "withdrawn"]),
                     "trained_games": r.trained_games, "calibrated": r.calibrated,
                     "market_weight": r.market_weight, "odds_source": r.odds_source} for r in runs],
        "games": [g for r in runs for g in r.games],
        "news": sorted([n for r in runs for n in r.news], key=lambda n: n["published"] or "", reverse=True)[:80],
        "ledger": sorted(ledger, key=lambda e: (e["date"], e["id"]), reverse=True),
    }


def run_nba_props(runs: list, data_dir: str, day: date, odds_key: Optional[str], ledger: list[dict],
                  leagues) -> Optional[dict]:
    """NBA player props (box scores, projections, props parlays). Never fails the update."""
    if "NBA" not in leagues or os.environ.get("PROPS", "1") == "0":
        return None
    nba = next((r for r in runs if r.league == "NBA" and r.status != "error"), None)
    if nba is None:
        return {"ready": False, "message": "Player props need today's NBA board, which did not load."}
    try:
        from .props.board import run_props

        return run_props(data_dir, day, nba.games, nba.news, odds_key, ledger,
                         budget=OddsBudget(data_dir) if odds_key else None)
    except Exception as e:
        log.warning("player props skipped: %s\n%s", e, traceback.format_exc())
        return {"ready": False, "message": f"Player props unavailable this update ({type(e).__name__})."}


def run_daily(leagues=ALL_LEAGUES, data_dir: str = "data", site_dir: str = "site",
              day: Optional[date] = None, policy: Optional[PickPolicy] = None,
              odds_key: Optional[str] = None, use_llm: bool = False, bootstrap_days: int = 730,
              progress=None) -> dict:
    from .site import write_site

    day = day or today_eastern()
    policy = policy or PickPolicy()
    ledger_path = os.path.join(data_dir, "ledger.json")
    ledger = json.load(open(ledger_path)) if os.path.exists(ledger_path) else []
    analyzer = None
    if use_llm:
        from .news.llm import ClaudeNewsAnalyzer

        analyzer = ClaudeNewsAnalyzer()
    try:
        shares = market_shares(data_dir)
    except Exception as e:  # the check is an improvement, never a reason to fail the update
        log.warning("market check unavailable: %s", e)
        shares = None
    runs = []
    for lg in leagues:
        try:
            if progress:
                progress(f"{lg}: updating...")
            run = run_league(lg, data_dir, day, policy, ledger, odds_key, analyzer, bootstrap_days, progress,
                             shares=shares)
        except Exception as e:  # one league failing must not take down the others
            from .data.sources import SourceUnavailable

            if isinstance(e, SourceUnavailable):
                log.warning("%s skipped: %s", lg, e)
                run = LeagueRun(lg, "error", str(e))
            else:
                log.error("%s failed: %s\n%s", lg, e, traceback.format_exc())
                run = LeagueRun(lg, "error", f"{type(e).__name__}: {e}")
        runs.append(run)
    finals: dict = {}
    for r in runs:
        finals.update(r.finals)
    settle_parlays(ledger, finals, day)
    props = run_nba_props(runs, data_dir, day, odds_key, ledger, leagues)
    player_box = update_player_boxscores(data_dir, day, leagues)
    if player_box:
        log.info("player box scores: %s", player_box)
    parlay_scan = update_parlays(ledger, [g for r in runs for g in r.games], day.isoformat())
    os.makedirs(data_dir, exist_ok=True)
    with open(ledger_path, "w") as f:
        json.dump(ledger, f, indent=1)
    data = build_site_data(runs, ledger, policy, day, "live", int(os.environ.get("REFRESH_MINUTES", "30")),
                           parlay_scan=parlay_scan, props=props)
    write_site(data, site_dir)
    return data
