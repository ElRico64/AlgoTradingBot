"""When the background job refreshes: every 30 minutes, and more often right before games."""
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_module():
    spec = importlib.util.spec_from_file_location("sportsedge_run", os.path.join(ROOT, "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _board(tmp_path, now, updated_min_ago, starts_in_min, state="pre"):
    data = {"generated_at": (now - timedelta(minutes=updated_min_ago)).isoformat(timespec="seconds"),
            "games": [{"start": (now + timedelta(minutes=m)).replace(tzinfo=None).isoformat(), "state": state}
                      for m in starts_in_min]}
    (tmp_path / "data.json").write_text(json.dumps(data))
    return str(tmp_path)


def test_refresh_cadence_tightens_before_tip_off(tmp_path):
    run = _run_module()
    now = datetime(2026, 12, 3, 23, 0, tzinfo=timezone.utc)
    due = lambda ago, starts, **k: run.refresh_due(_board(tmp_path, now, ago, starts, **k), now)[0]
    # nothing close: every 30 minutes
    assert not due(12, [300]) and due(30, [300])
    # in the hour before a game: every 10 minutes
    assert due(10, [60]) and not due(8, [60])
    # last 20 minutes: every 5 minutes, up to the start
    assert due(5, [15]) and due(5, [1]) and not due(3, [15])
    # games already under way do not count; the next upcoming one does
    assert not due(6, [-30, 200], state="in")
    assert due(10, [-30, 70])
    # no board yet: refresh
    (tmp_path / "data.json").unlink()
    assert run.refresh_due(str(tmp_path), now) == (True, "no board yet")
    # --watch can stretch the longest gap
    assert not run.refresh_due(_board(tmp_path, now, 40, [300]), now, base=60)[0]
