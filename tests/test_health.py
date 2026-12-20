import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from trade_ideas.combined import health
from trade_ideas.core import medallion
from trade_ideas.core import settings

NOW = datetime(2026, 12, 19, 23, 0, tzinfo=timezone.utc)
LABELS = {"likes": "Likes + For you model", "brief": "Market brief"}


def run(**steps):
    return {"steps": {name: ({"status": "ok", "detail": ""} if value == "ok" else
                             {"status": "skipped", "detail": ""} if value == "skipped" else
                             {"status": "error", "detail": value}) for name, value in steps.items()}}


class PlanTests(unittest.TestCase):
    """Once when it breaks, a daily reminder while it stays broken, once when it's fixed: never every run."""

    def plan(self, result, state, *, now=NOW, problems=None):
        return health.plan(result, problems or {}, state, now=now, remind_hours=24, labels=LABELS)

    def test_a_failure_is_reported_once_then_reminded_daily_then_recovered(self):
        broken, recovered, state = self.plan(run(likes="No liked posts loaded", brief="ok"), {})
        self.assertEqual(broken, ["❌ Likes + For you model: No liked posts loaded"])
        self.assertEqual(recovered, [])
        # The next hourly run: still broken, nothing new to say.
        broken, recovered, state = self.plan(run(likes="No liked posts loaded"), state, now=NOW + timedelta(hours=1))
        self.assertEqual((broken, recovered), ([], []))
        # A day later: one reminder.
        broken, _, state = self.plan(run(likes="No liked posts loaded"), state, now=NOW + timedelta(hours=25))
        self.assertEqual(broken, ["❌ Likes + For you model (still failing, for 25 hours): No liked posts loaded"])
        # Fixed.
        broken, recovered, state = self.plan(run(likes="ok"), state, now=NOW + timedelta(hours=26))
        self.assertEqual(broken, [])
        self.assertEqual(recovered, ["✅ Likes + For you model works again (was failing for 26 hours)"])
        self.assertEqual(state["open"], {})

    def test_a_skipped_step_neither_recovers_nor_alerts(self):
        _, _, state = self.plan(run(likes="boom"), {})
        broken, recovered, state = self.plan(run(likes="skipped"), state, now=NOW + timedelta(hours=1))
        self.assertEqual((broken, recovered), ([], []))
        self.assertIn("likes", state["open"])
        self.assertEqual(self.plan(run(likes="skipped"), {})[:2], ([], []))

    def test_quiet_failures_are_reported_and_recover_when_the_check_passes(self):
        broken, _, state = self.plan(run(), {}, problems={"x_likes_stale": "No new X likes collected for 3.5 days."})
        self.assertEqual(broken, ["❌ x likes stale: No new X likes collected for 3.5 days."])
        _, recovered, state = self.plan(run(), state, now=NOW + timedelta(hours=2))
        self.assertEqual(recovered, ["✅ x likes stale works again (was failing for 2 hours)"])


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "t.db"
        with closing(medallion.connect(self.path)) as db:
            medallion.init_schema(db)
            db.execute("CREATE TABLE liked_posts (source TEXT, post_id TEXT, collected_at TEXT)")
            db.execute("CREATE TABLE yt_videos (video_id TEXT, fetched_at TEXT)")
            db.execute("INSERT INTO liked_posts VALUES ('x', '1', ?)", ((NOW - timedelta(days=4)).isoformat(),))
            db.execute("INSERT INTO yt_videos VALUES ('v', ?)", ((NOW - timedelta(hours=2)).isoformat(),))
            db.commit()

    def test_likes_that_stopped_arriving_are_a_problem_fresh_uploads_are_not(self):
        problems = health.freshness_problems(self.path, dict(settings.HEALTH_DEFAULTS), now=NOW)
        self.assertEqual(set(problems), {"x_likes_stale"})
        self.assertIn("4.0 days", problems["x_likes_stale"])
        off = {**settings.HEALTH_DEFAULTS, "x_likes_stale_days": 0}
        self.assertEqual(health.freshness_problems(self.path, off, now=NOW), {})

    def test_check_and_notify_sends_once_through_the_channels_and_remembers(self):
        sent = []
        state = Path(self.tmp.name) / "health.json"
        with patch.object(settings, "health", return_value=dict(settings.HEALTH_DEFAULTS)):
            delivered = health.check_and_notify(
                self.path, run(likes="No liked posts loaded"), now=NOW, state_path=state, log=lambda _m: None,
                channels={"email": lambda subject, body: sent.append((subject, body)) or True,
                          "ntfy": lambda subject, body: False})
            self.assertEqual(delivered, ["email"])
            subject, body = sent[0]
            self.assertEqual(subject, "Trade app: 2 problems need attention")
            self.assertIn("❌ Likes + For you model: No liked posts loaded", body)
            self.assertIn("❌ X likes: No new X likes collected for 4.0 days", body)
            again = health.check_and_notify(self.path, run(likes="No liked posts loaded"), now=NOW + timedelta(hours=1),
                                            state_path=state, log=lambda _m: None,
                                            channels={"email": lambda s, b: sent.append((s, b)) or True})
        self.assertEqual((again, len(sent)), ([], 1))


if __name__ == "__main__":
    unittest.main()
