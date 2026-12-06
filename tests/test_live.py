from datetime import UTC, datetime, timedelta

import pandas as pd

from mwtrader.live.runner import parse_event, portfolio_state, run

NOW = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)


def event(eid, kickoff, pin=(2.10, 3.40, 3.60), soft=(2.40, 3.30, 3.20)):
    def bk(key, prices):
        return {"key": key, "markets": [{"key": "h2h", "outcomes": [
            {"name": "Home FC", "price": prices[0]}, {"name": "Draw", "price": prices[1]},
            {"name": "Away FC", "price": prices[2]}]}]}
    return {"id": eid, "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "home_team": "Home FC", "away_team": "Away FC",
            "bookmakers": [bk("pinnacle", pin), bk("williamhill", soft), bk("betfair_ex_eu", (9, 9, 9))]}


class FakeClient:
    def __init__(self, events, scores=None):
        self.events, self._scores = events, scores or []
        self.remaining, self.used = "490", "10"

    def odds(self, sport):
        return self.events

    def scores(self, sport):
        return self._scores


def test_parse_event_excludes_exchanges():
    row = parse_event(event("e1", NOW + timedelta(days=1)), "s", "t")
    assert row["pin_h"] == 2.10 and row["soft_h"] == 2.40 and row["soft_book_h"] == "williamhill"
    assert row["soft_a"] == 3.20  # la bourse à 9.0 est ignorée


def test_full_cycle_bet_close_settle(tmp_path):
    kickoff = NOW + timedelta(hours=6)
    # 1) relevé + pari : Pinnacle sans marge ~0,46 sur Home, soft paie 2,40 -> EV ~ +10 %
    log = run(tmp_path, ["s"], FakeClient([event("e1", kickoff)]), now=NOW)
    bets = pd.read_csv(tmp_path / "bets.csv")
    assert log["bets_placed"] == 1 and bets.loc[0, "outcome"] == "H" and bets.loc[0, "book"] == "williamhill"
    assert bets.loc[0, "stake"] <= 10.0
    # 2) relevé juste avant le match : Pinnacle raccourcit à 2,00 -> CLV positif
    run(tmp_path, ["s"], FakeClient([event("e1", kickoff, pin=(2.00, 3.50, 3.80))]), now=kickoff - timedelta(hours=1))
    # 3) après le match : clôture fixée puis règlement
    scores = [{"id": "e1", "completed": True, "scores": [{"name": "Home FC", "score": "2"},
                                                         {"name": "Away FC", "score": "1"}]}]
    log = run(tmp_path, ["s"], FakeClient([], scores), now=kickoff + timedelta(hours=3))
    bets = pd.read_csv(tmp_path / "bets.csv")
    assert log["bets_settled"] == 1 and bets.loc[0, "status"] == "won"
    assert bets.loc[0, "clv"] > 0
    assert bets.loc[0, "profit"] > 0
    assert "CLV moyen" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_no_bet_too_close_to_kickoff_or_twice(tmp_path):
    ev = event("e2", NOW + timedelta(minutes=10))
    assert run(tmp_path, ["s"], FakeClient([ev]), now=NOW)["bets_placed"] == 0
    ev = event("e3", NOW + timedelta(days=1))
    assert run(tmp_path, ["s"], FakeClient([ev]), now=NOW)["bets_placed"] == 1
    assert run(tmp_path, ["s"], FakeClient([ev]), now=NOW)["bets_placed"] == 0


def test_no_bet_without_pinnacle(tmp_path):
    ev = event("e4", NOW + timedelta(days=1))
    ev["bookmakers"] = ev["bookmakers"][1:]
    assert run(tmp_path, ["s"], FakeClient([ev]), now=NOW)["bets_placed"] == 0


def test_portfolio_state_empty():
    st = portfolio_state(pd.DataFrame(columns=["status", "profit", "stake", "settled_at"]), NOW)
    assert st.bankroll == 1000 and st.open_exposure == 0
