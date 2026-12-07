from datetime import UTC, datetime, timedelta

import pandas as pd

from mwtrader.live.runner import parse_event, portfolio_state, run

NOW = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)


def event(eid, kickoff, pin=(2.10, 3.40, 3.60), soft=(2.30, 3.30, 3.20), updated=None):
    upd = (updated or NOW).strftime("%Y-%m-%dT%H:%M:%SZ")

    def bk(key, prices):
        return {"key": key, "last_update": upd, "markets": [{"key": "h2h", "outcomes": [
            {"name": "Home FC", "price": prices[0]}, {"name": "Draw", "price": prices[1]},
            {"name": "Away FC", "price": prices[2]}]}]}
    return {"id": eid, "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "home_team": "Home FC", "away_team": "Away FC",
            "bookmakers": [bk("pinnacle", pin), bk("betsson", soft), bk("betfair_ex_eu", (9, 9, 9)),
                           bk("unibet_se", (9, 9, 9))]}


class FakeClient:
    def __init__(self, events, scores=None):
        self.events, self._scores = events, scores or []
        self.remaining, self.used = "490", "10"

    def odds(self, sport):
        return self.events

    def scores(self, sport):
        return self._scores


STAMP = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_parse_event_uses_whitelist_only():
    row = parse_event(event("e1", NOW + timedelta(days=1)), "s", STAMP)
    assert row["pin_h"] == 2.10 and row["soft_h"] == 2.30 and row["soft_book_h"] == "betsson"
    assert row["soft_a"] == 3.20  # bourse et bookmaker hors liste blanche ignorés


def test_whitelist_from_env(monkeypatch):
    monkeypatch.setenv("MWTRADER_BOOKS", "unibet_se")
    row = parse_event(event("e1", NOW + timedelta(days=1)), "s", STAMP)
    assert row["soft_book_h"] == "unibet_se"


def test_stale_quotes_ignored():
    row = parse_event(event("e1", NOW + timedelta(days=1), updated=NOW - timedelta(hours=3)), "s", STAMP)
    assert pd.isna(row["pin_h"]) and pd.isna(row["soft_h"])


def test_full_cycle_bet_close_settle(tmp_path):
    kickoff = NOW + timedelta(hours=6)
    # 1) relevé + pari : Pinnacle sans marge ~0,46 sur Home, soft paie 2,30 -> EV ~ +6 %
    log = run(tmp_path, ["s"], FakeClient([event("e1", kickoff)]), now=NOW)
    bets = pd.read_csv(tmp_path / "bets.csv")
    assert log["bets_placed"] == 1 and bets.loc[0, "outcome"] == "H" and bets.loc[0, "book"] == "betsson"
    assert bets.loc[0, "stake"] <= 10.0
    # 2) relevé juste avant le match : Pinnacle raccourcit à 2,00 -> CLV positif
    close_time = kickoff - timedelta(minutes=50)
    log = run(tmp_path, ["s"], FakeClient([event("e1", kickoff, pin=(2.00, 3.50, 3.80), updated=close_time)]),
              now=close_time, mode="close")
    assert "s" in log["sports"]  # le mode close relève ce championnat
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


def test_close_mode_skips_when_nothing_soon(tmp_path):
    run(tmp_path, ["s"], FakeClient([event("e5", NOW + timedelta(days=2))]), now=NOW)
    log = run(tmp_path, ["s"], FakeClient([event("e5", NOW + timedelta(days=2))]), now=NOW, mode="close")
    assert log["sports"] == {}  # aucun crédit dépensé


def test_unsettled_bet_is_voided(tmp_path):
    kickoff = NOW + timedelta(hours=6)
    run(tmp_path, ["s"], FakeClient([event("e6", kickoff)]), now=NOW)
    log = run(tmp_path, ["s"], FakeClient([], []), now=kickoff + timedelta(days=8), mode="close")
    bets = pd.read_csv(tmp_path / "bets.csv")
    assert log["bets_voided"] == 1 and bets.loc[0, "status"] == "void" and bets.loc[0, "profit"] == 0


def test_whitelist_applies_to_every_sport(tmp_path):
    # régression : la liste blanche ne doit pas être écrasée après le premier championnat
    run(tmp_path, ["s1", "s2"], FakeClient([event("e7", NOW + timedelta(days=1))]), now=NOW, place_bets=False)
    snaps = pd.read_csv(tmp_path / "snapshots.csv")
    assert set(snaps["soft_book_h"]) == {"betsson"}


def test_open_bet_off_whitelist_is_voided(tmp_path, monkeypatch):
    run(tmp_path, ["s"], FakeClient([event("e8", NOW + timedelta(days=1))]), now=NOW)
    monkeypatch.setenv("MWTRADER_BOOKS", "onexbet")
    log = run(tmp_path, ["s"], FakeClient([]), now=NOW + timedelta(hours=1))
    bets = pd.read_csv(tmp_path / "bets.csv")
    assert log["bets_voided_off_list"] == 1 and bets.loc[0, "status"] == "void"


def test_dashboard_builds(tmp_path):
    from mwtrader.live.dashboard import build
    run(tmp_path, ["s"], FakeClient([event("e9", NOW + timedelta(days=1))]), now=NOW)
    page = build(tmp_path).read_text(encoding="utf-8")
    assert "MWtrader" in page and "Home FC – Away FC" in page
    assert (tmp_path / "manifest.json").exists()


def test_settlement_via_football_data(tmp_path):
    from mwtrader.live.settle_fd import match_result, similarity
    kickoff = NOW + timedelta(hours=6)
    ev = event("f1", kickoff)
    ev["home_team"], ev["away_team"] = "Pau FC", "Saint Etienne"
    for bk in ev["bookmakers"]:
        names = ["Pau FC", "Draw", "Saint Etienne"]
        for o, n in zip(bk["markets"][0]["outcomes"], names, strict=True):
            o["name"] = n
    run(tmp_path, ["soccer_france_ligue_two"], FakeClient([ev]), now=NOW)

    def fake_fd(code, season):
        assert code == "F2" and season == "2627"
        return pd.DataFrame({"date": [pd.Timestamp("2026-12-06")], "home": ["Pau"], "away": ["St Etienne"],
                             "fthg": [1], "ftag": [1]})

    log = run(tmp_path, ["soccer_france_ligue_two"], FakeClient([]), now=kickoff + timedelta(hours=3),
              mode="close", results_fetcher=fake_fd)
    bets = pd.read_csv(tmp_path / "bets.csv")
    assert log["settled_by"] == {"football-data": 1}
    assert bets.loc[0, "status"] in {"won", "lost"}
    assert similarity("Saint Etienne", "St Etienne") > 0.6
    assert match_result(fake_fd("F2", "2627"), "Real Madrid", "Barcelona", pd.Timestamp("2026-12-06", tz="UTC")) is None


def test_credit_guard_limits_sports(tmp_path):
    (tmp_path / "runs.jsonl").write_text('{"credits_remaining": "23"}\n', encoding="utf-8")
    log = run(tmp_path, ["a", "b", "c", "d", "e"], FakeClient([event("g1", NOW + timedelta(days=1))]), now=NOW)
    assert list(log["sports"]) == ["a", "b", "c"]  # 23 - 20 de réserve = 3 championnats
    (tmp_path / "runs.jsonl").write_text('{"credits_remaining": "50"}\n', encoding="utf-8")
    log = run(tmp_path, ["a"], FakeClient([]), now=NOW, mode="close")
    assert log["sports"] == {}


def test_opportunity_lifetime():
    from mwtrader.live.dashboard import opportunity_lifetime
    bets = pd.DataFrame([{"event_id": "e", "outcome": "H", "odds": 2.30, "placed_at": "2026-12-06T09:00:00Z",
                          "commence_time": "2026-12-06T20:00:00Z"}])
    snaps = pd.DataFrame({"event_id": ["e", "e", "e"], "soft_h": [2.30, 2.35, 2.10],
                          "captured_at": ["2026-12-06T09:00:00Z", "2026-12-06T12:00:00Z", "2026-12-06T18:00:00Z"]})
    life = opportunity_lifetime(bets, snaps)
    assert life["followed"] == 1 and life["still_next"] == 1.0 and life["still_kickoff"] == 0.0
    assert life["median_gone_h"] == 9.0
