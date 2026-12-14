"""Notification and odds utility tests with no external network calls."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd

from liga_mx.notifications import telegram, twilio_whatsapp
from liga_mx.trading.odds import OddsFetcher


def test_telegram_send_and_summary_helpers(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json, timeout))
        return SimpleNamespace(status_code=200, text="ok")

    monkeypatch.setattr(telegram.requests, "post", fake_post)
    notifier = telegram.TelegramNotifier()
    assert notifier.enabled
    assert notifier.send("plain", parse_mode=None)
    assert "parse_mode" not in calls[-1][1]
    assert notifier.send_cron_summary(
        "job",
        "error",
        {
            "btts": {"auc": 0.6, "brier": 0.2, "accuracy": 0.7},
            "over25": {},
            "one_x_two": {},
            "n_test": 10,
            "error": "x",
        },
        2.0,
    )
    assert notifier.send_decay_alert({"model": "btts", "brier": 0.3, "auc": 0.4})
    assert notifier.send_backtest_summary({"btts": {}, "over25": {}, "one_x_two": {}})
    assert notifier.send_paper_trade_update("over25", "place", [], 1000)
    bets = [{"home": "A", "away": "B", "bet": "over", "odds": 2.0, "stake": 10}] * 6
    assert notifier.send_paper_trade_update("over25", "place", bets, 1000)

    monkeypatch.setattr(telegram, "_notifier", notifier)
    assert telegram.notify("helper")


def test_telegram_handles_http_error_exception_and_disabled(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    notifier = telegram.TelegramNotifier()
    monkeypatch.setattr(
        telegram.requests,
        "post",
        lambda *args, **kwargs: SimpleNamespace(status_code=400, text="bad"),
    )
    assert not notifier.send("x")
    monkeypatch.setattr(
        telegram.requests,
        "post",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    assert not notifier.send("x")

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    monkeypatch.delenv("TELEGRAM_CHAT_ID")
    disabled = telegram.TelegramNotifier()
    assert not disabled.enabled
    assert not disabled.send("x")


def test_twilio_send_alert_helpers_and_disabled(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-test")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-auth")
    monkeypatch.setenv("TWILIO_WHATSAPP_TO", "whatsapp:+521111111111")
    messages = []

    class Client:
        def __init__(self, sid, token):
            self.messages = SimpleNamespace(
                create=lambda **kwargs: messages.append(kwargs) or SimpleNamespace(sid="SM1")
            )

    monkeypatch.setitem(sys.modules, "twilio", SimpleNamespace(rest=SimpleNamespace(Client=Client)))
    monkeypatch.setitem(sys.modules, "twilio.rest", SimpleNamespace(Client=Client))
    notifier = twilio_whatsapp.TwilioWhatsAppNotifier()
    assert notifier.send("hello")
    assert notifier.send_alert("title", {"auc": 0.5})
    assert messages[-1]["body"].startswith("🔔 title")

    monkeypatch.setattr(twilio_whatsapp, "_notifier", notifier)
    assert twilio_whatsapp.notify_whatsapp("helper")

    monkeypatch.delenv("TWILIO_ACCOUNT_SID")
    disabled = twilio_whatsapp.TwilioWhatsAppNotifier()
    assert not disabled.send("x")


def test_odds_fetcher_cache_history_and_closing_lines(tmp_path, monkeypatch):
    jornada = tmp_path / "jornada.csv"
    pd.DataFrame({"home": ["America"], "over25_med": [2.0]}).to_csv(jornada, index=False)
    history_dir = tmp_path / "odds_history"
    history_dir.mkdir()
    rows = pd.DataFrame(
        {
            "home": ["America", "America"],
            "away": ["Tigres", "Tigres"],
            "commence": ["2026-12-10T02:00:00Z", "2026-12-10T02:00:00Z"],
            "fetched_at": ["2026-12-08T00:00:00Z", "2026-12-09T00:00:00Z"],
            "over25_med": [1.9, 2.0],
            "h2h_h_med": [1.8, 1.85],
            "h2h_d_med": [3.2, 3.25],
            "h2h_a_med": [4.0, 4.1],
        }
    )
    rows.iloc[:1].to_csv(history_dir / "odds_history_2026-11.csv", index=False)
    rows.iloc[1:].to_csv(history_dir / "odds_history_2026-12.csv", index=False)
    paths = {"odds_api_jornada": jornada, "data_dir": tmp_path}
    monkeypatch.setattr("liga_mx.trading.odds.get_path", paths.__getitem__)
    monkeypatch.setattr("liga_mx.trading.odds.fetch_odds_api", lambda: rows)

    fetcher = OddsFetcher()
    assert len(fetcher.fetch_jornada_odds()) == 2
    assert len(fetcher.load_jornada_odds()) == 1
    assert len(fetcher.load_odds_history()) == 2
    assert fetcher.get_closing_line("America", "Tigres", "over25") == 2.0
    assert fetcher.get_closing_line("America", "Tigres", "1x2") == {"H": 1.85, "D": 3.25, "A": 4.1}
    assert fetcher.get_closing_line("Chivas", "Pumas", "1x2") is None
    assert fetcher.get_closing_line("America", "Tigres", "other") is None


def test_odds_fetcher_handles_missing_and_unreadable_files(tmp_path, monkeypatch):
    paths = {"odds_api_jornada": tmp_path / "missing.csv", "data_dir": tmp_path}
    monkeypatch.setattr("liga_mx.trading.odds.get_path", paths.__getitem__)
    fetcher = OddsFetcher()
    assert fetcher.load_jornada_odds() is None
    assert fetcher.load_odds_history() is None

    history_dir = tmp_path / "odds_history"
    history_dir.mkdir()
    # Use a directory to force a read error and ensure no partitions can be loaded.
    (history_dir / "odds_history_error.csv").mkdir()
    assert fetcher.load_odds_history() is None
