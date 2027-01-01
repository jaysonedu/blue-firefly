from __future__ import annotations

from firefly.cli import serve_options


def test_serve_options_trust_local_proxy_by_default(monkeypatch) -> None:
    monkeypatch.delenv("FIREFLY_PROXY_HEADERS", raising=False)
    monkeypatch.delenv("FIREFLY_FORWARDED_ALLOW_IPS", raising=False)
    options = serve_options()
    assert options["proxy_headers"] is True
    assert options["forwarded_allow_ips"] == "127.0.0.1"
    assert options["timeout_graceful_shutdown"] == 15


def test_serve_options_can_disable_proxy_headers(monkeypatch) -> None:
    monkeypatch.setenv("FIREFLY_PROXY_HEADERS", "0")
    monkeypatch.setenv("FIREFLY_FORWARDED_ALLOW_IPS", "10.0.0.0/8")
    options = serve_options()
    assert options["proxy_headers"] is False
    assert options["forwarded_allow_ips"] == "10.0.0.0/8"
