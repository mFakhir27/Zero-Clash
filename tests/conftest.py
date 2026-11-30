"""Test-wide safety: ordinary pytest runs (local and CI) never reach a real network.

A test that calls the real Gemini API must be marked `live_gemini`. It runs only when
ZEROCLASH_RUN_LIVE_GEMINI_TESTS=1 is set AND a Gemini API key is configured. Every
other test is blocked from opening non-loopback connections, even if a developer's
`.env` holds a real key.
"""

import ipaddress
import os
import socket
from typing import Any

import pytest

from zeroclash.config import Settings

LIVE_FLAG = "ZEROCLASH_RUN_LIVE_GEMINI_TESTS"
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


def live_gemini_enabled(flag: str | None, api_key: str) -> bool:
    """Return True only for the explicit opt-in flag together with a non-blank key."""
    return flag == "1" and bool(api_key.strip())


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"live_gemini: calls the real Gemini API; needs {LIVE_FLAG}=1 and an API key",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    live_items = [item for item in items if item.get_closest_marker("live_gemini")]
    if not live_items or live_gemini_enabled(
        os.environ.get(LIVE_FLAG), Settings().gemini_api_key
    ):
        return
    skip = pytest.mark.skip(reason=f"live Gemini tests need {LIVE_FLAG}=1 and an API key")
    for item in live_items:
        item.add_marker(skip)


def _is_loopback(host: object) -> bool:
    if host in (None, "", "localhost", b"localhost"):
        return True
    try:
        text = host.decode() if isinstance(host, bytes) else str(host)
        return ipaddress.ip_address(text.split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _block_external_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("live_gemini"):
        return

    # A loopback proxy would otherwise forward requests past the guard below.
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)

    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _refuse(host: object) -> None:
        raise RuntimeError(f"External network access is blocked in tests (host: {host!r}).")

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_loopback(host):
            _refuse(host)
        return real_getaddrinfo(host, *args, **kwargs)

    def _check_address(sock: socket.socket, address: Any) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            _refuse(address[0])

    def guarded_connect(sock: socket.socket, address: Any) -> Any:
        _check_address(sock, address)
        return real_connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: Any) -> Any:
        _check_address(sock, address)
        return real_connect_ex(sock, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
