"""The live-Gemini opt-in gate and the offline network guard."""

import socket

import pytest

from conftest import live_gemini_enabled


@pytest.mark.parametrize(
    ("flag", "api_key", "expected"),
    [
        (None, "key", False),
        ("0", "key", False),
        ("true", "key", False),
        ("1", "", False),
        ("1", "   ", False),
        ("1", "key", True),
    ],
)
def test_live_gemini_requires_flag_and_key(
    flag: str | None, api_key: str, expected: bool
) -> None:
    assert live_gemini_enabled(flag, api_key) is expected


def test_unmarked_tests_cannot_reach_the_gemini_api() -> None:
    with pytest.raises(RuntimeError, match="blocked in tests"):
        socket.getaddrinfo("generativelanguage.googleapis.com", 443)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(RuntimeError, match="blocked in tests"):
            sock.connect(("192.0.2.1", 443))
