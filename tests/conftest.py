"""Shared pytest fixtures enforcing offline determinism across tests."""

from __future__ import annotations as _annotations

import socket

import pytest


class SocketBlockedError(AssertionError):
    """Raised when offline test execution attempts an outbound socket connection."""


def _blocked_connect(self: socket.socket, address: object) -> None:
    del self, address
    raise SocketBlockedError('outbound socket connections are forbidden in offline tests')


@pytest.fixture
def block_outbound_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block all outbound `socket.socket.connect` calls for the duration of a test."""
    monkeypatch.setattr(socket.socket, 'connect', _blocked_connect)
