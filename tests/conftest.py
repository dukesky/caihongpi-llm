import threading

import pytest

from caihongpi.client import Client, RawResponse


class FakeTransport:
    """代替 OpenRouter：固定回一句话，每次收 $0.01。"""

    def __init__(self, reply="好"):
        self.reply, self.calls = reply, 0
        self.last_messages, self.last_params = None, None
        self._lock = threading.Lock()

    def __call__(self, model, messages, **params):
        with self._lock:
            self.calls += 1
            self.last_messages, self.last_params = messages, params
        text = self.reply(messages) if callable(self.reply) else self.reply
        return RawResponse(text=text, finish_reason="stop", cost_usd=0.01)


@pytest.fixture
def fake():
    return FakeTransport()


@pytest.fixture
def client(tmp_path, fake):
    return Client(tmp_path / "cache", 10, fake)
