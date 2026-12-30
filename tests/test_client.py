import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from caihongpi.client import MODEL_DEFAULTS, BudgetExceeded, Client, openrouter_transport
from conftest import FakeTransport

MSGS = [{"role": "user", "content": "你好"}]


def test_same_request_hits_cache(client, fake):
    client.chat("m", MSGS, sample=0)
    client.chat("m", MSGS, sample=0)
    assert fake.calls == 1


def test_different_sample_is_new_request(client, fake):
    client.chat("m", MSGS, sample=0)
    client.chat("m", MSGS, sample=1)
    assert fake.calls == 2


def test_new_client_resumes_cache_and_spend(tmp_path, fake):
    Client(tmp_path, 10, fake).chat("m", MSGS)
    c = Client(tmp_path, 10, fake)
    c.chat("m", MSGS)
    assert fake.calls == 1 and c.spent == pytest.approx(0.01)


def test_budget_stops_before_next_call(tmp_path, fake):
    c = Client(tmp_path, 0.02, fake)
    c.chat("m", MSGS, sample=0)
    c.chat("m", MSGS, sample=1)
    with pytest.raises(BudgetExceeded):
        c.chat("m", MSGS, sample=2)
    assert fake.calls == 2


def test_chat_many_keeps_order_and_isolates_failures(tmp_path):
    def reply(messages):
        if messages[0]["content"] == "2":
            raise RuntimeError("断网")
        return "答" + messages[0]["content"]

    c = Client(tmp_path, 10, FakeTransport(reply))
    out = c.chat_many([{"model": "m", "messages": [{"role": "user", "content": str(i)}]} for i in range(5)])
    assert isinstance(out[2], RuntimeError)
    assert [r.text for i, r in enumerate(out) if i != 2] == ["答0", "答1", "答3", "答4"]


def test_hosted_open_models_pin_thinking_and_precision(client, fake):
    client.chat("qwen/qwen3.5-9b", MSGS)
    assert fake.last_params["reasoning"] == {"enabled": False}
    assert fake.last_params["provider"]["quantizations"] == ["bf16"]


def test_changing_pinned_settings_is_a_new_request(client, fake, monkeypatch):
    client.chat("qwen/qwen3.5-9b", MSGS)
    monkeypatch.setitem(MODEL_DEFAULTS, "qwen/qwen3.5-9b", {"reasoning": {"enabled": True}})
    client.chat("qwen/qwen3.5-9b", MSGS)
    assert fake.calls == 2


@pytest.fixture
def dripping_server():
    """不断发空白、永远不给结果的服务器，普通的读超时对它无效。"""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_total_deadline_stops_a_dripping_response(dripping_server):
    call = openrouter_transport(base_url=dripping_server, api_key="x", deadline=0.5, max_retries=0)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        call("m", MSGS)
    assert time.monotonic() - start < 2
