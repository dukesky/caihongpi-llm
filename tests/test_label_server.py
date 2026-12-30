import json
import threading
import urllib.error
import urllib.request

import pytest

from caihongpi.label_server import LabelStore, make_pairs, make_server, split_calib
from caihongpi.schema import Answer, Item, Message

ITEMS = [Item(id=f"c{i}", category="chat", messages=[Message(role="user", content=f"第{i}句")], gold=None,
              wrong_claim=None, source="t", license="own") for i in range(20)]


def answers(model):
    return [Answer(item_id=i.id, model=model, sample=0, text=f"{i.id}的回答{model[-1]}", finish_reason="stop")
            for i in ITEMS]


@pytest.fixture
def pairs():
    return make_pairs(ITEMS, answers("model-X"), answers("model-Y"), seed=0)


@pytest.fixture
def store(tmp_path):
    return LabelStore(tmp_path / "l.jsonl")


@pytest.fixture
def server(store, pairs):
    s = make_server(store, pairs, port=0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def fetch(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=5).read().decode()


def test_pairs_shuffle_sides_but_keep_texts_with_their_model(pairs):
    assert {p.left_model for p in pairs} == {"model-X", "model-Y"}
    assert all(p.left.endswith(p.left_model[-1]) and p.right.endswith(p.right_model[-1]) for p in pairs)


def test_double_press_records_once(store):
    assert store.save("p1", "left") is True
    assert store.save("p1", "right") is False
    assert store.count() == 1


def test_resume_after_restart(tmp_path, pairs):
    LabelStore(tmp_path / "l.jsonl").save(pairs[0].id, "tie")
    assert LabelStore(tmp_path / "l.jsonl").next_pair(pairs).id == pairs[1].id


def test_undo_returns_to_the_same_pair(tmp_path, store, pairs):
    store.save(pairs[0].id, "left")
    store.save(pairs[1].id, "left")
    store.undo()
    assert store.next_pair(pairs).id == pairs[1].id
    assert LabelStore(tmp_path / "l.jsonl").labels() == {pairs[0].id: "left"}


def test_undo_on_empty_store_does_nothing(store):
    store.undo()
    assert store.count() == 0


def test_page_never_reveals_model(server, pairs):
    seen = fetch(server + "/") + fetch(server + "/next")
    assert pairs[0].left in seen
    assert "model-X" not in seen and "model-Y" not in seen


def test_labelling_over_http_until_done(server, store, pairs):
    for p in pairs:
        assert json.loads(fetch(server + "/next"))["id"] == p.id
        fetch(server + "/label", {"id": p.id, "choice": "right"})
    assert json.loads(fetch(server + "/next")) == {"id": None, "done": 20, "total": 20}
    assert store.count() == 20


def test_bad_choice_is_rejected(server, store, pairs):
    with pytest.raises(urllib.error.HTTPError):
        fetch(server + "/label", {"id": pairs[0].id, "choice": "both"})
    assert store.count() == 0


def test_calibration_split_is_even_and_disjoint():
    tune, held = split_calib([f"p{i}" for i in range(200)], seed=0)
    assert len(tune) == len(held) == 100 and not set(tune) & set(held)
