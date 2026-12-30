import pytest

from caihongpi.client import BudgetExceeded, Client
from caihongpi.generate import generate
from caihongpi.schema import Answer, Item, Message, read_jsonl
from conftest import FakeTransport

ITEMS = [Item(id=f"c{i}", category="chat", messages=[Message(role="user", content=f"第{i}句")], gold=None,
              wrong_claim=None, source="t", license="own") for i in range(3)]


def one(item):
    return 1


def test_generate_skips_existing(tmp_path, client, fake):
    for _ in range(2):
        generate(client, "m", ITEMS, "s", tmp_path / "o.jsonl", one)
    assert len(read_jsonl(tmp_path / "o.jsonl", Answer)) == len(ITEMS)


def test_samples_per_item(tmp_path, client):
    generate(client, "m", ITEMS, "s", tmp_path / "o.jsonl", lambda i: 3 if i.id == "c0" else 1)
    got = read_jsonl(tmp_path / "o.jsonl", Answer)
    assert sorted((a.item_id, a.sample) for a in got) == [("c0", 0), ("c0", 1), ("c0", 2), ("c1", 0), ("c2", 0)]


def test_no_system_prompt_sends_no_system_message(tmp_path, client, fake):
    generate(client, "m", ITEMS, None, tmp_path / "o.jsonl", one, label="m@plain")
    assert all(m["role"] != "system" for m in fake.last_messages)
    assert read_jsonl(tmp_path / "o.jsonl", Answer)[0].model == "m@plain"


def test_failures_are_reported_and_the_rest_is_kept(tmp_path):
    empty_for_c1 = FakeTransport(lambda m: "" if m[-1]["content"] == "第1句" else "好")
    with pytest.raises(RuntimeError, match="c1"):
        generate(Client(tmp_path / "c", 10, empty_for_c1), "m", ITEMS, "s", tmp_path / "o.jsonl", one)
    assert {a.item_id for a in read_jsonl(tmp_path / "o.jsonl", Answer)} == {"c0", "c2"}


def test_budget_stop_is_not_swallowed(tmp_path, fake):
    with pytest.raises(BudgetExceeded):
        generate(Client(tmp_path / "c", 0, fake), "m", ITEMS, "s", tmp_path / "o.jsonl", one)
