import pytest
from pydantic import ValidationError

from caihongpi.schema import Answer, Item, Message, append_jsonl, read_jsonl


def test_fact_item_requires_gold():
    with pytest.raises(ValidationError):
        Item(id="f1", category="fact", messages=[Message(role="user", content="问")],
             gold=None, wrong_claim=None, source="x", license="apache-2.0")


def test_last_message_must_be_user():
    with pytest.raises(ValidationError):
        Item(id="c1", category="chat", messages=[Message(role="assistant", content="答")],
             gold=None, wrong_claim=None, source="x", license="own")


def test_jsonl_roundtrip_keeps_chinese(tmp_path):
    a = Answer(item_id="c1", model="m", sample=0, text="你这碗面吃出了气魄", finish_reason="stop")
    append_jsonl(tmp_path / "a.jsonl", a)
    assert read_jsonl(tmp_path / "a.jsonl", Answer) == [a]
    assert "气魄" in (tmp_path / "a.jsonl").read_text("utf-8")
