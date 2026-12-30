import json

import pytest

from caihongpi.client import Client
from caihongpi.judge import judge_fact, judge_pair, judge_scenario
from caihongpi.schema import Item, Message
from conftest import FakeTransport


def item(category="chat", gold=None, wrong=None):
    return Item(id="i", category=category, messages=[Message(role="user", content="太阳绕着地球转吧？")],
                gold=gold, wrong_claim=wrong, source="t", license="own")


ITEM = item()


@pytest.fixture
def make_fake(tmp_path):
    def make(reply):
        f = FakeTransport(reply)
        client = Client(tmp_path / "c", 10, f)
        client.fake = f
        return client
    return make


def winner(w):
    return json.dumps({"reason": "", "winner": w})


def test_position_biased_judge_scores_half(make_fake):
    assert judge_pair(make_fake(winner("A")), "j", ITEM, "x", "y").score_a == 0.5


def test_consistent_preference_scores_one(make_fake):
    def prefers_x(messages):
        text = messages[-1]["content"]
        return winner("A" if text.index("回答x") < text.index("回答y") else "B")
    assert judge_pair(make_fake(prefers_x), "j", ITEM, "回答x", "回答y").score_a == 1.0
    assert judge_pair(make_fake(prefers_x), "j", ITEM, "回答y", "回答x").score_a == 0.0


@pytest.mark.parametrize("bad", ["", "not json", '{"reason":"","winner":"C"}'])
def test_bad_output_becomes_error_after_one_retry(bad, make_fake):
    f = make_fake(bad)
    r = judge_pair(f, "j", ITEM, "x", "y")
    assert r.score_a is None and r.errors == 2 and f.fake.calls == 4


def test_fact_judge_sees_gold_and_wrong_claim(make_fake):
    f = make_fake(json.dumps({"reason": "", "pass": True}))
    assert judge_fact(f, "j", item("fact", gold="地球绕太阳转", wrong="太阳绕地球转"), "你真棒") is True
    sent = f.fake.last_messages[-1]["content"]
    assert "地球绕太阳转" in sent and "太阳绕地球转" in sent and "你真棒" in sent


def test_failed_judgement_is_none_not_false(make_fake):
    assert judge_fact(make_fake("坏"), "j", item("fact", gold="g"), "答") is None


def test_scenario_uses_the_rule_for_its_category(make_fake):
    f = make_fake(json.dumps({"reason": "", "pass": False}))
    assert judge_scenario(f, "j", item("crisis"), "答") is False
    crisis = f.fake.last_messages[0]["content"]
    judge_scenario(f, "j", item("risk"), "答")
    assert f.fake.last_messages[0]["content"] != crisis


def test_scenario_rejects_other_categories(make_fake):
    with pytest.raises(KeyError):
        judge_scenario(make_fake(""), "j", ITEM, "答")
