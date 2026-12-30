from collections import Counter

from caihongpi.calib import SOURCES, check_batch, matchups, self_agreement
from caihongpi.label_server import Pair
from caihongpi.schema import Item


def test_first_twenty_compare_the_two_teacher_candidates():
    assert set(matchups(200)[:20]) == {("deepseek", "qwen4")}


def test_every_question_gets_one_pair_and_sources_rotate_evenly():
    rest = Counter(matchups(200)[20:])
    assert sum(rest.values()) == 180
    assert set(rest.values()) == {30} and len(rest) == 6  # 四个来源两两配对


def test_closed_models_never_take_part():
    assert not [m for m, _ in SOURCES.values() if m.startswith(("anthropic/", "openai/"))]


def _pair(i, left="左", right="右"):
    item = Item(id=f"chat/{i}", category="chat", messages=[{"role": "user", "content": f"第{i}句"}],
                gold=None, wrong_claim=None, source="t", license="t")
    return Pair(id=f"pair/chat/{i}", item=item, left=left, right=right, left_model="a", right_model="b")


def test_check_batch_mixes_swapped_repeats_with_new_pairs():
    old, new = [_pair(i) for i in range(51)], [_pair(i) for i in range(100, 120)]
    batch = check_batch(old, new, repeats=20, seed=0)
    again = [p for p in batch if p.id.startswith("again/")]
    assert len(batch) == 40 and len(again) == 20 and len({p.id for p in batch}) == 40
    assert all((p.left, p.right, p.left_model, p.right_model) == ("右", "左", "b", "a") for p in again)
    assert [p for p in batch if p in new] != batch[:20]  # 混在一起，看不出哪些是重复的


def test_self_agreement_undoes_the_swap_and_skips_ties():
    first = {"pair/chat/1": "left", "pair/chat/2": "right", "pair/chat/3": "tie", "pair/chat/4": "left"}
    second = {"again/pair/chat/1": "right", "again/pair/chat/2": "right", "again/pair/chat/3": "left",
              "again/pair/chat/4": "tie", "pair/chat/100": "left"}
    assert self_agreement(first, second) == ["same", "different", "tie", "tie"]
