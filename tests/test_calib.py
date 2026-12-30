from collections import Counter

from caihongpi.calib import SOURCES, matchups


def test_first_twenty_compare_the_two_teacher_candidates():
    assert set(matchups(200)[:20]) == {("deepseek", "qwen4")}


def test_every_question_gets_one_pair_and_sources_rotate_evenly():
    rest = Counter(matchups(200)[20:])
    assert sum(rest.values()) == 180
    assert set(rest.values()) == {30} and len(rest) == 6  # 四个来源两两配对


def test_closed_models_never_take_part():
    assert not [m for m, _ in SOURCES.values() if m.startswith(("anthropic/", "openai/"))]
