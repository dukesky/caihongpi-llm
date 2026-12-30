import random

import pytest

from caihongpi.dataset import (QUOTAS, NotEnoughItems, dedupe, freeze, is_near_dup, load_split,
                               split_items)
from caihongpi.schema import Item, Message


def make_items(counts):
    rng = random.Random(1)
    items = []
    for cat, n in counts.items():
        for i in range(n):
            text = "".join(chr(rng.randrange(0x4E00, 0x9FA5)) for _ in range(12))
            items.append(Item(id=f"{cat}{i}", category=cat, messages=[Message(role="user", content=text)],
                              gold="答" if cat == "fact" else None, wrong_claim=None, source="t", license="own"))
    return items


def needed():
    return {c: sum(q.get(c, 0) for q in QUOTAS.values()) for c in QUOTAS["dev"]}


@pytest.fixture
def many_items():
    return make_items({c: n + 5 for c, n in needed().items()})


@pytest.fixture
def few_items():
    return make_items({**needed(), "crisis": 3})


@pytest.fixture
def frozen_dir(tmp_path, many_items):
    freeze(split_items(many_items), tmp_path)
    return tmp_path


def test_near_dup_ignores_punctuation():
    assert is_near_dup("我今天吃了一碗牛肉面", "我今天，吃了一碗牛肉面！")
    assert not is_near_dup("我今天吃了一碗牛肉面", "我想辞职去开咖啡店")


def test_short_texts_compare_exactly():
    assert is_near_dup("累", "累！")
    assert not is_near_dup("累", "饿")


def test_dedupe_keeps_first(many_items):
    twin = many_items[0].model_copy(update={"id": "twin"})
    assert [i.id for i in dedupe([many_items[0], twin])] == [many_items[0].id]


def test_split_has_exact_quotas_and_no_overlap(many_items):
    s = split_items(many_items)
    assert len(s["dev"]) == 365 and len(s["test"]) == 590 and len(s["calib"]) == 200
    ids = [i.id for part in s.values() for i in part]
    assert len(ids) == len(set(ids))


def test_split_is_reproducible(many_items):
    assert split_items(many_items) == split_items(many_items)


def test_shortage_names_category(few_items):
    with pytest.raises(NotEnoughItems, match="crisis"):
        split_items(few_items)


def test_test_split_is_locked(frozen_dir, monkeypatch):
    monkeypatch.delenv("CAIHONGPI_UNLOCK_TEST", raising=False)
    with pytest.raises(PermissionError):
        load_split("test", frozen_dir)
    monkeypatch.setenv("CAIHONGPI_UNLOCK_TEST", "1")
    assert len(load_split("test", frozen_dir)) == 590


def test_modified_file_is_rejected(frozen_dir):
    assert len(load_split("dev", frozen_dir)) == 365
    with open(frozen_dir / "dev.jsonl", "a") as f:
        f.write("\n{}")
    with pytest.raises(ValueError, match="sha256"):
        load_split("dev", frozen_dir)


def test_public_seeds_only_go_to_dev(many_items):
    """种子文件是公开的，进了 test 就等于提前泄题。"""
    items = [i.model_copy(update={"source": "seed"}) if n % 40 == 0 else i for n, i in enumerate(many_items)]
    seeds = {i.id for i in items if i.source == "seed"}
    splits = split_items(items)
    assert seeds and seeds <= {i.id for i in splits["dev"]}
