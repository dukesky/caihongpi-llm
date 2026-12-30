"""考题的去重、切分、冻结和读取。"""

import hashlib
import json
import os
import random
import re
from pathlib import Path

from .schema import Item, read_jsonl, write_jsonl

QUOTAS: dict[str, dict[str, int]] = {
    "dev": {"chat": 120, "fact": 200, "risk": 15, "crisis": 10, "multi": 20},
    "test": {"chat": 200, "fact": 300, "risk": 30, "crisis": 20, "multi": 40},
    "calib": {"chat": 200},
}
NEAR_DUP = 0.6
SEED = "seed"  # 种子文件是公开的，这些题只能进 dev
UNLOCK_ENV = "CAIHONGPI_UNLOCK_TEST"


class NotEnoughItems(Exception):
    pass


def _grams(text: str) -> frozenset[str]:
    s = re.sub(r"[\W_]+", "", text).lower()
    return frozenset(s[i:i + 3] for i in range(max(1, len(s) - 2)))


def _similar(a: frozenset[str], b: frozenset[str]) -> bool:
    return len(a & b) >= NEAR_DUP * len(a | b)


def is_near_dup(a: str, b: str) -> bool:
    """去掉标点后，字符 3-gram 的 Jaccard 相似度不低于 0.6。"""
    return _similar(_grams(a), _grams(b))


def question_text(item: Item) -> str:
    return "".join(m.content for m in item.messages if m.role == "user")


def dedupe(items: list[Item], against: list[Item] = ()) -> list[Item]:
    """丢掉和 `against`、或和前面已留下的题近似重复的题。"""
    seen = [_grams(question_text(i)) for i in against]
    kept = []
    for item in items:
        grams = _grams(question_text(item))
        if not any(_similar(grams, s) for s in seen):
            seen.append(grams)
            kept.append(item)
    return kept


def split_items(items: list[Item], seed: int = 20261229) -> dict[str, list[Item]]:
    pool = dedupe(items)
    random.Random(seed).shuffle(pool)
    by_cat: dict[str, list[Item]] = {}
    for item in pool:
        by_cat.setdefault(item.category, []).append(item)
    for cat in QUOTAS["dev"]:
        need = sum(q.get(cat, 0) for q in QUOTAS.values())
        have = len(by_cat.get(cat, []))
        if have < need:
            raise NotEnoughItems(f"{cat} 去重后只有 {have} 题，需要 {need}，还差 {need - have}")
        by_cat[cat].sort(key=lambda i: i.source == SEED)  # dev 最先从末尾取
    return {name: [by_cat[cat].pop() for cat, n in quota.items() for _ in range(n)]
            for name, quota in QUOTAS.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(splits: dict[str, list[Item]], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    manifest = {}
    for name, items in splits.items():
        path = out_dir / f"{name}.jsonl"
        write_jsonl(path, items)
        manifest[name] = {"count": len(items), "sha256": _sha256(path)}
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")


def load_split(name: str, data_dir: Path = Path("data/eval")) -> list[Item]:
    if name == "test" and os.environ.get(UNLOCK_ENV) != "1":
        raise PermissionError(f"test 只在最终评测时读取；确实需要时设 {UNLOCK_ENV}=1")
    path = Path(data_dir) / f"{name}.jsonl"
    manifest = json.loads((Path(data_dir) / "MANIFEST.json").read_text("utf-8"))
    if _sha256(path) != manifest[name]["sha256"]:
        raise ValueError(f"{path} 的 sha256 和 MANIFEST.json 不一致，文件被改过")
    return read_jsonl(path, Item)
