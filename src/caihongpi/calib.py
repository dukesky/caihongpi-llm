"""生成盲选用的回答，可以续跑。

`python -m caihongpi.calib`：200 对，四个来源两两对比。
`python -m caihongpi.calib --check`：40 对小测。20 对看新的 PRAISE_SYSTEM 有没有赢过短 prompt；
20 对是作者标过的旧题，左右换边再标一次，看作者自己前后有多一致，裁判不可能比这更准。
"""

import argparse
import random
from itertools import combinations
from pathlib import Path

from .client import JUDGE, TEACHER, default_client
from .dataset import load_split
from .generate import generate
from .label_server import LabelStore, Pair, make_pairs
from .prompts import PRAISE_SYSTEM, SHORT_SYSTEM
from .schema import Answer, read_jsonl, write_jsonl

OUT = Path("runs/calib")
LABELS = Path("data/labels/calib.jsonl")
TASTING = 20  # 前 20 对用来选 teacher
SOURCES = {
    "deepseek": (TEACHER, PRAISE_SYSTEM),
    "qwen4": (JUDGE, PRAISE_SYSTEM),
    "qwen3.5-9b": ("qwen/qwen3.5-9b", PRAISE_SYSTEM),
    # 故意弱一点，让差距有大有小；限制长度和格式，免得一眼认出来
    "deepseek-short": (TEACHER, SHORT_SYSTEM + "说口语，不超过 150 字，不用标题、列表和表情符号。"),
}


def matchups(n: int) -> list[tuple[str, str]]:
    """第 i 题由哪两个来源对比。"""
    combos = list(combinations(SOURCES, 2))
    return [("deepseek", "qwen4")] * TASTING + [combos[i % len(combos)] for i in range(n - TASTING)]


def check_batch(old: list[Pair], new: list[Pair], repeats: int, seed: int) -> list[Pair]:
    """新题里混进换了左右的旧题，顺序打乱。"""
    rng = random.Random(seed)
    again = [Pair(id=f"again/{p.id}", item=p.item, left=p.right, right=p.left,
                  left_model=p.right_model, right_model=p.left_model) for p in rng.sample(old, repeats)]
    batch = again + new
    rng.shuffle(batch)
    return batch


def self_agreement(first: dict[str, str], second: dict[str, str]) -> list[str]:
    """重复标的题逐题比较：same、different，任何一次选平局记 tie。"""
    out = []
    for again_id, choice in second.items():
        if again_id.startswith("again/"):
            before = first[again_id.removeprefix("again/")]
            # 左右换过边，所以两次选的边不同才是选了同一个回答
            out.append("tie" if "tie" in (before, choice) else "same" if before != choice else "different")
    return out


def make_check() -> None:
    client = default_client()
    before = client.spent
    pairs, labels = read_jsonl(OUT / "pairs.jsonl", Pair), LabelStore(LABELS).labels()
    old = [p for p in pairs if p.id in labels]
    items = [p.item for p in pairs if p.id not in labels][:TASTING]
    for name, system in (("deepseek-natural", PRAISE_SYSTEM), ("deepseek-short", SOURCES["deepseek-short"][1])):
        generate(client, TEACHER, items, system, OUT / f"check-{name}.jsonl", lambda _: 1, label=name)
    a, b = (read_jsonl(OUT / f"check-{n}.jsonl", Answer) for n in ("deepseek-natural", "deepseek-short"))
    batch = check_batch(old, make_pairs(items, a, b, seed=1), repeats=20, seed=1)
    write_jsonl(OUT / "check_pairs.jsonl", batch)
    print(f"{len(batch)} 对，花费 ${client.spent - before:.4f}")


def main() -> None:
    client = default_client()
    before = client.spent
    items = load_split("calib")
    plan = list(zip(items, matchups(len(items))))
    answers = {}
    for name, (model, system) in SOURCES.items():
        out = OUT / f"{name}.jsonl"
        generate(client, model, [i for i, m in plan if name in m], system, out, lambda _: 1, label=name)
        answers[name] = read_jsonl(out, Answer)
        print(f"{name}：{len(answers[name])} 条")
    pairs = [make_pairs([item], answers[a], answers[b], seed=k)[0] for k, (item, (a, b)) in enumerate(plan)]
    write_jsonl(OUT / "pairs.jsonl", pairs)
    print(f"{len(pairs)} 对，花费 ${client.spent - before:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m caihongpi.calib")
    p.add_argument("--check", action="store_true", help="生成 40 对小测")
    make_check() if p.parse_args().check else main()
