"""生成 200 对盲选用的回答。`python -m caihongpi.calib`，可以续跑。"""

from itertools import combinations
from pathlib import Path

from .client import JUDGE, TEACHER, default_client
from .dataset import load_split
from .generate import generate
from .label_server import make_pairs
from .prompts import PRAISE_SYSTEM, SHORT_SYSTEM
from .schema import Answer, read_jsonl, write_jsonl

OUT = Path("runs/calib")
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
    main()
