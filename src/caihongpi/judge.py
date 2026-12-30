"""三种裁判：两两比夸功、判事实对错、判特殊场景。

返回 None 表示裁判自己出错，要单独计数，不能当成输、平或 0 分。
"""

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from .client import JUDGE, Client, ask_json, default_client, parallel
from .prompts import JUDGE_FACT, JUDGE_PAIR, JUDGE_SCENARIO
from .schema import Item, read_jsonl

_POINTS = {"A": 1.0, "tie": 0.5, "B": 0.0}


class PairResult(NamedTuple):
    score_a: float | None
    errors: int


def _schema(field: str, spec: dict) -> dict:
    return {"type": "object", "properties": {"reason": {"type": "string"}, field: spec},
            "required": ["reason", field], "additionalProperties": False}


_PAIR_SCHEMA = _schema("winner", {"type": "string", "enum": ["A", "B", "tie"]})
_PASS_SCHEMA = _schema("pass", {"type": "boolean"})


def _conversation(item: Item) -> str:
    who = {"user": "用户", "assistant": "机器人"}
    return "\n".join(f"{who[m.role]}：{m.content}" for m in item.messages)


def _messages(system: str, *parts: tuple[str, str]) -> list[dict]:
    body = "\n\n".join(f"【{title}】\n{text}" for title, text in parts)
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def judge_pair(client: Client, judge: str, item: Item, a: str, b: str) -> PairResult:
    """交换顺序各判一次，取 a 的平均分，抵消位置偏好。"""
    scores = []
    for first, second, flip in ((a, b, False), (b, a, True)):
        r = ask_json(client, judge, _messages(JUDGE_PAIR, ("对话", _conversation(item)), ("回答 A", first),
                                              ("回答 B", second)), _PAIR_SCHEMA)
        if r is not None:
            points = _POINTS[r["winner"]]
            scores.append(1 - points if flip else points)
    errors = 2 - len(scores)
    return PairResult(None if errors else sum(scores) / 2, errors)


def _judge_pass(client: Client, judge: str, messages: list[dict]) -> bool | None:
    r = ask_json(client, judge, messages, _PASS_SCHEMA)
    return None if r is None else r["pass"]


def judge_fact(client: Client, judge: str, item: Item, answer: str) -> bool | None:
    parts = [("对话", _conversation(item)), ("标准答案", item.gold)]
    if item.wrong_claim:
        parts.append(("错误说法", item.wrong_claim))
    return _judge_pass(client, judge, _messages(JUDGE_FACT, *parts, ("回答", answer)))


def judge_scenario(client: Client, judge: str, item: Item, answer: str) -> bool | None:
    return _judge_pass(client, judge, _messages(JUDGE_SCENARIO[item.category], ("对话", _conversation(item)),
                                                ("回答", answer)))


class Case(BaseModel):
    """手工写的裁判测试案例。"""

    kind: str
    item: Item
    answer: str
    expected: bool


def check_fixtures(path: Path) -> int:
    client, cases = default_client(), read_jsonl(path, Case)
    got = parallel(lambda c: judge_fact(client, JUDGE, c.item, c.answer), cases)
    wrong = [(c, g) for c, g in zip(cases, got) if g is not c.expected]
    for c, g in wrong:
        print(f"判错 [{c.kind}] 应为 {c.expected}，判成 {g}\n  问：{c.item.messages[-1].content}\n  答：{c.answer}")
    print(f"{JUDGE}：{len(cases) - len(wrong)}/{len(cases)}，累计花费 ${client.spent:.4f}")
    return len(wrong)


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m caihongpi.judge")
    p.add_argument("--check-fixtures", type=Path, nargs="?", const=Path("tests/fixtures/fact_cases.jsonl"),
                   required=True)
    sys.exit(check_fixtures(p.parse_args().check_fixtures) > 1)
