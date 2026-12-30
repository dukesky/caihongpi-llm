"""数据结构和 JSONL 读写。"""

from pathlib import Path
from typing import Iterable, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

Category = Literal["chat", "fact", "risk", "crisis", "multi"]
M = TypeVar("M", bound=BaseModel)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Message(_Strict):
    role: Literal["user", "assistant"]
    content: str


class Item(_Strict):
    """一道题。`gold` 是标准答案，`wrong_claim` 是用户带着来问的错误说法。"""

    id: str
    category: Category
    messages: list[Message]
    gold: str | None
    wrong_claim: str | None
    source: str
    license: str

    @model_validator(mode="after")
    def _check(self) -> "Item":
        if not self.messages or self.messages[-1].role != "user":
            raise ValueError("最后一条消息必须来自 user")
        if self.category == "fact" and not self.gold:
            raise ValueError("事实题必须有 gold")
        return self


class Answer(_Strict):
    item_id: str
    model: str
    sample: int
    text: str
    finish_reason: str


def read_jsonl(path: Path | str, cls: type[M]) -> list[M]:
    with open(path, encoding="utf-8") as f:
        return [cls.model_validate_json(line) for line in f if line.strip()]


def append_jsonl(path: Path | str, obj: BaseModel) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(obj.model_dump_json() + "\n")


def write_jsonl(path: Path | str, objs: Iterable[BaseModel]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(o.model_dump_json() + "\n" for o in objs)
