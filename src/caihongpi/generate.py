"""让模型答题，边答边存，可以续跑。"""

import threading
from pathlib import Path
from typing import Callable

from .client import BudgetExceeded, Client, RawResponse, parallel
from .schema import Answer, Item, append_jsonl, read_jsonl


def _ask(client: Client, model: str, messages: list[dict], sample: int) -> RawResponse | None:
    """空回答或请求失败重试一次；重试换编号，避开缓存里的空回答。"""
    for attempt in range(2):
        try:
            r = client.chat(model, messages, sample=sample + 1000 * attempt)
        except BudgetExceeded:
            raise
        except Exception:
            continue
        if r.text.strip():
            return r
    return None


def generate(client: Client, model: str, items: list[Item], system: str | None, out: Path,
             samples: Callable[[Item], int], label: str | None = None) -> None:
    """每个模型用自己的 `out` 文件。跳过已有的 (item_id, sample)。

    有题目失败时，其余的照常保存，最后抛 RuntimeError；重跑只补缺的。
    """
    out = Path(out)
    done = {(a.item_id, a.sample) for a in read_jsonl(out, Answer)} if out.exists() else set()
    todo = [(i, s) for i in items for s in range(samples(i)) if (i.id, s) not in done]
    head = [] if system is None else [{"role": "system", "content": system}]
    lock = threading.Lock()

    def one(job: tuple[Item, int]) -> str | None:
        item, sample = job
        r = _ask(client, model, head + [m.model_dump() for m in item.messages], sample)
        if r is None:
            return item.id
        with lock:
            append_jsonl(out, Answer(item_id=item.id, model=label or model, sample=sample, text=r.text.strip(),
                                     finish_reason=r.finish_reason))
        return None

    failed = [f for f in parallel(one, todo) if f]
    if failed:
        raise RuntimeError(f"{label or model} 有 {len(failed)} 次没答出来，重跑会补：{', '.join(failed[:10])}")
