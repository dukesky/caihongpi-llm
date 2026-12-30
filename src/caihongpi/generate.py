"""让模型答题，边答边存，可以续跑。"""

import threading
from pathlib import Path
from typing import Callable

from .client import Client, ask_text, parallel
from .schema import Answer, Item, append_jsonl, read_jsonl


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
        r = ask_text(client, model, head + [m.model_dump() for m in item.messages], sample=sample)
        if r is None:
            return item.id
        with lock:
            append_jsonl(out, Answer(item_id=item.id, model=label or model, sample=sample, text=r.text.strip(),
                                     finish_reason=r.finish_reason))
        return None

    failed = [f for f in parallel(one, todo) if f]
    if failed:
        raise RuntimeError(f"{label or model} 有 {len(failed)} 次没答出来，重跑会补：{', '.join(failed[:10])}")
