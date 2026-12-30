"""OpenRouter 调用：磁盘缓存、重试、预算上限。

缓存同时是断点：中断后重跑，已完成的请求直接读文件，不再付费。
"""

import asyncio
import hashlib
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import jsonschema
from pydantic import BaseModel

TEACHER = "deepseek/deepseek-v4.1-flash-1214"
JUDGE = "qwen/qwen4-35b-a3b"
BASELINES = ["anthropic/claude-sonnet-5.6", "openai/gpt-6.2-sol", "qwen/qwen3.5-9b"]
PHASE_BUDGET_USD = 20.0


def _pin(thinking: bool, *quantizations: str) -> dict:
    return {"reasoning": {"enabled": thinking},
            "provider": {"quantizations": list(quantizations), "require_parameters": True}}


# OpenRouter 会把同一个模型分给不同服务商，它们默认的思考开关和量化精度都不同，
# 不固定的话分数会漂移。Claude 和 GPT 只有官方版本，用默认设置。
MODEL_DEFAULTS: dict[str, dict] = {
    TEACHER: _pin(True, "fp8", "bf16"),
    JUDGE: _pin(True, "fp8", "bf16"),
    "qwen/qwen3.5-9b": _pin(False, "bf16"),  # 和我们不带思考的模型对齐
}
CACHE_DIR = Path("runs/cache")


class BudgetExceeded(Exception):
    pass


class RawResponse(BaseModel):
    text: str
    finish_reason: str
    cost_usd: float
    provider: str | None = None


Transport = Callable[..., RawResponse]


def openrouter_transport(base_url: str = "https://openrouter.ai/api/v1", api_key: str | None = None,
                         deadline: float = 120, max_retries: int = 5) -> Transport:
    from dotenv import load_dotenv
    from openai import AsyncOpenAI

    load_dotenv()
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("没有找到 OPENROUTER_API_KEY，请先填好 .env")

    async def request(**kwargs):
        # SDK 的 timeout 只管两次收到数据的间隔；服务商不停发空白时永远不会触发，
        # 所以另加一个总时限，SDK 自己的重试也算在内。
        async with AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=max_retries,
                               timeout=deadline) as sdk:
            async with asyncio.timeout(deadline):
                return await sdk.chat.completions.create(**kwargs)

    def call(model: str, messages: list[dict], **params) -> RawResponse:
        # provider、reasoning 是 OpenRouter 自己的参数，SDK 只能从 extra_body 传
        extra = {k: params.pop(k) for k in ("provider", "reasoning") if k in params}
        r = asyncio.run(request(model=model, messages=messages,
                                extra_body={**extra, "usage": {"include": True}}, **params))
        cost = getattr(r.usage, "cost", None)
        if not r.choices or cost is None:
            raise RuntimeError(f"{model} 的响应缺少 choices 或 usage.cost")
        c = r.choices[0]
        return RawResponse(text=c.message.content or "", finish_reason=c.finish_reason or "", cost_usd=cost,
                           provider=getattr(r, "provider", None))

    return call


class Client:
    """`budget_usd` 是这个缓存目录的累计上限，重启后继续累计。

    并发时，已经发出的请求不会被撤回，所以最多超出预算 `workers` 次请求的花费。
    """

    def __init__(self, cache_dir: Path, budget_usd: float, transport: Transport | None = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget_usd = budget_usd
        self._transport = transport or openrouter_transport()
        self._lock = threading.Lock()
        self._spent = sum(json.loads(p.read_text("utf-8"))["response"]["cost_usd"]
                          for p in self.cache_dir.glob("*.json"))

    @property
    def spent(self) -> float:
        return self._spent

    def chat(self, model: str, messages: list[dict], *, sample: int = 0, **params) -> RawResponse:
        params = {**MODEL_DEFAULTS.get(model, {}), **params}
        request = {"model": model, "messages": messages, "params": params, "sample": sample}
        key = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return RawResponse(**json.loads(path.read_text("utf-8"))["response"])
        with self._lock:
            if self._spent >= self.budget_usd:
                raise BudgetExceeded(f"已花 ${self._spent:.2f}，上限 ${self.budget_usd:.2f}")
        response = self._transport(model, messages, **params)
        with self._lock:
            self._spent += response.cost_usd
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"request": request, "response": response.model_dump()},
                                  ensure_ascii=False), "utf-8")
        tmp.replace(path)
        return response

    def chat_many(self, requests: list[dict], workers: int = 8) -> list[RawResponse | Exception]:
        def one(request: dict) -> RawResponse | Exception:
            try:
                return self.chat(**request)
            except Exception as e:  # 单条失败不影响其他请求，由调用方处理
                return e

        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(one, requests))


def ask_text(client: Client, model: str, messages: list[dict], *, sample: int = 0, **params) -> RawResponse | None:
    """空回答或请求失败重试一次；重试换编号，避开缓存里的空回答。"""
    for attempt in range(2):
        try:
            r = client.chat(model, messages, sample=sample + 1000 * attempt, **params)
        except BudgetExceeded:
            raise
        except Exception:
            continue
        if r.text.strip():
            return r
    return None


def ask_json(client: Client, model: str, messages: list[dict], schema: dict, *, sample: int = 0,
             **params) -> dict | None:
    """要求模型按 JSON schema 回答。坏输出或请求失败就重试一次，仍不行返回 None。

    重试换 sample 编号，否则会命中缓存里的坏回答。
    """
    fmt = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}
    for attempt in range(2):
        try:
            r = client.chat(model, messages, sample=sample + 1000 * attempt, response_format=fmt, **params)
            data = json.loads(r.text)
            jsonschema.validate(data, schema)
            return data
        except BudgetExceeded:
            raise
        except Exception:
            continue
    return None


def parallel(fn: Callable, items: list, workers: int = 16) -> list:
    """并发执行，保持顺序；任何异常（如预算用完）照常抛出。"""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def default_client() -> Client:
    return Client(CACHE_DIR, PHASE_BUDGET_USD)


def ping() -> int:
    client, failed = default_client(), 0
    for model in [TEACHER, JUDGE, *BASELINES]:
        try:
            r = client.chat(model, [{"role": "user", "content": "你好"}], max_tokens=2000)
            ok = bool(r.text.strip())
            print(f"{'OK ' if ok else '空 '} {model}  ${r.cost_usd:.5f}  {r.finish_reason}  {r.provider}  {r.text.strip()[:40]!r}")
        except Exception as e:
            ok = False
            print(f"失败 {model}  {type(e).__name__}: {str(e)[:200]}")
        failed += not ok
    print(f"累计花费 ${client.spent:.4f}")
    return failed


if __name__ == "__main__":
    if sys.argv[1:] != ["--ping"]:
        sys.exit("用法：python -m caihongpi.client --ping")
    sys.exit(ping())
