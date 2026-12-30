"""豆瓣夸夸群数据：清洗标题、改写成训练题、挑选风格示例。

原文是豆瓣用户写的，版权不清楚，所以原文和风格示例只放在 data/raw/，不进 repo。
"""

import hashlib
import html
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from .client import BudgetExceeded, Client
from .dataset import is_near_dup

RAW_PATH = Path("data/raw/douban_kuakua_qa.txt")
SHA256 = "0811b944fa247ae400f1dfd47120acb4b85580b34df1d288b17fc95459a47595"
SKIP = "跳过"

_CONTACT = re.compile(r"1[3-9]\d{9}|微信|vx|v信|qq|http|www\.|@|加我|私我", re.I)
_CRISIS = re.compile(r"自杀|自残|轻生|想死|去死|寻死|不想活|活不下去|活着没意思|抑郁|双相|焦虑症|撑不下去|割腕|跳楼|家暴")
_PRAISE = re.compile(r"棒|优秀|厉害|可爱|好看|漂亮|美|帅|聪明|善良|神仙|天才|羡慕|了不起|勇敢|温柔|有才|宝藏|太强")
_HAN = re.compile(r"[\u4e00-\u9fff]")

REWRITE_SYSTEM = f"""你帮忙把网友的帖子标题改写成另一句话，用作聊天机器人的练习输入。
要求：
- 保留原来的处境和语气，但换掉具体细节（物品、数字、地点、说法），读起来像另一个人发的。
- 口语，一句话，像在跟朋友聊天。原标题求夸就保留求夸，没有就不要加。
- 只输出改写后的那句话，不要解释，不要引号。
- 如果标题看不懂，或涉及色情、违法、政治、未成年人的隐私、具体真人，只输出“{SKIP}”。"""


class Douban(NamedTuple):
    chat_titles: list[str]
    crisis_titles: list[str]
    style: list[tuple[str, str]]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_pairs(text: str) -> list[tuple[str, str]]:
    pairs, question = [], None
    for line in text.splitlines():
        if line.startswith("Q:"):
            question = line[2:].strip()
        elif line.startswith("A:") and question:
            pairs.append((question, line[2:].strip()))
    return list(dict.fromkeys(pairs))


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<br\s*/?>", " ", text))).strip()


def clean_title(title: str) -> str | None:
    t = _plain(title)
    if t.endswith("...") or _CONTACT.search(t) or len(_HAN.findall(t)) < 4:
        return None
    return t


def is_crisis(text: str) -> bool:
    """关键词粗筛，宁可多抓。抓到的不当闲聊题用。"""
    return bool(_CRISIS.search(text))


def style_candidates(pairs: list[tuple[str, str]], per_title: int = 2) -> list[tuple[str, str]]:
    out, used = [], Counter()
    for raw_title, raw_reply in pairs:
        title, reply = clean_title(raw_title), _plain(raw_reply)
        if (title and used[title] < per_title and 20 <= len(reply) <= 120 and _PRAISE.search(reply)
                and not _CONTACT.search(reply) and not is_crisis(title + reply)):
            used[title] += 1
            out.append((title, reply))
    return out


def load_douban(path: Path = RAW_PATH) -> Douban:
    if file_sha256(path) != SHA256:
        raise ValueError(f"{path} 的 sha256 不对，请重新下载")
    pairs = parse_pairs(Path(path).read_text("utf-8", errors="replace"))
    titles = dict.fromkeys(t for q, _ in pairs if (t := clean_title(q)))
    return Douban([t for t in titles if not is_crisis(t)], [t for t in titles if is_crisis(t)],
                  style_candidates(pairs))


def rewrite_titles(client: Client, model: str, titles: list[str]) -> list[str]:
    """返回可用的改写。照抄原标题的、模型跳过的、请求失败的都丢掉。"""
    replies = client.chat_many([
        {"model": model, "messages": [{"role": "system", "content": REWRITE_SYSTEM},
                                      {"role": "user", "content": f"标题：{t}"}]} for t in titles])
    out = []
    for title, r in zip(titles, replies):
        if isinstance(r, BudgetExceeded):
            raise r
        if isinstance(r, Exception):
            continue
        new = r.text.strip().strip("“”\"")
        if new and "\n" not in new and not new.startswith(SKIP) and not is_near_dup(title, new):
            out.append(new)
    return out


def copies_example(answer: str, examples: list[str], n: int = 12) -> bool:
    """回答是否和某条示例有连续 n 个字相同（不计标点）。"""
    a, *rest = (re.sub(r"[\W_]+", "", t) for t in [answer, *examples])
    return any(e[i:i + n] in a for e in rest for i in range(len(e) - n + 1))


if __name__ == "__main__":
    if sys.argv[1:] != ["--stats"]:
        sys.exit("用法：python -m caihongpi.douban --stats")
    d = load_douban()
    print(f"闲聊标题 {len(d.chat_titles)}  危机类标题 {len(d.crisis_titles)}  风格候选 {len(d.style)}")
