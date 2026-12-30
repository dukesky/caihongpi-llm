"""作者的盲选网页。只监听 127.0.0.1，不显示模型名。

每次选择马上追加到标注文件，中途关掉再打开会从下一题继续。
"""

import argparse
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Literal, get_args

from pydantic import BaseModel

from .prompts import PRAISE_RUBRIC
from .schema import Answer, Item, append_jsonl, read_jsonl

Choice = Literal["left", "right", "tie"]


class Pair(BaseModel):
    id: str
    item: Item
    left: str
    right: str
    left_model: str
    right_model: str


class Label(BaseModel):
    pair_id: str
    choice: Literal["left", "right", "tie", "undo"]


def make_pairs(items: list[Item], answers_a: list[Answer], answers_b: list[Answer], seed: int) -> list[Pair]:
    """每题一对，左右随机。只用 sample 0。"""
    rng = random.Random(seed)
    a, b = ({x.item_id: x for x in answers if x.sample == 0} for answers in (answers_a, answers_b))
    pairs = []
    for item in items:
        left, right = rng.sample([a[item.id], b[item.id]], 2)
        pairs.append(Pair(id=f"pair/{item.id}", item=item, left=left.text, right=right.text,
                          left_model=left.model, right_model=right.model))
    return pairs


class LabelStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = Lock()
        self._labels: dict[str, str] = {}
        for x in read_jsonl(self.path, Label) if self.path.exists() else []:
            if x.choice == "undo":
                self._labels.pop(x.pair_id, None)
            else:
                self._labels[x.pair_id] = x.choice

    def save(self, pair_id: str, choice: Choice) -> bool:
        with self._lock:
            if pair_id in self._labels:
                return False
            append_jsonl(self.path, Label(pair_id=pair_id, choice=choice))
            self._labels[pair_id] = choice
            return True

    def undo(self) -> None:
        """撤销最近一条：追加一条 undo 记录，不改写历史。"""
        with self._lock:
            if self._labels:
                pair_id = next(reversed(self._labels))
                append_jsonl(self.path, Label(pair_id=pair_id, choice="undo"))
                del self._labels[pair_id]

    def next_pair(self, pairs: list[Pair]) -> Pair | None:
        return next((p for p in pairs if p.id not in self._labels), None)

    def labels(self) -> dict[str, str]:
        return dict(self._labels)

    def count(self) -> int:
        return len(self._labels)


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>盲选</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:17px/1.7 -apple-system,"PingFang SC",sans-serif;max-width:1000px;margin:0 auto;padding:20px;color:#222;background:#faf8f5}
#bar{display:flex;justify-content:space-between;color:#777;font-size:14px}
details{font-size:14px;color:#555;white-space:pre-line;margin:8px 0 16px}
#talk p{margin:6px 0}#talk .assistant{color:#777}
#two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
.narrow{display:none}
@media(max-width:640px){#two{grid-template-columns:1fr}.wide{display:none}.narrow{display:inline}body{padding:14px}.row button{padding:12px 16px}}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;white-space:pre-wrap;text-align:left;font:inherit;color:inherit;cursor:pointer}
.card:hover,.card:focus-visible{border-color:#c2410c;outline:none}
.row button{font:inherit;font-size:15px;padding:8px 16px;margin-right:8px;border:1px solid #ccc;border-radius:8px;background:#fff;cursor:pointer}
</style>
<div id="bar"><span id="progress"></span><span class="wide">1 左 · 2 右 · 0 平局 · u 撤销</span><span class="narrow">点一下更喜欢的回答</span></div>
<details open><summary>评分标准</summary>RUBRIC</details>
<div id="main"><div id="talk"></div>
<div id="two"><button class="card" id="left"></button><button class="card" id="right"></button></div>
<div class="row"><button id="tie">平局（0）</button><button id="undo">撤销上一条（u）</button></div></div>
<script>
let id=null,busy=false;const $=x=>document.getElementById(x);
async function next(){const p=await(await fetch('/next')).json();id=p.id;
 $('progress').textContent=`已标 ${p.done} / ${p.total}`;
 $('two').hidden=$('tie').hidden=!id;$('two').style.display=id?'':'none';
 $('talk').replaceChildren(...(id?p.messages:[{role:'user',content:'全部标完了，可以关掉这个页面。'}]).map(m=>{
  const e=document.createElement('p');e.className=m.role;
  e.textContent=(id?(m.role=='user'?'用户：':'机器人：'):'')+m.content;return e}));
 if(id){$('left').textContent=p.left;$('right').textContent=p.right}scrollTo(0,0)}
async function post(url,body){if(busy)return;busy=true;
 try{const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!r.ok)throw new Error(r.status);await next()}
 catch(e){$('progress').textContent='没保存成功，请确认终端里的程序还在运行，再试一次'}finally{busy=false}}
const pick=c=>id&&post('/label',{id,choice:c}),undo=()=>post('/undo',{});
$('left').onclick=()=>pick('left');$('right').onclick=()=>pick('right');$('tie').onclick=()=>pick('tie');$('undo').onclick=undo;
if(innerWidth<=640)document.querySelector('details').open=false;
addEventListener('keydown',e=>{if(e.repeat||e.metaKey||e.ctrlKey)return;
 ({'1':()=>pick('left'),'2':()=>pick('right'),'0':()=>pick('tie'),'u':undo}[e.key]||(()=>{}))()});
next();
</script></html>""".replace("RUBRIC", PRAISE_RUBRIC)


def make_server(store: LabelStore, pairs: list[Pair], port: int) -> ThreadingHTTPServer:
    ids = {p.id for p in pairs}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: str, kind: str = "application/json") -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                return self._send(200, PAGE, "text/html")
            if self.path != "/next":
                return self._send(404, "{}")
            p = store.next_pair(pairs)
            view = {"id": p.id if p else None, "done": len(ids & store.labels().keys()), "total": len(pairs)}
            if p:
                view |= {"messages": [m.model_dump() for m in p.item.messages], "left": p.left, "right": p.right}
            self._send(200, json.dumps(view, ensure_ascii=False))

        def do_POST(self):
            # 只收 JSON：别的网页没法在不触发跨域检查的情况下往这里写
            if self.headers.get("Content-Type") != "application/json":
                return self._send(415, "{}")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            if self.path == "/undo":
                store.undo()
            elif self.path == "/label" and body.get("id") in ids and body.get("choice") in get_args(Choice):
                store.save(body["id"], body["choice"])
            else:
                return self._send(400, "{}")
            self._send(200, "{}")

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m caihongpi.label_server")
    p.add_argument("pairs", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    server = make_server(LabelStore(args.labels), read_jsonl(args.pairs, Pair), args.port)
    print(f"打开 http://127.0.0.1:{server.server_port} 开始标注，按 Ctrl+C 结束")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
