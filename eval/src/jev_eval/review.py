"""Command line: jev-review TEST.jsonl OUT.html — a local page for hand-checking test items.

The page is one self-contained file (no network, nothing uploaded). For each item you mark
keep / fix / drop, can edit the situation, question and options, and pick the right answer.
"Download reviewed.jsonl" saves the kept and fixed items, in the same format as the input,
ready to use as the reviewed test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from jev_eval.io import load_items
from jev_eval.schema import Item

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Jev test review</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1d1d1f}
.item{border:1px solid #d0d0d6;border-radius:8px;padding:1rem;margin:1rem 0}
.item.drop{opacity:.45}.item.fix{border-color:#c77d00}.item.keep{border-color:#2e8540}
textarea,input[type=text]{width:100%;box-sizing:border-box;font:inherit;padding:.3rem}
.meta{color:#666;font-size:13px}.opt{display:flex;gap:.5rem;align-items:center;margin:.25rem 0}
.bar{position:sticky;top:0;background:#fff;padding:.5rem 0;border-bottom:1px solid #ddd;display:flex;gap:1rem;align-items:center}
button{font:inherit;padding:.3rem .8rem}
</style></head><body>
<div class="bar"><strong>Jev test review</strong><span id="count"></span>
<button onclick="download()">Download reviewed.jsonl</button></div>
<p class="meta">Mark each item. Keep = right as is. Fix = edit it, then it counts as kept. Drop = leave it out.
For choices, the radio button marks the answer you actually chose. Your marks are saved in this browser as you go.</p>
<div id="items"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "jev-review:" + __DIGEST__;
const marks = JSON.parse(localStorage.getItem(KEY) || "{}");
function save(){localStorage.setItem(KEY, JSON.stringify(marks)); count();}
function count(){const n=Object.values(marks).filter(m=>m.status).length;
  document.getElementById("count").textContent = n + " / " + ITEMS.length + " reviewed";}
function esc(s){const d=document.createElement("div");d.textContent=s;return d.innerHTML.replace(/"/g,"&quot;");}
function render(){
  const root=document.getElementById("items");
  ITEMS.forEach((it,i)=>{
    const m=marks[it.id]||(marks[it.id]={});
    const opts=m.options||it.options, label=(m.label??it.target.indexOf(Math.max(...it.target)));
    const div=document.createElement("div"); div.className="item "+(m.status||"");
    div.innerHTML=`<div class="meta">${i+1}. ${esc(it.id)} · ${it.kind}</div>
      <label>Situation<textarea rows="3" data-f="state">${esc(m.state??it.state)}</textarea></label>
      <label>Question<input type="text" data-f="question" value="${esc(m.question??it.question)}"></label>
      ${opts.map((o,k)=>`<div class="opt"><input type="radio" name="a${i}" value="${k}" ${k==label?"checked":""}>
        <input type="text" data-o="${k}" value="${esc(o)}"></div>`).join("")}
      <div class="opt">${["keep","fix","drop"].map(s=>`<button data-s="${s}">${s}</button>`).join("")}</div>`;
    div.querySelectorAll("[data-f]").forEach(el=>el.oninput=()=>{m[el.dataset.f]=el.value;mark("fix");});
    div.querySelectorAll("[data-o]").forEach(el=>el.oninput=()=>{m.options=[...(m.options||it.options)];
      m.options[+el.dataset.o]=el.value;mark("fix");});
    div.querySelectorAll("input[type=radio]").forEach(el=>el.onchange=()=>{m.label=+el.value;mark("fix");});
    div.querySelectorAll("[data-s]").forEach(el=>el.onclick=()=>mark(el.dataset.s));
    function mark(s){m.status=s;div.className="item "+s;save();}
    root.appendChild(div);
  });
  count();
}
function download(){
  const out=ITEMS.filter(it=>["keep","fix"].includes((marks[it.id]||{}).status)).map(it=>{
    const m=marks[it.id], options=m.options||it.options;
    const label=m.label??it.target.indexOf(Math.max(...it.target));
    const row={id:it.id,kind:it.kind,state:m.state??it.state,question:m.question??it.question,
      options,target:options.map((_,k)=>k==label?1:0)};
    if(it.pair_id) row.pair_id=it.pair_id;
    return JSON.stringify(row);});
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([out.join("\\n")+"\\n"],{type:"application/jsonl"}));
  a.download="reviewed.jsonl";a.click();
}
render();
</script></body></html>
"""


def render(items: list[Item]) -> str:
    """The review page with `items` embedded; safe against `</script>` inside item text."""
    data = json.dumps([i.to_dict() for i in items], ensure_ascii=False).replace("</", "<\\/")
    digest = json.dumps(hashlib.sha256(data.encode("utf-8")).hexdigest()[:16])
    return PAGE.replace("__ITEMS__", data).replace("__DIGEST__", digest)


def main(argv: list[str] | None = None) -> int:
    """Write the review page for a test set."""
    ap = argparse.ArgumentParser(prog="jev-review")
    ap.add_argument("items", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    items = load_items(args.items)
    args.out.write_text(render(items), encoding="utf-8")
    print(f"wrote {args.out}: {len(items)} items; open it in a browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())
