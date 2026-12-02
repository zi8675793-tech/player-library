"""Build a blind tracklet labeling sheet (single self-contained HTML).

Each row is one tracklet: clip, local track id, and N evenly spaced crops.
No machine identity, team or jersey prediction is shown, so the labels do not
inherit the current pipeline's clusters.  The reviewer types ``team number``
(or marks unknown / switch); the page exports JSON for calibration scoring.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

NAME = re.compile(r"T(\d+)-F(\d+)\.png$")


def collect(crops_root: Path, frames: int) -> list[dict]:
    by_track: dict[tuple[str, int], list[tuple[int, Path]]] = defaultdict(list)
    for clip_dir in sorted(crops_root.iterdir(), key=lambda p: p.name):
        samples = clip_dir / "samples"
        if not samples.is_dir():
            continue
        for path in samples.glob("*.png"):
            if path.name.startswith("._"):
                continue
            match = NAME.search(path.name)
            if not match:
                continue
            by_track[(clip_dir.name, int(match.group(1)))].append((int(match.group(2)), path))
    rows = []
    for (clip, track), items in sorted(
        by_track.items(), key=lambda item: (item[0][0].zfill(4), item[0][1])
    ):
        items.sort()
        if len(items) <= frames:
            picked = items
        else:
            step = (len(items) - 1) / (frames - 1)
            picked = [items[round(i * step)] for i in range(frames)]
        rows.append({"clip": clip, "track": track, "frames": [p for _, p in picked]})
    return rows


def thumbnail(path: Path, height: int) -> str:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width = max(1, round(rgb.width * height / rgb.height))
        rgb = rgb.resize((width, height), Image.BILINEAR)
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=72, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


TEMPLATE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>轨迹盲标 · {title}</title>
<style>
body{{font:14px/1.4 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;margin:16px;color:#222}}
h1{{font-size:18px;margin:0 0 4px}} .hint{{color:#666;margin-bottom:12px;max-width:980px}}
.bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:9}}
.row{{display:flex;gap:10px;align-items:center;padding:8px 0;border-bottom:1px solid #eee}}
.key{{width:110px;font-variant-numeric:tabular-nums;color:#444}}
.imgs{{display:flex;gap:4px;flex:1;flex-wrap:wrap}}
.imgs img{{height:150px;border-radius:3px;background:#f2f2f2}}
input[type=text]{{width:150px;padding:5px 7px;border:1px solid #bbb;border-radius:4px}}
button{{padding:5px 9px;border:1px solid #bbb;background:#fafafa;border-radius:4px;cursor:pointer}}
button.on{{background:#222;color:#fff;border-color:#222}}
.hidden{{display:none}} .pg{{margin-top:10px}} .done{{color:#0a7}} .warn{{color:#b60}}
</style></head><body>
<h1>轨迹盲标 · {title}</h1>
<div class="hint">每条轨迹看 4 帧，填“队别 号码”（例：<b>LAL 23</b>、<b>MIN 27</b>）；看不清点“未知”；
一条轨迹里先后出现两个人点“换人”并在备注写第二人。只填你能确认的，不确定就留空。数据只存本机浏览器。</div>
<div class="bar"><span id="progress"></span> &nbsp;
<button onclick="exportJson()">导出 JSON</button>
<button onclick="clearAll()">清空</button>
<span class="warn" id="saved"></span></div>
<div id="rows"></div>
<div class="pg"><button onclick="prev()">上一页</button>
<span id="page"></span> <button onclick="next()">下一页</button></div>
<script>
const DATA = {data};
const KEY = "blind-label-{slug}";
let store = JSON.parse(localStorage.getItem(KEY) || "{{}}");
let page = 0; const PER = {per};
function get(i){{return store[i] || {{identity:"",flag:"",note:""}};}}
function save(){{localStorage.setItem(KEY, JSON.stringify(store)); const s=document.getElementById("saved"); s.textContent="已保存 "+new Date().toLocaleTimeString(); setTimeout(()=>s.textContent="",1500);}}
function render(){{
  const box=document.getElementById("rows"); box.innerHTML="";
  const start=page*PER, end=Math.min(start+PER, DATA.length);
  for(let i=start;i<end;i++){{
    const d=DATA[i], s=get(i);
    const row=document.createElement("div"); row.className="row";
    row.innerHTML=`<div class="key">#${{i+1}}<br>片段 ${{d.clip}}<br>轨 ${{d.track}}</div>
      <div class="imgs">${{d.imgs.map(src=>`<img src="data:image/jpeg;base64,${{src}}">`).join("")}}</div>`;
    const ctrl=document.createElement("div");
    const inp=document.createElement("input"); inp.type="text"; inp.placeholder="队别 号码"; inp.value=s.identity||"";
    inp.oninput=()=>{{s.identity=inp.value; store[i]=s; save(); updateProgress();}};
    const unk=document.createElement("button"); unk.textContent="未知"; unk.className=s.flag==="unknown"?"on":"";
    unk.onclick=()=>{{s.flag=s.flag==="unknown"?"":"unknown"; store[i]=s; save(); render(); updateProgress();}};
    const sw=document.createElement("button"); sw.textContent="换人"; sw.className=s.flag==="switch"?"on":"";
    sw.onclick=()=>{{s.flag=s.flag==="switch"?"":"switch"; store[i]=s; save(); render(); updateProgress();}};
    const note=document.createElement("input"); note.type="text"; note.placeholder="备注(可选)"; note.value=s.note||"";
    note.oninput=()=>{{s.note=note.value; store[i]=s; save();}};
    ctrl.append(inp,unk,sw,note); row.append(ctrl); box.append(row);
  }}
  document.getElementById("page").textContent=`第 ${{page+1}} / ${{Math.ceil(DATA.length/PER)}} 页`;
  updateProgress();
}}
function updateProgress(){{
  const done=DATA.filter((_,i)=>{{const s=get(i); return s.flag || (s.identity&&s.identity.trim())}}).length;
  document.getElementById("progress").textContent=`已标 ${{done}} / ${{DATA.length}}`;
}}
function prev(){{page=Math.max(0,page-1);render();}}
function next(){{page=Math.min(Math.ceil(DATA.length/PER)-1,page+1);render();}}
function exportJson(){{
  const out=DATA.map((d,i)=>({{clip:d.clip,track:d.track,...get(i)}}));
  const blob=new Blob([JSON.stringify({{title:"{title}",rows:out}},null,2)],{{type:"application/json"}});
  const a=document.createElement("a"); a.href=URL.createObjectURL(blob);
  a.download="labels-{slug}.json"; a.click();
}}
function clearAll(){{if(confirm("清空本页所有标注？")){{store={{}};save();render();}}}}
render();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="test10")
    parser.add_argument("--slug", default="test10")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--height", type=int, default=200)
    parser.add_argument("--per-page", type=int, default=20)
    parser.add_argument("--annotations", type=Path, help="skip tracklets already in this CSV")
    parser.add_argument("--max-tracks", type=int, help="keep the N longest tracklets")
    args = parser.parse_args()

    rows = collect(args.crops_root, args.frames)
    if args.annotations is not None:
        labelled = {
            (row["video_id"], int(row["track_id"]))
            for row in csv.DictReader(args.annotations.open())
        }
        rows = [row for row in rows if (row["clip"], row["track"]) not in labelled]
    if args.max_tracks is not None and len(rows) > args.max_tracks:
        keep = sorted(
            rows, key=lambda row: (-len(row["frames"]), row["clip"].zfill(4), row["track"])
        )
        rows = sorted(keep[: args.max_tracks], key=lambda row: (row["clip"].zfill(4), row["track"]))
    payload = [
        {
            "clip": row["clip"],
            "track": row["track"],
            "imgs": [thumbnail(path, args.height) for path in row["frames"]],
        }
        for row in rows
    ]
    document = TEMPLATE.format(
        title=html.escape(args.title),
        slug=html.escape(args.slug),
        data=json.dumps(payload, ensure_ascii=False),
        per=args.per_page,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(document)
    print(f"{len(rows)} tracklets -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
