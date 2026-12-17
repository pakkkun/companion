"""Автономная HTML-презентация эпизодов из отдельной simulation DB."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .journal import OUTCOME_KIND, ExperienceJournal


def _episodes(conn: sqlite3.Connection, episode_id: str = "") -> list[dict[str, Any]]:
    journal = ExperienceJournal(conn)
    params: list[Any] = []
    where = "kind = ?"
    if episode_id:
        where += " AND json_extract(payload, '$.after.episode_id') = ?"
        params.append(episode_id)
    rows = conn.execute(
        f"SELECT id FROM machine_observations WHERE {where} ORDER BY id DESC LIMIT 500",
        (OUTCOME_KIND, *params),
    ).fetchall()
    result = [journal.chain(int(row["id"])) for row in reversed(rows)]
    if not result:
        raise ValueError("в simulation DB нет подходящих эпизодов")
    return result


def _html(episodes: list[dict[str, Any]]) -> str:
    payload = json.dumps(episodes, ensure_ascii=False).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Companion simulation replay</title><style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#10151c;color:#e8edf4}body{margin:0;padding:14px;max-width:1100px;margin:auto}h1{font-size:20px}canvas{display:block;width:100%;height:auto;aspect-ratio:1;background:#17212b;border:1px solid #405064;border-radius:10px}.controls{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}button,select{font:inherit;padding:8px 12px}input[type=range]{flex:1;min-width:140px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.card{background:#1b2632;border-radius:10px;padding:12px;margin:8px 0}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;max-height:260px;overflow:auto}.legend{color:#b8c7d9;font-size:13px;line-height:1.5}.bad{color:#ff9b91}.good{color:#9de6ac}@media(max-width:650px){.grid{grid-template-columns:1fr}h1{font-size:17px}}
</style></head><body><h1>Simulation replay <span id="episode"></span></h1>
<div class="legend">Вид сверху · только сенсоры тела: FOV, слух и контакты. Скрытые объекты не показаны. Мир имеет 3D-координаты, но движение идёт по плоскости.<br>В демо действует записанная policy_version; fully-random студент ещё не обучен и не управляет этим эпизодом.</div>
<canvas id="world" width="800" height="800"></canvas><div class="controls">
<button id="prev">← Шаг</button><button id="play">Play</button><button id="next">Шаг →</button>
<select id="speed"><option value="1000">1×</option><option value="400">2.5×</option><option value="150">6×</option></select>
<input id="position" type="range" min="0" max="0" value="0"></div>
<div class="card"><b id="action"></b><div id="body"></div><div id="events"></div></div>
<div class="grid"><details class="card"><summary>Raw outcome</summary><pre id="raw"></pre></details>
<details class="card"><summary>Appraisal (интерпретация)</summary><pre id="appraisal"></pre></details></div>
<script>
const EPISODES=__PAYLOAD__;let index=0,timer=null;const canvas=document.getElementById('world'),ctx=canvas.getContext('2d');
const pos=document.getElementById('position');pos.max=Math.max(0,EPISODES.length-1);
function xy(p){return {x:(p.x+6)/12*canvas.width,y:(6-p.y)/12*canvas.height}}
function text(value){return JSON.stringify(value,null,2)}
function draw(){const e=EPISODES[index],before=e.raw.before,p=xy(before.position),scale=canvas.width/12;
 document.getElementById('episode').textContent=before.world_id+' / '+before.episode_id;
 document.getElementById('action').textContent=`#${index+1} ${e.decision.action} · ${e.raw.accepted?'принято':'отклонено'} · ${e.raw.reason}`;
 document.getElementById('body').textContent=`tick ${before.tick} · energy ${before.energy.toFixed(3)} · health ${before.health.toFixed(3)} · ${e.decision.policy.control_mode} · ${e.decision.policy.policy_version}`;
 document.getElementById('events').textContent=e.raw.events.map(x=>x.kind+': '+x.detail).join(' | ')||'Событий нет';
 document.getElementById('raw').textContent=text(e.raw);document.getElementById('appraisal').textContent=text(e.appraisal);pos.value=index;
 ctx.clearRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#2b3a49';ctx.lineWidth=1;
 for(let i=0;i<=12;i++){ctx.beginPath();ctx.moveTo(i*scale,0);ctx.lineTo(i*scale,canvas.height);ctx.stroke();ctx.beginPath();ctx.moveTo(0,i*scale);ctx.lineTo(canvas.width,i*scale);ctx.stroke()}
 ctx.fillStyle='rgba(100,170,230,.09)';ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.arc(p.x,p.y,7*scale,-before.heading-55*Math.PI/180,-before.heading+55*Math.PI/180);ctx.closePath();ctx.fill();
 for(const cue of before.sounds){const q=xy({x:before.position.x+cue.relative.x,y:before.position.y+cue.relative.y});ctx.strokeStyle='#c4a7ff';ctx.setLineDash([4,5]);ctx.beginPath();ctx.arc(q.x,q.y,12,0,Math.PI*2);ctx.stroke();ctx.setLineDash([])}
 for(const entity of before.visible){const q=xy({x:before.position.x+entity.relative.x,y:before.position.y+entity.relative.y});let hue=0;for(const c of entity.kind)hue=(hue+c.charCodeAt(0))%360;ctx.fillStyle=`hsl(${hue},65%,62%)`;ctx.beginPath();ctx.arc(q.x,q.y,9,0,Math.PI*2);ctx.fill();ctx.fillStyle='#edf3fa';ctx.font='12px system-ui';ctx.fillText(entity.entity_id,q.x+12,q.y+4);ctx.fillText(entity.kind,q.x+12,q.y+18)}
 for(const id of before.contacts){const entity=before.visible.find(x=>x.entity_id===id);if(entity){const q=xy({x:before.position.x+entity.relative.x,y:before.position.y+entity.relative.y});ctx.strokeStyle='#ff716b';ctx.lineWidth=3;ctx.beginPath();ctx.arc(q.x,q.y,15,0,Math.PI*2);ctx.stroke()}}
 ctx.save();ctx.translate(p.x,p.y);ctx.rotate(-before.heading);ctx.fillStyle=before.health<.5?'#ff716b':'#72d9ff';ctx.beginPath();ctx.moveTo(16,0);ctx.lineTo(-10,-9);ctx.lineTo(-10,9);ctx.closePath();ctx.fill();ctx.restore();ctx.fillStyle='#edf3fa';ctx.fillText('body',p.x+14,p.y-12);
}
function stop(){clearInterval(timer);timer=null;document.getElementById('play').textContent='Play'}function play(){if(timer){stop();return}timer=setInterval(()=>{if(index>=EPISODES.length-1){stop();return}index++;draw()},Number(document.getElementById('speed').value));document.getElementById('play').textContent='Pause'}
document.getElementById('play').onclick=play;document.getElementById('speed').onchange=()=>{if(timer){stop();play()}};
document.getElementById('prev').onclick=()=>{stop();index=Math.max(0,index-1);draw()};document.getElementById('next').onclick=()=>{stop();index=Math.min(EPISODES.length-1,index+1);draw()};pos.oninput=()=>{stop();index=Number(pos.value);draw()};draw();
</script></body></html>"""
    return template.replace("__PAYLOAD__", payload)


def write_replay(
    conn: sqlite3.Connection, path: Path, *, episode_id: str = ""
) -> int:
    episodes = _episodes(conn, episode_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_html(episodes), encoding="utf-8")
    temporary.replace(path)
    return len(episodes)


__all__ = ["write_replay"]
