"""A small local control panel for the llama.cpp server and SillyTavern.

Everything runs on 127.0.0.1: the panel starts and stops the services of this
repository (the llama.cpp router and the bundled SillyTavern), shows their
state, lists the models the router can serve and lets one be loaded.

Usage:
    python panel.py                # http://127.0.0.1:8765
    python panel.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sillytavern"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local-llm"))
import control as st_control  # noqa: E402
import vram_report  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[2]
LLMCTL = REPO / "scripts" / "local-llm" / "llmctl.py"
LLM_BASE = Path(os.environ.get("LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"))
LLM_STATE = LLM_BASE / "run" / "server.json"
LLM_LOG = LLM_BASE / "run" / "server.log"
PANEL_TOKEN_FILE = LLM_BASE / "run" / "panel.token"
ST_LOG = st_control.LOG_FILE

LLAMA_PORT = 8080

PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Панель управления</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: system-ui, "Segoe UI", sans-serif; margin: 0; padding: 24px; background: #14161a; color: #e6e6e6; }
  h1 { font-size: 20px; margin: 0 0 18px; }
  h2 { font-size: 15px; margin: 0 0 10px; color: #9fb4d0; text-transform: uppercase; letter-spacing: .06em; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
  .card { background: #1c1f26; border: 1px solid #2b303b; border-radius: 10px; padding: 16px; }
  .row { display: flex; justify-content: space-between; gap: 12px; padding: 4px 0; }
  .row span:last-child { color: #aab; text-align: right; }
  button { background: #2d5bd7; color: #fff; border: 0; border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; }
  button.danger { background: #8a2f36; }
  button.ghost { background: #2a2f3a; }
  button:disabled { opacity: .45; cursor: default; }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 4px; border-bottom: 1px solid #2b303b; }
  .ok { color: #6fd08c; } .down { color: #e2777a; }
  pre { background: #101216; border: 1px solid #2b303b; border-radius: 8px; padding: 10px; max-height: 320px; overflow: auto; font-size: 12px; }
  .muted { color: #7d8798; font-size: 12px; }
</style>
</head>
<body>
<h1>Панель управления — локальный инференс</h1>
<div class="grid">
  <div class="card">
    <h2>llama.cpp (роутер)</h2>
    <div class="row"><span>Состояние</span><span id="llama-state">—</span></div>
    <div class="row"><span>Модель загружена</span><span id="llama-model">—</span></div>
    <div class="row"><span>Endpoint</span><span id="llama-url">—</span></div>
    <div class="row"><span>VRAM карты</span><span id="llama-vram">—</span></div>
    <div class="row"><span>VRAM сервера</span><span id="llama-vram-server">—</span></div>
    <div class="row"><span>Контекст сервера</span><span id="llama-ctx">—</span></div>
    <p class="muted">VRAM карты — общий счётчик по всем программам. VRAM сервера — то, что llama.cpp занял сам: веса, KV-кэш контекста и compute-буфер.</p>
    <div class="actions">
      <button onclick="act('llama','start')">Запустить</button>
      <button onclick="act('llama','restart')">Перезапустить</button>
      <button class="danger" onclick="act('llama','stop')">Остановить</button>
    </div>
  </div>
  <div class="card">
    <h2>SillyTavern</h2>
    <div class="row"><span>Состояние</span><span id="st-state">—</span></div>
    <div class="row"><span>URL</span><span><a id="st-url" href="http://127.0.0.1:8000" target="_blank">http://127.0.0.1:8000</a></span></div>
    <div class="row"><span>Выбранный профиль</span><span id="st-profile">—</span></div>
    <div class="actions">
      <button onclick="act('st','start')">Запустить</button>
      <button onclick="act('st','restart')">Перезапустить</button>
      <button class="danger" onclick="act('st','stop')">Остановить</button>
      <button class="ghost" onclick="open('/')">Открыть</button>
    </div>
  </div>
  <div class="card">
    <h2>Модели роутера</h2>
    <table><thead><tr><th>Модель</th><th>Состояние</th><th></th></tr></thead><tbody id="models"></tbody></table>
    <p class="muted">Переключение модели в SillyTavern меняет только поле model в пресете — сервер подгружает нужную сам.</p>
  </div>
  <div class="card">
    <h2>Логи llama.cpp</h2>
    <pre id="logs">загрузка…</pre>
    <div class="actions"><button class="ghost" onclick="refreshLogs()">Обновить</button></div>
  </div>
  <div class="card">
    <h2>Логи SillyTavern</h2>
    <pre id="st-logs">загрузка…</pre>
    <div class="actions"><button class="ghost" onclick="refreshStLogs()">Обновить</button></div>
  </div>
</div>
<script>
const token = "__TOKEN__";
let warned = false;
async function call(path, options = {}) {
  const response = await fetch(path, { headers: { "X-Panel-Token": token }, ...options });
  if (!response.ok) {
    // A restart of the panel may change the token; one warning is enough.
    if (!warned) { warned = true; alert(await response.text()); }
    return null;
  }
  return response.json();
}
async function act(target, action) {
  const payload = await call(`/api/${target}/${action}`, { method: "POST" });
  if (payload) { await refresh(); setTimeout(refresh, 2500); }
}
async function loadModel(model) {
  await call(`/api/model/load?model=${encodeURIComponent(model)}`, { method: "POST" });
  setTimeout(refresh, 3000);
}
async function refresh() {
  const state = await call("/api/state");
  if (!state) return;
  const llama = state.llama;
  document.getElementById("llama-state").innerHTML = llama.running ? '<span class="ok">работает</span>' : '<span class="down">остановлен</span>';
  document.getElementById("llama-model").textContent = llama.loaded || "—";
  document.getElementById("llama-url").textContent = llama.url;
  document.getElementById("llama-vram").textContent = llama.vram
    ? `карта: ${llama.vram.used} / ${llama.vram.total} МБ (свободно ${llama.vram.free})`
    : "—";
  const server = llama.server_vram;
  document.getElementById("llama-vram-server").textContent = server && server.total
    ? `веса ${server.weights ?? server.model} + KV ${server.kv ?? server.context} + compute ${server.compute} = ${server.total} МБ`
    : "—";
  const ctx = server && server.n_ctx ? `${server.n_ctx} токенов` : "";
  document.getElementById("llama-ctx").textContent = ctx || "—";
  const st = state.sillytavern;
  document.getElementById("st-state").innerHTML = st.running ? '<span class="ok">работает</span>' : '<span class="down">остановлен</span>';
  document.getElementById("st-profile").textContent = st.profile || "—";
  const rows = (llama.models || []).map(m =>
    `<tr><td>${m.id}</td><td>${m.status}</td><td><button class="ghost" onclick="loadModel('${m.id}')">загрузить</button></td></tr>`).join("");
  document.getElementById("models").innerHTML = rows;
}
async function refreshLogs() {
  const data = await call("/api/logs?lines=60");
  if (data) document.getElementById("logs").textContent = data.logs || "(лог пуст)";
}
async function refreshStLogs() {
  const data = await call("/api/st/logs?lines=60");
  if (data) document.getElementById("st-logs").textContent = data.logs || "(лог пуст)";
}
refresh(); refreshLogs(); refreshStLogs(); setInterval(refresh, 5000);
</script>
</body>
</html>
"""


def run_llmctl(action: str, *extra: str) -> str:
    result = subprocess.run(
        [sys.executable, str(LLMCTL), action, *extra],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return (result.stdout or "") + (result.stderr or "")


def llama_state() -> dict:
    state = {}
    if LLM_STATE.exists():
        try:
            state = json.loads(LLM_STATE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    models = []
    loaded = ""
    alive = False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/models", timeout=10) as response:
            alive = response.status < 500
            payload = json.loads(response.read().decode("utf-8"))
        for item in payload.get("data", []):
            value = (item.get("status") or {}).get("value", "?")
            models.append({"id": item.get("id"), "status": value})
            if value == "loaded":
                loaded = item.get("id")
    except urllib.error.HTTPError as error:
        alive = error.code < 500
    except Exception:
        alive = False
    return {
        # The server is alive only if it answers on its port. The state file
        # keeps the settings of the last run, so it cannot be used as a sign
        # of life: after a crash it would report a running server forever.
        "running": alive,
        "loaded": loaded,
        "url": f"http://127.0.0.1:{LLAMA_PORT}/v1",
        "vram": vram_report.gpu_usage(),
        "server_vram": vram_report.server_usage(),
        "models": models,
        "mode": state.get("mode", "single model"),
        "since": state.get("started"),
    }


def sillytavern_state() -> dict:
    return st_control.status()


def start_sillytavern() -> str:
    return st_control.start()


def stop_sillytavern() -> str:
    return st_control.stop()


def restart_sillytavern() -> str:
    return st_control.restart()


def load_model(model: str) -> dict:
    """The router has no /models/load endpoint: a minimal completion loads it."""

    request = urllib.request.Request(
        f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "stream": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read().decode("utf-8"))


def tail_log(path: Path, lines: int) -> str:
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


class Handler(BaseHTTPRequestHandler):
    token = ""

    def log_message(self, *args: object) -> None:
        return

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # The browser closed the tab while the answer was being written.
            pass

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def authorised(self) -> bool:
        return secrets.compare_digest(self.headers.get("X-Panel-Token", ""), self.token)

    def do_GET(self) -> None:
        if self.path == "/":
            body = PAGE.replace("__TOKEN__", self.token).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.authorised():
            self.send_json({"error": "forbidden"}, 403)
            return
        if self.path.startswith("/api/state"):
            self.send_json({"llama": llama_state(), "sillytavern": sillytavern_state()})
            return
        if self.path.startswith("/api/logs"):
            lines = 60
            if "lines=" in self.path:
                try:
                    lines = int(self.path.split("lines=")[1].split("&")[0])
                except ValueError:
                    lines = 60
            self.send_json({"logs": tail_log(LLM_LOG, lines)})
            return
        if self.path.startswith("/api/st/logs"):
            lines = 60
            if "lines=" in self.path:
                try:
                    lines = int(self.path.split("lines=")[1].split("&")[0])
                except ValueError:
                    lines = 60
            self.send_json({"logs": tail_log(ST_LOG, lines)})
            return
        self.send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if not self.authorised():
            self.send_json({"error": "forbidden"}, 403)
            return
        if self.path.startswith("/api/llama/"):
            action = self.path.rsplit("/", 1)[-1]
            if action not in {"start", "stop", "restart"}:
                self.send_json({"error": "unknown action"}, 400)
                return
            # The router is the default service mode: it serves every model
            # from models/ and loads the one a client asks for.
            output = run_llmctl(action, "--router") if action == "start" else run_llmctl(action)
            self.send_json({"ok": True, "output": output[-2000:]})
            return
        if self.path.startswith("/api/st/"):
            action = self.path.rsplit("/", 1)[-1]
            if action == "start":
                self.send_json({"ok": True, "output": start_sillytavern()})
                return
            if action == "stop":
                self.send_json({"ok": True, "output": stop_sillytavern()})
                return
            if action == "restart":
                self.send_json({"ok": True, "output": restart_sillytavern()})
                return
            self.send_json({"error": "unknown action"}, 400)
            return
        if self.path.startswith("/api/model/load"):
            model = ""
            if "model=" in self.path:
                model = self.path.split("model=")[1].split("&")[0]
            try:
                payload = load_model(model)
                self.send_json({"ok": True, "result": payload})
            except Exception as error:
                self.send_json({"ok": False, "error": str(error)}, 500)
            return
        self.send_json({"error": "not found"}, 404)


def panel_token() -> str:
    """Returns a stable token so a page opened before a restart keeps working."""

    try:
        if PANEL_TOKEN_FILE.exists():
            token = PANEL_TOKEN_FILE.read_text(encoding="utf-8").strip()
            if token:
                return token
    except OSError:
        pass
    token = secrets.token_urlsafe(24)
    try:
        PANEL_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        PANEL_TOKEN_FILE.write_text(token, encoding="utf-8")
    except OSError:
        pass
    return token


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    Handler.token = panel_token()
    server = HTTPServer((args.host, args.port), Handler)
    print(f"[panel] http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[panel] stopped", flush=True)


if __name__ == "__main__":
    main()
