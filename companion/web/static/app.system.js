/* Служебные вкладки: эмоции, активность, проекты, машина, инструменты, настройки.
 *
 * Часть панели: app.system.js
 */

async function refreshEmotions() {
  const data = await api.get("/api/emotions");
  $("#emotion-now").innerHTML = emotionCard(data.current);
  $("#emotion-params").innerHTML =
    kvTable({ baseline: data.baseline, sigmoid: data.sigmoid, mirroring: data.mirroring, "руминация": data.rumination_chance }) +
    `<h3>Времена жизни эмоций (мин)</h3>` + kvTable(data.tau);
  $("#emotion-history").innerHTML = table(data.history.slice().reverse(), [
    { label: "метка", key: "label" },
    { label: "сила", key: "intensity" },
    { label: "повод", key: "context" },
  ]);
  drawChart(data.history);
}

function drawChart(history) {
  const canvas = $("#emotion-chart");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!history.length) return;
  const w = canvas.width, h = canvas.height, pad = 24;
  const max = Math.max(0.2, ...history.map((x) => x.intensity || 0));
  ctx.strokeStyle = "#3b4a75";
  ctx.beginPath();
  history.forEach((point, i) => {
    const x = pad + (i / Math.max(history.length - 1, 1)) * (w - pad * 2);
    const y = h - pad - ((point.intensity || 0) / max) * (h - pad * 2);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = "#939aab";
  ctx.font = "11px sans-serif";
  ctx.fillText(`макс ${max.toFixed(2)}`, 4, 12);
}

async function refreshActivity() {
  const data = await api.get("/api/activity");
  $("#activities").innerHTML = table(data.activities, [
    { label: "когда", get: (r) => localTime(r.ts, true) },
    { label: "что", key: "kind" },
    { label: "цель", key: "target" },
    { label: "итог", key: "result" },
  ]);
  $("#projects").innerHTML = table(data.projects, [
    { label: "название", key: "title" },
    { label: "цель", key: "goal" },
    { label: "статус", key: "status" },
  ]);
}

function projectCards(projects) {
  if (!projects || !projects.length) {
    return '<span class="pill">проектов пока нет — она ещё не завела своё дело</span>';
  }
  return (
    '<div class="project-grid">' +
    projects
      .map((p) => {
        const status = PROJECT_STATUS[p.status] || p.status || "—";
        const next = p.next_step
          ? `<div class="project-next"><span>следующий шаг</span> ${esc(p.next_step)}</div>`
          : '<div class="project-next muted">следующий шаг пока не поставлен</div>';
        const notes = p.notes
          ? `<pre class="project-notes">${esc(p.notes)}</pre>`
          : '<div class="project-notes muted">пока ничего не записано</div>';
        return `<div class="project-card status-${esc(p.status || "active")}">
          <div class="project-head"><b>${esc(p.title || "без названия")}</b><span class="pill">${esc(status)}</span></div>
          ${p.goal ? `<div class="project-goal">цель: ${esc(p.goal)}</div>` : ""}
          ${next}
          <div class="project-meta">последний прогресс: ${p.last_progress_ts ? localTime(p.last_progress_ts, true) : "ещё не было"}</div>
          ${notes}
        </div>`;
      })
      .join("") +
    "</div>"
  );
}

async function refreshProjects() {
  const data = await api.get("/api/projects");
  const active = (data.projects || []).filter((p) => p.status === "active").length;
  $("#projects-status").textContent = `активных: ${active} · всего: ${(data.projects || []).length}`;
  $("#projects-explain").textContent = data.explain || "";
  $("#project-cards").innerHTML = projectCards(data.projects || []);
  $("#project-feed").innerHTML = table(data.activities || [], [
    { label: "когда", get: (r) => localTime(r.ts, true) },
    { label: "что", get: (r) => SELF_WORDS[r.target] || r.target },
    { label: "итог", key: "result" },
  ]);
}

async function refreshMachine() {
  const data = await api.get("/api/machine");
  const s = data.snapshot;
  $("#machine-now").innerHTML =
    kvTable({
      окно: s.active_window || "—",
      простой: s.idle_human,
      cpu: s.load?.cpu_percent,
      память: s.load?.ram_percent,
      диск: s.disk ? `${s.disk.free_gb} ГБ свободно` : "—",
      батарея: s.battery ? `${s.battery.percent}%` : "—",
      вывод: s.summary || "—",
    }) + `<div class="pill">psutil: ${s.available.psutil} · окна: ${s.available.window}</div>`;
  $("#machine-history").innerHTML = table(
    data.history.map((h) => ({ ts: h.ts, payload: h.payload })),
    [
      { label: "когда", get: (r) => localTime(r.ts, true) },
      { label: "наблюдение", key: "payload" },
    ],
  );
}

async function refreshTools() {
  const data = await api.get("/api/tools");
  $("#tools-catalog").innerHTML = table(data.catalog, [
    { label: "инструмент", key: "name" },
    { label: "что делает", key: "description" },
  ]);
  $("#tools-policy").innerHTML = kvTable({
    песочница: (data.sandbox_roots || []).join(", ") || "пусто (файлы недоступны)",
    запрещено: (data.forbidden || []).length + " путей",
    "только по его словам": (data.verbal_rules || [])
      .map((r) => `${r.tool}: ${r.words.join(", ")}`)
      .join("; ") || "—",
  });
  $("#audit").innerHTML = table(data.audit, [
    { label: "когда", get: (r) => localTime(r.ts, true) },
    { label: "инструмент", key: "tool" },
    { label: "итог", key: "outcome" },
    { label: "детали", key: "result_summary" },
  ]);
}

async function refreshSettings() {
  const data = await api.get("/api/settings");
  $("#settings-service").innerHTML = kvTable({ ...data.service, ...data.latency });
  $("#settings-memory").innerHTML = kvTable({
    ...data.memory,
    ...data.autonomy,
    ...data.sleep,
    ...data.clip,
  });
  $("#settings-privacy").innerHTML = kvTable({ privacy: data.privacy, budgets: data.budgets });
  // Кто в какой роли и кто ответил последним: цепочка видна целиком, вместе
  // с запасными — по ней понятно, куда она переключится, если первая умрёт.
  const models = data.models || {};
  const roleRows = Object.entries(models.roles || {}).map(([role, r]) => ({
    role,
    chain: [r.primary, ...(r.fallbacks || [])].filter(Boolean).join(" → ") || "—",
    last: r.last || "—",
  }));
  $("#settings-models").innerHTML = roleRows.length
    ? table(roleRows, [
        { label: "роль", key: "role" },
        { label: "цепочка", key: "chain" },
        { label: "ответила", key: "last" },
      ])
    : '<span class="pill">ролей нет</span>';
  const recent = models.recent || [];
  $("#models-recent").innerHTML = recent.length
    ? table(recent, [
        { label: "роль", key: "role" },
        { label: "модель", get: (r) => r.alias || "—" },
        { label: "заняло", get: (r) => `${(Math.round(r.ms / 100) / 10).toFixed(1)} с` },
        // Время самой попытки: видно, что апстрим быстрый, а каскад длинный
        // из-за очереди или запасной модели.
        {
          label: "попытка",
          get: (r) =>
            r.first_chunk_ms === undefined
              ? "—"
              : `${(Math.round(r.first_chunk_ms / 100) / 10).toFixed(1)} с`,
        },
        { label: "итог", get: (r) => (r.ok ? "ответила" : "не вышло") },
      ])
    : '<span class="pill">вызовов ещё не было</span>';
  // Живые счётчики: кто съедает квоту — видно сразу.
  const spent = data.budget_spent || {};
  const rows = Object.entries(spent).map(([role, s]) => [
    role,
    `${s.hour}${s.hour_limit ? "/" + s.hour_limit : ""} за час, ` +
      `${s.day}${s.day_limit ? "/" + s.day_limit : ""} за сутки`,
  ]);
  $("#budgets-spent").innerHTML = rows.length
    ? table(
        rows.map(([role, value]) => ({ role, value })),
        [
          { label: "роль", key: "role" },
          { label: "израсходовано", key: "value" },
        ],
      )
    : '<span class="pill">счётчики пусты (сервис недавно перезапустился)</span>';
  const logs = await api.get("/api/logs?lines=40");
  $("#logs").innerHTML = `<pre>${esc(logs.lines.join("\n"))}</pre>`;

  // CLIP: два порога похожести — можно менять без перезапуска.
  try {
    const clip = await api.get("/api/settings/clip");
    const frame = Number(clip.similar_threshold || 0.9).toFixed(2);
    const character = Number(clip.character_threshold || 0.62).toFixed(2);
    const state = clip.loaded
      ? `<span class="pill">в памяти</span> <span class="meta-line">простой ${Math.round((clip.idle_seconds || 0) / 60)} мин, выгрузится через ${clip.idle_unload_minutes || 10} мин</span>`
      : '<span class="pill">выгружена — RAM свободен</span>';
    $("#settings-clip").innerHTML = `
      <label>Порог «тот же кадр» (CLIP, 0–1):</label>
      <input type="range" id="clip-threshold" min="0" max="1" step="0.05" value="${frame}" />
      <span id="clip-threshold-val">${frame}</span>
      <div class="meta-line">Тот же кадр после сжатия ≈ 0.96–0.99, обрезка ≈ 0.91. Ниже — уже другая картинка.</div>
      <label>Порог «тот же образ» (CLIP, 0–1):</label>
      <input type="range" id="clip-character" min="0" max="1" step="0.02" value="${character}" />
      <span id="clip-character-val">${character}</span>
      <div class="meta-line">Разные арты одного персонажа ≈ 0.60–0.81, похожие другие ≈ 0.58–0.72.</div>
      <button id="clip-threshold-save">Сохранить</button>
      <button id="clip-unload" title="Закончить работника CLIP и вернуть память системе">Освободить память сейчас</button>
      <div class="meta-line">Модель CLIP: ${state}</div>
    `;
    const range = $("#clip-threshold");
    const valEl = $("#clip-threshold-val");
    range.addEventListener("input", () => {
      valEl.textContent = range.value;
    });
    const charRange = $("#clip-character");
    const charVal = $("#clip-character-val");
    charRange.addEventListener("input", () => {
      charVal.textContent = charRange.value;
    });
    $("#clip-threshold-save").addEventListener("click", async () => {
      const btn = $("#clip-threshold-save");
      const value = parseFloat(range.value);
      const charValue = parseFloat(charRange.value);
      btn.disabled = true;
      btn.textContent = "сохраняю…";
      try {
        await api.post("/api/settings/clip", {
          similar_threshold: value,
          character_threshold: charValue,
        });
        setStatus(`пороги CLIP сохранены: кадр ${value.toFixed(2)}, образ ${charValue.toFixed(2)}`);
      } catch (err) {
        setStatus("не удалось сохранить пороги CLIP", true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Сохранить";
      }
    });
    $("#clip-unload").addEventListener("click", async () => {
      const btn = $("#clip-unload");
      btn.disabled = true;
      btn.textContent = "освобождаю…";
      try {
        await api.post("/api/settings/clip", { unload: true });
        setStatus("CLIP выгружен: память возвращена системе");
        await refreshSettings();
      } catch (err) {
        setStatus("не удалось выгрузить CLIP", true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Освободить память сейчас";
      }
    });
  } catch (err) {
    $("#settings-clip").innerHTML = `<span class="pill">CLIP недоступен</span>`;
  }
}

async function refreshServiceStatus() {
  let data;
  try {
    data = await api.get("/api/service/status");
  } catch (err) {
    $("#service-status").textContent = "офлайн";
    $("#service-status").className = "badge offline";
    $("#service-restart").disabled = false;
    return;
  }
  const badge = $("#service-status");
  badge.textContent = `онлайн · ${data.uptime}`;
  badge.className = "badge online";
  const btn = $("#service-restart");
  btn.disabled = false;
  btn.title = `Перезапустить сервис (pid ${data.pid}, работает ${data.uptime})`;
}
