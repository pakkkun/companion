/* Общие куски разметки: карточка эмоции, таблицы и время.
 *
 * Часть панели: app.render.js
 */

/* --- рендер --- */
function emotionCard(emotion, appraisal) {
  if (!emotion) return "";
  const pad = `P ${fmt(emotion.pleasure)} · A ${fmt(emotion.arousal)} · D ${fmt(emotion.dominance)}`;
  return `<div class="kv"><span>состояние</span><span>${esc(emotion.label)}</span></div>
    <div class="kv"><span>интенсивность</span><span>${Math.round((emotion.intensity || 0) * 100)}%</span></div>
    <div class="kv"><span>ядро</span><span>${pad}</span></div>
    <div class="kv"><span>повод</span><span>${esc(emotion.reason || "—")}</span></div>
    ${emotion.rumination ? `<div class="kv"><span>не отпускает</span><span>${esc(emotion.rumination)}</span></div>` : ""}
    ${appraisal ? `<div class="kv"><span>оценка</span><span>${esc(appraisal.source)} · ${Math.round((appraisal.significance || 0) * 100)}%</span></div>` : ""}`;
}

/* «Не отпускает» — отдельным блоком: это не строка в настроении, а то,
   что занимает её голову. Видно, сколько держит и когда отпустит. */
function ruminationBlock(emotion, ttlMinutes) {
  if (!emotion || !emotion.rumination) return '<span class="pill">ничего не держит</span>';
  const at = Number(emotion.rumination_at || 0);
  const ttl = Number(ttlMinutes || 0);
  const ageMin = at ? Math.max(0, Math.round((Date.now() / 1000 - at) / 60)) : 0;
  const age = ageMin < 60 ? `${ageMin} мин` : `${Math.floor(ageMin / 60)} ч ${ageMin % 60} мин`;
  const until = at && ttl ? new Date((at + ttl * 60) * 1000).toLocaleString("ru-RU") : "—";
  return kvTable({
    тема: emotion.rumination,
    "держит уже": age,
    "отпустит к": until,
  });
}

const fmt = (v) => (v >= 0 ? "+" : "") + Number(v || 0).toFixed(2);

function kvTable(obj) {
  return Object.entries(obj || {})
    .map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><span>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</span></div>`)
    .join("");
}

function table(rows, cols) {
  if (!rows.length) return '<span class="pill">пусто</span>';
  const head = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const body = rows
    .map(
      (r) =>
        `<tr>${cols
          .map((c) => {
            const value = typeof c.get === "function" ? c.get(r) : r[c.key];
            // Кнопки приходят готовым HTML: их экранировать нельзя, иначе
            // пользователь увидит разметку вместо кнопки.
            return `<td>${c.raw ? value : esc(value)}</td>`;
          })
          .join("")}</tr>`,
    )
    .join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

// В базе время в UTC, а человек думает в местном. Без перевода «время последнего
// прогресса» на три часа отстаёт и выглядит как застывшее.
function localTime(ts, withDate = false) {
  if (!ts) return "—";
  const s = String(ts).trim();
  if (!s) return "—";
  const iso = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}/.test(s) ? s.replace(" ", "T") + "Z" : s;
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return s;
  return withDate
    ? date.toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })
    : date.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
}
