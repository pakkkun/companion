/* Обновление вкладок по расписанию: кто что обновляет и как часто.
 *
 * Часть панели: app.scheduler.js
 */

const REFRESHERS = {
  chat: refreshState,
  life: refreshLife,
  projects: refreshProjects,
  solo: refreshSolo,
  memory: refreshMemory,
  knowledge: refreshKnowledge,
  images: refreshImagesTab,
  service: refreshServiceStatus,
  emotions: refreshEmotions,
  activity: refreshActivity,
  machine: refreshMachine,
  tools: refreshTools,
  settings: refreshSettings,
};
const TAB_NAMES = {
  chat: "чат",
  life: "жизнь",
  projects: "проекты",
  solo: "размышления",
  memory: "память",
  knowledge: "знания",
  images: "изображения",
  emotions: "эмоции",
  activity: "активности",
  machine: "машина",
  tools: "инструменты",
  settings: "настройки",
  service: "сервис",
};
const POLL_MS = 4000;
const busy = new Set();
let pollTimer = null;

function setStatus(text, isError) {
  const el = $("#refresh-status");
  if (!el) return;
  el.textContent = text;
  el.className = isError ? "badge warn" : "meta";
}

// Обновление вкладки — строго по одному запросу. Пока идёт текущий, второй не
// стартует: иначе медленный ответ может переписать свежий, и вкладка выглядит
// «застывшей», хотя данные приходили.
async function refreshTab(name) {
  if (!name || !REFRESHERS[name] || busy.has(name)) return;
  busy.add(name);
  try {
    await REFRESHERS[name]();
    setStatus(`обновлено ${new Date().toLocaleTimeString("ru-RU")} · ${TAB_NAMES[name] || name}`, false);
  } catch (err) {
    // Прежние данные остаются на месте: пустой экран врёт больше, чем устаревший.
    setStatus(
      `не обновилось: ${TAB_NAMES[name] || name} — ${err && err.message ? err.message : err}`,
      true,
    );
  } finally {
    busy.delete(name);
  }
}

function refreshAll() {
  refreshTab("chat");
  refreshWatch();
  refreshServiceStatus();
  const active = $$(".tab").find((t) => t.classList.contains("active"))?.dataset.tab;
  if (active && active !== "chat") refreshTab(active);
}

function schedulePoll() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(() => {
    if (!document.hidden) refreshAll();
    schedulePoll();
  }, POLL_MS);
}

$("#memory-search").addEventListener("click", () => refreshMemory($("#memory-query").value.trim()));
$("#memory-all").addEventListener("click", () => refreshMemory());

// База знаний: вкладки-дерево и записи — то, что она подметила сама.
