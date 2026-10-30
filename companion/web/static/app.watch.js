/* Виджет слежения за экраном.
 *
 * Часть панели: app.watch.js
 */

/* --- виджет слежения за экраном --- */
let watchState = { available: false, on: false, until: 0, reason: "проверяю…" };

function renderWatch(state) {
  watchState = state || watchState;
  const dot = $("#watch-dot");
  const title = $("#watch-title");
  const status = $("#watch-status");
  const button = $("#watch-toggle");
  const on = !!watchState.on;
  const available = !!watchState.available;
  dot.className = `watch-dot${on ? " on" : available ? "" : " warn"}`;
  title.textContent = on ? "Следит за экраном" : "Слежение за экраном";
  if (on) {
    const until = watchState.until
      ? new Date(watchState.until * 1000).toLocaleTimeString("ru-RU", {
          hour: "2-digit",
          minute: "2-digit",
        })
      : "";
    status.textContent = until ? `включено до ${until}` : "включено";
  } else {
    status.textContent = available ? "выключено" : watchState.reason || "недоступно";
  }
  button.textContent = on ? "остановить" : "включить";
  button.disabled = !available && !on;
}

$("#watch-toggle").addEventListener("click", async () => {
  const button = $("#watch-toggle");
  button.disabled = true;
  try {
    const res = await api.post("/api/watch", { on: !watchState.on });
    if (res.status) renderWatch(res.status);
    else if (!res.ok) setStatus(res.reason || "слежение не переключилось", true);
  } catch (err) {
    setStatus("слежение не переключилось", true);
  } finally {
    button.disabled = false;
  }
});

async function refreshWatch() {
  // Виджет обновляется отдельно от чата: ошибка истории не должна
  // оставлять его навсегда в «проверяю…».
  try {
    const state = await api.get("/api/watch");
    renderWatch(state);
  } catch (err) {
    // 404 значит, что панель новая, а сервис ещё старый: маршрута /api/watch
    // там нет. Честно говорим об этом, а не оставляем «проверяю…».
    const stale = String((err && err.message) || err).includes("404");
    renderWatch({
      ...watchState,
      available: false,
      reason: stale
        ? "сервис ещё не перезапущен: слежение появится после рестарта"
        : "не удалось проверить слежение",
    });
  }
}
