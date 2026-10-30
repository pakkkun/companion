/* Обновление вкладок: состояние, контекст, её жизнь и одиночный чат.
 *
 * Часть панели: app.panels.js
 */

/* --- обновление панелей --- */
async function refreshState() {
  const s = await api.get("/api/state");
  const dc = s.discord || {};
  const dcId = dc.chat_id || "";
  if (dcId !== discordChatId) {
    discordChatId = dcId;
    // Беседа сменилась — перерисовываем зеркало под новую.
    if (chatTarget.channel === "discord") setChatTarget({ channel: "discord", chat_id: dcId });
  }
  discordRestricted = !!dc.restricted;
  $("#chan-discord").hidden = !discordChatId;
  const browser = dc.browser || {};
  // Окно браузера: в нём она пишет сама и в нём же проходит проверка Discord.
  $("#chan-open").hidden = !!browser.running;
  $("#chan-check").hidden = !discordChatId;
  if (chatTarget.channel === "discord") {
    $("#chat-note").textContent = discordRestricted
      ? "Discord ограничил отправку"
      : !browser.running
        ? "окно Discord закрыто — открой его"
        : browser.logged_in
          ? "пишет через окно браузера"
          : "войди в аккаунт в окне браузера";
  }
  await loadHistory();
  $("#who").textContent = `${s.persona.name}${s.persona.character_filled ? "" : " (характер не заполнен)"}`;
  $("#model").textContent = (s.models.chain || []).map((m) => m.id).join(" → ") || "нет моделей";
  $("#privacy").textContent = s.privacy_strict ? "приватность: строгая" : "приватность: свободная";
  $("#privacy").className = `badge ${s.privacy_strict ? "good" : "warn"}`;
  const phase = s.lifecycle?.phase || "—";
  $("#phase").textContent = phase;
  $("#phase").className = `badge ${phase === "спит" ? "warn" : "good"}`;
  $("#counters").innerHTML = kvTable(s.counters);
  // Сколько места она занимает: пока чистит сама, а перевалила — предупреждаем.
  const disk = s.disk || {};
  if (disk.total_gb !== undefined) {
    const heavy = !!disk.over_limit;
    $("#disk").textContent = heavy
      ? `диск: ${disk.total_gb} ГБ из ${disk.limit_gb} — пора чистить`
      : `диск: ${disk.total_gb} ГБ`;
    $("#disk").className = `badge ${heavy ? "warn" : "good"}`;
    $("#disk").title = (disk.parts || [])
      .map((p) => `${p.name}: ${p.mb} МБ`)
      .join(" · ");
  }
  $("#now-state").innerHTML = emotionCard(s.emotion);
  await refreshContext();
}

/* Контекст — живой: «он не появлялся N часов» меняется само, без нового хода. */
async function refreshContext() {
  try {
    const c = await api.get(
      `/api/context?channel=${encodeURIComponent(chatTarget.channel)}` +
        `&chat_id=${encodeURIComponent(chatTarget.chat_id)}`,
    );
    $("#now-context").textContent = c.text || "";
  } catch (err) {
    /* контекст не показался — не беда, следующая попытка */
  }
}

async function refreshLife() {
  const data = await api.get("/api/lifecycle");
  const st = data.state || {};
  const since = st.since ? new Date(st.since * 1000).toLocaleString("ru-RU") : "—";
  $("#life-state").innerHTML = kvTable({
    фаза: st.phase || "—",
    "с этого момента": since,
    "последняя реплика": st.last_message || "—",
    "почему спит": st.sleep_reason || "—",
    "чем проснулась": st.woke || st.wake_reason || "—",
    "его простой": data.idle_seconds != null ? `${Math.round(data.idle_seconds / 60)} мин` : "—",
    "он рядом": data.he_around ? "да, за компьютером" : "отошёл",
    автономия: data.enabled ? "вкл" : "выкл",
  });
  $("#life-budget").textContent = `бюджет часа: ${data.budget_left ?? "—"}`;
  $("#life-rumination").innerHTML = ruminationBlock(data.emotion, data.rumination_ttl_minutes);
  const init = data.initiative || {};
  $("#life-initiative").innerHTML = kvTable({
    "пишет первой": init.enabled ? "да" : "нет",
    "почему сейчас": init.may_write ? `да — ${init.reason}` : `нет — ${init.reason}`,
    "сегодня написала": `${init.count_today ?? 0}`,
    "следующая попытка": init.next_possible || "—",
    "её последние инициативы": (init.recent || []).map((r) => `${localTime(r.ts, true)} — ${r.text}`).join(" / ") || "—",
  });
  const notice = data.noticing || {};
  $("#life-notice").innerHTML = kvTable({
    "замечает": notice.enabled ? "да" : "нет",
    "что она видела": (notice.recent || []).join(" / ") || "—",
    "фактов о нём сегодня": `${notice.facts_today ?? 0} из ${notice.facts_per_day ?? "?"}`,
  });
  const act = data.last_action || {};
  $("#life-action").innerHTML = Object.keys(act).length
    ? kvTable({
        когда: localTime(act.ts, true),
        чем: act.detail || act.action || "—",
        настроение: data.mood || act.mood || "—",
        "что тянет": data.duty?.why || "ничего",
      })
    : '<span class="pill">ещё ничего не делала</span>';
  // План — отдельно и честно: «собиралась» — это не «делала».
  const plan = data.last_plan || {};
  $("#life-plan").innerHTML = plan.detail
    ? kvTable({ когда: localTime(plan.ts, true), собиралась: plan.detail, "но не вышло": "да" })
    : '<span class="pill">планов не было</span>';
  $("#life-episodes").innerHTML = (data.episodes || []).length
    ? data.episodes
        .map(
          (e) =>
            `<div class="kv"><span>${esc(e.day)}</span><span>${esc(e.summary || "")}</span></div>` +
            (e.topics ? `<div class="meta-line">${esc(e.topics)}</div>` : ""),
        )
        .join("")
    : '<span class="pill">ещё не спала</span>';
  const projects = await api.get("/api/activity");
  $("#life-projects").innerHTML = table(projects.projects, [
    { label: "проект", key: "title" },
    { label: "цель", key: "goal" },
    { label: "когда последний раз", get: (r) => localTime(r.last_progress_ts, true) },
  ]);
  $("#life-diary").innerHTML = (data.diary || []).length
    ? data.diary.map((line) => `<div class="meta-line">${esc(line)}</div>`).join("")
    : '<span class="pill">дневник пока пуст</span>';
  $("#life-diary-updated").textContent = data.diary_updated
    ? `дневник обновлён ${localTime(data.diary_updated, true)}`
    : "дневник ещё не заведён";
}

async function refreshSolo() {
  const data = await api.get("/api/solo");
  const thoughts = data.thoughts || [];
  $("#solo-thoughts").innerHTML = thoughts.length
    ? thoughts
        .map((t) => {
          const bits = [localTime(t.ts, true)];
          if (t.topic) bits.push(t.topic);
          if (t.verdict) bits.push(t.verdict === "skip" ? "решила промолчать" : "решила ответить");
          if (t.place) bits.push(`писать: ${t.place}`);
          const shot = t.image
            ? `<div><img src="/api/solo/image/${t.id}" alt="снимок экрана" class="solo-shot" /></div>`
            : "";
          return (
            `<div class="solo-thought">` +
            `<div class="meta-line">${esc(bits.join(" · "))}</div>` +
            `<div>${esc(t.text)}</div>` +
            shot +
            `</div>`
          );
        })
        .join("")
    : '<span class="pill">она пока ни о чём не думала</span>';
}

/* Ярусы памяти: как она помнит факты и что с каждым из них будет. */
const TIERS = [
  {
    key: "always",
    title: "Помнит всегда",
    hint: "это в промпте всегда, независимо от вопроса",
  },
  {
    key: "minor",
    title: "Маловажное — найдёт по запросу",
    hint: "в промпте само не лежит, но находится, если спросить",
  },
  {
    key: "low",
    title: "Мусор",
    hint: "ниже порога: в памяти не хранится и удаляется при уборке",
  },
];

const CHANNEL_WORDS = { discord: "Discord", web: "панель", telegram: "Telegram" };

// «Кто» у факта — по-человечески: в базе лежат служебные значения.
const SUBJECT_WORDS = {
  user: "он",
  her: "она",
  relationship: "отношения",
  project: "проект",
};

/* Правка факта руками: форма прямо в таблице памяти. */
