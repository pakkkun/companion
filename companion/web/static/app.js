/* Companion — панель управления. Без сборки и фреймворков: обычный JS. */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
// Адрес картинки с версией файла: кадр у записи один и перезаписывается
// свежим, а адрес остаётся прежним. Без версии браузер отдаёт из кэша старый
// кадр — и в панели видно не то, что лежит на диске.
function attachmentSrc(path, version) {
  if (!path) return "";
  const v = version ? `&v=${encodeURIComponent(version)}` : "";
  return `/api/attachment?path=${encodeURIComponent(path)}${v}`;
}

// Битая картинка: если файла нет, браузер показывает значок сломанной
// картинки. Вместо него — честное «нет файла»: так видно, что пропало
// именно изображение, а не что панель сломалась. Событие error не
// всплывает, поэтому слушаем его в фазе захвата.
document.addEventListener(
  "error",
  (ev) => {
    const node = ev.target;
    if (!(node instanceof HTMLImageElement)) return;
    node.replaceWith(
      Object.assign(document.createElement("span"), {
        className: "image-missing",
        textContent: "нет файла",
      }),
    );
  },
  true,
);

// Внутренние имена слоёв памяти — на панели они должны быть человеческими.
const KIND_WORDS = { message: "реплика", fact: "факт", image: "картинка", activity: "её дела" };
const SELF_WORDS = {
  "projects.progress": "двигала проект",
  "projects.plan": "планировала проект",
  "self.reflect": "думала о себе",
  "notes.write": "записала мысль",
  "web.read_news": "читала новости",
  "web.read_twitter": "читала X",
  "web.find_books": "искала книги",
  "browser.open": "открывала страницу",
  "browser.read": "читала страницу",
  "machine.observe": "смотрела на машину",
  "screen.watch": "смотрела на экран",
  "discord.read_channel": "читала канал",
  "discord.servers": "смотрела серверы",
  "discord.friends": "смотрела друзей",
  "discord.chats": "смотрела беседы",
  "discord.open_chat": "переключила беседу",
};
const PROJECT_STATUS = {
  active: "в работе",
  paused: "на паузе",
  done: "закончен",
  dropped: "брошен",
};

const api = {
  async get(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`${path} → ${res.status}`);
    return res.json();
  },
  async post(path, body) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
    return res.json();
  },
  async del(path) {
    const res = await fetch(path, { method: "DELETE" });
    return res.json();
  },
  async patch(path, body) {
    const res = await fetch(path, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
    return res.json();
  },
  async put(path, body) {
    const res = await fetch(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
    return res.json();
  },
};

/* --- вкладки --- */
const tabButtons = $$(".tab");
tabButtons.forEach((btn) =>
  btn.addEventListener("click", () => {
    tabButtons.forEach((b) => b.classList.remove("active"));
    $$(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    refreshTab(btn.dataset.tab);
    // Запоминаем выбранную вкладку, чтобы после перезапуска сервера
    // пользователь вернулся на ту же страницу.
    try {
      localStorage.setItem("companion:activeTab", btn.dataset.tab);
    } catch {
      // localStorage недоступен — игнорируем.
    }
  }),
);

// Alt + цифра — быстрый переход по вкладкам. Цифры идут по порядку сверху
// вниз, десятая — на «0»: двенадцать вкладок мышью выбирать каждый раз
// слишком долго.
const HOTKEY_DIGITS = "1234567890";
tabButtons.forEach((btn, index) => {
  const digit = HOTKEY_DIGITS[index];
  if (!digit) return;
  btn.dataset.hotkey = `Alt+${digit}`;
  btn.title = `${btn.textContent.trim()} (${btn.dataset.hotkey})`;
});
document.addEventListener("keydown", (event) => {
  if (!event.altKey || event.ctrlKey || event.metaKey) return;
  const index = HOTKEY_DIGITS.indexOf(event.key);
  if (index < 0) return;
  const btn = tabButtons[index];
  if (!btn) return;
  event.preventDefault();
  btn.click();
});

// Восстановить выбранную вкладку из localStorage при загрузке страницы.
// Сам вызов — в конце файла: к тому моменту REFRESHERS уже объявлен,
// иначе refreshTab упал бы на неинициализированной константе.
function restoreSavedTab() {
  try {
    const savedTab = localStorage.getItem("companion:activeTab");
    if (savedTab) {
      const savedBtn = $$(".tab").find((b) => b.dataset.tab === savedTab);
      if (savedBtn) savedBtn.click();
    }
  } catch {
    // localStorage недоступен — открываем первую вкладку (чат).
  }
}

// Восстановить позицию скролла и фильтры после перезагрузки страницы.
try {
  const scrollPos = localStorage.getItem("companion:scrollY");
  if (scrollPos) window.scrollTo(0, parseInt(scrollPos, 10));
  const savedKnowledgeQuery = localStorage.getItem("companion:knowledgeQuery");
  if (savedKnowledgeQuery) {
    const el = $("#knowledge-query");
    if (el) el.value = savedKnowledgeQuery;
  }
  const savedImageQuery = localStorage.getItem("companion:imageQuery");
  if (savedImageQuery) {
    const el = $("#image-query");
    if (el) el.value = savedImageQuery;
  }
} catch {
  // localStorage недоступен.
}

// Сохранять позицию скролла и активные фильтры перед выгрузкой страницы
// (в т.ч. при перезапуске сервера), чтобы после возврата пользователь
// увидел то же место.
window.addEventListener("beforeunload", () => {
  try {
    localStorage.setItem("companion:scrollY", String(window.scrollY));
    const kq = $("#knowledge-query");
    if (kq) localStorage.setItem("companion:knowledgeQuery", kq.value);
    const ks = $("#knowledge-source-filter");
    if (ks) localStorage.setItem("companion:knowledgeSource", ks.value);
    const kc = $("#knowledge-confidence-filter");
    if (kc) localStorage.setItem("companion:knowledgeConfidence", kc.value);
    const iq = $("#image-query");
    if (iq) localStorage.setItem("companion:imageQuery", iq.value);
    const ip = $("#image-pinned-filter");
    if (ip) localStorage.setItem("companion:imagePinned", ip.value);
    const ii = $("#image-importance-filter");
    if (ii) localStorage.setItem("companion:imageImportance", ii.value);
  } catch {
    // localStorage недоступен — игнорируем.
  }
});

/* --- чат: поток событий --- */
const messages = $("#messages");

function addMessage(role, text, meta, images = []) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  // Первый div — всегда текст: в него дописываются токены, когда она отвечает.
  const body = document.createElement("div");
  body.textContent = text || "";
  el.appendChild(body);
  if (images && images.length) {
    const box = document.createElement("div");
    box.className = "msg-images";
    images.forEach((src) => {
      const link = document.createElement("a");
      link.href = src;
      link.target = "_blank";
      link.rel = "noopener";
      const img = document.createElement("img");
      img.src = src;
      img.alt = "картинка из переписки";
      img.loading = "lazy";
      link.appendChild(img);
      box.appendChild(link);
    });
    el.appendChild(box);
  }
  if (meta) {
    const note = document.createElement("div");
    note.className = "meta-line";
    note.textContent = meta;
    el.appendChild(note);
  }
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
  return el;
}

// Путь к картинке в истории: сервер отдаёт его отдельным списком.
function historyImages(message) {
  const paths = Array.isArray(message.images) ? message.images : [];
  return paths.map((path) => `/api/attachment?path=${encodeURIComponent(path)}`);
}

// В старой истории путь лежал прямо в тексте. Показываем картинку, но
// служебную пометку «(файл: …)» в пузыре не оставляем.
function historyText(message) {
  return String(message.text || "").replace(/\s*\(файл:\s*[^)]+\)/g, "").trim();
}

/* История диалога: после перезагрузки страницы чат не должен выглядеть пустым */
let historyLoaded = false;

/* Два канала в одном окне. В Discord она отвечает сама и туда же пишет первой,
   поэтому панель показывает ту же переписку — это окно в беседу, а не второй чат. */
const WEB_TARGET = { channel: "web", chat_id: "local" };
let chatTarget = WEB_TARGET;
let discordChatId = "";
let discordRestricted = false;
let lastRenderedId = 0; // для зеркала Discord: что уже нарисовано

function parseMeta(raw) {
  if (!raw) return {};
  try {
    return typeof raw === "string" ? JSON.parse(raw) : raw;
  } catch {
    return {};
  }
}

// Ответ может не дойти: Discord отклонил отправку. Панель не должна молчать об этом.
function deliveryNote(meta) {
  if (!meta || meta.delivery !== "failed") return "";
  return `не доставлено: ${meta.delivery_reason || "причина неизвестна"}`;
}

// Чья модель сказала эти слова. Это не «модель вообще», а та, что ответила
// именно на эту реплику: по ней видно, переключился ли каскад на запасную.
function modelNote(meta) {
  if (!meta || !meta.model) return "";
  return `через ${meta.model}`;
}

async function loadHistory() {
  // Пока грузили, беседа могла смениться: тогда показывать нечего — иначе
  // в зеркале Discord окажутся реплики из веба.
  const target = { ...chatTarget };
  if (target.channel === "discord") {
    await renderDiscordHistory(target);
    return;
  }
  if (historyLoaded) return;
  const data = await api.get("/api/chat/history?limit=60");
  if (chatTarget.channel !== target.channel) return;
  (data.messages || []).forEach((m) => {
    const note = [localTime(m.ts, true), modelNote(parseMeta(m.meta))].filter(Boolean).join(" · ");
    addMessage(m.role, historyText(m), note, historyImages(m));
  });
  historyLoaded = true;
}

async function renderDiscordHistory(target = chatTarget) {
  if (!discordChatId) return;
  const data = await api.get(
    `/api/chat/history?channel=discord&chat_id=${encodeURIComponent(discordChatId)}&limit=60`,
  );
  if (chatTarget.channel !== target.channel) return;
  const rows = data.messages || [];
  rows
    .filter((m) => m.id > lastRenderedId)
    .forEach((m) => {
      const note = [localTime(m.ts, true), modelNote(parseMeta(m.meta)), deliveryNote(parseMeta(m.meta))]
        .filter(Boolean)
        .join(" · ");
      addMessage(m.role, historyText(m), note, historyImages(m));
    });
  if (rows.length) lastRenderedId = rows[rows.length - 1].id;
}

function setChatTarget(target) {
  chatTarget = target;
  messages.innerHTML = "";
  historyLoaded = false;
  lastRenderedId = 0;
  $$(".chan").forEach((b) => b.classList.toggle("active", b.dataset.chan === target.channel));
  const isDiscord = target.channel === "discord";
  $("#chat-input").disabled = isDiscord;
  $("#chat-attach").disabled = isDiscord;
  if (isDiscord) clearImageFiles();
  $("#chat-input").placeholder = isDiscord
    ? "здесь показывают её переписку в Discord"
    : "напиши ей…";
  $("#chat-note").textContent = isDiscord
    ? discordRestricted
      ? "Discord ограничил отправку"
      : "зеркало переписки: окно браузера — это её аккаунт, писать ей нужно из своего Discord"
    : "";
}

$$(".chan").forEach((btn) =>
  btn.addEventListener("click", () => {
    if (btn.dataset.chan === "discord") {
      if (!discordChatId) return;
      setChatTarget({ channel: "discord", chat_id: discordChatId });
    } else {
      setChatTarget(WEB_TARGET);
    }
    loadHistory();
  }),
);

// Окно Discord нужно, чтобы она писала сама и чтобы прошла проверку.
$("#chan-open").addEventListener("click", async () => {
  const btn = $("#chan-open");
  btn.disabled = true;
  btn.textContent = "открываю…";
  try {
    await api.post("/api/discord/browser", {});
    btn.hidden = true;
  } catch (err) {
    btn.textContent = "не открылось";
  } finally {
    btn.disabled = false;
  }
});

// Проверка доставки: короткое сообщение уходит в Discord мимо модели —
// видно, работает ли канал вообще.
$("#chan-check").addEventListener("click", async () => {
  const btn = $("#chan-check");
  btn.disabled = true;
  btn.textContent = "проверяю…";
  try {
    const res = await api.post("/api/discord/send", { chat_id: discordChatId });
    btn.textContent = res.delivered ? "доставлено ✓" : "не доставилось";
  } catch (err) {
    btn.textContent = "не получилось";
  } finally {
    btn.disabled = false;
    setTimeout(() => {
      btn.textContent = "проверить связь";
    }, 5000);
  }
});

/* --- картинки в веб-чате -------------------------------------------------- */
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
let pendingImages = [];

function imageFiles(files) {
  return Array.from(files || []).filter((file) => file && String(file.type || "").startsWith("image/"));
}

function renderImagePreviews() {
  const box = $("#chat-previews");
  box.innerHTML = "";
  pendingImages.forEach((item, index) => {
    const preview = document.createElement("div");
    preview.className = "preview";
    const img = document.createElement("img");
    img.src = item.url;
    img.alt = item.file.name || "картинка";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.title = "убрать";
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      URL.revokeObjectURL(item.url);
      pendingImages.splice(index, 1);
      renderImagePreviews();
    });
    preview.append(img, remove);
    box.appendChild(preview);
  });
  box.classList.toggle("hidden", pendingImages.length === 0);
}

function addImageFiles(files) {
  const images = imageFiles(files);
  if (!images.length) return;
  images.forEach((file) => {
    if (file.size > MAX_IMAGE_BYTES) {
      setStatus(`картинка больше ${Math.round(MAX_IMAGE_BYTES / 1024 / 1024)} МБ — не прикрепил`, true);
      return;
    }
    pendingImages.push({ file, url: URL.createObjectURL(file) });
  });
  renderImagePreviews();
}

function clearImageFiles() {
  pendingImages.forEach((item) => URL.revokeObjectURL(item.url));
  pendingImages = [];
  renderImagePreviews();
}

$("#chat-attach").addEventListener("click", () => $("#chat-file").click());
$("#chat-file").addEventListener("change", (event) => {
  addImageFiles(event.target.files);
  event.target.value = "";
});

// Вставка из буфера: скриншот или картинка, скопированная в браузере.
document.addEventListener("paste", (event) => {
  if (chatTarget.channel !== "web") return;
  const files = imageFiles(event.clipboardData?.files || []);
  if (!files.length) return;
  event.preventDefault();
  addImageFiles(files);
});

// Перетаскивание: подсвечиваем зону, чтобы было понятно, куда бросать.
const chatWrap = $(".chat-wrap");
["dragenter", "dragover"].forEach((name) =>
  chatWrap.addEventListener(name, (event) => {
    if (chatTarget.channel !== "web") return;
    event.preventDefault();
    chatWrap.classList.add("dragging");
  }),
);
["dragleave", "drop"].forEach((name) =>
  chatWrap.addEventListener(name, (event) => {
    event.preventDefault();
    chatWrap.classList.remove("dragging");
  }),
);
chatWrap.addEventListener("drop", (event) => {
  if (chatTarget.channel !== "web") return;
  addImageFiles(event.dataTransfer?.files || []);
});

async function uploadImage(item) {
  const name = item.file.name || "image.png";
  const res = await fetch(`/api/attachments?filename=${encodeURIComponent(name)}`, {
    method: "POST",
    headers: { "Content-Type": item.file.type || "application/octet-stream" },
    body: item.file,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data.ok) throw new Error(data.detail || "картинка не загрузилась");
  return data;
}

$("#chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("#chat-input");
  const text = input.value.trim();
  const queued = pendingImages.slice();
  if (!text && !queued.length) return;
  input.value = "";
  $("#thinking").classList.remove("hidden");
  $("#thinking").innerHTML = queued.length
    ? '<span class="dots">загружаю картинку</span>'
    : '<span class="dots">печатает</span>';

  const uploaded = [];
  for (const item of queued) {
    try {
      uploaded.push(await uploadImage(item));
    } catch (err) {
      setStatus(err.message || "картинка не загрузилась", true);
    }
  }
  clearImageFiles();
  if (!text && !uploaded.length) {
    $("#thinking").classList.add("hidden");
    return;
  }
  addMessage(
    "user",
    text,
    "",
    uploaded.map((item) => `/api/attachment?path=${encodeURIComponent(item.path)}`),
  );
  const bubble = addMessage("her", "");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        channel: chatTarget.channel,
        chat_id: chatTarget.chat_id,
        pictures: uploaded.map((item) => ({
          path: item.path,
          filename: item.filename,
          note: item.note,
          mark: item.mark,
          description: item.description,
        })),
      }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let acc = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop();
      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const evt = JSON.parse(line.slice(5).trim());
        if (evt.type === "delay") {
          $("#thinking").classList.remove("hidden");
        } else if (evt.type === "state") {
          bubble.dataset.emotion = JSON.stringify(evt.emotion);
        } else if (evt.type === "context") {
          $("#now-context").textContent = evt.context?.text || "";
          $("#now-state").innerHTML = emotionCard(evt.emotion, evt.appraisal);
        } else if (evt.type === "tool_call") {
          $("#thinking").innerHTML = `<span class="dots">делает: ${esc(evt.tool)}</span>`;
        } else if (evt.type === "tool_result") {
          const ok = evt.result?.ok;
          $("#thinking").innerHTML = ok
            ? `<span class="dots">сделала</span>`
            : `<span class="dots">не вышло: ${esc(evt.result?.reason || "")}</span>`;
        } else if (evt.type === "token") {
          // Текст приходит кусками: показываем его сразу, как она пишет.
          acc += evt.text || "";
          bubble.querySelector("div").textContent = acc;
        } else if (evt.type === "thought") {
          // Её мысль перед ответом: видна сразу, не дожидаясь реплики.
          $("#thinking").innerHTML = `<span class="dots">подумала: ${esc(evt.thought?.thought || "")}</span>`;
        } else if (evt.type === "done") {
          acc = evt.text || acc;
          bubble.querySelector("div").innerHTML = esc(acc);
          if (evt.emotion) bubble.dataset.emotion = JSON.stringify(evt.emotion);
          const note = [
            evt.emotion?.label || "",
            `${Math.round((evt.emotion?.intensity || 0) * 100)}%`,
            evt.model ? `через ${evt.model}` : "",
          ]
            .filter(Boolean)
            .join(" · ");
          bubble.querySelector("div").insertAdjacentHTML(
            "afterend",
            `<div class="meta-line">${esc(note)}</div>`,
          );
        } else if (evt.type === "error") {
          acc = evt.reason || "ошибка";
          bubble.querySelector("div").textContent = acc;
        }
      }
    }
  } catch (err) {
    bubble.querySelector("div").textContent = `ошибка связи: ${err}`;
  } finally {
    $("#thinking").classList.add("hidden");
    refreshAll();
  }
});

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
let factItems = [];
// Открытый редактор: null — форма закрыта, иначе id правимого факта.
let factEditId = null;

function factById(id) {
  return factItems.find((f) => Number(f.id) === Number(id)) || null;
}

// Форма правки: текст, важность (в процентах, так привычнее) и закрепление.
function factEditForm(fact) {
  const percent = Math.round(Number(fact.importance || 0) * 100);
  return (
    `<tr class="fact-edit-row"><td colspan="4"><div class="fact-edit">` +
    `<textarea data-fact-text rows="2" placeholder="текст факта">${esc(fact.text || "")}</textarea>` +
    `<div class="fact-edit-controls">` +
    `<label>важность <input type="number" min="0" max="100" step="5" data-fact-importance value="${percent}" /></label>` +
    `<label class="fact-edit-pin"><input type="checkbox" data-fact-pinned ${fact.pinned ? "checked" : ""} /> закрепить</label>` +
    `<button data-fact-save="${esc(fact.id)}">сохранить</button>` +
    `<button data-fact-cancel="${esc(fact.id)}">отмена</button>` +
    `</div></div></td></tr>`
  );
}

// Форма ставится строкой под тем фактом, который правят: так таблица не
// рассыпается и видно, что именно редактируется.
function renderFactEditor() {
  if (!factEditId) return;
  const fact = factById(factEditId);
  const button = $(`[data-edit="${factEditId}"]`);
  const row = button ? button.closest("tr") : null;
  if (!fact || !row) {
    factEditId = null;
    return;
  }
  if (row.nextElementSibling && row.nextElementSibling.classList.contains("fact-edit-row")) return;
  row.insertAdjacentHTML("afterend", factEditForm(fact));
  const area = row.nextElementSibling.querySelector("[data-fact-text]");
  if (area) area.focus();
}

function imageMemoryCard(images) {
  if (!images || !images.length) return '<span class="pill">пока пусто</span>';
  return (
    '<div class="image-grid">' +
    images
      .map((img) => {
        const src = attachmentSrc(img.path, img.sha256 || img.last_seen_ts);
        const tags = (img.tags || []).slice(0, 8).map((tag) => `<span>${esc(tag)}</span>`).join("");
        return `<div class="image-card">
          ${src ? `<a href="${src}" target="_blank" rel="noopener"><img class="image-thumb" src="${src}" alt="${esc(img.description || "картинка")}" loading="lazy" /></a>` : '<div class="image-missing">нет файла</div>'}
          <div class="image-copy"><b>#${esc(img.id)}</b> ${esc(img.description || "без описания")}</div>
          <div class="image-meta">важность ${Math.round((img.importance || 0) * 100)}% · ${esc(img.seen || "")}${img.pinned ? " · 📌" : ""}${(img.links || []).length ? ` · связей ${img.links.length}` : ""}</div>
          ${tags ? `<div class="image-tags">${tags}</div>` : ""}
          <div class="image-actions">
            <button data-image-pin="${esc(img.id)}" data-pinned="${img.pinned ? 1 : 0}" title="${img.pinned ? "снять закрепление" : "закрепить: всегда перед глазами"}">📌</button>
            <button data-image-forget="${esc(img.id)}" title="забыть: убрать из памяти, файл — в мусорку">✕</button>
          </div>
        </div>`;
      })
      .join("") +
    "</div>"
  );
}

async function refreshMemory(query) {
  const data = await api.get(`/api/memory${query ? `?q=${encodeURIComponent(query)}` : ""}`);
  factItems = data.facts || [];
  const cols = [
    { label: "факт", key: "text" },
    { label: "кто", get: (r) => SUBJECT_WORDS[r.subject] || r.subject },
    { label: "важн.", get: (r) => r.importance },
    {
      label: "",
      raw: true,
      get: (r) =>
        `<span class="fact-actions">` +
        `<button data-evidence="${r.id}" title="показать, на чём этот факт стоит: его слова и наблюдения">?</button>` +
        `<button data-edit="${r.id}" title="править факт руками: текст, важность, закрепление">✎</button>` +
        `<button data-pin="${r.id}" data-pinned="${r.pinned ? 1 : 0}" title="${r.pinned ? "снять закрепление: факт больше не всегда перед глазами" : "закрепить: факт всегда перед глазами"}">📌</button>` +
        `<button data-del="${r.id}" title="перекрыть: факт останется в базе, но уйдёт из памяти">✕</button>` +
        `<button data-purge="${r.id}" title="удалить насовсем: стереть из базы и из памяти">🗑</button>` +
        `</span>`,
    },
  ];
  $("#facts").innerHTML = TIERS.map((tier) => {
    const rows = factItems.filter((f) => f.tier === tier.key);
    return (
      `<h4 class="tier-title">${esc(tier.title)} <span class="tier-count">${rows.length}</span></h4>` +
      `<div class="tier-hint">${esc(tier.hint)}</div>` +
      table(rows, cols)
    );
  }).join("");
  // Открытый редактор возвращается после автообновления: вкладка памяти
  // перерисовывается каждые четыре секунды, и без этого правка исчезала бы
  // из-под курсора.
  renderFactEditor();
  // Открытые свидетельства не прячем при автообновлении: иначе карточка
  // исчезает через четыре секунды, и кнопка «?» выглядит нерабочей.
  $("#profile").innerHTML = data.profile && Object.keys(data.profile).length ? kvTable(data.profile) : '<span class="pill">пусто</span>';
  $("#recent").innerHTML = table(data.recent.slice().reverse(), [
    { label: "когда", get: (r) => localTime(r.ts, true) },
    { label: "где", get: (r) => CHANNEL_WORDS[r.channel] || r.channel },
    { label: "роль", key: "role" },
    { label: "текст", key: "text" },
  ]);
  $("#image-memory").innerHTML = imageMemoryCard(data.images);
  $$("[data-image-pin]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const pinned = btn.dataset.pinned !== "1";
      await api.post(`/api/images/${btn.dataset.imagePin}/importance`, { pinned });
      refreshMemory($("#memory-query").value.trim());
    }),
  );
  $$("[data-image-forget]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      if (!confirm("Забыть картинку? Из памяти она уйдёт, файл — в мусорку.")) return;
      await api.del(`/api/images/${btn.dataset.imageForget}`);
      refreshMemory($("#memory-query").value.trim());
    }),
  );
  if (query) {
    $("#found").innerHTML = table(data.found, [
      { label: "тип", get: (r) => KIND_WORDS[r.kind] || r.kind },
      { label: "вес", key: "score" },
      { label: "текст", key: "text" },
    ]);
  }
  $$("[data-evidence]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const box = $("#fact-evidence");
      // Карточка свидетельств живёт ниже длинной таблицы. Без прокрутки
      // кажется, что кнопка «?» ничего не сделала.
      box.hidden = false;
      box.innerHTML = '<span class="pill">собираю свидетельства…</span>';
      // Без smooth: в фоновой вкладке браузер может вообще не прокрутить,
      // и кнопка снова выглядит нерабочей.
      box.scrollIntoView({ block: "center" });
      try {
        const data = await api.get(`/api/facts/${btn.dataset.evidence}/evidence`);
        if (!data.ok) {
          box.innerHTML = `<span class="pill">${esc(data.error || "не нашлось")}</span>`;
          return;
        }
        const quotes = (data.quotes || [])
          .map((q) => `<div class="ev-quote">[${esc(localTime(q.ts, true))}] ${esc(q.text)}</div>`)
          .join("");
        const obs = (data.observations || [])
          .map((o) => `<div class="ev-obs">[${esc(localTime(o.ts, true))}] ${esc(o.text)}</div>`)
          .join("");
        const hers = (data.her_words || [])
          .map((h) => `<div class="ev-her">[${esc(localTime(h.ts, true))}] ${esc(h.text)}</div>`)
          .join("");
        box.innerHTML =
          `<div class="ev-head"><h4>${data.grounded ? "Стоит на его словах и наблюдениях" : "Только на её словах"}</h4>` +
          `<button id="evidence-close" title="скрыть свидетельства">✕</button></div>` +
          (quotes ? `<div class="ev-block"><b>Его слова</b>${quotes}</div>` : "") +
          (obs ? `<div class="ev-block"><b>Наблюдения</b>${obs}</div>` : "") +
          (hers ? `<div class="ev-block"><b>Её слова (слабое свидетельство)</b>${hers}</div>` : "") +
          (!quotes && !obs && !hers ? '<span class="pill">свидетельств нет</span>' : "");
        $("#evidence-close").addEventListener("click", () => {
          box.hidden = true;
          box.innerHTML = "";
        });
      } catch (err) {
        box.innerHTML = `<span class="pill">не удалось собрать свидетельства: ${esc(err.message || err)}</span>`;
      }
      box.scrollIntoView({ block: "center" });
    }),
  );
  $$("[data-pin]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const value = btn.dataset.pinned === "1" ? false : true;
      await api.post(`/api/facts/${btn.dataset.pin}/pin`, { pinned: value });
      refreshMemory();
    }),
  );
  // Правка факта: форма открывается прямо в таблице и переживает
  // автообновление вкладки.
  $$("[data-edit]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const id = Number(btn.dataset.edit);
      factEditId = factEditId === id ? null : id;
      refreshMemory($("#memory-query").value.trim());
    }),
  );
  $$("[data-fact-cancel]").forEach((btn) =>
    btn.addEventListener("click", () => {
      factEditId = null;
      refreshMemory($("#memory-query").value.trim());
    }),
  );
  $$("[data-fact-save]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const form = btn.closest(".fact-edit");
      if (!form) return;
      const area = form.querySelector("[data-fact-text]");
      const importance = form.querySelector("[data-fact-importance]");
      const pinned = form.querySelector("[data-fact-pinned]");
      const text = area ? area.value.trim() : "";
      if (!text) {
        area && area.focus();
        setStatus("факт не может быть пустым", true);
        return;
      }
      btn.disabled = true;
      const res = await api.patch(`/api/facts/${btn.dataset.factSave}`, {
        text,
        importance: importance ? Math.max(0, Math.min(100, Number(importance.value))) / 100 : undefined,
        pinned: pinned ? pinned.checked : undefined,
      });
      btn.disabled = false;
      if (!res.ok) {
        setStatus(res.error || "не получилось исправить факт", true);
        return;
      }
      factEditId = null;
      setStatus("факт исправлен", false);
      refreshMemory($("#memory-query").value.trim());
    }),
  );
  $$("[data-del]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api.del(`/api/facts/${btn.dataset.del}`);
      refreshMemory();
    }),
  );
  $$("[data-purge]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      if (!confirm("Удалить факт насовсем? Он исчезнет из базы и из памяти.")) return;
      await api.del(`/api/facts/${btn.dataset.purge}/purge`);
      refreshMemory();
    }),
  );
}

let imageOffset = 0;
let imageLimit = 60;

// Образы и картинки обновляются вместе: выбор образа в карточке картинки
// должен знать, какие образы уже есть.
async function refreshImagesTab() {
  await refreshProfiles();
  await refreshImages($("#image-query").value.trim());
}

async function refreshImages(query) {
  const pinned = $("#image-pinned-filter").value;
  const importance = $("#image-importance-filter").value;
  const params = new URLSearchParams();
  if (query) params.set("q", query);
  if (pinned) params.set("pinned", pinned);
  if (importance) params.set("min_importance", importance);
  params.set("limit", imageLimit);
  params.set("offset", imageOffset);
  const qs = params.toString() ? `?${params.toString()}` : "";
  const data = await api.get(`/api/images${qs}`);
  const images = data.images || [];
  const total = data.total || 0;
  $("#image-count").textContent = total
    ? total + " картинок"
    : "картинок нет";
  const shown = Math.min(imageLimit, Math.max(0, total - imageOffset));
  const hasPrev = imageOffset > 0;
  const hasNext = imageOffset + imageLimit < total;
  $("#image-pagination").innerHTML = [
    hasPrev ? `<button id="image-prev">‹ назад</button>` : "",
    `показано ${imageOffset + 1}–${imageOffset + shown} из ${total}`,
    hasNext ? `<button id="image-next">вперёд ›</button>` : "",
  ].join(" ");
  $("#image-grid").innerHTML = images.length
    ? images.map(renderImageCard).join("")
    : '<span class="pill">картинок пока нет</span>';
  $$("[data-image-pin]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pinnedNew = btn.dataset.pinned !== "1";
      await api.post(`/api/images/${btn.dataset.imagePin}/importance`, { pinned: pinnedNew });
      refreshImages($("#image-query").value.trim());
    });
  });
  $$("[data-image-forget]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("Забыть картинку? Из памяти она уйдёт, файл — в мусорку.")) return;
      await api.del(`/api/images/${btn.dataset.imageForget}`);
      refreshImages($("#image-query").value.trim());
    });
  });
  // Пагинация.
  const prevBtn = $("#image-prev");
  const nextBtn = $("#image-next");
  if (prevBtn) {
    prevBtn.disabled = !hasPrev;
    prevBtn.addEventListener("click", () => {
      imageOffset = Math.max(0, imageOffset - imageLimit);
      refreshImages($("#image-query").value.trim());
    });
  }
  if (nextBtn) {
    nextBtn.disabled = !hasNext;
    nextBtn.addEventListener("click", () => {
      imageOffset += imageLimit;
      refreshImages($("#image-query").value.trim());
    });
  }
  // Образы: добавить картинку в выбранный образ и проверить, чей это образ.
  $$("[data-image-profile-add]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const card = btn.closest(".image-card");
      const select = card ? card.querySelector("[data-profile-pick]") : null;
      const profileId = select ? Number(select.value) : 0;
      if (!profileId) {
        profileStatus("выбери образ — без него добавлять некуда", true);
        return;
      }
      btn.disabled = true;
      const res = await api.post(`/api/profiles/${profileId}/references`, {
        image_id: Number(btn.dataset.imageProfileAdd),
      });
      btn.disabled = false;
      if (!res.ok) {
        profileStatus(res.error || "не получилось добавить", true);
        return;
      }
      const picked = profileItems.find((item) => Number(item.id) === profileId);
      profileStatus(
        `картинка #${btn.dataset.imageProfileAdd} — в образ «${picked ? picked.display_name : profileId}»`,
      );
      await refreshProfiles();
    }),
  );
  $$("[data-image-profile-check]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      const res = await api.post("/api/profiles/check", {
        image_id: Number(btn.dataset.imageProfileCheck),
      });
      btn.disabled = false;
      if (!res.ok) {
        profileStatus(res.error || res.reason || "не получилось проверить", true);
        return;
      }
      if (!res.profile_name) {
        profileStatus("образов нет — не с чем сравнивать", true);
        return;
      }
      const verdict = res.matched ? "похоже" : "не похоже";
      const other = res.other_score === null || res.other_score === undefined ? "—" : res.other_score;
      profileStatus(
        `#${res.image_id}: ${verdict} на «${res.profile_name}» · к образу ${res.score} · к остальным ${other}`,
      );
    }),
  );
}

function renderImageCard(img) {
  const src = img.exists === false ? "" : attachmentSrc(img.path, img.sha256 || img.last_seen_ts);
  const tags = (img.tags || []).slice(0, 8).map((tag) => `<span>${esc(tag)}</span>`).join("");
  const links = img.links || [];
  const knowledgeLink = links.find((l) => l.kind === "knowledge");
  const linkText = knowledgeLink ? `в записи #${knowledgeLink.target_id}` : "";
  // Образ, в который картинка уже положилась: он и подставляется в выбор,
  // а у остальных картинок остаётся пустой вариант.
  const profileLink = links.find((l) => l.kind === "profile");
  const profile = profileLink
    ? profileItems.find((item) => Number(item.id) === Number(profileLink.target_id))
    : null;
  const profileText = profile
    ? ` · образ: ${profile.display_name || profile.name}`
    : "";

  return (
    `<div class="image-card">` +
    (src
      ? `<a href="${src}" target="_blank" rel="noopener"><img class="image-thumb" src="${src}" alt="${esc(img.description || "картинка")}" loading="lazy" /></a>`
      : '<div class="image-missing">нет файла</div>') +
    `<div class="image-copy"><b>#${esc(img.id)}</b> ${esc(img.description || "без описания")}</div>` +
    `<div class="image-meta">важность ${Math.round((img.importance || 0) * 100)}% · ${esc(img.seen || "")}${img.pinned ? " · 📌" : ""}${links.length ? ` · связей ${links.length}` : ""}${linkText ? ` · ${esc(linkText)}` : ""}${esc(profileText)}</div>` +
    (tags ? `<div class="image-tags">${tags}</div>` : "") +
    `<div class="image-actions">` +
    `<button data-image-pin="${esc(img.id)}" data-pinned="${img.pinned ? 1 : 0}" title="${img.pinned ? "снять закрепление" : "закрепить: всегда перед глазами"}">📌</button>` +
    `<button data-image-forget="${esc(img.id)}" title="забыть: убрать из памяти, файл — в мусорку">✕</button>` +
    `<select class="profile-pick" data-profile-pick="${esc(img.id)}" title="в какой образ добавить">${profileOptions(profileLink ? profileLink.target_id : 0)}</select>` +
    `<button data-image-profile-add="${esc(img.id)}" title="добавить в выбранный образ">◈</button>` +
    `<button data-image-profile-check="${esc(img.id)}" title="проверить, чей это образ">?</button>` +
    `</div></div>`
  );
}

/* --- образы ---------------------------------------------------------------- */

// Образы нужны в двух местах: свой блок наверху и выбор в карточке картинки.
// Поэтому держим их в одной переменной, а не перезапрашиваем отдельно.
let profileItems = [];
// Какой образ открыт в карточке справа. Ноль — пока никто не выбран.
let selectedProfileId = 0;

// Поиск в панели изображений: одна строка ищет и по образам, и по галерее.
function imagesQuery() {
  const el = $("#image-query");
  return el ? el.value.trim().toLowerCase() : "";
}

// Подходит ли образ под запрос: по имени, заметке и виду.
function profileMatches(profile, query) {
  if (!query) return true;
  const name = String(profile.display_name || profile.name || "").toLowerCase();
  const note = String(profile.note || "").toLowerCase();
  const kind = String(profile.kind_name || profile.kind || "").toLowerCase();
  return name.includes(query) || note.includes(query) || kind.includes(query);
}

// Пустой вариант обязателен: без него браузер выбирал первый образ сам, и
// у каждой картинки светилось «2B (персонаж)» — будто система решила, что
// всё на свете это 2B. На деле это был просто выбор «куда добавить».
function profileOptions(selectedId = 0) {
  const chosen = Number(selectedId || 0);
  const none = `<option value=""${chosen ? "" : " selected"}>— без образа —</option>`;
  if (!profileItems.length) return `${none}<option value="" disabled>образов пока нет</option>`;
  return (
    none +
    profileItems
      .map((profile) => {
        const id = Number(profile.id);
        const mark = id === chosen ? " selected" : "";
        return (
          `<option value="${esc(profile.id)}"${mark}>${esc(profile.display_name || profile.name)}` +
          ` (${esc(profile.kind_name || profile.kind || "персонаж")})</option>`
        );
      })
      .join("")
  );
}

function profileIdByName(name) {
  const found = profileItems.find(
    (profile) =>
      String(profile.name || "").trim().toLowerCase() === String(name).trim().toLowerCase(),
  );
  return found ? Number(found.id) : 0;
}

async function refreshProfiles() {
  const data = await api.get("/api/profiles");
  profileItems = data.items || [];
  // Выбранный образ мог исчезнуть (удалили) — тогда карточку показывать нечего.
  if (
    selectedProfileId &&
    !profileItems.some((item) => Number(item.id) === selectedProfileId)
  ) {
    selectedProfileId = 0;
  }
  renderProfiles();
}

// Список образов слева: короткие строки, а не карточки во всю ширину.
// Детали (заметка, палитра, опоры) живут в карточке справа — по клику.
function renderProfiles() {
  const list = $("#profile-list");
  if (!list) return;
  const query = imagesQuery();
  const items = profileItems.filter((item) => profileMatches(item, query));
  const counter = $("#profile-count");
  if (counter) {
    counter.textContent = profileItems.length
      ? items.length === profileItems.length
        ? String(profileItems.length)
        : `${items.length} из ${profileItems.length}`
      : "—";
  }
  list.innerHTML = items.length
    ? items.map(renderProfileItem).join("")
    : `<span class="meta-line">${
        profileItems.length ? "под этот запрос образов нет" : "образов пока нет"
      }</span>`;
  $$("[data-profile-open]").forEach((btn) =>
    btn.addEventListener("click", () => {
      selectedProfileId = Number(btn.dataset.profileOpen);
      renderProfiles();
    }),
  );
  renderProfileDetail();
}

function renderProfileItem(profile) {
  const id = Number(profile.id);
  const refs = profile.references || [];
  const active = id === selectedProfileId ? " active" : "";
  return (
    `<button class="profile-item${active}" data-profile-open="${esc(profile.id)}">` +
    `<span class="profile-item-name">${esc(profile.display_name || profile.name)}</span>` +
    `<span class="pill">${esc(profile.kind_name || profile.kind || "персонаж")}</span>` +
    `<span class="pill">${refs.length} опор</span>` +
    `</button>`
  );
}

// Карточка выбранного образа: описание, заметка, палитра и опорные картинки.
function renderProfileDetail() {
  const box = $("#profile-detail");
  if (!box) return;
  const profile = profileItems.find((item) => Number(item.id) === selectedProfileId);
  if (!profile) {
    box.innerHTML =
      '<span class="meta-line">Выбери образ слева — здесь его описание, заметка и опорные картинки.</span>';
    return;
  }
  box.innerHTML = renderProfileCard(profile);
  bindProfileCardActions();
}

// Действия карточки образа: удалить, убрать опору, переименовать.
function bindProfileCardActions() {
  $$("[data-profile-delete]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      if (!confirm("Удалить образ? Опорные картинки останутся в памяти.")) return;
      await api.del(`/api/profiles/${btn.dataset.profileDelete}`);
      selectedProfileId = 0;
      await refreshProfiles();
      await refreshImages(imagesQuery());
    }),
  );
  $$("[data-profile-ref-del]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api.del(
        `/api/profiles/${btn.dataset.profileRefDel}/references/${btn.dataset.imageId}`,
      );
      await refreshProfiles();
      await refreshImages(imagesQuery());
    }),
  );
  $$("[data-profile-rename]").forEach((btn) =>
    btn.addEventListener("click", () => {
      // Форма живёт в самой карточке: системные prompt() здесь и не работали
      // как надо — окно вылезало поверх панели, а кнопка выглядела мёртвой.
      const card = btn.closest(".profile-card");
      const form = card ? card.querySelector("[data-profile-edit]") : null;
      if (!form) return;
      const hidden = form.classList.toggle("hidden");
      btn.textContent = hidden ? "✎" : "✕";
      if (!hidden) {
        const input = form.querySelector("[data-profile-name]");
        if (input) input.focus();
      }
    }),
  );
  $$("[data-profile-cancel]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const form = btn.closest("[data-profile-edit]");
      if (form) form.classList.add("hidden");
    }),
  );
  $$("[data-profile-save]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const form = btn.closest("[data-profile-edit]");
      if (!form) return;
      const nameInput = form.querySelector("[data-profile-name]");
      const kindInput = form.querySelector("[data-profile-kind]");
      btn.disabled = true;
      const res = await api.patch(`/api/profiles/${btn.dataset.profileSave}`, {
        name: nameInput ? nameInput.value : "",
        kind: kindInput ? kindInput.value : "person",
      });
      btn.disabled = false;
      if (!res.ok) {
        profileStatus(res.error || "не получилось переименовать", true);
        return;
      }
      // Сервер отдаёт обновлённый образ в profile: display_name есть и у
      // безымянного образа («без имени»), поэтому берём то, что он прислал.
      const shown = res.profile?.display_name || res.profile?.name || (nameInput ? nameInput.value : "");
      profileStatus(`образ теперь «${shown}»`);
      await refreshProfiles();
    }),
  );
}

// Виды образа: те же четыре, что и на сервере.
const PROFILE_KINDS = [
  ["person", "персонаж"],
  ["place", "локация"],
  ["style", "стиль"],
  ["thing", "предмет"],
];

function profileKindOptions(selected) {
  const current = String(selected || "person");
  return PROFILE_KINDS.map(
    ([key, title]) =>
      `<option value="${key}"${key === current ? " selected" : ""}>${title}</option>`,
  ).join("");
}

function renderProfileCard(profile) {
  const refs = profile.references || [];
  const thumbs = refs
    .map((ref) => {
      const src = ref.exists === false ? "" : attachmentSrc(ref.path, ref.sha256);
      return (
        `<span class="profile-ref" title="${esc(ref.description || "опорная картинка")}">` +
        (src
          ? `<img src="${src}" alt="" loading="lazy" />`
          : '<span class="profile-ref-missing">нет файла</span>') +
        `<button data-profile-ref-del="${esc(profile.id)}" data-image-id="${esc(ref.image_id)}" title="убрать из образа">✕</button>` +
        `</span>`
      );
    })
    .join("");
  const kind = profile.kind || "person";
  const kindName = profile.kind_name || kind;
  const palette = profile.palette ? `<span class="pill">гамма: ${esc(profile.palette)}</span>` : "";
  return (
    `<div class="profile-card">` +
    `<div class="profile-head"><b>${esc(profile.display_name || profile.name)}</b>` +
    `<span class="pill">${esc(kindName)}</span>` +
    `<span class="pill">${refs.length} опор</span>` +
    palette +
    `<button data-profile-rename="${esc(profile.id)}" title="переименовать или сменить вид">✎</button>` +
    `<button data-profile-delete="${esc(profile.id)}" title="удалить образ">✕</button></div>` +
    (profile.note ? `<div class="meta-line">${esc(profile.note)}</div>` : "") +
    `<div class="profile-refs">${thumbs || '<span class="meta-line">опор пока нет</span>'}</div>` +
    `<div class="profile-edit hidden" data-profile-edit="${esc(profile.id)}">` +
    `<input data-profile-name value="${esc(profile.name || "")}" placeholder="имя образа (пусто — безымянный)" />` +
    `<select data-profile-kind title="вид образа">${profileKindOptions(kind)}</select>` +
    `<button data-profile-save="${esc(profile.id)}">сохранить</button>` +
    `<button data-profile-cancel="${esc(profile.id)}">отмена</button>` +
    `</div>` +
    `</div>`
  );
}

function profileStatus(text, isError) {
  const el = $("#profile-status");
  if (!el) return;
  el.textContent = text;
  el.className = isError ? "meta-line warn" : "meta-line";
}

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
let knowledgeOffset = 0;
let knowledgeLimit = 30;

async function refreshKnowledge(query) {
  const source = $("#knowledge-source-filter").value;
  const confidence = $("#knowledge-confidence-filter").value;
  const params = new URLSearchParams();
  if (query) params.set("q", query);
  if (source) params.set("source", source);
  if (confidence) params.set("min_confidence", confidence);
  params.set("limit", knowledgeLimit);
  params.set("offset", knowledgeOffset);
  const qs = params.toString() ? `?${params.toString()}` : "";
  const data = await api.get(`/api/knowledge${qs}`);
  const tabs = (data.categories || []).map(
    (c) =>
      `<div class="kv-row"><span>${esc(c.path)}</span><span class="pill">${esc(c.records)}</span></div>`,
  );
  $("#knowledge-tabs").innerHTML = tabs.length
    ? tabs.join("")
    : '<span class="pill">вкладок пока нет</span>';
  const recordsContainer = $("#knowledge-records");
  const scrollBefore = recordsContainer.scrollTop;
  recordsContainer.innerHTML = table(data.records || [], [
    {
      label: "кадр",
      raw: true,
      get: (r) => {
        const shots = r.images || [];
        if (!shots.length) return "";
        return shots
          .slice(0, 2)
          .map((img) => {
            const src = attachmentSrc(img.path, img.sha256 || img.last_seen_ts);
            return src
              ? `<a href="${src}" target="_blank" rel="noopener"><img class="knowledge-thumb" src="${src}" alt="${esc(img.description || "кадр")}" loading="lazy" /></a>`
              : "";
          })
          .join("");
      },
    },
    { label: "вкладка", get: (r) => r.category_path || "—" },
    { label: "заголовок", raw: true, get: (r) => {
        const imgs = r.images || [];
        const hasImg = imgs.length ? " 📷" : "";
        return `<span data-knowledge-open="${esc(r.id)}" style="cursor:pointer;color:var(--accent);text-decoration:underline;">${esc(r.title)}${hasImg}</span>`;
      } },
    { label: "запись", key: "text" },
    { label: "откуда", key: "source" },
    { label: "когда", get: (r) => localTime(r.ts, true) },
    {
      label: "",
      raw: true,
      get: (r) =>
        `<button data-knowledge-del="${r.id}" title="удалить запись из базы знаний насовсем">🗑</button>`,
    },
  ]);
  // Восстановить позицию скролла после перерисовки таблицы, иначе поиск
  // или пагинация выбрасывают пользователя в начало списка.
  recordsContainer.scrollTop = scrollBefore;
  // Пагинация: показано X из Y, кнопки назад/вперёд.
  const total = data.total || 0;
  const shown = Math.min(knowledgeLimit, Math.max(0, total - knowledgeOffset));
  const hasPrev = knowledgeOffset > 0;
  const hasNext = knowledgeOffset + knowledgeLimit < total;
  $("#knowledge-pagination").innerHTML = [
    hasPrev ? `<button id="knowledge-prev">‹ назад</button>` : "",
    `показано ${knowledgeOffset + 1}–${knowledgeOffset + shown} из ${total}`,
    hasNext ? `<button id="knowledge-next">вперёд ›</button>` : "",
  ].join(" ");
  // Удаление по кнопке: запись уходит из базы, значит и из мыслей — она эту
  // заметку больше не прочитает.
  $$("[data-knowledge-del]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      if (!confirm("Удалить эту запись из знаний насовсем? Она больше не всплывёт.")) return;
      btn.disabled = true;
      try {
        await api.del(`/api/knowledge/${btn.dataset.knowledgeDel}`);
      } finally {
        btn.disabled = false;
      }
      knowledgeOffset = 0;
      refreshKnowledge($("#knowledge-query").value.trim());
    }),
  );
  // Пагинация: назад/вперёд.
  const prevBtn = $("#knowledge-prev");
  const nextBtn = $("#knowledge-next");
  if (prevBtn) {
    prevBtn.disabled = !hasPrev;
    prevBtn.addEventListener("click", () => {
      knowledgeOffset = Math.max(0, knowledgeOffset - knowledgeLimit);
      refreshKnowledge($("#knowledge-query").value.trim());
    });
  }
  if (nextBtn) {
    nextBtn.disabled = !hasNext;
    nextBtn.addEventListener("click", () => {
      knowledgeOffset += knowledgeLimit;
      refreshKnowledge($("#knowledge-query").value.trim());
    });
  }
  // Открытие записи по клику на заголовок (переподписываем после перерисовки).
  $$("[data-knowledge-open]").forEach((btn) =>
    btn.addEventListener("click", () => openKnowledgeRecord(btn.dataset.knowledgeOpen)),
  );
}

async function openKnowledgeRecord(recordId) {
  const data = await api.get(`/api/knowledge/${recordId}`);
  if (!data.ok) {
    setStatus(data.error || "не удалось открыть запись", true);
    return;
  }
  const r = data.record;
  const modal = $("#knowledge-modal");
  $("#knowledge-modal-title").textContent = r.title || "Без названия";
  $("#knowledge-modal-category").textContent = r.category_path || "—";
  $("#knowledge-modal-source").textContent = r.source || "—";
  $("#knowledge-modal-time").textContent = localTime(r.ts, true);
  $("#knowledge-modal-text").textContent = r.text || "";

  const images = r.images || [];
  const grid = $("#knowledge-modal-images");
  if (images.length) {
    grid.innerHTML = images.map(img => {
      const src = attachmentSrc(img.path, img.sha256 || img.last_seen_ts);
      return src
        ? `<div class="knowledge-modal-image"><a href="${src}" target="_blank" rel="noopener"><img class="image-thumb" src="${src}" alt="${esc(img.description || "картинка")}" loading="lazy" /></a><div class="image-copy">${esc(img.description || "без описания")}</div></div>`
        : `<div class="image-missing">нет файла</div>`;
    }).join("");
  } else {
    grid.innerHTML = '<span class="pill">у этой записи нет картинок</span>';
  }

  const showBtn = $("#knowledge-modal-show-her");
  const delBtn = $("#knowledge-modal-delete");
  const newShow = showBtn.cloneNode(true);
  showBtn.parentNode.replaceChild(newShow, showBtn);
  const newDel = delBtn.cloneNode(true);
  delBtn.parentNode.replaceChild(newDel, newDel);

  newShow.addEventListener("click", async () => {
    const img = images.find(i => i.path);
    if (!img) {
      setStatus("у этой записи нет картинки для показа", true);
      return;
    }
    modal.close();
    await switchToTab("chat");
    await showImageToHer(img.path, img.filename, img.description || "", r.title);
  });

  newDel.addEventListener("click", async () => {
    if (!confirm("Удалить эту запись из знаний насовсем? Она больше не всплывёт.")) return;
    try {
      await api.del(`/api/knowledge/${recordId}`);
    } finally {
      modal.close();
    }
    refreshKnowledge($("#knowledge-query").value.trim());
  });

  modal.showModal();
}

$("#knowledge-search").addEventListener("click", () => {
  knowledgeOffset = 0;
  refreshKnowledge($("#knowledge-query").value.trim());
});
$("#knowledge-all").addEventListener("click", () => {
  knowledgeOffset = 0;
  refreshKnowledge();
});
$("#knowledge-source-filter").addEventListener("change", () => {
  knowledgeOffset = 0;
  refreshKnowledge($("#knowledge-query").value.trim());
});
$("#knowledge-confidence-filter").addEventListener("change", () => {
  knowledgeOffset = 0;
  refreshKnowledge($("#knowledge-query").value.trim());
});

// Экспорт базы знаний в JSON.
$("#knowledge-export").addEventListener("click", async () => {
  try {
    const data = await api.get("/api/knowledge/export");
    if (!data.ok) {
      setStatus("экспорт не удался: " + (data.error || "неизвестная ошибка"), true);
      return;
    }
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `знания_${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    setStatus("база знаний экспортирована");
  } catch (err) {
    setStatus("ошибка экспорта: " + (err && err.message ? err.message : err), true);
  }
});

// Импорт базы знаний из JSON.
$("#knowledge-import").addEventListener("click", () => {
  $("#knowledge-import-file").click();
});
$("#knowledge-import-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const body = JSON.parse(text);
    const data = await api.post("/api/knowledge/import", body);
    if (!data.ok) {
      setStatus("импорт не удался: " + (data.error || "неизвестная ошибка"), true);
      return;
    }
    setStatus(
      `импорт завершён: добавлено ${data.imported}, обновлено ${data.updated}`,
    );
    knowledgeOffset = 0;
    refreshKnowledge($("#knowledge-query").value.trim());
  } catch (err) {
    setStatus(
      "ошибка импорта: " + (err && err.message ? err.message : err),
      true,
    );
  }
});

function switchToTab(tabName) {
  const btn = $$(".tab").find(b => b.dataset.tab === tabName);
  if (!btn) return;
  $$(".tab").forEach(b => b.classList.remove("active"));
  $$(".panel").forEach(p => p.classList.remove("active"));
  btn.classList.add("active");
  $(`#tab-${tabName}`).classList.add("active");
  refreshTab(tabName);
}

async function showImageToHer(path, filename, description, recordTitle) {
  const text = recordTitle ? `Посмотри на это: ${recordTitle}` : "Посмотри на это.";
  await api.post("/api/chat", {
    text,
    channel: "web",
    chat_id: "local",
    pictures: [{
      path,
      filename: filename || "",
      note: description ? `[картинка ${filename}: ${description}]` : `[картинка ${filename}]`,
      mark: `[картинка ${filename}]`,
      description: description || "",
    }],
  });
  refreshTab("chat");
}

$("#knowledge-search").addEventListener("click", () =>
  refreshKnowledge($("#knowledge-query").value.trim()),
);
$("#knowledge-all").addEventListener("click", () => refreshKnowledge());

// Открытие записи знаний по клику на заголовок.
$$("[data-knowledge-open]").forEach((btn) =>
  btn.addEventListener("click", () => openKnowledgeRecord(btn.dataset.knowledgeOpen)),
);

// Модалка записи знаний.
$("#knowledge-modal-close").addEventListener("click", () => {
  $("#knowledge-modal").close();
});
$("#knowledge-modal").addEventListener("click", (event) => {
  if (event.target === $("#knowledge-modal")) $("#knowledge-modal").close();
});

// Поиск и фильтры галереи. Запрос один и для образов, и для картинок:
// иначе пришлось бы искать дважды и в двух местах.
$("#image-search").addEventListener("click", () => {
  imageOffset = 0;
  refreshImagesTab();
});
$("#image-all").addEventListener("click", () => {
  imageOffset = 0;
  $("#image-query").value = "";
  refreshImagesTab();
});
$("#image-pinned-filter").addEventListener("change", () => {
  imageOffset = 0;
  refreshImages(imagesQuery());
});
$("#image-importance-filter").addEventListener("change", () => {
  imageOffset = 0;
  refreshImages(imagesQuery());
});
// Enter в строке поиска — то же, что кнопка «Найти».
$("#image-query").addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  event.preventDefault();
  imageOffset = 0;
  refreshImagesTab();
});

// Создание образа: имя, вид и заметка. Имя можно оставить пустым — образ будет
// безымянным, и имя можно дать позже (кнопка «✎» в карточке).
$("#profile-create").addEventListener("click", async () => {
  const name = $("#profile-name").value.trim();
  const note = $("#profile-note").value.trim();
  const kind = $("#profile-kind") ? $("#profile-kind").value : "person";
  const res = await api.post("/api/profiles", { name, note, kind });
  if (!res.ok) {
    profileStatus(res.error || "не получилось создать образ", true);
    return;
  }
  $("#profile-name").value = "";
  $("#profile-note").value = "";
  // Новый образ сразу открыт в карточке: иначе он появляется в списке
  // молча, и непонятно, куда класть его опорные картинки.
  selectedProfileId = Number(res.id || 0);
  profileStatus(
    `образ «${res.display_name || res.name}» создан — добавь в него картинки-опоры`,
  );
  await refreshProfiles();
  await refreshImages(imagesQuery());
});

// Кнопка перезапуска сервиса: запрашивает у сервера запуск нового процесса,
// текущий процесс при этом завершается — страница перезагрузится сама, когда
// новый сервис поднимет сокет.
$("#service-restart").addEventListener("click", async () => {
  const btn = $("#service-restart");
  btn.disabled = true;
  btn.textContent = "перезапуск…";
  try {
    await api.post("/api/service/restart", {});
    // Не ждём ответа: сервер умирает. Страница обновится, когда новый процесс
    // поднимет сокет (браузер покажет ошибку соединения, затем — новую страницу).
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "🔄";
    setStatus(`не удалось перезапустить: ${err && err.message ? err.message : err}`, true);
  }
});

// Кнопка выключения сервера: после остановки веб-панель недоступна до ручного
// запуска через start_service.ps1 / start_service.bat / start_service.vbs.
$("#service-stop").addEventListener("click", async () => {
  const btn = $("#service-stop");
  btn.disabled = true;
  btn.textContent = "выключаю…";
  try {
    const res = await api.post("/api/service/stop", {});
    if (res.ok) {
      setStatus("сервер выключен. Включить: запустите start_service.ps1 / .bat / .vbs", true);
    } else {
      setStatus("не удалось выключить: " + (res.error || "неизвестная ошибка"), true);
      btn.disabled = false;
      btn.textContent = "⏹";
    }
    // Не ждём ответа долго: процесс завершится, соединение обрвётся.
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "⏹";
    setStatus(`не удалось выключить сервер: ${err && err.message ? err.message : err}`, true);
  }
});

// Кнопки одиночного чата: «подумать» и «подумать, посмотрев на экран».
async function soloThink(look) {
  const btn = look ? $("#solo-look") : $("#solo-think");
  const status = $("#solo-status");
  btn.disabled = true;
  status.textContent = "думает…";
  try {
    const topic = $("#solo-topic").value.trim();
    const res = await api.post(
      `/api/solo/think?topic=${encodeURIComponent(topic)}&look=${look ? "true" : "false"}`,
      {},
    );
    status.textContent = res.ok ? "подумала" : res.reason || "не получилось";
    refreshSolo();
  } catch (err) {
    status.textContent = "не получилось";
  } finally {
    btn.disabled = false;
  }
}
$("#solo-think").addEventListener("click", () => soloThink(false));
$("#solo-look").addEventListener("click", () => soloThink(true));

$("#life-tick").addEventListener("click", async () => {
  const btn = $("#life-tick");
  btn.disabled = true;
  btn.textContent = "занята…";
  try {
    await api.post("/api/tick");
  } finally {
    btn.disabled = false;
    btn.textContent = "заняться делом сейчас";
    refreshLife();
    refreshActivity();
  }
});
$("#life-dream").addEventListener("click", async () => {
  await api.post("/api/dream");
  refreshLife();
});
$("#life-write").addEventListener("click", async () => {
  const btn = $("#life-write");
  btn.disabled = true;
  btn.textContent = "пишет…";
  try {
    const result = await api.post("/api/write-first");
    if (result.wrote) addMessage("her", result.text, `написала первой: ${result.reason}`);
    else $("#life-initiative").innerHTML += `<div class="meta-line">Молчит: ${esc(result.reason)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "написать первой сейчас";
    refreshLife();
  }
});

refreshAll();
schedulePoll();
// Вернулись на вкладку — сразу свежие данные, не дожидаясь следующего тика.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshAll();
});

// Разделятелей между колонками больше нет: панель идёт по высоте,
// блоки стоят друг под другом. Перетаскивать ширину нечего.

// Вкладка восстанавливается последней: к этому моменту все обработчики
// и REFRESHERS готовы, поэтому данные вкладки сразу подгрузятся.
restoreSavedTab();