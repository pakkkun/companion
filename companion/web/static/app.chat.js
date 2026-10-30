/* Чат: поток событий, история, беседы Discord и отправка картинок.
 *
 * Часть панели: app.chat.js
 */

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
