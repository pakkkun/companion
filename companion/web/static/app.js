/* Вход панели: переключение вкладки, обработчики кнопок и первый запуск.
 *
 * Часть панели: app.js
 */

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
