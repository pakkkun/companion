/* Память: факты, поиск по памяти и галерея картинок.
 *
 * Часть панели: app.memory.js
 */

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
