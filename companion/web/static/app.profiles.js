/* Образы: список, карточка, создание и правка.
 *
 * Часть панели: app.profiles.js
 */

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
