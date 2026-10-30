/* Общие мелочи панели: выбор элементов, экранирование, запросы к серверу.
 *
 * Часть панели: app.core.js
 */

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
