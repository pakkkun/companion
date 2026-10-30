/* Вкладки панели: переключение, горячие клавиши, восстановление вида.
 *
 * Часть панели: app.tabs.js
 */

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
