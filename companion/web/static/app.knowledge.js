/* База знаний: список записей, поиск и открытие записи.
 *
 * Часть панели: app.knowledge.js
 */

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
