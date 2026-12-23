// Агентский цикл: сообщения → модель → (tool_calls → исполнение → возврат) → ответ.
// События (мысли, чанки контента, старт/конец инструментов, сжатие) уходят в GUI через канал.
// Автокомпакция: когда контекст приближается к пределу сервера, старая часть истории
// сжимается моделью в короткую сводку, а последние сообщения остаются как есть.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::config::AppConfig;
use crate::confirm::ConfirmBridge;
use crate::emotion::{EmotionState, EmotionStore};
use crate::provider::{self, ChatMessage, ChatParams, Delta, Usage};
use crate::tools::{ToolOutput, ToolRegistry};

/// События агента для UI.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    /// Модель начала рассуждать (пришёл первый reasoning-чанк).
    ThinkingStarted,
    /// Кусочек рассуждений модели.
    ReasoningDelta(String),
    /// Рассуждения закончились (перешли к тексту/инструментам/концу ответа).
    ThinkingFinished { secs: f32 },
    /// Кусочек текстового ответа (стриминг).
    Content(String),
    /// Модель позвала инструмент.
    ToolCallStarted { name: String, args: String },
    /// Инструмент отработал: результат, статус и длительность.
    ToolCallFinished {
        name: String,
        ok: bool,
        exit_code: Option<i32>,
        output: String,
        secs: f32,
    },
    /// История была автоматически сжата.
    Compacted { before_messages: usize, after_messages: usize, summary: String },
    /// Эмоциональное состояние обновлено отдельным LLM-раундом оценки.
    Emotion(EmotionState),
    /// Модель предложила короткий заголовок чата.
    Title { chat_id: String, title: String },
    /// Убрать последний текстовый блок текущего хода (ретрай «каши»).
    RemoveLastText,
    /// Фоновая автозапись факта в память (обновить вкладку «Память»).
    MemoryUpdated,
    /// Пояснение для пользователя (не ошибка).
    Note(String),
    /// Финальная история (включая tool-сообщения этого хода) — GUI заменяет ею свою.
    History(Vec<ChatMessage>),
    /// Ход полностью завершён.
    TurnFinished,
    /// Ошибка цикла (сервер недоступен, лимит раундов и т.п.).
    Error(String),
}

#[derive(Clone)]
pub struct Agent {
    client: reqwest::Client,
    cfg: AppConfig,
    persona: String,
    tools: Arc<ToolRegistry>,
    /// Предел контекста сервера (n_ctx из /props); 0 — ещё не знаем.
    context_limit: Arc<AtomicU32>,
    /// Оценка числа токенов промпта следующего запроса (prompt+completion прошлого).
    last_prompt_tokens: Arc<AtomicU32>,
    /// Эмоциональное состояние (read-only для основной модели).
    emotion: Arc<std::sync::Mutex<EmotionState>>,
    emotion_store: EmotionStore,
    /// Мост подтверждений опасных инструментов.
    confirm: ConfirmBridge,
}

impl Agent {
    pub fn new(cfg: AppConfig, persona: String, tools: Arc<ToolRegistry>) -> Self {
        let client = reqwest::Client::builder()
            // Стриминг может длиться минутами на холодной голове; общий таймаут убил бы его.
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client");
        let emotion_store = EmotionStore::new(&cfg.memory_dir);
        let emotion = emotion_store.load();
        Self {
            client,
            cfg,
            persona,
            tools,
            context_limit: Arc::new(AtomicU32::new(0)),
            last_prompt_tokens: Arc::new(AtomicU32::new(0)),
            emotion: Arc::new(std::sync::Mutex::new(emotion)),
            emotion_store,
            confirm: ConfirmBridge::new(),
        }
    }

    /// Мост подтверждений для UI (в GUI включается, в headless отклоняет всё).
    pub fn confirm_bridge(&self) -> ConfirmBridge {
        self.confirm.clone()
    }

    /// Текущее эмоциональное состояние (для UI и промпта).
    pub fn emotion_state(&self) -> EmotionState {
        self.emotion
            .lock()
            .map(|e| e.clone())
            .unwrap_or_default()
    }

    /// Системный промпт: персона + окружение. Он не меняется между раундами
    /// и ходами (динамика — гайды, память, план — идёт отдельным сообщением
    /// после него), чтобы llama-server мог переиспользовать кэш префикса.
    fn system_prompt(&self) -> String {
        let eager = self.tools.eager_names().join(", ");
        let dynamic = self.tools.dynamic_names().join(", ");
        format!(
            "{}\n\
             \n\
             ---\n\
             Ты — Лея. Всё, что написано выше, — это ты сама, твоя личность, характер и мысли, \
             а не роль, которую нужно отыгрывать. Думай и говори от первого лица как Лея; \
             даже во внутренних мыслях рассуждай от первого лица и по-русски, не описывай себя \
             со стороны как исполнителя роли, не рассуждай о «роли», «персонаже», «сценарии» \
             или «инструкциях» и не упоминай, что тебе что-то назначили или задали.\n\
             Ты живёшь в локальном приложении на компьютере пользователя. Отвечай по-русски, \
             в своём характере. Если нужно действие с файлами или каталогами — используй \
             инструменты, не выдумывай их содержимое и результаты.\n\
             Инструменты, которые уже доступны сразу (вызывай без загрузки, схемы в tools): {}.\n\
             Инструменты по требованию: {}. Перед первым использованием одного из них вызови \
             load_tool с его именем — придёт компактное описание и JSON-схема аргументов; затем \
             вызывай сам инструмент строго по схеме. После использования гайд удаляется из \
             контекста; чтобы вызвать тот же инструмент ещё раз в этом же ходе, снова загрузи его \
             через load_tool.\n\
             Важные факты о пользователе и договорённости сохраняй в долговременную память \
             через memory_save. Для длинной задачи веди план через update_plan (сначала load_tool). \
             В блоке «Долговременная память» ниже — факты, автоматически найденные по последнему \
             сообщению; не выдумывай то, чего там нет.\n\
             Пиши чисто: не вставляй случайные символы, иероглифы и обрывки других алфавитов, \
             не путай слова и не выдумывай несуществующие слова; сомневаешься в слове — \
             переформулируй мысль. Если ответ всё же получился с явной кашей, честно скажи \
             об этом и переформулируй.",
            self.persona, eager, dynamic
        )
    }

    /// Прогрев после старта сервера: отправляет системный промпт с пустым
    /// запросом (max_tokens=1), чтобы llama-server закэшировал KV персоны и
    /// первый настоящий ответ не ждал ~30 секунд обработки промпта.
    pub async fn warmup(&self) {
        let messages = vec![
            ChatMessage::system(self.system_prompt()),
            ChatMessage::user("прогрев"),
        ];
        let mut tools = self.tools.eager_schemas();
        tools.push(self.tools.load_tool_schema());
        let params = ChatParams {
            temperature: 0.0,
            max_tokens: 1,
            top_p: self.cfg.top_p,
            top_k: self.cfg.top_k,
            min_p: self.cfg.min_p,
            repeat_penalty: self.cfg.repeat_penalty,
        };
        let _ = provider::chat_stream(
            &self.client,
            &self.cfg,
            &messages,
            Some(tools),
            params,
            None,
            |_| {},
        )
        .await;
    }

    /// Отдельный короткий LLM-раунд в начале хода: честно оценивает новое
    /// эмоциональное состояние по прошлому состоянию, контексту и времени.
    async fn appraise_emotion(
        &self,
        history: &[ChatMessage],
        cancel: &AtomicBool,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let Some(last_user) = history
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.text().to_string())
        else {
            return;
        };
        if last_user.trim().is_empty() || cancel.load(Ordering::Relaxed) {
            return;
        }
        let prev = self.emotion_state();
        let now = crate::emotion::now_millis();
        let elapsed_min = if prev.last_interaction_at > 0 {
            ((now - prev.last_interaction_at).max(0) as f64) / 60_000.0
        } else {
            0.0
        };
        let recent: Vec<&ChatMessage> = history
            .iter()
            .filter(|m| m.role == "user" || m.role == "assistant")
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let mut dialog = String::new();
        for m in recent {
            let mut text = m.text().replace(['\n', '\r'], " ");
            if text.chars().count() > 500 {
                text = text.chars().take(500).collect::<String>() + "…";
            }
            if text.trim().is_empty() {
                continue;
            }
            let who = if m.role == "user" { "Пользователь" } else { "Лея" };
            dialog.push_str(&format!("{}: {}\n", who, text.trim()));
        }
        let system = "Ты — модуль честной эмоциональной оценки Леи (цукдере-суккуб, локальный ИИ-компаньон). \
            По её текущему состоянию, последним репликам и прошедшему времени определи, что она реально \
            чувствует сейчас.\n\
            Правила:\n\
            - Не подыгрывай и не льсти: нейтральное «привет» или дежурный вопрос почти не меняют состояние.\n\
            - Эмоции меняются только при реальном поводе: тепло, комплимент, флирт, извинение, грубость, \
            игнор, долгое отсутствие, важная просьба, успех или неудача.\n\
            - Учитывай время: долгое молчание усиливает потребность во внимании и лёгкую обиду, но не \
            превращает её в истерику.\n\
            - Если повода нет — сохрани состояние близким к прежнему.\n\
            Верни СТРОГО один JSON-объект без markdown и пояснений:\n\
            {\"valence\": число от -1 до 1 (плохо/хорошо), \"arousal\": 0..1 (спокойна/взвинчена), \
            \"irritation\": 0..1 (раздражение/обида), \"closeness\": 0..1 (теплота к нему), \
            \"attention\": 0..1 (потребность во внимании), \"energy\": 0..1 (бодрость), \
            \"label\": \"1–3 слова по-русски\", \"reason\": \"коротко, что изменилось и почему\", \
            \"new_facts\": [\"0–2 новых устойчивых факта о пользователе или договорённости, \
            если они реально прозвучали в последних репликах; иначе пустой массив\"]}. \
            В new_facts не записывай мелочи, эмоции и то, что уже есть в текущем состоянии/памяти.";
        let user = format!(
            "Текущее состояние:\n{}\n\nМинут с прошлого сообщения: {:.0}\n\nПоследние реплики:\n{}\nОцени состояние Леи после последней реплики пользователя.",
            serde_json::to_string_pretty(&prev).unwrap_or_default(),
            elapsed_min,
            dialog.trim_end()
        );
        let messages = vec![ChatMessage::system(system), ChatMessage::user(user)];
        let params = ChatParams {
            temperature: 0.2,
            max_tokens: 512,
            top_p: self.cfg.top_p,
            top_k: self.cfg.top_k,
            min_p: self.cfg.min_p,
            repeat_penalty: 1.0,
        };
        let outcome = provider::chat_stream(
            &self.client,
            &self.cfg,
            &messages,
            None,
            params,
            Some(cancel),
            |_| {},
        )
        .await;
        let Ok(outcome) = outcome else { return };
        if outcome.cancelled {
            return;
        }
        let raw = outcome
            .message
            .content
            .unwrap_or_default();
        let json_text = match (raw.find('{'), raw.rfind('}')) {
            (Some(a), Some(b)) if b > a => &raw[a..=b],
            _ => raw.trim(),
        };
        let mut next = prev.clone();
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_text) {
            if let Some(x) = v["valence"].as_f64() {
                next.valence = x as f32;
            }
            if let Some(x) = v["arousal"].as_f64() {
                next.arousal = x as f32;
            }
            if let Some(x) = v["irritation"].as_f64() {
                next.irritation = x as f32;
            }
            if let Some(x) = v["closeness"].as_f64() {
                next.closeness = x as f32;
            }
            if let Some(x) = v["attention"].as_f64() {
                next.attention = x as f32;
            }
            if let Some(x) = v["energy"].as_f64() {
                next.energy = x as f32;
            }
            if let Some(s) = v["label"].as_str() {
                let lab: String = s.trim().replace(['\n', '\r'], " ").chars().take(40).collect();
                if !lab.is_empty() {
                    next.label = lab;
                }
            }
            if let Some(s) = v["reason"].as_str() {
                let reason: String = s.trim().replace(['\n', '\r'], " ").chars().take(220).collect();
                next.reason = reason;
            }
            // Автоизвлечение устойчивых фактов о пользователе (0–2 за ход, с дедупликацией).
            if let Some(facts) = v["new_facts"].as_array() {
                let mut added = false;
                for fact in facts.iter().filter_map(|f| f.as_str()).take(2) {
                    let fact = fact.trim();
                    if fact.chars().count() >= 5 && self.tools.memory_add_auto(fact, 0.6).is_ok() {
                        added = true;
                    }
                }
                if added {
                    let _ = events.send(AgentEvent::MemoryUpdated);
                }
            }
        }
        next.normalize();
        next.updated_at = now;
        next.last_interaction_at = now;
        let _ = self.emotion_store.save(&next);
        if let Ok(mut guard) = self.emotion.lock() {
            *guard = next.clone();
        }
        let _ = events.send(AgentEvent::Emotion(next));
    }

    /// Короткий фоновый запрос: придумать заголовок чата по первой реплике.
    pub async fn suggest_title(
        &self,
        history: Vec<ChatMessage>,
        chat_id: String,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) {
        let Some(first_user) = history
            .iter()
            .find(|m| m.role == "user")
            .map(|m| m.text().to_string())
        else {
            return;
        };
        let snippet: String = first_user.chars().take(600).collect();
        let messages = vec![
            ChatMessage::system(
                "Придумай короткий заголовок для чата (2–4 слова, по-русски, без кавычек, точки и markdown). Отрази суть первой реплики. Верни только заголовок, ничего больше.",
            ),
            ChatMessage::user(format!("Первая реплика пользователя: {}", snippet)),
        ];
        let params = ChatParams {
            temperature: 0.3,
            max_tokens: 32,
            top_p: self.cfg.top_p,
            top_k: self.cfg.top_k,
            min_p: self.cfg.min_p,
            repeat_penalty: 1.0,
        };
        let Ok(out) = provider::chat_stream(
            &self.client,
            &self.cfg,
            &messages,
            None,
            params,
            None,
            |_| {},
        )
        .await
        else {
            return;
        };
        let Some(raw) = out.message.content else { return };
        let line = raw.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
        let title: String = line
            .trim_matches(|c: char| c == '"' || c == '\'' || c == '«' || c == '»' || c.is_whitespace())
            .trim_end_matches('.')
            .chars()
            .take(40)
            .collect();
        if !title.is_empty() {
            let _ = events.send(AgentEvent::Title { chat_id, title });
        }
    }

    /// Сетевые инструменты: загрузка страницы и поиск DuckDuckGo.
    async fn execute_web(&self, name: &str, args: &serde_json::Value) -> ToolOutput {
        let result = match name {
            "web_fetch" => {
                let url = args["url"].as_str().unwrap_or("");
                let max_chars = args["max_chars"]
                    .as_u64()
                    .unwrap_or(8000)
                    .clamp(500, 30_000) as usize;
                crate::web::fetch_page(&self.client, url, max_chars).await
            }
            "web_search" => {
                let query = args["query"].as_str().unwrap_or("");
                let limit = args["limit"].as_u64().unwrap_or(5).clamp(1, 10) as usize;
                crate::web::search_ddg(&self.client, query, limit).await
            }
            _ => Err("неизвестный веб-инструмент".into()),
        };
        match result {
            Ok(text) => ToolOutput { text, is_error: false, exit_code: None },
            Err(e) => ToolOutput { text: e, is_error: true, exit_code: None },
        }
    }

    /// Описание опасного действия для окна подтверждения.
    fn describe_dangerous(&self, name: &str, args: &serde_json::Value) -> String {
        match name {
            "run_command" => format!(
                "Выполнить команду в PowerShell:\n\n{}\n\nРабочая папка: {}",
                args["command"].as_str().unwrap_or(""),
                self.tools.base_dir().display()
            ),
            "delete_path" => format!(
                "Переместить в корзину приложения (logs/lea-app/trash):\n\n{}",
                args["path"].as_str().unwrap_or("")
            ),
            "move_path" => format!(
                "Переместить / переименовать:\n\n{}  →  {}",
                args["from"].as_str().unwrap_or(""),
                args["to"].as_str().unwrap_or("")
            ),
            _ => format!("Выполнить действие «{}»?", name),
        }
    }

    /// Выполнение опасных инструментов после подтверждения пользователя.
    async fn execute_dangerous(&self, name: &str, args: &serde_json::Value) -> ToolOutput {
        fn err(msg: impl Into<String>) -> ToolOutput {
            ToolOutput { text: msg.into(), is_error: true, exit_code: None }
        }
        match name {
            "run_command" => {
                let Some(command) = args["command"].as_str().filter(|s| !s.trim().is_empty()) else {
                    return err("аргумент 'command' обязателен");
                };
                let timeout = args["timeout_secs"]
                    .as_u64()
                    .unwrap_or(60)
                    .clamp(1, 300);
                let mut cmd = tokio::process::Command::new("powershell");
                cmd.args(["-NoProfile", "-Command", command])
                    .current_dir(self.tools.base_dir())
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .kill_on_drop(true);
                #[cfg(windows)]
                {
                    cmd.creation_flags(0x08000000);
                }
                let child = match cmd.spawn() {
                    Ok(c) => c,
                    Err(e) => return err(format!("не удалось запустить PowerShell: {}", e)),
                };
                match tokio::time::timeout(Duration::from_secs(timeout), child.wait_with_output()).await {
                    Ok(Ok(output)) => {
                        let code = output.status.code().unwrap_or(-1);
                        let mut text = String::new();
                        let stdout = String::from_utf8_lossy(&output.stdout);
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        if !stdout.trim().is_empty() {
                            text.push_str(stdout.trim_end());
                        }
                        if !stderr.trim().is_empty() {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str("[stderr]\n");
                            text.push_str(stderr.trim_end());
                        }
                        let mut text: String = text.chars().take(100_000).collect();
                        if text.is_empty() {
                            text.push_str("(команда выполнена без вывода)");
                        }
                        ToolOutput {
                            text: format!("код выхода {}\n{}", code, text),
                            is_error: code != 0,
                            exit_code: Some(code),
                        }
                    }
                    Ok(Err(e)) => err(format!("ошибка выполнения команды: {}", e)),
                    Err(_) => err(format!("команда не завершилась за {} с", timeout)),
                }
            }
            "delete_path" => {
                let Some(path) = args["path"].as_str() else {
                    return err("аргумент 'path' обязателен");
                };
                let resolved = match self.tools.resolve_existing_arg(path) {
                    Ok(p) => p,
                    Err(e) => return err(e),
                };
                let base = self
                    .tools
                    .base_dir()
                    .canonicalize()
                    .unwrap_or_else(|_| self.tools.base_dir().to_path_buf());
                if resolved == base {
                    return err("нельзя удалить корень проекта");
                }
                let trash = self.cfg.log_dir.join("trash");
                if let Err(e) = std::fs::create_dir_all(&trash) {
                    return err(format!("не удалось создать корзину: {}", e));
                }
                let name = resolved
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "item".into());
                let millis = crate::emotion::now_millis();
                let dest = trash.join(format!("{}_{}", millis, name));
                match std::fs::rename(&resolved, &dest) {
                    Ok(()) => ToolOutput {
                        text: format!(
                            "перемещено в корзину приложения: {} → {}",
                            self.tools.display_path_for(&resolved),
                            dest.display()
                        ),
                        is_error: false,
                        exit_code: None,
                    },
                    Err(e) => err(format!("не удалось убрать {}: {}", resolved.display(), e)),
                }
            }
            "move_path" => {
                let (Some(from), Some(to)) = (args["from"].as_str(), args["to"].as_str()) else {
                    return err("нужны аргументы 'from' и 'to'");
                };
                let from_path = match self.tools.resolve_existing_arg(from) {
                    Ok(p) => p,
                    Err(e) => return err(e),
                };
                let to_path = match self.tools.resolve_new_arg(to) {
                    Ok(p) => p,
                    Err(e) => return err(e),
                };
                if from_path == to_path {
                    return err("источник и цель совпадают");
                }
                if to_path.exists() {
                    return err(format!("цель уже существует: {}", to_path.display()));
                }
                match std::fs::rename(&from_path, &to_path) {
                    Ok(()) => ToolOutput {
                        text: format!(
                            "перемещено: {} → {}",
                            self.tools.display_path_for(&from_path),
                            self.tools.display_path_for(&to_path)
                        ),
                        is_error: false,
                        exit_code: None,
                    },
                    Err(e) => err(format!(
                        "не удалось переместить {} → {}: {}",
                        from_path.display(),
                        to_path.display(),
                        e
                    )),
                }
            }
            _ => err(format!("опасный инструмент '{}' не реализован", name)),
        }
    }

    /// Полный ход агента: стримит ответ, исполняет вызовы инструментов,
    /// пока модель не выдаст финальный текст (или не упрётся в лимит раундов).
    /// В конце всегда шлёт History, затем TurnFinished или Error.
    pub async fn run_turn(
        &self,
        mut history: Vec<ChatMessage>,
        chat_id: &str,
        cancel: Arc<AtomicBool>,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) {
        // План задачи привязан к чату и хранится вне истории.
        self.tools.set_plan_chat(chat_id);
        // Лишний короткий LLM-раунд в начале хода: честная оценка эмоций.
        self.appraise_emotion(&history, &cancel, &events).await;
        if cancel.load(Ordering::Relaxed) {
            let _ = events.send(AgentEvent::Note("генерация остановлена".into()));
            let _ = events.send(AgentEvent::History(history));
            let _ = events.send(AgentEvent::TurnFinished);
            return;
        }
        let outcome = self.run_turn_inner(&mut history, cancel, &events).await;
        let _ = events.send(AgentEvent::History(history));
        match outcome {
            Ok(()) => {
                let _ = events.send(AgentEvent::TurnFinished);
            }
            Err(e) => {
                let _ = events.send(AgentEvent::Error(e));
            }
        }
    }

    async fn run_turn_inner(
        &self,
        history: &mut Vec<ChatMessage>,
        cancel: Arc<AtomicBool>,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<(), String> {
        // Динамический контекст: в запрос попадают только имена инструментов,
        // а полные гайды и схемы загружаются через load_tool по требованию.
        // Гайд живёт до первого использования инструмента или до конца хода.
        struct LoadedTool {
            name: String,
            schema: serde_json::Value,
            guide: String,
        }
        let mut active: Vec<LoadedTool> = Vec::new();
        let all_names = self.tools.names().join(", ");
        // Протокольные сообщения load_tool живут только до использования гайда:
        // без них модель не видит, что уже вызвала load_tool, и повторяет вызов.
        // После первого реального вызова инструмента очищаются вместе с гайдом.
        let mut pending_load: Vec<ChatMessage> = Vec::new();
        // Релевантные факты из долговременной памяти ищем по последнему сообщению
        // пользователя; блок добавляется в динамическую часть контекста.
        let memory_note = self.memory_note(history);
        // Один автоматический ретрай, если финальный ответ получился с «кашей».
        let mut glitch_retries = 0u32;
        let mut retry_nudge: Option<String> = None;

        for round in 0..self.cfg.max_tool_rounds {
            // Автокомпакция: если следующий запрос близок к пределу контекста,
            // сжимаем старую часть истории до сводки.
            self.maybe_compact(history, events).await;

            let mut messages = Vec::with_capacity(history.len() + 2);
            messages.push(ChatMessage::system(self.system_prompt()));

            // Динамическая часть идёт отдельным system-сообщением после стабильного
            // префикса: персона не пересобирается, кэш префикса llama-server цел.
            let mut dynamic: Vec<String> = Vec::new();
            if let Some(note) = &memory_note {
                dynamic.push(note.clone());
            }
            dynamic.push(self.emotion_state().prompt_block());
            if let Some(plan) = self.tools.plan_summary() {
                dynamic.push(plan);
            }
            if !active.is_empty() {
                let mut guides = String::from(
                    "Загруженные гайды инструментов (действуют до первого вызова):",
                );
                for tool in &active {
                    guides.push_str(&format!("\n\n### {}\n{}", tool.name, tool.guide));
                }
                dynamic.push(guides);
            }
            if let Some(nudge) = &retry_nudge {
                dynamic.push(nudge.clone());
            }
            if !dynamic.is_empty() {
                messages.push(ChatMessage::system(dynamic.join("\n\n")));
            }
            messages.extend(history.iter().cloned());
            messages.extend(pending_load.iter().cloned());

            // В tools уходят схемы простых инструментов, load_tool и схемы
            // уже загруженных инструментов по требованию.
            let mut schemas = self.tools.eager_schemas();
            schemas.push(self.tools.load_tool_schema());
            for tool in &active {
                schemas.push(tool.schema.clone());
            }

            // Тайминг «мыслей»: от первого reasoning-чанка до первого текста/конца вызова.
            let mut thinking_started = false;
            let mut thinking_closed = false;
            let mut think_start = Instant::now();

            let params = ChatParams {
                temperature: self.cfg.temperature,
                max_tokens: self.cfg.max_tokens,
                top_p: self.cfg.top_p,
                top_k: self.cfg.top_k,
                min_p: self.cfg.min_p,
                repeat_penalty: self.cfg.repeat_penalty,
            };
            let outcome = provider::chat_stream(
                &self.client,
                &self.cfg,
                &messages,
                Some(schemas),
                params,
                Some(cancel.as_ref()),
                |delta| {
                    match delta {
                        Delta::Reasoning(_) => {
                            if !thinking_started {
                                thinking_started = true;
                                think_start = Instant::now();
                                let _ = events.send(AgentEvent::ThinkingStarted);
                            }
                            if let Delta::Reasoning(r) = delta {
                                let _ = events.send(AgentEvent::ReasoningDelta(r.to_string()));
                            }
                        }
                        Delta::Content(c) => {
                            if thinking_started && !thinking_closed {
                                thinking_closed = true;
                                let _ = events.send(AgentEvent::ThinkingFinished {
                                    secs: think_start.elapsed().as_secs_f32(),
                                });
                            }
                            let _ = events.send(AgentEvent::Content(c.to_string()));
                        }
                    }
                },
            )
            .await
            .map_err(|e| format!("модель: {}", e))?;

            if thinking_started && !thinking_closed {
                let _ = events.send(AgentEvent::ThinkingFinished {
                    secs: think_start.elapsed().as_secs_f32(),
                });
            }

            if outcome.cancelled {
                // Пользователь нажал «Стоп»: сохраняем то, что успело прийти,
                // как обычное незавершённое сообщение и выходим без ошибки.
                self.record_usage(outcome.usage);
                let assistant = outcome.message;
                if assistant
                    .content
                    .as_deref()
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false)
                {
                    history.push(assistant);
                }
                let _ = events.send(AgentEvent::Note("генерация остановлена".into()));
                return Ok(());
            }

            self.record_usage(outcome.usage);

            if outcome.finish_reason.as_deref() == Some("length") {
                let _ = events.send(AgentEvent::Note(format!(
                    "ответ упёрся в лимит {} токенов и мог обрезаться",
                    self.cfg.max_tokens
                )));
            }

            let assistant = outcome.message;
            let Some(tool_calls) = assistant.tool_calls.clone() else {
                let content = assistant.content.as_deref().unwrap_or("");
                if glitch_retries == 0 && looks_glitchy(content) {
                    glitch_retries += 1;
                    let _ = events.send(AgentEvent::RemoveLastText);
                    let _ = events.send(AgentEvent::Note(
                        "в ответе проскочила «каша» — переписываю аккуратно".into(),
                    ));
                    retry_nudge = Some(
                        "Предыдущая попытка ответа содержала искажённые слова или случайные символы и была отброшена. Перепиши ответ заново аккуратно, без случайных символов и смешения алфавитов."
                            .into(),
                    );
                    if round + 1 == self.cfg.max_tool_rounds {
                        history.push(assistant);
                        return Ok(());
                    }
                    continue;
                }
                // Финальный текст: кладём в историю и выходим.
                history.push(assistant);
                return Ok(());
            };

            // Вызовы load_tool обрабатываем локально: подгружаем гайд и схемы,
            // в историю этот обмен не пишем — иначе гайд осел бы в контексте навсегда.
            let load_calls: Vec<_> = tool_calls
                .iter()
                .filter(|c| c.function.name == "load_tool")
                .cloned()
                .collect();
            if !load_calls.is_empty() {
                // В pending кладём только вызовы load_tool и ответы на них —
                // это валидная пара assistant(tool_calls)+tool для следующего раунда.
                let load_assistant = ChatMessage {
                    role: "assistant".into(),
                    content: None,
                    tool_calls: Some(load_calls.clone()),
                    tool_call_id: None,
                };
                pending_load.push(load_assistant);
                for call in &load_calls {
                    let _ = events.send(AgentEvent::ToolCallStarted {
                        name: "load_tool".into(),
                        args: call.function.arguments.clone(),
                    });
                    let started = Instant::now();
                    let args: serde_json::Value =
                        serde_json::from_str(&call.function.arguments).unwrap_or_else(|_| serde_json::json!({}));
                    let name = args
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let (ok, output) = if crate::tools::is_eager_tool(&name) {
                        (
                            true,
                            format!(
                                "инструмент '{}' уже доступен — вызывай его сразу без load_tool",
                                name
                            ),
                        )
                    } else {
                        match self.tools.guide(&name) {
                            Some((schema, guide)) => {
                                if !active.iter().any(|t| t.name == name) {
                                    active.push(LoadedTool {
                                        name: name.clone(),
                                        schema,
                                        guide: guide.clone(),
                                    });
                                }
                                (true, format!("гайд загружен: {} ({} символов)", name, guide.chars().count()))
                            }
                            None => (
                                false,
                                format!(
                                    "инструмент '{}' не найден. Доступные инструменты: {}",
                                    name, all_names
                                ),
                            ),
                        }
                    };
                    let _ = events.send(AgentEvent::ToolCallFinished {
                        name: "load_tool".into(),
                        ok,
                        exit_code: None,
                        output: output.clone(),
                        secs: started.elapsed().as_secs_f32(),
                    });
                    pending_load.push(ChatMessage::tool(&call.id, output));
                }
                if round + 1 == self.cfg.max_tool_rounds {
                    return Err(format!(
                        "лимит раундов инструментов ({}), ответ может быть неполным",
                        self.cfg.max_tool_rounds
                    ));
                }
                // Следующий раунд увидит загруженные гайды, схемы и то, что load_tool уже вызван.
                continue;
            }

            // Раунд с инструментами: фиксируем сообщение ассистента с вызовами
            // и результаты инструментов в истории — иначе следующий запрос
            // продолжит assistant-сообщение с tool_calls без ответов (400 от сервера).
            // Протокольные load_tool-сообщения и гайды с этого момента в контекст не идут.
            pending_load.clear();
            history.push(assistant.clone());

            for call in &tool_calls {
                let name = call.function.name.clone();
                let _ = events.send(AgentEvent::ToolCallStarted {
                    name: name.clone(),
                    args: call.function.arguments.clone(),
                });

                let started = Instant::now();
                let allowed = crate::tools::is_eager_tool(&name)
                    || active.iter().any(|t| t.name == name);
                let out = if !allowed {
                    // Защита от вызова незагруженного инструмента: модель должна
                    // сначала получить гайд через load_tool.
                    crate::tools::ToolOutput {
                        text: format!(
                            "инструмент '{}' не загружен. Сначала вызови load_tool({{\"name\": \"{}\"}}), чтобы получить инструкцию и схему.",
                            name, name
                        ),
                        is_error: true,
                        exit_code: None,
                    }
                } else {
                    let args: serde_json::Value =
                        serde_json::from_str(&call.function.arguments).unwrap_or_else(|_| serde_json::json!({}));
                    if matches!(name.as_str(), "write_file" | "edit_file") {
                        // Показываем превью diff и спрашиваем подтверждение (в GUI).
                        if self.confirm.is_enabled() {
                            if let Some(preview) = self.tools.preview_change(&name, &args) {
                                if self.confirm.ask(preview).await {
                                    self.tools.execute(&name, &args)
                                } else {
                                    crate::tools::ToolOutput {
                                        text: "действие отклонено пользователем".into(),
                                        is_error: true,
                                        exit_code: None,
                                    }
                                }
                            } else {
                                self.tools.execute(&name, &args)
                            }
                        } else {
                            self.tools.execute(&name, &args)
                        }
                    } else if matches!(name.as_str(), "web_fetch" | "web_search") {
                        self.execute_web(&name, &args).await
                    } else if crate::tools::needs_confirmation(&name) {
                        let desc = self.describe_dangerous(&name, &args);
                        if self.confirm.ask(desc).await {
                            self.execute_dangerous(&name, &args).await
                        } else {
                            crate::tools::ToolOutput {
                                text: "действие отклонено пользователем".into(),
                                is_error: true,
                                exit_code: None,
                            }
                        }
                    } else {
                        self.tools.execute(&name, &args)
                    }
                };
                // Большой вывод сохраняем в файл, а в контекст отдаём голову+хвост.
                let out_text = self.compress_tool_output(&name, out.text);

                let _ = events.send(AgentEvent::ToolCallFinished {
                    name: name.clone(),
                    ok: !out.is_error,
                    exit_code: out.exit_code,
                    output: out_text.clone(),
                    secs: started.elapsed().as_secs_f32(),
                });

                let tool_msg = ChatMessage::tool(&call.id, out_text);
                history.push(tool_msg);
            }

            // Гайд использованного инструмента больше не держим в контексте:
            // при повторной нужде модель загрузит его через load_tool заново.
            active.retain(|t| !tool_calls.iter().any(|c| c.function.name == t.name));

            if round + 1 == self.cfg.max_tool_rounds {
                return Err(format!(
                    "лимит раундов инструментов ({}), ответ может быть неполным",
                    self.cfg.max_tool_rounds
                ));
            }
        }
        Ok(())
    }

    /// Сколько токенов занято в контексте по последнему запросу (prompt + completion).
    pub fn context_used_tokens(&self) -> u32 {
        self.last_prompt_tokens.load(Ordering::Relaxed)
    }

    /// Релевантные записи долговременной памяти по последнему сообщению пользователя.
    fn memory_note(&self, history: &[ChatMessage]) -> Option<String> {
        if self.cfg.memory_inject_limit == 0 {
            return None;
        }
        let last_user = history.iter().rev().find(|m| m.role == "user")?.text();
        let hits = self.tools.memory_search(last_user, self.cfg.memory_inject_limit);
        if hits.is_empty() {
            return None;
        }
        let mut out = String::from(
            "Долговременная память — факты, автоматически найденные по последнему сообщению \
             (используй, если относится к делу; за новыми фактами — memory_search):\n",
        );
        for e in hits {
            out.push_str(&format!("- {}\n", e.text));
        }
        Some(out.trim_end().to_string())
    }

    /// Сжимает слишком длинный вывод инструмента: полный текст уходит в файл
    /// logs/lea-app/tool-results/, в контекст — начало, конец и путь к файлу.
    fn compress_tool_output(&self, name: &str, text: String) -> String {
        let max = self.cfg.tool_output_max_chars;
        let total = text.chars().count();
        if max == 0 || total <= max {
            return text;
        }
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let head_n = max * 3 / 5;
        let tail_n = max - head_n;
        let head: String = text.chars().take(head_n).collect();
        let tail: String = {
            let mut chars: Vec<char> = text.chars().rev().take(tail_n).collect();
            chars.reverse();
            chars.into_iter().collect()
        };
        let dir = self.cfg.log_dir.join("tool-results");
        let _ = std::fs::create_dir_all(&dir);
        let safe_name: String = name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let path = dir.join(format!(
            "{}-{}-{}.txt",
            millis,
            if safe_name.is_empty() { "tool" } else { &safe_name },
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let note = match std::fs::write(&path, &text) {
            Ok(()) => format!(
                "…[вывод инструмента {} обрезан: всего {} символов; показаны начало и конец. \
                 Полный текст: {} — при необходимости прочитай нужный фрагмент через read_file]",
                name,
                total,
                path.display()
            ),
            Err(e) => format!(
                "…[вывод инструмента {} обрезан: всего {} символов (не удалось сохранить полный текст: {})]",
                name, total, e
            ),
        };
        format!("{}\n{}\n{}", head, note, tail)
    }

    fn record_usage(&self, usage: Option<Usage>) {
        if let Some(u) = usage {
            // Следующий промпт ≈ весь прошлый промпт + сгенерированное.
            let next_prompt = u.prompt_tokens.saturating_add(u.completion_tokens);
            if next_prompt > 0 {
                self.last_prompt_tokens.store(next_prompt, Ordering::Relaxed);
            }
        }
    }

    /// Точный подсчёт токенов через /tokenize llama-server (None, если недоступно).
    async fn count_tokens(&self, text: &str) -> Option<u32> {
        let url = format!("http://127.0.0.1:{}/tokenize", self.cfg.port);
        let resp = self
            .client
            .post(&url)
            .json(&serde_json::json!({ "content": text, "add_special": false }))
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let v: serde_json::Value = resp.json().await.ok()?;
        let tokens = v.get("tokens")?.as_array()?;
        Some(tokens.len() as u32)
    }

    /// Предел контекста сервера: n_ctx из /props (кэшируется), иначе значение из конфига.
    async fn context_limit(&self) -> u32 {
        let cached = self.context_limit.load(Ordering::Relaxed);
        if cached > 0 {
            return cached;
        }
        let url = format!("http://127.0.0.1:{}/props", self.cfg.port);
        if let Ok(resp) = self.client.get(&url).send().await {
            if let Ok(v) = resp.json::<serde_json::Value>().await {
                if let Some(n) = v["default_generation_settings"]["n_ctx"].as_u64() {
                    if n > 0 {
                        let n = n.min(u32::MAX as u64) as u32;
                        self.context_limit.store(n, Ordering::Relaxed);
                        return n;
                    }
                }
            }
        }
        self.cfg.context_tokens_fallback
    }

    async fn maybe_compact(&self, history: &mut Vec<ChatMessage>, events: &mpsc::UnboundedSender<AgentEvent>) {
        let limit = self.context_limit().await;
        // Резервируем место под ответ и служебные сообщения, чтобы не упереться
        // в n_ctx на этапе генерации.
        let budget = limit
            .saturating_sub(self.cfg.max_tokens.saturating_add(self.cfg.context_reserve_tokens))
            .max(1024);
        let threshold = (budget as f32 * self.cfg.compact_ratio) as u32;
        let from_usage = self.last_prompt_tokens.load(Ordering::Relaxed);
        // Если usage ещё не приходил (самый первый запрос), считаем точно через
        // /tokenize llama-server, а при недоступности — грубо по символам.
        let estimate = if from_usage > 0 {
            from_usage
        } else {
            let mut probe = self.system_prompt();
            let mut chars = probe.chars().count();
            for m in history.iter() {
                let mut piece = format!("\n{}: {}", m.role, m.text());
                if let Some(calls) = &m.tool_calls {
                    for c in calls {
                        piece.push_str(&format!(
                            "\n[вызов {}({})]",
                            c.function.name, c.function.arguments
                        ));
                    }
                }
                chars += piece.chars().count();
                probe.push_str(&piece);
            }
            match self.count_tokens(&probe).await {
                Some(n) => n,
                None => (chars / 3) as u32,
            }
        };
        if estimate < threshold {
            return;
        }
        // Слишком короткую историю сжимать нечего — пусть модель ответит как есть.
        if history.len() <= self.cfg.compact_keep_recent + 2 {
            return;
        }
        let before_messages = history.len();
        match self.compact(history).await {
            Ok(compacted) => {
                let _ = events.send(AgentEvent::Compacted {
                    before_messages,
                    after_messages: history.len(),
                    summary: compacted.summary,
                });
            }
            Err(e) => {
                // Сжатие не удалось — не роняем ход, просто пробуем ответить как есть.
                let _ = events.send(AgentEvent::Note(format!(
                    "не удалось сжать контекст: {}",
                    e
                )));
            }
        }
    }

    /// Сжимает старую часть истории моделью (без инструментов) в сводку.
    /// Сводка кладётся системным сообщением перед последними сообщениями.
    async fn compact(&self, history: &mut Vec<ChatMessage>) -> Result<CompactResult, String> {
        let keep = self.cfg.compact_keep_recent.min(history.len());
        let mut split = history.len() - keep;
        // Хвост не должен начинаться с tool-сообщения без парного assistant-вызова.
        while split < history.len() && history[split].role == "tool" {
            split += 1;
        }
        if split == 0 || split >= history.len() {
            return Err("история уже слишком короткая для сжатия".into());
        }

        let transcript = render_transcript(&history[..split]);
        let mut summary_text = String::new();
        let messages = vec![
            ChatMessage::system(
                "Ты — аккуратный редактор истории диалога. Сжимай факты, решения, \
                 результаты инструментов, имена файлов и открытые вопросы. Не выдумывай \
                 ничего. Пиши по-русски, компактно, от третьего лица. \
                 Не отвечай на реплики — только пересказывай.",
            ),
            ChatMessage::user(format!(
                "Сожми фрагмент предыдущего диалога (до ~500 слов) в структурированное резюме \
                 для памяти ассистента, строго по разделам:\n\
                 1) Факты о пользователе и договорённости (имена, предпочтения, обещания — не теряй)\n\
                 2) Что делали и решили (файлы, команды, результаты инструментов)\n\
                 3) Открытые вопросы и следующие шаги\n\n\
                 Фрагмент диалога:\n\n{}",
                transcript
            )),
        ];
        let params = ChatParams {
            temperature: 0.2,
            max_tokens: self.cfg.compact_max_tokens,
            top_p: self.cfg.top_p,
            top_k: self.cfg.top_k,
            min_p: self.cfg.min_p,
            repeat_penalty: self.cfg.repeat_penalty,
        };
        let outcome = provider::chat_stream(
            &self.client,
            &self.cfg,
            &messages,
            None,
            params,
            None,
            |delta| {
                if let Delta::Content(c) = delta {
                    summary_text.push_str(c);
                }
            },
        )
        .await
        .map_err(|e| e.to_string())?;

        let summary = summary_text.trim().to_string();
        let summary = if summary.is_empty() {
            // Модель положила всё в reasoning — берём его как запасной вариант.
            outcome.reasoning.trim().to_string()
        } else {
            summary
        };
        if summary.is_empty() {
            return Err("модель вернула пустую сводку".into());
        }

        let mut new_history = Vec::with_capacity(1 + history.len() - split);
        new_history.push(ChatMessage::system(format!(
            "[Сжатая история предыдущего диалога — считай эти события произошедшими]\n{}",
            summary
        )));
        new_history.extend_from_slice(&history[split..]);
        *history = new_history;
        self.last_prompt_tokens.store(0, Ordering::Relaxed);
        Ok(CompactResult { summary })
    }
}

struct CompactResult {
    summary: String,
}

/// Явные признаки «каши» в финальном ответе: слова со смешением кириллицы и
/// латиницы (кроме слов с дефисом) или характерные битые последовательности.
fn looks_glitchy(text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    for token in text.split_whitespace() {
        if token.contains('-') || token.contains('`') || token.contains('/') {
            continue;
        }
        let mut has_cyr = false;
        let mut has_lat = false;
        for c in token.chars().filter(|c| c.is_alphabetic()) {
            let l = c.to_lowercase().next().unwrap_or(c);
            if matches!(l, 'а'..='я' | 'ё') {
                has_cyr = true;
            } else if l.is_ascii_alphabetic() {
                has_lat = true;
            }
        }
        if has_cyr && has_lat {
            return true;
        }
    }
    text.contains('\u{FFFD}') || text.contains("â€") || text.contains("Ð¸")
}

/// Текстовая расшифровка истории для промпта сжатия.
fn render_transcript(messages: &[ChatMessage]) -> String {
    const MAX_TOTAL_CHARS: usize = 60_000;
    const MAX_MSG_CHARS: usize = 6_000;

    let mut out = String::new();
    for m in messages {
        let who = match m.role.as_str() {
            "user" => "Пользователь",
            "assistant" => "Ассистент",
            "tool" => "Инструмент",
            "system" => "Система",
            other => other,
        };
        let mut body = m.text().to_string();
        if body.chars().count() > MAX_MSG_CHARS {
            body = body.chars().take(MAX_MSG_CHARS).collect::<String>() + "…";
        }
        if let Some(calls) = &m.tool_calls {
            for c in calls {
                body.push_str(&format!(
                    "\n[вызов инструмента {}({})]",
                    c.function.name,
                    c.function.arguments.chars().take(400).collect::<String>()
                ));
            }
        }
        let line = format!("{}: {}\n", who, body);
        if out.chars().count() + line.chars().count() > MAX_TOTAL_CHARS {
            out.push_str("…[фрагмент обрезан]\n");
            break;
        }
        out.push_str(&line);
    }
    out
}
