// Агентский цикл: сообщения → модель → (tool_calls → исполнение → возврат) → ответ.
// События (мысли, чанки контента, старт/конец инструментов, сжатие) уходят в GUI через канал.
// Автокомпакция: когда контекст приближается к пределу сервера, старая часть истории
// сжимается моделью в короткую сводку, а последние сообщения остаются как есть.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::config::AppConfig;
use crate::provider::{self, ChatMessage, ChatParams, Delta, Usage};
use crate::tools::ToolRegistry;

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
}

impl Agent {
    pub fn new(cfg: AppConfig, persona: String, tools: Arc<ToolRegistry>) -> Self {
        let client = reqwest::Client::builder()
            // Стриминг может длиться минутами на холодной голове; общий таймаут убил бы его.
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client");
        Self {
            client,
            cfg,
            persona,
            tools,
            context_limit: Arc::new(AtomicU32::new(0)),
            last_prompt_tokens: Arc::new(AtomicU32::new(0)),
        }
    }

    /// Системный промпт: персона + краткая инструкция про инструменты и язык.
    fn system_prompt(&self) -> String {
        format!(
            "{}\n\
             \n\
             ---\n\
             Инструкции среды: ты работаешь в локальном приложении на компьютере пользователя. \
             Отвечай по-русски, в своём характере. Если нужно действие с файлами или каталогами — \
             вызывай соответствующие инструменты, не выдумывай их содержимое. \
             Результаты инструментов приходят отдельным сообщением — опирайся на них.",
            self.persona
        )
    }

    /// Полный ход агента: стримит ответ, исполняет вызовы инструментов,
    /// пока модель не выдаст финальный текст (или не упрётся в лимит раундов).
    /// В конце всегда шлёт History, затем TurnFinished или Error.
    pub async fn run_turn(&self, mut history: Vec<ChatMessage>, events: mpsc::UnboundedSender<AgentEvent>) {
        let outcome = self.run_turn_inner(&mut history, &events).await;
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
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<(), String> {
        let schemas = self.tools.schemas();

        for round in 0..self.cfg.max_tool_rounds {
            // Автокомпакция: если следующий запрос близок к пределу контекста,
            // сжимаем старую часть истории до сводки.
            self.maybe_compact(history, events).await;

            let mut messages = Vec::with_capacity(history.len() + 1);
            messages.push(ChatMessage::system(self.system_prompt()));
            messages.extend(history.iter().cloned());

            // Тайминг «мыслей»: от первого reasoning-чанка до первого текста/конца вызова.
            let mut thinking_started = false;
            let mut thinking_closed = false;
            let mut think_start = Instant::now();

            let params = ChatParams {
                temperature: self.cfg.temperature,
                max_tokens: self.cfg.max_tokens,
            };
            let outcome = provider::chat_stream(
                &self.client,
                &self.cfg,
                &messages,
                Some(schemas.clone()),
                params,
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

            self.record_usage(outcome.usage);

            if outcome.finish_reason.as_deref() == Some("length") {
                let _ = events.send(AgentEvent::Note(format!(
                    "ответ упёрся в лимит {} токенов и мог обрезаться",
                    self.cfg.max_tokens
                )));
            }

            let assistant = outcome.message;
            let Some(tool_calls) = assistant.tool_calls.clone() else {
                // Финальный текст: кладём в историю и выходим.
                history.push(assistant);
                return Ok(());
            };

            // Раунд с инструментами: фиксируем сообщение ассистента с вызовами
            // и результаты инструментов в истории — иначе следующий запрос
            // продолжит assistant-сообщение с tool_calls без ответов (400 от сервера).
            history.push(assistant.clone());
            messages.push(assistant);

            for call in &tool_calls {
                let _ = events.send(AgentEvent::ToolCallStarted {
                    name: call.function.name.clone(),
                    args: call.function.arguments.clone(),
                });

                let started = Instant::now();
                let args: serde_json::Value = serde_json::from_str(&call.function.arguments)
                    .unwrap_or_else(|_| serde_json::json!({}));
                let out = self.tools.execute(&call.function.name, &args);

                let _ = events.send(AgentEvent::ToolCallFinished {
                    name: call.function.name.clone(),
                    ok: !out.is_error,
                    exit_code: out.exit_code,
                    output: out.text.clone(),
                    secs: started.elapsed().as_secs_f32(),
                });

                let tool_msg = ChatMessage::tool(&call.id, out.text);
                messages.push(tool_msg.clone());
                history.push(tool_msg);
            }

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

    fn record_usage(&self, usage: Option<Usage>) {
        if let Some(u) = usage {
            // Следующий промпт ≈ весь прошлый промпт + сгенерированное.
            let next_prompt = u.prompt_tokens.saturating_add(u.completion_tokens);
            if next_prompt > 0 {
                self.last_prompt_tokens.store(next_prompt, Ordering::Relaxed);
            }
        }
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
        let threshold = (limit as f32 * self.cfg.compact_ratio) as u32;
        let from_usage = self.last_prompt_tokens.load(Ordering::Relaxed);
        // Если usage ещё не приходил (самый первый запрос), грубо оцениваем по символам.
        let estimate = if from_usage > 0 {
            from_usage
        } else {
            let chars = self.system_prompt().chars().count()
                + history
                    .iter()
                    .map(|m| {
                        m.text().chars().count()
                            + m.tool_calls
                                .as_ref()
                                .map(|calls| calls.iter().map(|c| c.function.arguments.chars().count() + 32).sum::<usize>())
                                .unwrap_or(0)
                    })
                    .sum::<usize>();
            // ~3 символа на токен — консервативно для русского текста.
            (chars / 3) as u32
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
                 ничего. Пиши по-русски, компактным связным текстом от третьего лица. \
                 Не отвечай на реплики — только пересказывай.",
            ),
            ChatMessage::user(format!(
                "Сожми этот фрагмент предыдущего диалога в краткое резюме (до ~400 слов), \
                 чтобы ассистент потом мог опираться на него как на память:\n\n{}",
                transcript
            )),
        ];
        let params = ChatParams {
            temperature: 0.2,
            max_tokens: self.cfg.compact_max_tokens,
        };
        let outcome = provider::chat_stream(
            &self.client,
            &self.cfg,
            &messages,
            None,
            params,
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
