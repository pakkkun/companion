// Агентский цикл: сообщения → модель → (tool_calls → исполнение → возврат) → ответ.
// События (чанки контента, старт/конец инструментов) уходят в GUI через канал.

use std::sync::Arc;

use tokio::sync::mpsc;

use crate::config::AppConfig;
use crate::provider::{self, ChatMessage};
use crate::tools::ToolRegistry;

/// События агента для UI.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    /// Кусочек текстового ответа (стриминг).
    Content(String),
    /// Модель позвала инструмент.
    ToolCallStarted { name: String, args: String },
    /// Инструмент отработал.
    ToolCallFinished { name: String, ok: bool, output: String },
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
}

impl Agent {
    pub fn new(cfg: AppConfig, persona: String, tools: Arc<ToolRegistry>) -> Self {
        let client = reqwest::Client::builder()
            // Стриминг может длиться минутами на холодной голове; общий таймаут убил бы его.
            .connect_timeout(std::time::Duration::from_secs(10))
            .build()
            .expect("reqwest client");
        Self { client, cfg, persona, tools }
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
        let mut messages = Vec::with_capacity(history.len() + 1);
        messages.push(ChatMessage::system(self.system_prompt()));
        messages.extend(history.iter().cloned());

        let schemas = self.tools.schemas();

        for round in 0..self.cfg.max_tool_rounds {
            let assistant = match provider::chat_stream(
                &self.client,
                &self.cfg,
                &messages,
                Some(schemas.clone()),
                &mut |chunk: &str| {
                    let _ = events.send(AgentEvent::Content(chunk.to_string()));
                },
            )
            .await
            {
                Ok(m) => m,
                Err(e) => return Err(format!("модель: {}", e)),
            };

            let Some(tool_calls) = assistant.tool_calls.clone() else {
                // Финальный текст: кладём в историю и выходим.
                history.push(assistant);
                return Ok(());
            };

            // Раунд с инструментами: фиксируем сообщение ассистента с вызовами.
            messages.push(assistant.clone());
            history.push(assistant);

            for call in &tool_calls {
                let _ = events.send(AgentEvent::ToolCallStarted {
                    name: call.function.name.clone(),
                    args: call.function.arguments.clone(),
                });

                let args: serde_json::Value = serde_json::from_str(&call.function.arguments)
                    .unwrap_or_else(|_| serde_json::json!({}));
                let out = self.tools.execute(&call.function.name, &args);

                let _ = events.send(AgentEvent::ToolCallFinished {
                    name: call.function.name.clone(),
                    ok: !out.is_error,
                    output: out.text.clone(),
                });

                messages.push(ChatMessage::tool(&call.id, out.text));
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
}
