// OpenAI-совместимый клиент: /v1/chat/completions со стримингом (SSE).
// Стриминг tool_calls: фрагменты аргументов приходят частями по index —
// склеиваем в цельные вызовы по мере потока.
// Дополнительно отдаём «мысли» модели (delta.reasoning_content) и usage
// (stream_options.include_usage) — нужны для таймлайна и автокомпакции.

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Сообщение в истории диалога (OpenAI-формат).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-строка аргументов (может приходить фрагментами — склеивается в provider).
    pub arguments: String,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self { role: "system".into(), content: Some(text.into()), tool_calls: None, tool_call_id: None }
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self { role: "user".into(), content: Some(text.into()), tool_calls: None, tool_call_id: None }
    }
    pub fn tool(call_id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(text.into()),
            tool_calls: None,
            tool_call_id: Some(call_id.into()),
        }
    }
    /// Короткое представление содержимого для UI и сводок.
    pub fn text(&self) -> &str {
        self.content.as_deref().unwrap_or("")
    }
}

/// Параметры сэмплирования одного запроса.
#[derive(Debug, Clone, Copy)]
pub struct ChatParams {
    pub temperature: f32,
    pub max_tokens: u32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
}

/// Кусочек стрима модели.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delta<'a> {
    /// Внутренние рассуждения (reasoning_content).
    Reasoning(&'a str),
    /// Пользовательский текст ответа.
    Content(&'a str),
}

/// Использование контекста, которое вернул сервер в финальном чанке.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
}

/// Итог одного стримового запроса.
pub struct StreamOutcome {
    pub message: ChatMessage,
    /// Накопленные рассуждения (если модель их отдавала).
    pub reasoning: String,
    pub usage: Option<Usage>,
    pub finish_reason: Option<String>,
    /// Генерацию остановил пользователь (кнопка «Стоп»).
    pub cancelled: bool,
}

/// Чистит текст модели от типичных глюков квантованного Qwen: управляющих
/// символов, нулевой ширины, replacement-символов и случайных CJK-иероглифов.
fn clean_model_text(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            let cp = c as u32;
            !matches!(cp,
                0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F | 0x7F..=0x9F
                | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0xFEFF | 0xFFFD
                | 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
            )
        })
        .collect()
}

/// Промежуточный аккумулятор одного tool_call (фрагменты по index).
#[derive(Default)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

/// Один стриминговый запрос к модели. Куски текста/рассуждений отдаются
/// через on_delta по мере потока; в конце возвращается собранное сообщение,
/// reasoning, usage и finish_reason.
pub async fn chat_stream(
    client: &reqwest::Client,
    cfg: &crate::config::AppConfig,
    messages: &[ChatMessage],
    tools: Option<Vec<Value>>,
    params: ChatParams,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut on_delta: impl FnMut(Delta<'_>),
) -> anyhow::Result<StreamOutcome> {
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", cfg.port);

    let mut body = json!({
        "model": "local",
        "messages": messages,
        "temperature": params.temperature,
        "max_tokens": params.max_tokens,
        "top_p": params.top_p,
        "top_k": params.top_k,
        "min_p": params.min_p,
        "repeat_penalty": params.repeat_penalty,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        body["tools"] = Value::Array(tools);
        body["tool_choice"] = json!("auto");
    }

    let resp = client.post(&url).json(&body).send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        anyhow::bail!("сервер ответил {}{}", status, snippet(&text));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_acc: Vec<ToolCallAcc> = Vec::new();
    let mut usage: Option<Usage> = None;
    let mut finish_reason: Option<String> = None;
    let mut done = false;
    let mut cancelled = false;

    while let Some(chunk) = stream.next().await {
        if cancel
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false)
        {
            cancelled = true;
            break;
        }
        let chunk = chunk?;
        buf.push_str(&String::from_utf8_lossy(&chunk));

        // SSE-строки разделяются \n; обрабатываем полные строки, остаток копим.
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim_end_matches('\r').to_string();
            buf.drain(..=pos);

            let Some(data) = line.strip_prefix("data:").map(str::trim_start) else {
                continue;
            };
            if data == "[DONE]" {
                done = true;
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };

            // Финальный чанк с usage может идти с пустым choices.
            if let Some(u) = v.get("usage").and_then(|u| u.as_object()) {
                let parsed: Usage = serde_json::from_value(Value::Object(u.clone())).unwrap_or_default();
                if parsed.prompt_tokens > 0 || parsed.total_tokens > 0 {
                    usage = Some(parsed);
                }
            }

            let Some(choice) = v["choices"].get(0) else { continue };
            if let Some(fr) = choice["finish_reason"].as_str() {
                finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta") else { continue };

            // «Мысли» модели: llama-server кладёт их в reasoning_content
            // (в зависимости от reasoning_format — иногда в reasoning).
            let reasoning_piece = delta["reasoning_content"]
                .as_str()
                .or_else(|| delta["reasoning"].as_str());
            if let Some(r) = reasoning_piece {
                let cleaned = clean_model_text(r);
                if !cleaned.is_empty() {
                    reasoning.push_str(&cleaned);
                    on_delta(Delta::Reasoning(&cleaned));
                }
            }

            if let Some(c) = delta["content"].as_str() {
                let cleaned = clean_model_text(c);
                if !cleaned.is_empty() {
                    content.push_str(&cleaned);
                    on_delta(Delta::Content(&cleaned));
                }
            }

            if let Some(calls) = delta["tool_calls"].as_array() {
                for tc in calls {
                    let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                    while tool_acc.len() <= idx {
                        tool_acc.push(ToolCallAcc::default());
                    }
                    let acc = &mut tool_acc[idx];
                    if let Some(id) = tc["id"].as_str() {
                        if !id.is_empty() {
                            acc.id = id.to_string();
                        }
                    }
                    if let Some(name) = tc["function"]["name"].as_str() {
                        if !name.is_empty() {
                            // Имя обычно приходит целиком в первом фрагменте;
                            // на всякий случай берём самое длинное совпадение-префикс.
                            if acc.name.is_empty() || (name.len() > acc.name.len() && name.starts_with(&acc.name)) {
                                acc.name = name.to_string();
                            }
                        }
                    }
                    if let Some(args) = tc["function"]["arguments"].as_str() {
                        acc.arguments.push_str(args);
                    }
                }
            }
        }
        if done {
            break;
        }
    }

    let tool_calls = if tool_acc.is_empty() || cancelled {
        None
    } else {
        Some(
            tool_acc
                .into_iter()
                .enumerate()
                .map(|(i, acc)| ToolCall {
                    id: if acc.id.is_empty() { format!("call_{}", i) } else { acc.id },
                    kind: "function".into(),
                    function: FunctionCall { name: acc.name, arguments: acc.arguments },
                })
                .collect(),
        )
    };

    Ok(StreamOutcome {
        message: ChatMessage {
            role: "assistant".into(),
            content: if content.is_empty() { None } else { Some(content) },
            tool_calls,
            tool_call_id: None,
        },
        reasoning,
        usage,
        finish_reason,
        cancelled,
    })
}

fn snippet(text: &str) -> String {
    const MAX: usize = 300;
    let t = text.trim();
    if t.chars().count() <= MAX {
        format!(": {}", t)
    } else {
        let head: String = t.chars().take(MAX).collect();
        format!(": {}…", head)
    }
}
