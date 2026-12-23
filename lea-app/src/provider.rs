// OpenAI-совместимый клиент: /v1/chat/completions со стримингом (SSE).
// Стриминг tool_calls: фрагменты аргументов приходят частями по index —
// склеиваем в цельные вызовы по мере потока.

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
}

/// Промежуточный аккумулятор одного tool_call (фрагменты по index).
#[derive(Default)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

/// Один стриминговый запрос к модели. Контент отдаётся колбэком по частям,
/// в конце возвращается полное сообщение (с собранными tool_calls, если были).
pub async fn chat_stream(
    client: &reqwest::Client,
    cfg: &crate::config::AppConfig,
    messages: &[ChatMessage],
    tools: Option<Vec<Value>>,
    mut on_content: impl FnMut(&str),
) -> anyhow::Result<ChatMessage> {
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", cfg.port);

    let mut body = json!({
        "model": "local",
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": true,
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
    let mut tool_acc: Vec<ToolCallAcc> = Vec::new();
    let mut done = false;

    while let Some(chunk) = stream.next().await {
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

            let Some(delta) = v["choices"][0].get("delta") else { continue };

            if let Some(c) = delta["content"].as_str() {
                if !c.is_empty() {
                    content.push_str(c);
                    on_content(c);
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

    let tool_calls = if tool_acc.is_empty() {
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

    Ok(ChatMessage {
        role: "assistant".into(),
        content: if content.is_empty() { None } else { Some(content) },
        tool_calls,
        tool_call_id: None,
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
