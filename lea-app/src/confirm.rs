// Мост подтверждений для опасных инструментов (run_command, delete_path, move_path).
// Агент кладёт запрос и ждёт ответа, UI показывает модальное окно и отвечает.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use tokio::sync::oneshot;

pub struct ConfirmRequest {
    pub description: String,
    pub reply: Option<oneshot::Sender<bool>>,
}

struct Inner {
    enabled: bool,
    pending: VecDeque<ConfirmRequest>,
}

#[derive(Clone)]
pub struct ConfirmBridge {
    inner: Arc<Mutex<Inner>>,
}

impl Default for ConfirmBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfirmBridge {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                enabled: false,
                pending: VecDeque::new(),
            })),
        }
    }

    /// Включает подтверждения (GUI). В headless-режиме выключены: опасные
    /// инструменты там автоматически отклоняются.
    pub fn enable(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.enabled = true;
        }
    }

    /// Включены ли подтверждения (GUI). В headless опасные инструменты отклоняются,
    /// а write_file/edit_file выполняются без диалога (иначе отладка сломалась бы).
    pub fn is_enabled(&self) -> bool {
        self.inner.lock().map(|i| i.enabled).unwrap_or(false)
    }

    /// Спросить пользователя; true — разрешено.
    pub async fn ask(&self, description: String) -> bool {
        let (tx, rx) = oneshot::channel();
        {
            let Ok(mut inner) = self.inner.lock() else {
                return false;
            };
            if !inner.enabled {
                return false;
            }
            inner.pending.push_back(ConfirmRequest {
                description,
                reply: Some(tx),
            });
        }
        rx.await.unwrap_or(false)
    }

    /// Забрать следующий запрос для показа в UI.
    pub fn pop(&self) -> Option<ConfirmRequest> {
        self.inner.lock().ok()?.pending.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn disabled_bridge_denies() {
        let b = ConfirmBridge::new();
        assert!(!b.ask("тест".into()).await);
        assert!(b.pop().is_none());
    }
}
