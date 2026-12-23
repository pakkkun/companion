// Хранилище чатов: каждый чат — отдельный JSON-файл в папке chats/.
// Храним и историю для модели (ChatMessage), и ленту для UI (ChatItem),
// чтобы после перезапуска приложения диалог выглядел ровно так же.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::provider::ChatMessage;
use crate::ChatItem;

/// Полный сохранённый чат.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredChat {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(default)]
    pub history: Vec<ChatMessage>,
    #[serde(default)]
    pub chat: Vec<ChatItem>,
    /// Индексы закреплённых элементов ленты.
    #[serde(default)]
    pub pinned: Vec<usize>,
}

/// Краткая карточка чата для списка в сайдбаре.
#[derive(Debug, Clone)]
pub struct ChatMeta {
    pub id: String,
    pub title: String,
    pub updated_at: i64,
}

pub struct ChatStore {
    dir: PathBuf,
}

impl ChatStore {
    pub fn new(dir: &Path) -> Self {
        Self { dir: dir.to_path_buf() }
    }

    /// Новый уникальный id: время в миллисекундах + счётчик на случай совпадения.
    pub fn new_id() -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        format!("{}-{}", now_millis_inner(), n)
    }

    pub fn now_millis() -> i64 {
        now_millis_inner()
    }

    pub fn delete(&self, id: &str) -> std::io::Result<()> {
        let path = self.path_for(id);
        if path.exists() {
            fs::remove_file(path)?;
        }
        self.clear_plan(id);
        Ok(())
    }

    /// Убираем план удалённого чата, чтобы не копился мусор.
    fn clear_plan(&self, id: &str) {
        let safe: String = id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        // Планы лежат в chats/plans/ (рядом с файлами чатов).
        if let Some(parent) = self.dir.parent() {
            let plan = parent.join("plans").join(format!("{}.json", safe));
            let _ = fs::remove_file(plan);
        }
    }

    fn path_for(&self, id: &str) -> PathBuf {
        // id генерируем сами (цифры и дефис), но на всякий случай чистим путь.
        let safe: String = id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        self.dir.join(format!("{}.json", safe))
    }

    /// Все чаты, свежие сверху.
    pub fn list(&self) -> Vec<ChatMeta> {
        let mut out = Vec::new();
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return out;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else { continue };
            let Ok(chat) = serde_json::from_str::<StoredChat>(&text) else { continue };
            out.push(ChatMeta {
                id: chat.id,
                title: chat.title,
                updated_at: chat.updated_at,
            });
        }
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        out
    }

    pub fn load(&self, id: &str) -> Option<StoredChat> {
        let text = fs::read_to_string(self.path_for(id)).ok()?;
        serde_json::from_str(&text).ok()
    }

    /// Атомарная запись: сначала во временный файл, потом rename поверх.
    pub fn save(&self, chat: &StoredChat) -> std::io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let path = self.path_for(&chat.id);
        let tmp = path.with_extension("json.tmp");
        let data = serde_json::to_vec_pretty(chat)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_and_loads_chat() {
        let dir = std::env::temp_dir().join(format!("lea-chats-test-{}", std::process::id()));
        let store = ChatStore::new(&dir);
        let chat = StoredChat {
            id: ChatStore::new_id(),
            title: "Привет".into(),
            created_at: 1000,
            updated_at: 2000,
            history: vec![ChatMessage::user("привет")],
            chat: vec![ChatItem::User("привет".into())],
            pinned: Vec::new(),
        };
        store.save(&chat).unwrap();
        let list = store.list();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Привет");
        let loaded = store.load(&chat.id).unwrap();
        assert_eq!(loaded.history.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn now_millis_inner() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
