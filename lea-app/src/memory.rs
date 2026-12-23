// Долговременная память: небольшие факты о пользователе и договорённостях.
// Хранится в memory/memory.json (вне git). Поиск — по ключевым словам,
// без внешних зависимостей и векторной БД.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub created_at: i64,
    /// Важность 0..1 (влияет на ранжирование при поиске).
    #[serde(default = "default_importance")]
    pub importance: f32,
    /// Срок жизни (unix ms); None/0 — бессрочно.
    #[serde(default)]
    pub expires_at: Option<i64>,
}

fn default_importance() -> f32 {
    0.5
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct MemoryFile {
    #[serde(default)]
    entries: Vec<MemoryEntry>,
}

#[derive(Clone)]
pub struct MemoryStore {
    dir: PathBuf,
}

impl MemoryStore {
    pub fn new(dir: &Path) -> Self {
        Self { dir: dir.to_path_buf() }
    }

    fn path(&self) -> PathBuf {
        self.dir.join("memory.json")
    }

    fn load(&self) -> Vec<MemoryEntry> {
        let Ok(text) = fs::read_to_string(self.path()) else {
            return Vec::new();
        };
        serde_json::from_str::<MemoryFile>(&text)
            .map(|f| f.entries)
            .unwrap_or_default()
    }

    fn save(&self, entries: &[MemoryEntry]) -> Result<(), String> {
        fs::create_dir_all(&self.dir).map_err(|e| format!("не удалось создать {}: {}", self.dir.display(), e))?;
        let path = self.path();
        let tmp = path.with_extension("json.tmp");
        let data = serde_json::to_vec_pretty(&MemoryFile { entries: entries.to_vec() })
            .map_err(|e| e.to_string())?;
        fs::write(&tmp, data).map_err(|e| format!("не удалось записать память: {}", e))?;
        fs::rename(&tmp, &path).map_err(|e| format!("не удалось сохранить память: {}", e))?;
        Ok(())
    }

    /// Добавляет факт; точный дубль или почти-дубль не плодим.
    pub fn add(&self, text: &str, tags: Vec<String>) -> Result<MemoryEntry, String> {
        self.add_with(text, tags, 0.5, None)
    }

    /// Добавляет факт с важностью и сроком жизни (None — бессрочно).
    pub fn add_with(
        &self,
        text: &str,
        tags: Vec<String>,
        importance: f32,
        expires_at: Option<i64>,
    ) -> Result<MemoryEntry, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("текст для запоминания пуст".into());
        }
        let mut entries = self.load();
        let low = text.to_lowercase();
        if let Some(existing) = entries.iter().find(|e| e.text.trim().to_lowercase() == low) {
            return Ok(existing.clone());
        }
        // Почти-дубли (например, «любимый цвет — синий» и «любимый цвет синий») не плодим.
        let new_tokens = tokenize(text);
        if let Some(existing) = entries
            .iter()
            .find(|e| jaccard(&new_tokens, &tokenize(&e.text)) >= 0.8)
        {
            return Ok(existing.clone());
        }
        let now = now_millis();
        let entry = MemoryEntry {
            id: format!("mem-{}", now),
            text: text.to_string(),
            tags: tags
                .into_iter()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect(),
            created_at: now,
            importance: importance.clamp(0.0, 1.0),
            expires_at,
        };
        entries.push(entry.clone());
        self.save(&entries)?;
        Ok(entry)
    }

    /// Все записи памяти (свежие сверху), без истёкших.
    pub fn all(&self) -> Vec<MemoryEntry> {
        let now = now_millis();
        let mut entries = self.load();
        entries.retain(|e| is_active(e, now));
        entries.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        entries
    }

    /// Удалить запись по id.
    pub fn delete(&self, id: &str) -> Result<(), String> {
        let mut entries = self.load();
        let before = entries.len();
        entries.retain(|e| e.id != id);
        if entries.len() == before {
            return Err("запись не найдена".into());
        }
        self.save(&entries)
    }

    /// Обновить текст записи по id.
    pub fn update(&self, id: &str, text: &str) -> Result<(), String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("текст не может быть пустым".into());
        }
        let mut entries = self.load();
        let Some(entry) = entries.iter_mut().find(|e| e.id == id) else {
            return Err("запись не найдена".into());
        };
        entry.text = text.to_string();
        self.save(&entries)
    }

    /// Поиск по ключевым словам (с грубым стеммингом по первым 4 символам).
    pub fn search(&self, query: &str, limit: usize) -> Vec<MemoryEntry> {
        let now = now_millis();
        let entries: Vec<MemoryEntry> = self
            .load()
            .into_iter()
            .filter(|e| is_active(e, now))
            .collect();
        let limit = limit.max(1);
        if query.trim().is_empty() {
            let mut all = entries;
            all.sort_by(|a, b| b.created_at.cmp(&a.created_at));
            all.truncate(limit);
            return all;
        }
        let q_tokens = tokenize(query);
        let q_low = query.trim().to_lowercase();
        let mut scored: Vec<(i32, MemoryEntry)> = entries
            .into_iter()
            .filter_map(|e| {
                let hay = format!("{} {}", e.text, e.tags.join(" ")).to_lowercase();
                let mut score = 0;
                if hay.contains(&q_low) {
                    score += 5;
                }
                for token in &q_tokens {
                    if hay.contains(token.as_str()) {
                        score += 3;
                    } else {
                        let prefix: String = token.chars().take(4).collect();
                        if prefix.chars().count() >= 4 && hay.contains(&prefix) {
                            score += 2;
                        }
                    }
                }
                if score > 0 {
                    score += (e.importance.clamp(0.0, 1.0) * 4.0) as i32;
                    Some((score, e))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.created_at.cmp(&a.1.created_at)));
        scored.into_iter().take(limit).map(|(_, e)| e).collect()
    }
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(|w| w.to_lowercase())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn is_active(e: &MemoryEntry, now: i64) -> bool {
    match e.expires_at {
        Some(t) if t > 0 => t > now,
        _ => true,
    }
}

fn jaccard(a: &[String], b: &[String]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.iter().filter(|t| b.contains(t)).count();
    let union = a.len() + b.len() - inter;
    inter as f32 / union.max(1) as f32
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_and_searches_memory() {
        let dir = std::env::temp_dir().join(format!("lea-memory-test-{}", std::process::id()));
        let store = MemoryStore::new(&dir);
        store.add("Пользователя зовут Тест, любимый цвет — синий", vec!["профиль".into()]).unwrap();
        store.add("Любимый кот — Пушок", vec![]).unwrap();
        let hits = store.search("как зовут пользователя?", 3);
        assert!(!hits.is_empty());
        assert!(hits[0].text.contains("Тест"));
        let hits = store.search("Пушок", 3);
        assert_eq!(hits.len(), 1);
        // Дубль и почти-дубль не создаются.
        store.add("Любимый кот — Пушок", vec![]).unwrap();
        store.add("Любимый кот Пушок", vec![]).unwrap();
        assert_eq!(store.search("", 10).len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
