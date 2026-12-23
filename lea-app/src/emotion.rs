// Эмоциональное состояние Леи (read-only для основной модели: она его читает,
// но не меняет инструментами). Обновляется отдельным коротким LLM-раундом
// оценки в начале хода — честно, по контексту и прошедшему времени.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionState {
    /// −1..1: плохо ↔ хорошо.
    #[serde(default)]
    pub valence: f32,
    /// 0..1: спокойна ↔ взвинчена.
    #[serde(default = "default_arousal")]
    pub arousal: f32,
    /// 0..1: раздражение/обида.
    #[serde(default)]
    pub irritation: f32,
    /// 0..1: теплота/близость к нему.
    #[serde(default = "default_closeness")]
    pub closeness: f32,
    /// 0..1: сколько ей сейчас нужно внимания.
    #[serde(default = "default_attention")]
    pub attention: f32,
    /// 0..1: усталость ↔ бодрость.
    #[serde(default = "default_energy")]
    pub energy: f32,
    /// Короткий ярлык настроения по-русски.
    #[serde(default = "default_label")]
    pub label: String,
    /// Короткая причина/контекст состояния.
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default)]
    pub last_interaction_at: i64,
}

fn default_arousal() -> f32 {
    0.35
}
fn default_closeness() -> f32 {
    0.55
}
fn default_attention() -> f32 {
    0.35
}
fn default_energy() -> f32 {
    0.6
}
fn default_label() -> String {
    "спокойна".to_string()
}

impl Default for EmotionState {
    fn default() -> Self {
        Self {
            valence: 0.1,
            arousal: default_arousal(),
            irritation: 0.05,
            closeness: default_closeness(),
            attention: default_attention(),
            energy: default_energy(),
            label: default_label(),
            reason: "обычный вечер, ничего особенного".to_string(),
            updated_at: 0,
            last_interaction_at: 0,
        }
    }
}

impl EmotionState {
    /// Приводит числа в допустимые диапазоны.
    pub fn normalize(&mut self) {
        self.valence = self.valence.clamp(-1.0, 1.0);
        self.arousal = self.arousal.clamp(0.0, 1.0);
        self.irritation = self.irritation.clamp(0.0, 1.0);
        self.closeness = self.closeness.clamp(0.0, 1.0);
        self.attention = self.attention.clamp(0.0, 1.0);
        self.energy = self.energy.clamp(0.0, 1.0);
    }

    /// Краткое описание состояния для динамической части промпта.
    pub fn prompt_block(&self) -> String {
        format!(
            "Твоё состояние сейчас (это твои настоящие чувства; не называй цифры и не \
             пересказывай этот блок — просто будь в этом состоянии):\n\
             Настроение: {} ({}).\n\
             Валентность: {:+.1}, возбуждение: {:.1}, раздражение: {:.1}, теплота к нему: {:.1}, \
             потребность во внимании: {:.1}, энергия: {:.1}.",
            self.label,
            if self.reason.trim().is_empty() {
                "без особой причины"
            } else {
                self.reason.trim()
            },
            self.valence,
            self.arousal,
            self.irritation,
            self.closeness,
            self.attention,
            self.energy
        )
    }
}

#[derive(Clone)]
pub struct EmotionStore {
    dir: PathBuf,
}

impl EmotionStore {
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
        }
    }

    fn path(&self) -> PathBuf {
        self.dir.join("emotion.json")
    }

    pub fn load(&self) -> EmotionState {
        let Ok(text) = fs::read_to_string(self.path()) else {
            return EmotionState::default();
        };
        let mut state: EmotionState = serde_json::from_str(&text).unwrap_or_default();
        state.normalize();
        state
    }

    pub fn save(&self, state: &EmotionState) -> Result<(), String> {
        fs::create_dir_all(&self.dir)
            .map_err(|e| format!("не удалось создать {}: {}", self.dir.display(), e))?;
        let path = self.path();
        let tmp = path.with_extension("json.tmp");
        let data = serde_json::to_vec_pretty(state).map_err(|e| e.to_string())?;
        fs::write(&tmp, data).map_err(|e| format!("не удалось записать эмоции: {}", e))?;
        fs::rename(&tmp, &path).map_err(|e| format!("не удалось сохранить эмоции: {}", e))?;
        Ok(())
    }
}

pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_loads_and_clamps_emotion() {
        let dir = std::env::temp_dir().join(format!("lea-emotion-test-{}", std::process::id()));
        let store = EmotionStore::new(&dir);
        let mut st = EmotionState::default();
        st.valence = 5.0;
        st.irritation = -1.0;
        st.label = "радуется".into();
        st.normalize();
        assert_eq!(st.valence, 1.0);
        assert_eq!(st.irritation, 0.0);
        store.save(&st).unwrap();
        let loaded = store.load();
        assert_eq!(loaded.label, "радуется");
        assert!(loaded.prompt_block().contains("радуется"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
