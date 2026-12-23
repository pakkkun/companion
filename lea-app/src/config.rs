// Конфигурация приложения: профиль сервера, пути, сэмплирование.
// Все пути относительные разрешаются от корня репозитория; абсолютные — как есть.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Профиль запуска llama-server: fast (24K ctx) или long (32K ctx).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServerProfile {
    Fast,
    #[default]
    Long,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppConfig {
    /// Порт локального llama-server (OpenAI-совместимый API).
    pub port: u16,
    /// Активный профиль по умолчанию.
    #[serde(default)]
    pub profile: ServerProfile,
    /// Таймаут ожидания готовности сервера при холодном старте, сек.
    #[serde(default = "default_startup_timeout")]
    pub startup_timeout_secs: u64,
    /// Температура сэмплирования.
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Максимум токенов в ответе модели.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Максимум раундов «модель → инструмент → модель» за один ход.
    #[serde(default = "default_max_tool_rounds")]
    pub max_tool_rounds: u32,
    /// Путь к start-fast.bat.
    pub bat_fast: PathBuf,
    /// Путь к start-long.bat.
    pub bat_long: PathBuf,
    /// Путь к файлу персоны (lea.md с YAML-frontmatter).
    pub persona_path: PathBuf,
    /// Корни песочницы для файловых инструментов.
    #[serde(default)]
    pub allowed_roots: Vec<PathBuf>,
}

fn default_startup_timeout() -> u64 {
    240
}
fn default_temperature() -> f32 {
    0.7
}
fn default_max_tokens() -> u32 {
    2048
}
fn default_max_tool_rounds() -> u32 {
    6
}

impl AppConfig {
    /// Загружает config.toml: сначала рядом с исполняемым файлом,
    /// затем в каталоге исходников (для `cargo run`).
    pub fn load() -> anyhow::Result<Self> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("config.toml"));
            }
        }
        candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("config.toml"));
        candidates.push(PathBuf::from("config.toml"));

        for path in candidates {
            if path.is_file() {
                let text = std::fs::read_to_string(&path)?;
                let cfg: Self = toml::from_str(&text)
                    .map_err(|e| anyhow::anyhow!("{}: {}", path.display(), e))?;
                return Ok(cfg);
            }
        }
        anyhow::bail!("config.toml не найден (ряду с exe, в каталоге проекта или в cwd)");
    }

    /// bat-файл выбранного профиля.
    pub fn bat_for(&self, profile: ServerProfile) -> &Path {
        match profile {
            ServerProfile::Fast => &self.bat_fast,
            ServerProfile::Long => &self.bat_long,
        }
    }
}
