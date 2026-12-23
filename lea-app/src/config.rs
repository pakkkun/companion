// Конфигурация приложения: профиль сервера, пути, сэмплирование, сжатие контекста.
// Все пути относительные разрешаются от корня репозитория; абсолютные — как есть.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Профиль запуска llama-server: fast (24K ctx) или long (32K ctx).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ServerProfile {
    Fast,
    #[default]
    Long,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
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
    /// Нуклеус-сэмплирование (top_p): ниже — меньше случайных токенов.
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Сколько самых вероятных токенов рассматривать (top_k).
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    /// Порог минимальной вероятности (min_p).
    #[serde(default = "default_min_p")]
    pub min_p: f32,
    /// Штраф за повторы (repeat_penalty): чуть выше 1.0 уменьшает зацикливания.
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f32,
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
    /// Каталог логов приложения (llama-server.log и т.п.).
    #[serde(default = "default_log_dir")]
    pub log_dir: PathBuf,
    /// Доля заполнения контекста, после которой история автоматически сжимается.
    #[serde(default = "default_compact_ratio")]
    pub compact_ratio: f32,
    /// Сколько последних сообщений оставлять нетронутыми при сжатии.
    #[serde(default = "default_compact_keep_recent")]
    pub compact_keep_recent: usize,
    /// Максимум токенов на сводку при сжатии контекста.
    #[serde(default = "default_compact_max_tokens")]
    pub compact_max_tokens: u32,
    /// Период опроса метрик сервера в GUI, мс.
    #[serde(default = "default_metrics_interval_ms")]
    pub metrics_interval_ms: u64,
    /// Сколько строк лога сервера показывать в UI.
    #[serde(default = "default_log_tail_lines")]
    pub log_tail_lines: usize,
    /// Уровень подробности лога llama-server (передаётся через LLAMA_ARG_LOG_VERBOSITY).
    /// На 4 сервер печатает memory breakdown (веса/KV/compute) в наш лог.
    #[serde(default)]
    pub log_verbosity: Option<u32>,
    /// Запасной предел контекста, если /props сервера недоступен.
    #[serde(default = "default_context_tokens_fallback")]
    pub context_tokens_fallback: u32,
    /// Каталог с JSON-файлами чатов (относительно корня репозитория).
    #[serde(default = "default_chats_dir")]
    pub chats_dir: PathBuf,
    /// Каталог долговременной памяти (относительно корня репозитория).
    #[serde(default = "default_memory_dir")]
    pub memory_dir: PathBuf,
    /// Максимум символов результата инструмента, который уходит в контекст.
    /// Более длинный вывод сохраняется в logs/lea-app/tool-results/ и обрезается.
    #[serde(default = "default_tool_output_max_chars")]
    pub tool_output_max_chars: usize,
    /// Резерв токенов под ответ и служебные сообщения при расчёте порога сжатия.
    #[serde(default = "default_context_reserve_tokens")]
    pub context_reserve_tokens: u32,
    /// Сколько записей долговременной памяти автоматически подмешивать в контекст.
    #[serde(default = "default_memory_inject_limit")]
    pub memory_inject_limit: usize,
    /// Каталог резервных копий чатов и памяти (относительно корня репозитория).
    #[serde(default = "default_backups_dir")]
    pub backups_dir: PathBuf,
    /// Сколько последних резервных копий хранить.
    #[serde(default = "default_backups_keep")]
    pub backups_keep: usize,
    /// Максимум символов текста из прикреплённого drag&drop файла.
    #[serde(default = "default_attachment_max_chars")]
    pub attachment_max_chars: usize,
}

fn default_startup_timeout() -> u64 {
    240
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.9
}
fn default_top_k() -> u32 {
    20
}
fn default_min_p() -> f32 {
    0.05
}
fn default_repeat_penalty() -> f32 {
    1.05
}
fn default_max_tokens() -> u32 {
    4096
}
fn default_max_tool_rounds() -> u32 {
    12
}
fn default_log_dir() -> PathBuf {
    PathBuf::from("logs/lea-app")
}
fn default_compact_ratio() -> f32 {
    0.72
}
fn default_compact_keep_recent() -> usize {
    4
}
fn default_compact_max_tokens() -> u32 {
    2048
}
fn default_metrics_interval_ms() -> u64 {
    1500
}
fn default_log_tail_lines() -> usize {
    2000
}
fn default_context_tokens_fallback() -> u32 {
    32_768
}
fn default_chats_dir() -> PathBuf {
    PathBuf::from("chats")
}
fn default_memory_dir() -> PathBuf {
    PathBuf::from("memory")
}
fn default_tool_output_max_chars() -> usize {
    3000
}
fn default_context_reserve_tokens() -> u32 {
    512
}
fn default_memory_inject_limit() -> usize {
    4
}
fn default_backups_dir() -> PathBuf {
    PathBuf::from("backups")
}
fn default_backups_keep() -> usize {
    10
}
fn default_attachment_max_chars() -> usize {
    100_000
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
                let mut cfg: Self = toml::from_str(&text)
                    .map_err(|e| anyhow::anyhow!("{}: {}", path.display(), e))?;
                if cfg.log_dir.is_relative() {
                    // Относительные пути — от корня репозитория, а не от cwd/каталога exe.
                    cfg.log_dir = repo_root().join(&cfg.log_dir);
                }
                if cfg.chats_dir.is_relative() {
                    cfg.chats_dir = repo_root().join(&cfg.chats_dir);
                }
                if cfg.memory_dir.is_relative() {
                    cfg.memory_dir = repo_root().join(&cfg.memory_dir);
                }
                if cfg.backups_dir.is_relative() {
                    cfg.backups_dir = repo_root().join(&cfg.backups_dir);
                }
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

    /// Путь к лог-файлу llama-server.
    pub fn server_log_path(&self) -> PathBuf {
        self.log_dir.join("llama-server.log")
    }

    /// Сохраняет текущие настройки в config.toml (рядом с исходниками приложения).
    pub fn save(&self) -> anyhow::Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.toml");
        let text = toml::to_string_pretty(self)
            .map_err(|e| anyhow::anyhow!("не удалось сериализовать конфиг: {}", e))?;
        std::fs::write(&path, text)
            .map_err(|e| anyhow::anyhow!("не удалось записать {}: {}", path.display(), e))?;
        Ok(())
    }
}

/// Корень репозитория: родитель каталога lea-app.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}
