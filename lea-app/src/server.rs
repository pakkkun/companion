// Менеджер жизненного цикла llama-server: проверка :port/health,
// автозапуск выбранного .bat-профиля, ожидание готовности, остановка.

use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::process::{Child, Command};

use crate::config::{AppConfig, ServerProfile};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerState {
    Unknown,
    Starting,
    Ready,
    Failed(String),
}

pub struct ServerManager {
    cfg: AppConfig,
    profile: ServerProfile,
    child: Option<Child>,
}

impl ServerManager {
    pub fn new(cfg: AppConfig, profile: ServerProfile) -> Self {
        Self { cfg, profile, child: None }
    }

    pub fn set_profile(&mut self, profile: ServerProfile) {
        self.profile = profile;
    }

    /// Жив ли сервер на порту (OpenAI-совместимый /health).
    pub async fn is_alive(&self) -> bool {
        let url = format!("http://127.0.0.1:{}/health", self.cfg.port);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .ok();
        match client {
            Some(c) => matches!(c.get(&url).send().await, Ok(r) if r.status().is_success()),
            None => false,
        }
    }

    /// Гарантированно поднимает сервер: если мёртв — запускает .bat и ждёт готовности.
    /// Возвращает состояние; при успехе Ready.
    pub async fn ensure_running(&mut self) -> Result<(), String> {
        if self.is_alive().await {
            return Ok(());
        }
        // Если ранее запущенный нами процесс умер — чистим труп, чтобы не плодить зомби.
        self.reap_dead_child().await;

        let bat = self.cfg.bat_for(self.profile);
        if !bat.is_file() {
            return Err(format!("bat-файл профиля не найден: {}", bat.display()));
        }

        // cmd /c .bat — так батники запускаются с их pushd/окружением;
        // CREATE_NO_WINDOW, чтобы не мигать консолью поверх GUI.
        let child = Command::new("cmd")
            .args(["/c", &bat.to_string_lossy()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("не удалось запустить {}: {}", bat.display(), e))?;
        self.child = Some(child);

        // Холодный старт читает ~27 ГБ с диска: ждём до startup_timeout_secs.
        let deadline = Instant::now() + Duration::from_secs(self.cfg.startup_timeout_secs);
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_secs(2)).await;
            if self.is_alive().await {
                return Ok(());
            }
            // Если наш процесс умер на старте — дальше ждать бессмысленно.
            if let Some(child) = self.child.as_mut() {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        return Err(format!(
                            "llama-server завершился при старте (код {})",
                            status.code().unwrap_or(-1)
                        ));
                    }
                    Ok(None) => {}
                    Err(e) => return Err(format!("ошибка ожидания процесса: {}", e)),
                }
            }
        }
        Err(format!(
            "сервер не ответил за {} с (порт {})",
            self.cfg.startup_timeout_secs, self.cfg.port
        ))
    }

    /// Останавливает сервер, только если его запустили мы сами (свой процесс).
    /// Чужой llama-server не трогаем — правило проекта.
    pub async fn stop_owned(&mut self) -> bool {
        match self.child.as_mut() {
            None => false,
            Some(child) => {
                if let Ok(Some(_)) = child.try_wait() {
                    self.child = None;
                    return false;
                }
                // Убиваем всё дерево cmd → llama-server, а не только cmd.
                if let Some(pid) = child.id() {
                    let _ = Command::new("taskkill")
                        .args(["/pid", &pid.to_string(), "/t", "/f"])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .await;
                }
                let _ = child.wait().await;
                self.child = None;
                true
            }
        }
    }

    async fn reap_dead_child(&mut self) {
        if let Some(child) = self.child.as_mut() {
            if let Ok(Some(_)) = child.try_wait() {
                self.child = None;
            }
        }
    }
}

// Windows: не показывать консоль дочернего cmd.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;
#[cfg(not(windows))]
const CREATE_NO_WINDOW: u32 = 0;
