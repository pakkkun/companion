// Менеджер жизненного цикла llama-server: проверка :port/health,
// автозапуск выбранного .bat-профиля с перенаправлением вывода в лог,
// ожидание готовности, остановка (своего процесса или проверенного чужого
// llama-server на нашем порту), сбор метрик для панели сервера.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt as _;

use tokio::process::{Child, Command};

use crate::config::{AppConfig, ServerProfile};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerState {
    Unknown,
    Starting,
    Ready,
    Stopped,
    Failed(String),
}

/// Итог попытки остановить сервер.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopOutcome {
    StoppedOwned,
    StoppedExternal { pid: u32, name: String },
    NotRunning,
    Refused(String),
}

/// Разбивка памяти из лога llama-server (строка memory breakdown, CUDA-устройство).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VramBreakdown {
    pub device: String,
    pub total_mib: i64,
    pub free_mib: i64,
    pub self_mib: i64,
    pub model_mib: i64,
    pub context_mib: i64,
    pub compute_mib: i64,
    pub unaccounted_mib: i64,
}

/// Снимок состояния сервера для панели «Сервер».
#[derive(Debug, Clone, Default)]
pub struct ServerMetrics {
    pub alive: bool,
    pub n_ctx: Option<u32>,
    pub total_slots: Option<u32>,
    pub busy_slots: Option<u32>,
    pub model_name: Option<String>,
    pub model_path: Option<String>,
    pub model_ftype: Option<String>,
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    pub breakdown: Option<VramBreakdown>,
    /// Оперативная память всей системы (MiB).
    pub ram_used_mib: Option<u64>,
    pub ram_total_mib: Option<u64>,
    pub ram_free_mib: Option<u64>,
}

pub struct ServerManager {
    cfg: AppConfig,
    profile: ServerProfile,
    child: Option<Child>,
    log_path: PathBuf,
}

impl ServerManager {
    pub fn new(cfg: AppConfig, profile: ServerProfile) -> Self {
        let log_path = cfg.server_log_path();
        Self { cfg, profile, child: None, log_path }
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
    /// Вывод процесса пишется в log_dir/llama-server.log (его смотрит вкладка «Логи»).
    pub async fn ensure_running(&mut self) -> Result<(), String> {
        if self.is_alive().await {
            return Ok(());
        }
        // Если прошлый запуск приложения оставил наш llama-server (аварийное завершение),
        // гасим его перед новым стартом.
        self.cleanup_stale_owned().await;
        // Если ранее запущенный нами процесс умер — чистим труп, чтобы не плодить зомби.
        self.reap_dead_child().await;

        let bat = self.cfg.bat_for(self.profile);
        if !bat.is_file() {
            return Err(format!("bat-файл профиля не найден: {}", bat.display()));
        }

        let (out_file, err_file) = self.open_log().map_err(|e| {
            format!("не удалось открыть лог {}: {}", self.log_path.display(), e)
        })?;

        // cmd /c .bat — так батники запускаются с их pushd/окружением;
        // CREATE_NO_WINDOW, чтобы не мигать консолью поверх GUI.
        let mut cmd = Command::new("cmd");
        cmd.args(["/c", &bat.to_string_lossy()])
            .stdin(Stdio::null())
            .stdout(Stdio::from(out_file))
            .stderr(Stdio::from(err_file))
            .creation_flags(CREATE_NO_WINDOW);
        if let Some(lv) = self.cfg.log_verbosity {
            // Уровень подробности llama-server наследуется из окружения дочернего cmd;
            // на 4 в лог попадает разбивка VRAM (memory breakdown).
            cmd.env("LLAMA_ARG_LOG_VERBOSITY", lv.to_string());
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("не удалось запустить {}: {}", bat.display(), e))?;
        self.child = Some(child);

        // Холодный старт читает ~27 ГБ с диска: ждём до startup_timeout_secs.
        let deadline = Instant::now() + Duration::from_secs(self.cfg.startup_timeout_secs);
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_secs(2)).await;
            if self.is_alive().await {
                // Запоминаем PID слушающего llama-server: если приложение упадёт
                // или его убьют, следующий запуск сможет погасить именно наш сервер.
                if let Some(pid) = find_listening_pid(self.cfg.port).await {
                    self.write_owned_marker(pid);
                }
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

    /// Открывает лог на перезапись и пишет заголовок запуска.
    fn open_log(&self) -> std::io::Result<(std::fs::File, std::fs::File)> {
        if let Some(dir) = self.log_path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.log_path)?;
        let _ = writeln!(
            file,
            "=== lea-app: запуск llama-server, профиль {:?}, {} ===",
            self.profile,
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S")
        );
        let clone = file.try_clone()?;
        Ok((file, clone))
    }

    /// Синхронно гасит только наш дочерний процесс (вызывается при выходе из приложения).
    pub fn kill_owned_blocking(&mut self) {
        self.clear_owned_marker();
        let Some(child) = self.child.as_mut() else {
            return;
        };
        if let Ok(Some(_)) = child.try_wait() {
            self.child = None;
            return;
        }
        if let Some(pid) = child.id() {
            let _ = std::process::Command::new("taskkill")
                .args(["/pid", &pid.to_string(), "/t", "/f"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        self.child = None;
    }

    fn owned_marker_path(&self) -> PathBuf {
        self.log_path.with_file_name("server.owned")
    }

    fn write_owned_marker(&self, pid: u32) {
        if let Some(dir) = self.log_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(self.owned_marker_path(), pid.to_string());
    }

    fn read_owned_marker(&self) -> Option<u32> {
        std::fs::read_to_string(self.owned_marker_path())
            .ok()?
            .trim()
            .parse::<u32>()
            .ok()
    }

    fn clear_owned_marker(&self) {
        let _ = std::fs::remove_file(self.owned_marker_path());
    }

    /// Гасит llama-server, который остался от прошлого аварийного запуска приложения.
    /// Трогаем только процесс с тем же PID, что мы записали, и только llama-server.
    async fn cleanup_stale_owned(&mut self) {
        let Some(stale_pid) = self.read_owned_marker() else {
            return;
        };
        if self.is_alive().await {
            if let Some(listen_pid) = find_listening_pid(self.cfg.port).await {
                if listen_pid == stale_pid {
                    if let Some(name) = process_name(listen_pid).await {
                        if name.to_ascii_lowercase().contains("llama-server") {
                            kill_pid(listen_pid).await;
                            for _ in 0..25 {
                                tokio::time::sleep(Duration::from_millis(200)).await;
                                if !self.is_alive().await {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.clear_owned_marker();
    }

    /// Останавливает сервер, только если его запустили мы сами (свой процесс).
    pub async fn stop_owned(&mut self) -> bool {
        match self.child.as_mut() {
            None => false,
            Some(child) => {
                if let Ok(Some(_)) = child.try_wait() {
                    self.child = None;
                    self.clear_owned_marker();
                    return false;
                }
                // Убиваем всё дерево cmd → llama-server, а не только cmd.
                if let Some(pid) = child.id() {
                    kill_pid(pid).await;
                }
                let _ = child.wait().await;
                self.child = None;
                self.clear_owned_marker();
                true
            }
        }
    }

    /// Останавливает сервер: свой процесс, либо чужой llama-server на нашем порту
    /// (после проверки имени процесса — чужие программы не трогаем).
    pub async fn stop(&mut self) -> StopOutcome {
        if self.stop_owned().await {
            return StopOutcome::StoppedOwned;
        }
        // Сервер мог быть запущен прошлым экземпляром приложения (PID в маркере):
        // для такого случая тоже считаем его «нашим» и останавливаем.
        self.cleanup_stale_owned().await;
        if !self.is_alive().await {
            return StopOutcome::NotRunning;
        }
        let Some(pid) = find_listening_pid(self.cfg.port).await else {
            return StopOutcome::Refused(format!(
                "сервер отвечает, но слушающий процесс на порту {} не найден",
                self.cfg.port
            ));
        };
        let Some(name) = process_name(pid).await else {
            return StopOutcome::Refused(format!(
                "не удалось определить процесс с PID {}",
                pid
            ));
        };
        if !name.to_ascii_lowercase().contains("llama-server") {
            return StopOutcome::Refused(format!(
                "порт {} занят процессом {} (PID {}) — это не llama-server, не трогаю",
                self.cfg.port, name, pid
            ));
        }
        kill_pid(pid).await;
        for _ in 0..30 {
            tokio::time::sleep(Duration::from_millis(200)).await;
            if !self.is_alive().await {
                return StopOutcome::StoppedExternal { pid, name };
            }
        }
        StopOutcome::Refused(format!(
            "llama-server (PID {}) не завершился за 6 с",
            pid
        ))
    }

    async fn reap_dead_child(&mut self) {
        if let Some(child) = self.child.as_mut() {
            if let Ok(Some(_)) = child.try_wait() {
                self.child = None;
            }
        }
    }
}

/// Собирает метрики сервера для панели: /health, /props, /slots, nvidia-smi
/// и последнюю известную разбивку VRAM из лога llama-server.
pub async fn fetch_metrics(cfg: &AppConfig, log_path: &Path) -> ServerMetrics {
    let mut m = ServerMetrics::default();

    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    else {
        return m;
    };
    let base = format!("http://127.0.0.1:{}", cfg.port);

    m.alive = matches!(client.get(format!("{}/health", base)).send().await, Ok(r) if r.status().is_success());

    if m.alive {
        if let Ok(v) = client.get(format!("{}/props", base)).send().await {
            if let Ok(v) = v.json::<serde_json::Value>().await {
                m.n_ctx = v["default_generation_settings"]["n_ctx"].as_u64().map(|n| n as u32);
                m.total_slots = v["total_slots"].as_u64().map(|n| n as u32);
                let path = v["model_path"].as_str().or_else(|| v["model_alias"].as_str()).map(str::to_string);
                if let Some(p) = &path {
                    m.model_name = Path::new(p)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .or_else(|| Some(p.clone()));
                }
                m.model_path = path;
                m.model_ftype = v["model_ftype"].as_str().map(str::to_string);
            }
        }
        if let Ok(resp) = client.get(format!("{}/slots", base)).send().await {
            if let Ok(serde_json::Value::Array(slots)) = resp.json::<serde_json::Value>().await {
                let busy = slots.iter().filter(|s| s["is_processing"].as_bool().unwrap_or(false)).count();
                m.busy_slots = Some(busy as u32);
            }
        }
    }

    if let Some((used, total, free)) = query_nvidia_smi().await {
        m.vram_used_mib = Some(used);
        m.vram_total_mib = Some(total);
        m.vram_free_mib = Some(free);
    }
    m.breakdown = parse_memory_breakdown(log_path);
    if let Some((used, total, free)) = query_system_ram() {
        m.ram_used_mib = Some(used);
        m.ram_total_mib = Some(total);
        m.ram_free_mib = Some(free);
    }
    m
}

/// Оперативная память системы: (used, total, free) в МиБ.
#[cfg(windows)]
fn query_system_ram() -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return None;
    }
    let total = status.ullTotalPhys / (1024 * 1024);
    let free = status.ullAvailPhys / (1024 * 1024);
    let used = total.saturating_sub(free);
    Some((used, total, free))
}

#[cfg(not(windows))]
fn query_system_ram() -> Option<(u64, u64, u64)> {
    None
}

/// `nvidia-smi --query-gpu=memory.used,memory.total,memory.free` (MiB).
async fn query_nvidia_smi() -> Option<(u64, u64, u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .await
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let nums: Vec<u64> = line
        .split(',')
        .filter_map(|p| p.trim().parse::<u64>().ok())
        .collect();
    if nums.len() >= 3 {
        Some((nums[0], nums[1], nums[2]))
    } else {
        None
    }
}

/// Ищет последнюю таблицу `memory breakdown` в логе и достаёт строку CUDA-устройства:
/// `| - CUDA0 (RTX 4060) | 8187 = 7107 + (5955 = 4810 + 596 + 549) + -4875 |`
/// Порядок чисел: total, free, self, model, context, compute, unaccounted.
fn parse_memory_breakdown(log_path: &Path) -> Option<VramBreakdown> {
    const TAIL_BYTES: u64 = 512 * 1024;
    let mut file = std::fs::File::open(log_path).ok()?;
    let len = file.metadata().ok()?.len();
    if len > TAIL_BYTES {
        file.seek(SeekFrom::Start(len - TAIL_BYTES)).ok()?;
    }
    let mut buf = Vec::with_capacity(TAIL_BYTES as usize);
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    text.lines().rev().find_map(parse_breakdown_line)
}

/// Разбирает строку лога с CUDA-строкой таблицы memory breakdown.
fn parse_breakdown_line(line: &str) -> Option<VramBreakdown> {
    // Строка лога с префиксом: "0.00.976.595 I common_memory_breakdown_print: | - CUDA0 ... |"
    let pos = line.find('|')?;
    let trimmed = line[pos..].trim();
    if !trimmed.contains("CUDA") {
        return None;
    }
    let cells: Vec<&str> = trimmed.split('|').collect();
    if cells.len() < 3 {
        return None;
    }
    let device = cells[1].trim().trim_start_matches('-').trim().to_string();
    let nums: Vec<i64> = cells[2]
        .split_whitespace()
        .filter_map(|tok| tok.trim_matches(|c| c == '(' || c == ')').parse::<i64>().ok())
        .collect();
    if nums.len() < 6 {
        return None;
    }
    Some(VramBreakdown {
        device,
        total_mib: nums[0],
        free_mib: nums[1],
        self_mib: nums[2],
        model_mib: nums[3],
        context_mib: nums[4],
        compute_mib: nums[5],
        unaccounted_mib: nums.get(6).copied().unwrap_or(0),
    })
}

/// PID процесса, слушающего 127.0.0.1/0.0.0.0:port (через netstat -ano).
async fn find_listening_pid(port: u16) -> Option<u32> {
    let out = Command::new("netstat")
        .args(["-ano", "-p", "tcp"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .await
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let suffix = format!(":{}", port);
    for line in text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 5 || cols[0] != "TCP" {
            continue;
        }
        // Локальный адрес вида 127.0.0.1:8080 или [::]:8080.
        if !cols[1].ends_with(&suffix) {
            continue;
        }
        if !cols[3].eq_ignore_ascii_case("LISTENING") {
            continue;
        }
        if let Ok(pid) = cols[4].parse::<u32>() {
            return Some(pid);
        }
    }
    None
}

/// Имя процесса по PID через tasklist (CSV: "llama-server.exe","15892",...).
async fn process_name(pid: u32) -> Option<String> {
    let filter = format!("PID eq {}", pid);
    let out = Command::new("tasklist")
        .args(["/FI", &filter, "/FO", "CSV", "/NH"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .await
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
    let name = line.split(',').next()?.trim().trim_matches('"');
    if name.is_empty() || name.starts_with("INFO:") || name.starts_with('«') {
        None
    } else {
        Some(name.to_string())
    }
}

async fn kill_pid(pid: u32) {
    let _ = Command::new("taskkill")
        .args(["/pid", &pid.to_string(), "/t", "/f"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .await;
}

// Windows: не показывать консоль дочернего процесса.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;
#[cfg(not(windows))]
const CREATE_NO_WINDOW: u32 = 0;

/// Вешает приложение в Job Object с KILL_ON_JOB_CLOSE: ОС сама завершит
/// дочерний llama-server при любом выходе приложения, даже аварийном.
pub fn install_kill_on_close_job() {
    #[cfg(windows)]
    {
        if let Err(e) = job::install_kill_on_close() {
            eprintln!("job object: {}", e);
        }
    }
}

#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    struct Job(HANDLE);
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}
    impl Drop for Job {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    static JOB: OnceLock<Job> = OnceLock::new();

    pub fn install_kill_on_close() -> Result<(), String> {
        if JOB.get().is_some() {
            return Ok(());
        }
        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return Err("CreateJobObjectW не удался".into());
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(handle);
                return Err("SetInformationJobObject не удался".into());
            }
            // Все дочерние процессы наследуют job, поэтому cmd → llama-server
            // умрёт вместе с приложением без отдельного трекинга PID.
            let ok = AssignProcessToJobObject(handle, GetCurrentProcess());
            if ok == 0 {
                CloseHandle(handle);
                return Err("AssignProcessToJobObject не удался".into());
            }
            let _ = JOB.set(Job(handle));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_memory_breakdown_cuda_line() {
        let line = "0.00.976.595 I common_memory_breakdown_print: |   - CUDA0 (RTX 4060)   | \
                    8187 = 7107 + ( 6183 =  1825 +    4099 +     258) +       -5103 |";
        let b = parse_breakdown_line(line).expect("строка должна разобраться");
        assert_eq!(b.device, "CUDA0 (RTX 4060)");
        assert_eq!(b.total_mib, 8187);
        assert_eq!(b.free_mib, 7107);
        assert_eq!(b.self_mib, 6183);
        assert_eq!(b.model_mib, 1825);
        assert_eq!(b.context_mib, 4099);
        assert_eq!(b.compute_mib, 258);
        assert_eq!(b.unaccounted_mib, -5103);
    }

    #[test]
    fn ignores_non_cuda_and_garbage_lines() {
        assert!(parse_breakdown_line("| memory breakdown [MiB] | total free self |").is_none());
        assert!(parse_breakdown_line("обычная строка лога без таблицы").is_none());
    }
}
