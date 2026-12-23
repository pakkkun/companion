#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

// Лея — локальный AI-компаньон: GUI (eframe/egui) + агентский цикл поверх
// локального llama-server (OpenAI-совместимый API) с автозапуском сервера.
//
// Архитектура: config → server (жизненный цикл + метрики + лог) → agent
// (цикл с тулами и автокомпакцией) → UI (чат, панель сервера, логи, трей).
// GUI не блокируется: агентские события идут через канал и опрашиваются в update().

mod agent;
mod backup;
mod chats;
mod config;
mod confirm;
mod emotion;
mod memory;
mod persona;
mod provider;
mod server;
mod tools;
mod tray;
mod ui;
mod web;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use tokio::sync::{mpsc, Mutex};

use agent::{Agent, AgentEvent};
use chats::{ChatMeta, ChatStore, StoredChat};
use config::{AppConfig, ServerProfile};
use confirm::{ConfirmBridge, ConfirmRequest};
use emotion::EmotionState;
use memory::MemoryEntry;
use provider::ChatMessage;
use server::{ServerManager, ServerMetrics, ServerState, StopOutcome};
use tools::ToolRegistry;

/// События менеджера сервера для UI.
#[derive(Debug, Clone)]
enum ServerEvent {
    State(ServerState),
    Note(String),
    Metrics(ServerMetrics),
}

/// Вкладки основного окна.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Chat,
    Memory,
    Server,
    Logs,
}

/// Элемент ленты чата.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum ChatItem {
    User(String),
    /// Сообщение в очереди: уйдёт, когда завершится текущий ход ассистента.
    Queued(String),
    Assistant(AssistantTurn),
    System(String),
}

/// Ход ассистента: блоки текста, «мысли» и вызовы инструментов в порядке появления.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct AssistantTurn {
    pub blocks: Vec<Block>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Block {
    Text(String),
    Thought(ThoughtBlock),
    Tool(ToolBlock),
}

/// Строка таймлайна «Мысль NN с» (рассуждения модели, сворачиваемые).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ThoughtBlock {
    /// Уникальный id блока: стабильные id для ScrollArea/состояний egui.
    pub uid: u64,
    pub text: String,
    pub secs: f32,
    pub active: bool,
    pub open: bool,
}

/// Строка таймлайна «инструмент»: аргументы, статус, длительность, вывод.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolBlock {
    pub uid: u64,
    pub name: String,
    pub args: String,
    pub running: bool,
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub output: String,
    pub secs: f32,
    pub open: bool,
}

/// Уникальный id для новых блоков таймлайна.
pub fn next_block_uid() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Сдвигает счётчик uid выше загруженных из истории, чтобы id не повторялись.
pub fn bump_block_uid(max_uid: u64) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let _ = NEXT.fetch_max(max_uid.saturating_add(1), Ordering::Relaxed);
}

/// Хвост лога llama-server + события самого приложения (вкладка «Логи»).
#[derive(Default)]
pub struct LogView {
    pub server_lines: Vec<String>,
    pub last_len: Option<u64>,
    pub app_lines: Vec<String>,
    pub last_poll: Option<Instant>,
}

pub struct LeaApp {
    cfg: AppConfig,
    agent: Agent,
    /// Общий доступ к менеджеру сервера (GUI-поток + фоновые задачи).
    server: Arc<Mutex<ServerManager>>,
    profile: ServerProfile,
    runtime: tokio::runtime::Handle,

    // Чаты: история для модели и отображение в UI.
    history: Vec<ChatMessage>,
    pub chat: Vec<ChatItem>,
    pub pinned: Vec<usize>,
    /// Индекс текущего (незакрытого) хода ассистента в `chat`.
    current_turn: Option<usize>,
    pub input: String,
    /// Сообщения, отправленные пока Лея ещё отвечает (как очередь в OpenCode).
    pub queue: VecDeque<String>,
    /// Флаг остановки текущей генерации (кнопка «Стоп»).
    pub cancel_flag: Arc<AtomicBool>,
    /// Инструменты нужны и UI: список инструментов, память, поиск по чатам.
    tools: Arc<ToolRegistry>,

    // Чаты: хранилище JSON в chats/ и список для сайдбара.
    store: ChatStore,
    pub chats: Vec<ChatMeta>,
    pub current_chat_id: String,
    chat_title: String,
    chat_created_at: i64,
    /// Заголовок уже финальный (загружен/переименован/сгенерирован моделью).
    title_generated: bool,
    /// Запрос на автозаголовок уже отправлен, чтобы не плодить вызовы.
    title_requested: bool,
    /// Поиск по списку чатов в сайдбаре.
    pub chat_query: String,
    /// Открытый диалог переименования: (id чата, новый заголовок).
    pub renaming_chat: Option<(String, String)>,
    /// Подтверждение удаления чата (id).
    pub confirm_delete_chat: Option<String>,

    // Вкладка «Память».
    pub memory_entries: Vec<MemoryEntry>,
    pub memory_draft: String,
    /// Редактирование записи памяти: (id, текст).
    pub memory_editing: Option<(String, String)>,

    // Каналы событий.
    agent_tx: mpsc::UnboundedSender<AgentEvent>,
    agent_rx: Option<mpsc::UnboundedReceiver<AgentEvent>>,
    server_tx: mpsc::UnboundedSender<ServerEvent>,
    server_rx: Option<mpsc::UnboundedReceiver<ServerEvent>>,

    pub busy: bool,
    pub tab: Tab,
    pub server_state: ServerState,
    pub server_op: bool,
    pub metrics: ServerMetrics,
    metrics_inflight: bool,
    last_metrics_poll: Option<Instant>,
    pub logs: LogView,
    /// Эмоциональное состояние для отображения в шапке (read-only).
    pub emotion: EmotionState,
    /// Подтверждения опасных инструментов (run_command, delete_path, move_path).
    pub confirm_bridge: ConfirmBridge,
    pub pending_confirm: Option<ConfirmRequest>,

    // Окно настроек.
    pub show_settings: bool,
    pub settings_error: Option<String>,
    pub settings_temperature: String,
    pub settings_top_p: String,
    pub settings_top_k: String,
    pub settings_min_p: String,
    pub settings_repeat_penalty: String,
    pub settings_max_tokens: String,
    pub settings_max_tool_rounds: String,
    pub settings_compact_ratio: String,
    pub settings_allowed_roots: String,

    /// Иконка трея (живёт всё время жизни окна).
    _tray: Option<tray_icon::TrayIcon>,
    /// Разрешить реальное закрытие окна (после «Закрыть полностью»).
    allow_close: bool,
}

fn main() -> eframe::Result {
    // Job Object: дочерний llama-server умирает вместе с приложением при любом выходе.
    server::install_kill_on_close_job();

    // Скрытый headless-режим для отладки: lea-app --ask "вопрос"
    // гоняет один ход агента против локального сервера и печатает события.
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--ask") {
        let question = args.get(pos + 1).cloned().unwrap_or_default();
        std::process::exit(headless_turn(&question));
    }

    // Конфиг и персона грузятся до окна: без них приложение бессмысленно.
    let cfg = match AppConfig::load() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("конфиг: {:#}", e);
            std::process::exit(1);
        }
    };
    let persona_text = match persona::load(&cfg.persona_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("персона: {:#}", e);
            std::process::exit(1);
        }
    };

    let icon = egui::IconData {
        rgba: include_bytes!("../assets/icon_64.rgba").to_vec(),
        width: 64,
        height: 64,
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 740.0])
            .with_min_inner_size([760.0, 520.0])
            .with_title("Лея")
            .with_icon(Arc::new(icon)),
        ..Default::default()
    };
    eframe::run_native(
        "lea-app",
        options,
        Box::new(move |cc| {
            tray::attach_ctx(cc.egui_ctx.clone());
            ui::apply_theme(&cc.egui_ctx);
            let tray = match tray::build_tray() {
                Ok(t) => Some(t),
                Err(e) => {
                    eprintln!("трей: {:#}", e);
                    None
                }
            };
            Ok(Box::new(LeaApp::new(cfg.clone(), persona_text.clone(), tray)))
        }),
    )
}

/// Headless-один ход агента: прогоняет вопрос против локального сервера
/// и печатает события в stdout. Используется для отладки цикла и тулов.
fn headless_turn(question: &str) -> i32 {
    use std::io::Write;

    let cfg = match AppConfig::load() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("конфиг: {:#}", e);
            return 1;
        }
    };
    let persona_text = match persona::load(&cfg.persona_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("персона: {:#}", e);
            return 1;
        }
    };

    // Автозапуск сервера — тот же путь, что и в GUI (health → bat → ожидание).
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let mut mgr = ServerManager::new(cfg.clone(), cfg.profile);
    let profile = cfg.profile;
    rt.block_on(async {
        if !mgr.is_alive().await {
            eprintln!(
                "[server] не отвечает — запускаю профиль {} (холодный старт ~45–60 с)...",
                match profile {
                    config::ServerProfile::Fast => "fast",
                    config::ServerProfile::Long => "long",
                }
            );
        }
        match mgr.ensure_running().await {
            Ok(()) => eprintln!("[server] готов"),
            Err(e) => {
                eprintln!("[server] {}", e);
                std::process::exit(1);
            }
        }
    });

    let tools = Arc::new(ToolRegistry::new(
        &cfg.allowed_roots,
        &cfg.memory_dir,
        &cfg.chats_dir,
        &cfg.chats_dir.join("plans"),
    ));
    let agent = Agent::new(cfg, persona_text, tools);

    let (tx, mut rx) = mpsc::unbounded_channel();
    // Печатаем события в отдельном потоке, пока block_on крутит агента.
    let printer = std::thread::spawn(move || {
        let mut ok = false;
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                AgentEvent::ThinkingStarted => {
                    if std::env::var("LEA_SHOW_THINKING").is_ok() {
                        println!("\n--- мысли ---");
                    }
                }
                AgentEvent::ReasoningDelta(r) => {
                    if std::env::var("LEA_SHOW_THINKING").is_ok() {
                        print!("{}", r);
                        let _ = std::io::stdout().flush();
                    }
                }
                AgentEvent::ThinkingFinished { secs } => {
                    println!("\n[think {:.1}s]", secs);
                }
                AgentEvent::Content(c) => {
                    print!("{}", c);
                    let _ = std::io::stdout().flush();
                }
                AgentEvent::ToolCallStarted { name, args } => {
                    println!("\n[tool → {}({})]", name, trim(&args, 120));
                }
                AgentEvent::ToolCallFinished { name, ok: tool_ok, exit_code, output, secs } => {
                    println!(
                        "[tool {} {} {} {:.1}s] {}",
                        if tool_ok { "✓" } else { "✗" },
                        name,
                        exit_code.map(|c| format!("код {}", c)).unwrap_or_default(),
                        secs,
                        trim(&output, 200)
                    );
                }
                AgentEvent::Compacted { before_messages, after_messages, .. } => {
                    println!("\n[compact] {} → {} сообщений", before_messages, after_messages);
                }
                AgentEvent::Emotion(e) => {
                    eprintln!("[emotion] {} — {}", e.label, e.reason);
                }
                AgentEvent::Title { title, .. } => {
                    eprintln!("[title] {}", title);
                }
                AgentEvent::MemoryUpdated => {}
                AgentEvent::RemoveLastText => {}
                AgentEvent::Note(n) => {
                    eprintln!("[note] {}", n);
                }
                AgentEvent::History(_) => {}
                AgentEvent::TurnFinished => {
                    ok = true;
                    println!("\n[done]");
                }
                AgentEvent::Error(e) => {
                    eprintln!("\n[error] {}", e);
                }
            }
        }
        ok
    });

    let history = vec![ChatMessage::user(question)];
    rt.block_on(agent.run_turn(history, "headless", Arc::new(AtomicBool::new(false)), tx));

    if printer.join().unwrap_or(false) {
        0
    } else {
        1
    }
}

impl LeaApp {
    fn new(cfg: AppConfig, persona_text: String, tray: Option<tray_icon::TrayIcon>) -> Self {
        // Резервная копия чатов и памяти перед запуском (последние N копий).
        backup::run_backups(
            &cfg.chats_dir,
            &cfg.memory_dir,
            &cfg.backups_dir,
            cfg.backups_keep,
        );
        let (agent_tx, agent_rx) = mpsc::unbounded_channel();
        let (server_tx, server_rx) = mpsc::unbounded_channel();

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let handle = runtime.handle().clone();
        // Держим runtime живым всё время жизни приложения.
        std::mem::forget(runtime);

        let tools = Arc::new(ToolRegistry::new(
            &cfg.allowed_roots,
            &cfg.memory_dir,
            &cfg.chats_dir,
            &cfg.chats_dir.join("plans"),
        ));
        let agent = Agent::new(cfg.clone(), persona_text, tools.clone());
        // В GUI подтверждения опасных инструментов показываются модальным окном.
        agent.confirm_bridge().enable();
        let confirm_bridge = agent.confirm_bridge();
        let server = Arc::new(Mutex::new(ServerManager::new(cfg.clone(), cfg.profile)));
        let initial_profile = cfg.profile;
        let store = ChatStore::new(&cfg.chats_dir);
        let chats = store.list();

        let mut app = Self {
            cfg,
            agent,
            server,
            profile: initial_profile,
            runtime: handle,
            history: Vec::new(),
            chat: Vec::new(),
            pinned: Vec::new(),
            current_turn: None,
            input: String::new(),
            queue: VecDeque::new(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            tools,
            store,
            chats,
            current_chat_id: String::new(),
            chat_title: "Новый чат".into(),
            chat_created_at: ChatStore::now_millis(),
            title_generated: false,
            title_requested: false,
            chat_query: String::new(),
            renaming_chat: None,
            confirm_delete_chat: None,
            memory_entries: Vec::new(),
            memory_draft: String::new(),
            memory_editing: None,
            agent_tx,
            agent_rx: Some(agent_rx),
            server_tx,
            server_rx: Some(server_rx),
            busy: false,
            tab: Tab::Chat,
            server_state: ServerState::Unknown,
            server_op: false,
            metrics: ServerMetrics::default(),
            metrics_inflight: false,
            last_metrics_poll: None,
            logs: LogView::default(),
            emotion: EmotionState::default(),
            confirm_bridge,
            pending_confirm: None,
            show_settings: false,
            settings_error: None,
            settings_temperature: String::new(),
            settings_top_p: String::new(),
            settings_top_k: String::new(),
            settings_min_p: String::new(),
            settings_repeat_penalty: String::new(),
            settings_max_tokens: String::new(),
            settings_max_tool_rounds: String::new(),
            settings_compact_ratio: String::new(),
            settings_allowed_roots: String::new(),
            _tray: tray,
            allow_close: false,
        };

        app.memory_entries = app.tools.memory_list();
        app.emotion = app.agent.emotion_state();

        // Открываем последний чат или начинаем новый, если истории ещё нет.
        if let Some(last) = app.chats.first().map(|m| m.id.clone()) {
            app.load_chat(&last);
        } else {
            app.reset_current_chat();
        }

        // Автозапуск сервера при старте приложения.
        app.push_app_log("приложение запущено");
        app.start_server();
        app
    }

    /// Сбрасывает состояние текущего чата и заводит новый id.
    fn reset_current_chat(&mut self) {
        self.history.clear();
        self.chat.clear();
        self.pinned.clear();
        self.queue.clear();
        self.current_turn = None;
        self.input.clear();
        self.current_chat_id = ChatStore::new_id();
        self.chat_title = "Новый чат".into();
        self.chat_created_at = ChatStore::now_millis();
        self.title_generated = false;
        self.title_requested = false;
    }

    /// Кнопка «Новый чат»: сохраняет текущий и открывает пустой.
    pub fn new_chat(&mut self) {
        if self.busy {
            return;
        }
        self.save_current_chat();
        self.reset_current_chat();
    }

    /// Переключение на чат из истории.
    pub fn open_chat(&mut self, id: &str) {
        if self.busy || id == self.current_chat_id {
            return;
        }
        self.save_current_chat();
        self.load_chat(id);
    }

    fn load_chat(&mut self, id: &str) {
        let Some(stored) = self.store.load(id) else {
            return;
        };
        let mut chat: Vec<ChatItem> = stored
            .chat
            .into_iter()
            .filter(|c| !matches!(c, ChatItem::Queued(_)))
            .collect();
        let mut max_uid = 0u64;
        for item in &mut chat {
            if let ChatItem::Assistant(turn) = item {
                for block in &mut turn.blocks {
                    match block {
                        Block::Thought(t) => {
                            t.active = false;
                            t.open = false;
                            max_uid = max_uid.max(t.uid);
                        }
                        Block::Tool(t) => {
                            t.running = false;
                            t.open = false;
                            max_uid = max_uid.max(t.uid);
                        }
                        Block::Text(_) => {}
                    }
                }
            }
        }
        bump_block_uid(max_uid);
        self.history = stored.history;
        self.chat = chat;
        self.pinned = stored
            .pinned
            .into_iter()
            .filter(|&p| p < self.chat.len())
            .collect();
        self.current_turn = None;
        self.queue.clear();
        self.input.clear();
        self.current_chat_id = stored.id;
        self.chat_title = stored.title;
        self.chat_created_at = stored.created_at;
        self.title_generated = true;
        self.title_requested = true;
    }

    /// Сохраняет текущий чат в chats/ (пустой чат без сообщений не пишем).
    fn save_current_chat(&mut self) {
        let has_dialog = self
            .chat
            .iter()
            .any(|c| matches!(c, ChatItem::User(_) | ChatItem::Assistant(_)));
        if !has_dialog {
            return;
        }
        if self.chat_title == "Новый чат" || self.chat_title.is_empty() {
            if let Some(ChatItem::User(t)) =
                self.chat.iter().find(|c| matches!(c, ChatItem::User(_)))
            {
                self.chat_title = trim(t, 42);
            }
        }
        let chat: Vec<ChatItem> = self
            .chat
            .iter()
            .filter(|c| !matches!(c, ChatItem::Queued(_)))
            .cloned()
            .collect();
        let stored = StoredChat {
            id: self.current_chat_id.clone(),
            title: self.chat_title.clone(),
            created_at: self.chat_created_at,
            updated_at: ChatStore::now_millis(),
            history: self.history.clone(),
            chat,
            pinned: self.pinned.clone(),
        };
        if let Err(e) = self.store.save(&stored) {
            self.push_app_log(format!("не удалось сохранить чат: {}", e));
            return;
        }
        self.chats = self.store.list();
    }

    pub fn push_sys(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.push_app_log(text.clone());
        self.chat.push(ChatItem::System(text));
        self.current_turn = None;
    }

    pub fn push_app_log(&mut self, text: impl Into<String>) {
        let line = format!(
            "[{}] {}",
            chrono::Local::now().format("%H:%M:%S"),
            text.into()
        );
        self.logs.app_lines.push(line);
        if self.logs.app_lines.len() > 400 {
            let extra = self.logs.app_lines.len() - 400;
            self.logs.app_lines.drain(..extra);
        }
    }

    /// Ход ассистента, в который дописываются блоки текущего ответа.
    fn assistant_turn(&mut self) -> &mut AssistantTurn {
        let valid = self
            .current_turn
            .filter(|&i| matches!(self.chat.get(i), Some(ChatItem::Assistant(_))));
        let idx = match valid {
            Some(i) => i,
            None => {
                self.chat.push(ChatItem::Assistant(AssistantTurn::default()));
                let i = self.chat.len() - 1;
                self.current_turn = Some(i);
                i
            }
        };
        match &mut self.chat[idx] {
            ChatItem::Assistant(turn) => turn,
            _ => unreachable!("current_turn всегда указывает на ход ассистента"),
        }
    }

    /// Кнопка «Запустить»: поднять сервер (если уже жив — просто подтвердить).
    pub fn start_server(&mut self) {
        if self.server_op {
            return;
        }
        self.server_op = true;
        self.server_state = ServerState::Starting;
        self.push_app_log("запуск сервера…");
        let manager = self.server.clone();
        let tx = self.server_tx.clone();
        let profile = self.profile;
        let agent = self.agent.clone();
        self.push_app_log("прогрев модели…");
        self.runtime.clone().spawn(async move {
            let mut mgr = manager.lock().await;
            mgr.set_profile(profile);
            let result = mgr.ensure_running().await;
            drop(mgr);
            let state = match result {
                Ok(()) => {
                    // Прогрев кэширует системный промпт в слоте llama-server.
                    agent.warmup().await;
                    ServerState::Ready
                }
                Err(e) => ServerState::Failed(e),
            };
            let _ = tx.send(ServerEvent::State(state));
        });
    }

    /// «Перезапустить»: остановить (свой или проверенный внешний llama-server) и поднять заново.
    pub fn restart_server(&mut self) {
        if self.server_op {
            return;
        }
        self.server_op = true;
        self.server_state = ServerState::Starting;
        self.push_app_log("перезапуск сервера…");
        let manager = self.server.clone();
        let tx = self.server_tx.clone();
        let profile = self.profile;
        let agent = self.agent.clone();
        self.runtime.clone().spawn(async move {
            let mut mgr = manager.lock().await;
            mgr.set_profile(profile);
            match mgr.stop().await {
                StopOutcome::StoppedOwned => {
                    let _ = tx.send(ServerEvent::Note("сервер остановлен, запускаю заново…".into()));
                }
                StopOutcome::StoppedExternal { pid, .. } => {
                    let _ = tx.send(ServerEvent::Note(format!(
                        "остановлен внешний llama-server (PID {}), запускаю заново…",
                        pid
                    )));
                }
                StopOutcome::NotRunning => {}
                StopOutcome::Refused(e) => {
                    let _ = tx.send(ServerEvent::Note(format!("перезапуск отменён: {}", e)));
                    let state = if mgr.is_alive().await { ServerState::Ready } else { ServerState::Failed(e) };
                    let _ = tx.send(ServerEvent::State(state));
                    return;
                }
            }
            let result = mgr.ensure_running().await;
            drop(mgr);
            let state = match result {
                Ok(()) => {
                    agent.warmup().await;
                    ServerState::Ready
                }
                Err(e) => ServerState::Failed(e),
            };
            let _ = tx.send(ServerEvent::State(state));
        });
    }

    /// «Остановить»: свой процесс или проверенный llama-server на нашем порту.
    pub fn stop_server(&mut self) {
        if self.server_op {
            return;
        }
        self.server_op = true;
        self.push_app_log("остановка сервера…");
        let manager = self.server.clone();
        let tx = self.server_tx.clone();
        self.runtime.clone().spawn(async move {
            let mut mgr = manager.lock().await;
            let outcome = mgr.stop().await;
            let alive = mgr.is_alive().await;
            let state = if alive { ServerState::Ready } else { ServerState::Stopped };
            match outcome {
                StopOutcome::StoppedOwned => {
                    let _ = tx.send(ServerEvent::Note("сервер остановлен".into()));
                }
                StopOutcome::StoppedExternal { pid, name } => {
                    let _ = tx.send(ServerEvent::Note(format!(
                        "остановлен внешний {} (PID {})",
                        name, pid
                    )));
                }
                StopOutcome::NotRunning => {
                    let _ = tx.send(ServerEvent::Note("сервер уже остановлен".into()));
                }
                StopOutcome::Refused(e) => {
                    let _ = tx.send(ServerEvent::Note(e));
                }
            }
            let _ = tx.send(ServerEvent::State(state));
        });
    }

    /// Смена профиля fast/long. Если сервер жив, применяется только после перезапуска.
    pub fn set_profile(&mut self, profile: ServerProfile) {
        if self.profile == profile {
            return;
        }
        self.profile = profile;
        let name = match profile {
            ServerProfile::Fast => "fast (24K)",
            ServerProfile::Long => "long (32K)",
        };
        if self.server_state == ServerState::Ready {
            self.push_sys(format!(
                "выбран профиль {} — нажми «Перезапустить», чтобы применить",
                name
            ));
        } else {
            self.push_app_log(format!("выбран профиль {}", name));
        }
    }

    fn send_message(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        if self.busy {
            // Очередь: пока Лея отвечает, сообщения копятся и уходят по одному после хода.
            self.input.clear();
            self.queue.push_back(text.clone());
            self.chat.push(ChatItem::Queued(text));
            return;
        }
        if self.server_state != ServerState::Ready {
            self.push_sys("сервер ещё не готов — подожди запуска или нажми «Запустить» на вкладке «Сервер»");
            return;
        }
        self.input.clear();
        self.start_turn(text);
    }

    /// Запускает ход агента по готовому тексту пользователя (из ввода или очереди).
    fn start_turn(&mut self, text: String) {
        self.current_turn = None;
        self.chat.push(ChatItem::User(text.clone()));
        self.history.push(ChatMessage::user(text));
        // Сохраняем сразу: сообщение пользователя и заголовок чата видны в истории,
        // даже если приложение закроют посреди ответа.
        self.save_current_chat();

        // История уходит в фоновый поток; обратно вернётся событием History.
        let history = std::mem::take(&mut self.history);
        self.busy = true;
        self.cancel_flag.store(false, Ordering::SeqCst);
        let agent = self.agent.clone();
        let tx = self.agent_tx.clone();
        let chat_id = self.current_chat_id.clone();
        let cancel = self.cancel_flag.clone();
        self.runtime.clone().spawn(async move {
            agent.run_turn(history, &chat_id, cancel, tx).await;
        });
    }

    /// Кнопка «Стоп»: просит агента прервать текущую генерацию.
    pub fn stop_generation(&mut self) {
        if let Some(req) = self.pending_confirm.take() {
            if let Some(tx) = req.reply {
                let _ = tx.send(false);
            }
        }
        if self.busy {
            self.cancel_flag.store(true, Ordering::SeqCst);
        }
    }

    /// Подставить последнее сообщение пользователя в поле ввода для правки:
    /// последний ход (сообщение + ответ) убирается и будет перегенерирован после
    /// отправки исправленного текста.
    pub fn edit_last_message(&mut self) {
        if self.busy {
            return;
        }
        let Some(idx) = self
            .chat
            .iter()
            .rposition(|c| matches!(c, ChatItem::User(_)))
        else {
            return;
        };
        let text = match &self.chat[idx] {
            ChatItem::User(t) => t.clone(),
            _ => return,
        };
        self.chat.truncate(idx);
        self.pinned.retain(|&p| p < idx);
        if let Some(hi) = self.history.iter().rposition(|m| m.role == "user") {
            self.history.truncate(hi);
        } else {
            self.history.clear();
        }
        self.queue.clear();
        self.current_turn = None;
        self.input = text;
    }

    /// Закрепить/открепить элемент ленты (индекс в `chat`).
    pub fn toggle_pin(&mut self, idx: usize) {
        if idx >= self.chat.len() {
            return;
        }
        if let Some(pos) = self.pinned.iter().position(|&p| p == idx) {
            self.pinned.remove(pos);
        } else {
            self.pinned.push(idx);
            self.pinned.sort_unstable();
        }
        self.save_current_chat();
    }

    /// Ответвить чат от сообщения пользователя: новый чат с копией ленты и
    /// истории до этого сообщения включительно; текущий чат остаётся как был.
    pub fn branch_from(&mut self, idx: usize) {
        if self.busy || idx >= self.chat.len() || !matches!(self.chat[idx], ChatItem::User(_)) {
            return;
        }
        let rank = self.chat[..=idx]
            .iter()
            .filter(|c| matches!(c, ChatItem::User(_)))
            .count();
        let mut seen = 0usize;
        let mut hist_len = 0usize;
        for (mi, m) in self.history.iter().enumerate() {
            if m.role == "user" {
                seen += 1;
                if seen == rank {
                    hist_len = mi + 1;
                    break;
                }
            }
        }
        let new_chat: Vec<ChatItem> = self.chat[..=idx].to_vec();
        let new_history = if hist_len > 0 {
            self.history[..hist_len].to_vec()
        } else {
            self.history.clone()
        };
        let new_pinned: Vec<usize> = self.pinned.iter().copied().filter(|&p| p <= idx).collect();
        self.save_current_chat();
        let new_title = format!("Ветка: {}", trim(&self.chat_title, 28));
        self.current_chat_id = ChatStore::new_id();
        self.chat_title = new_title;
        self.title_generated = true;
        self.title_requested = true;
        self.chat_created_at = ChatStore::now_millis();
        self.chat = new_chat;
        self.history = new_history;
        self.pinned = new_pinned;
        self.queue.clear();
        self.input.clear();
        self.current_turn = None;
        self.save_current_chat();
    }

    /// Перегенерировать последний ход: убирает последний ответ и заново
    /// отправляет последнее сообщение пользователя.
    pub fn regenerate_last(&mut self) {
        if self.busy {
            return;
        }
        if self.server_state != ServerState::Ready {
            self.push_sys("сервер не готов — не могу перегенерировать ответ");
            return;
        }
        let Some(idx) = self
            .chat
            .iter()
            .rposition(|c| matches!(c, ChatItem::User(_)))
        else {
            return;
        };
        let text = match &self.chat[idx] {
            ChatItem::User(t) => t.clone(),
            _ => return,
        };
        self.chat.truncate(idx);
        self.pinned.retain(|&p| p < idx);
        if let Some(hi) = self.history.iter().rposition(|m| m.role == "user") {
            self.history.truncate(hi);
        } else {
            self.history.clear();
        }
        self.queue.clear();
        self.start_turn(text);
    }

    /// Экспорт текущего чата в markdown (chats/exports/<id>.md).
    pub fn export_current_chat(&mut self) {
        let mut out = String::new();
        out.push_str(&format!("# {}\n\n", self.chat_title));
        for item in &self.chat {
            match item {
                ChatItem::User(t) | ChatItem::Queued(t) => {
                    out.push_str(&format!("**Пользователь:** {}\n\n", t));
                }
                ChatItem::System(t) => {
                    out.push_str(&format!("> {}\n\n", t));
                }
                ChatItem::Assistant(turn) => {
                    for block in &turn.blocks {
                        match block {
                            Block::Text(t) => out.push_str(&format!("**Лея:** {}\n\n", t)),
                            Block::Thought(t) => {
                                out.push_str(&format!("<!-- мысль, {:.1} с: {} -->\n\n", t.secs, trim(&t.text, 300)));
                            }
                            Block::Tool(t) => {
                                out.push_str(&format!(
                                    "- инструмент `{}` ({}) — {}\n",
                                    t.name,
                                    if t.ok { "готово" } else { "ошибка" },
                                    trim(&t.args, 160)
                                ));
                            }
                        }
                    }
                    out.push('\n');
                }
            }
        }
        let dir = self.cfg.chats_dir.join("exports");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.push_app_log(format!("экспорт не удался: {}", e));
            return;
        }
        let safe: String = self
            .current_chat_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let path = dir.join(format!("{}.md", safe));
        match std::fs::write(&path, out) {
            Ok(()) => {
                let msg = format!("чат экспортирован: {}", path.display());
                self.push_app_log(msg.clone());
                self.push_sys(msg);
            }
            Err(e) => self.push_app_log(format!("экспорт не удался: {}", e)),
        }
    }

    /// Переименование чата из истории или текущего.
    pub fn rename_chat(&mut self, id: &str, new_title: &str) {
        let title = new_title.trim();
        if title.is_empty() {
            return;
        }
        if id == self.current_chat_id {
            self.chat_title = title.to_string();
            self.title_generated = true;
            self.title_requested = true;
            self.save_current_chat();
            return;
        }
        if let Some(mut stored) = self.store.load(id) {
            stored.title = title.to_string();
            stored.updated_at = ChatStore::now_millis();
            if let Err(e) = self.store.save(&stored) {
                self.push_app_log(format!("не удалось переименовать чат: {}", e));
                return;
            }
            self.chats = self.store.list();
        }
    }

    /// Удаление чата (с подтверждением в UI).
    pub fn delete_chat(&mut self, id: &str) {
        if self.busy {
            return;
        }
        if let Err(e) = self.store.delete(id) {
            self.push_app_log(format!("не удалось удалить чат: {}", e));
            return;
        }
        self.chats = self.store.list();
        if id == self.current_chat_id {
            if let Some(first) = self.chats.first().map(|m| m.id.clone()) {
                self.current_chat_id.clear();
                self.load_chat(&first);
            } else {
                self.reset_current_chat();
            }
        }
    }

    /// Проверка, подходит ли чат под строку поиска в сайдбаре.
    pub fn chat_matches(&self, meta: &ChatMeta) -> bool {
        let q = self.chat_query.trim().to_lowercase();
        if q.is_empty() {
            return true;
        }
        if meta.title.to_lowercase().contains(&q) {
            return true;
        }
        match self.store.load(&meta.id) {
            Some(chat) => chat
                .chat
                .iter()
                .any(|item| chat_item_search_text(item).to_lowercase().contains(&q)),
            None => false,
        }
    }

    // ---------------------------------------------------------- Память (UI)

    /// Открыть окно настроек и заполнить поля текущими значениями.
    pub fn open_settings(&mut self) {
        self.show_settings = true;
        self.settings_error = None;
        self.settings_temperature = format!("{}", self.cfg.temperature);
        self.settings_top_p = format!("{}", self.cfg.top_p);
        self.settings_top_k = self.cfg.top_k.to_string();
        self.settings_min_p = format!("{}", self.cfg.min_p);
        self.settings_repeat_penalty = format!("{}", self.cfg.repeat_penalty);
        self.settings_max_tokens = self.cfg.max_tokens.to_string();
        self.settings_max_tool_rounds = self.cfg.max_tool_rounds.to_string();
        self.settings_compact_ratio = format!("{}", self.cfg.compact_ratio);
        self.settings_allowed_roots = self
            .cfg
            .allowed_roots
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join("\n");
    }

    /// Применить настройки из окна: обновить cfg и сохранить в config.toml.
    pub fn apply_settings(&mut self) {
        let parse_f32 = |s: &str, what: &str| -> Result<f32, String> {
            s.trim()
                .replace(',', ".")
                .parse::<f32>()
                .map_err(|_| format!("{}: нужно число", what))
        };
        let res = (|| -> Result<(), String> {
            let temperature = parse_f32(&self.settings_temperature, "температура")?;
            let top_p = parse_f32(&self.settings_top_p, "top_p")?;
            let min_p = parse_f32(&self.settings_min_p, "min_p")?;
            let repeat_penalty = parse_f32(&self.settings_repeat_penalty, "repeat_penalty")?;
            let compact_ratio = parse_f32(&self.settings_compact_ratio, "compact_ratio")?;
            let top_k: u32 = self
                .settings_top_k
                .trim()
                .parse()
                .map_err(|_| "top_k: нужно целое число".to_string())?;
            let max_tokens: u32 = self
                .settings_max_tokens
                .trim()
                .parse()
                .map_err(|_| "max_tokens: нужно целое число".to_string())?;
            let max_tool_rounds: u32 = self
                .settings_max_tool_rounds
                .trim()
                .parse()
                .map_err(|_| "max_tool_rounds: нужно целое число".to_string())?;
            if !(0.0..=2.0).contains(&temperature) {
                return Err("температура должна быть в 0..2".into());
            }
            if !(0.0..=1.0).contains(&top_p) || !(0.0..=1.0).contains(&min_p) {
                return Err("top_p и min_p должны быть в 0..1".into());
            }
            if !(0.1..=1.0).contains(&compact_ratio) {
                return Err("compact_ratio должен быть в 0.1..1".into());
            }
            let roots: Vec<std::path::PathBuf> = self
                .settings_allowed_roots
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(std::path::PathBuf::from)
                .collect();
            if roots.is_empty() {
                return Err("нужен хотя бы один корень песочницы".into());
            }
            self.cfg.temperature = temperature;
            self.cfg.top_p = top_p;
            self.cfg.top_k = top_k;
            self.cfg.min_p = min_p;
            self.cfg.repeat_penalty = repeat_penalty;
            self.cfg.max_tokens = max_tokens;
            self.cfg.max_tool_rounds = max_tool_rounds;
            self.cfg.compact_ratio = compact_ratio;
            self.cfg.allowed_roots = roots;
            self.cfg.profile = self.profile;
            self.cfg
                .save()
                .map_err(|e| format!("не удалось сохранить config.toml: {:#}", e))?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.show_settings = false;
                self.settings_error = None;
                self.push_sys(
                    "настройки сохранены в config.toml; параметры модели и песочницы применятся после перезапуска приложения",
                );
            }
            Err(e) => self.settings_error = Some(e),
        }
    }

    /// Добавляет текстовый файл, перетащенный в окно, в поле ввода как блок.
    fn attach_dropped_file(&mut self, path: &std::path::Path) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "файл".into());
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) => {
                self.push_app_log(format!("вложение {}: {}", name, e));
                return;
            }
        };
        if meta.len() > 4 * 1024 * 1024 {
            self.push_sys(format!(
                "вложение {} пропущено: файл больше 4 МБ",
                name
            ));
            return;
        }
        let Ok(text) = std::fs::read_to_string(path) else {
            self.push_sys(format!(
                "вложение {} пропущено: это не текстовый файл",
                name
            ));
            return;
        };
        let max = self.cfg.attachment_max_chars.max(1000);
        let mut body = text;
        if body.chars().count() > max {
            body = body.chars().take(max).collect::<String>();
            body.push_str("\n…[файл обрезан по лимиту]");
        }
        if !self.input.trim().is_empty() {
            self.input.push_str("\n\n");
        }
        self.input.push_str(&format!("[файл: {}]\n```\n{}\n```", name, body.trim_end()));
        self.push_app_log(format!("вложен файл {}", name));
    }

    pub fn file_undo_available(&self) -> bool {
        self.tools.last_file_undo_info().is_some()
    }

    /// Кнопка «Отменить правку файла»: возвращает последнее изменение write/edit.
    pub fn undo_file_change(&mut self) {
        match self.tools.undo_last_file_change() {
            Ok(msg) => self.push_sys(msg),
            Err(e) => self.push_app_log(format!("откат правки: {}", e)),
        }
    }

    pub fn refresh_memory(&mut self) {
        self.memory_entries = self.tools.memory_list();
    }

    pub fn add_memory_entry(&mut self, text: &str) {
        match self.tools.memory_add(text, Vec::new()) {
            Ok(_) => {
                self.memory_draft.clear();
                self.refresh_memory();
            }
            Err(e) => self.push_app_log(format!("память: {}", e)),
        }
    }

    pub fn delete_memory_entry(&mut self, id: &str) {
        if let Err(e) = self.tools.memory_delete(id) {
            self.push_app_log(format!("память: {}", e));
        }
        self.refresh_memory();
    }

    pub fn update_memory_entry(&mut self, id: &str, text: &str) {
        if let Err(e) = self.tools.memory_update(id, text) {
            self.push_app_log(format!("память: {}", e));
        }
        self.memory_editing = None;
        self.refresh_memory();
    }

    /// Берёт следующее сообщение из очереди после завершения текущего хода.
    fn pump_queue(&mut self) {
        while let Some(text) = self.queue.pop_front() {
            if let Some(pos) = self
                .chat
                .iter()
                .position(|c| matches!(c, ChatItem::Queued(_)))
            {
                self.chat.remove(pos);
            }
            if self.server_state != ServerState::Ready {
                self.push_sys(format!(
                    "сообщение из очереди не отправлено (сервер не готов): {}",
                    trim(&text, 80)
                ));
                continue;
            }
            self.start_turn(text);
            return;
        }
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        // События сервера (rx забираем на время, чтобы не держать заимствование self).
        if let Some(mut rx) = self.server_rx.take() {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    ServerEvent::State(s) => {
                        self.server_op = false;
                        match &s {
                            ServerState::Ready => {
                                self.push_app_log(format!(
                                    "сервер готов (порт {})",
                                    self.cfg.port
                                ));
                                // Сразу запрашиваем свежие метрики.
                                self.last_metrics_poll = None;
                            }
                            ServerState::Failed(e) => self.push_sys(format!("сервер: {}", e)),
                            ServerState::Stopped => self.push_app_log("сервер остановлен"),
                            ServerState::Starting | ServerState::Unknown => {}
                        }
                        self.server_state = s;
                        ctx.request_repaint();
                    }
                    ServerEvent::Note(n) => {
                        self.push_sys(n);
                        ctx.request_repaint();
                    }
                    ServerEvent::Metrics(m) => {
                        self.metrics_inflight = false;
                        let alive = m.alive;
                        self.metrics = m;
                        if !self.server_op {
                            if alive && self.server_state == ServerState::Stopped {
                                self.server_state = ServerState::Ready;
                            } else if !alive && self.server_state == ServerState::Ready {
                                self.server_state = ServerState::Stopped;
                                self.push_sys("сервер перестал отвечать");
                            }
                        }
                        ctx.request_repaint();
                    }
                }
            }
            self.server_rx = Some(rx);
        }
        // События агента.
        if let Some(mut rx) = self.agent_rx.take() {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    AgentEvent::ThinkingStarted => {
                        let turn = self.assistant_turn();
                        match turn.blocks.last_mut() {
                            Some(Block::Thought(t)) if t.active => {}
                            _ => turn.blocks.push(Block::Thought(ThoughtBlock {
                                uid: next_block_uid(),
                                text: String::new(),
                                secs: 0.0,
                                active: true,
                                open: false,
                            })),
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::ReasoningDelta(chunk) => {
                        let turn = self.assistant_turn();
                        match turn.blocks.last_mut() {
                            Some(Block::Thought(t)) if t.active => t.text.push_str(&chunk),
                            _ => turn.blocks.push(Block::Thought(ThoughtBlock {
                                uid: next_block_uid(),
                                text: chunk,
                                secs: 0.0,
                                active: true,
                                open: false,
                            })),
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::ThinkingFinished { secs } => {
                        let turn = self.assistant_turn();
                        if let Some(Block::Thought(t)) = turn.blocks.last_mut() {
                            t.secs = secs;
                            t.active = false;
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::Content(chunk) => {
                        let turn = self.assistant_turn();
                        match turn.blocks.last_mut() {
                            Some(Block::Text(text)) => text.push_str(&chunk),
                            _ => turn.blocks.push(Block::Text(chunk)),
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::ToolCallStarted { name, args } => {
                        let turn = self.assistant_turn();
                        turn.blocks.push(Block::Tool(ToolBlock {
                            uid: next_block_uid(),
                            name,
                            args,
                            running: true,
                            ok: false,
                            exit_code: None,
                            output: String::new(),
                            secs: 0.0,
                            open: false,
                        }));
                        ctx.request_repaint();
                    }
                    AgentEvent::ToolCallFinished { name, ok, exit_code, output, secs } => {
                        let turn = self.assistant_turn();
                        let found = turn.blocks.iter_mut().rev().find_map(|b| match b {
                            Block::Tool(t) if t.running && t.name == name => Some(t),
                            _ => None,
                        });
                        match found {
                            Some(t) => {
                                t.running = false;
                                t.ok = ok;
                                t.exit_code = exit_code;
                                t.output = output;
                                t.secs = secs;
                            }
                            None => turn.blocks.push(Block::Tool(ToolBlock {
                                uid: next_block_uid(),
                                name,
                                args: String::new(),
                                running: false,
                                ok,
                                exit_code,
                                output,
                                secs,
                                open: false,
                            })),
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::Compacted { before_messages, after_messages, summary } => {
                        self.push_sys(format!(
                            "контекст сжат: {} → {} сообщений (сводка сохранена в истории)",
                            before_messages, after_messages
                        ));
                        self.push_app_log(format!("сводка: {}", trim(&summary, 300)));
                        self.save_current_chat();
                        ctx.request_repaint();
                    }
                    AgentEvent::Emotion(e) => {
                        self.push_app_log(format!(
                            "эмоции: {} — {}",
                            e.label,
                            trim(&e.reason, 160)
                        ));
                        self.emotion = e;
                        ctx.request_repaint();
                    }
                    AgentEvent::Note(n) => {
                        self.push_sys(n);
                        ctx.request_repaint();
                    }
                    AgentEvent::History(h) => {
                        self.history = h;
                    }
                    AgentEvent::Title { chat_id, title } => {
                        if chat_id == self.current_chat_id && !self.title_generated {
                            self.chat_title = title;
                            self.title_generated = true;
                            self.save_current_chat();
                            ctx.request_repaint();
                        }
                    }
                    AgentEvent::MemoryUpdated => {
                        self.refresh_memory();
                        ctx.request_repaint();
                    }
                    AgentEvent::RemoveLastText => {
                        let turn = self.assistant_turn();
                        if let Some(Block::Text(_)) = turn.blocks.last() {
                            turn.blocks.pop();
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::TurnFinished => {
                        self.busy = false;
                        self.current_turn = None;
                        self.save_current_chat();
                        self.pump_queue();
                        // Уведомление вниманием ОС, если окно не в фокусе/свёрнуто в трей.
                        let focused = ctx.input(|i| i.viewport().focused.unwrap_or(true));
                        if !focused {
                            ctx.send_viewport_cmd(egui::ViewportCommand::RequestUserAttention(
                                egui::UserAttentionType::Informational,
                            ));
                            self.push_app_log("ответ готов (окно было не в фокусе)");
                        }
                        // Автозаголовок моделью после первого ответа в чате.
                        if !self.busy
                            && !self.title_generated
                            && !self.title_requested
                            && self
                                .chat
                                .iter()
                                .any(|c| matches!(c, ChatItem::Assistant(_)))
                        {
                            self.title_requested = true;
                            let history = self.history.clone();
                            let chat_id = self.current_chat_id.clone();
                            let agent = self.agent.clone();
                            let tx = self.agent_tx.clone();
                            self.runtime.clone().spawn(async move {
                                agent.suggest_title(history, chat_id, tx).await;
                            });
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::Error(e) => {
                        self.push_sys(format!("ошибка: {}", e));
                        self.busy = false;
                        self.current_turn = None;
                        self.save_current_chat();
                        self.pump_queue();
                        ctx.request_repaint();
                    }
                }
            }
            self.agent_rx = Some(rx);
        }
    }

    /// Обновляет хвост лога llama-server (не чаще ~3 раз в секунду и только при росте файла).
    fn poll_log_file(&mut self) {
        let now = Instant::now();
        if let Some(t) = self.logs.last_poll {
            if now.duration_since(t) < Duration::from_millis(350) {
                return;
            }
        }
        self.logs.last_poll = Some(now);

        let path = self.cfg.server_log_path();
        let Ok(meta) = std::fs::metadata(&path) else {
            self.logs.server_lines.clear();
            self.logs.last_len = None;
            return;
        };
        let len = meta.len();
        if self.logs.last_len == Some(len) {
            return;
        }
        self.logs.last_len = Some(len);
        match std::fs::read(&path) {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(&bytes);
                let all: Vec<&str> = text.lines().collect();
                let skip = all.len().saturating_sub(self.cfg.log_tail_lines);
                self.logs.server_lines = all[skip..].iter().map(|s| s.to_string()).collect();
            }
            Err(_) => {}
        }
    }

    fn spawn_metrics(&mut self) {
        if self.metrics_inflight {
            return;
        }
        let interval = Duration::from_millis(self.cfg.metrics_interval_ms);
        if let Some(t) = self.last_metrics_poll {
            if t.elapsed() < interval {
                return;
            }
        }
        self.metrics_inflight = true;
        self.last_metrics_poll = Some(Instant::now());
        let cfg = self.cfg.clone();
        let tx = self.server_tx.clone();
        let log_path = self.cfg.server_log_path();
        self.runtime.clone().spawn(async move {
            let m = server::fetch_metrics(&cfg, &log_path).await;
            let _ = tx.send(ServerEvent::Metrics(m));
        });
    }
}

impl eframe::App for LeaApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Команды из трея: показать окно / полностью закрыть.
        if tray::take_show_request() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        if tray::take_new_chat_request() {
            if !self.busy {
                self.new_chat();
                self.tab = Tab::Chat;
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            }
        }
        if tray::take_quit_request() {
            self.allow_close = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.pending_confirm.is_none() {
            if let Some(req) = self.confirm_bridge.pop() {
                self.pending_confirm = Some(req);
                ctx.request_repaint();
            }
        }
        // Drag&drop текстовых файлов в окно — вставляем как блок в поле ввода.
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            let path = file.path().to_path_buf();
            if !path.as_os_str().is_empty() {
                self.attach_dropped_file(&path);
                ctx.request_repaint();
            }
        }

        self.poll_log_file();
        self.spawn_metrics();

        if self.busy || self.server_op {
            ctx.request_repaint_after(Duration::from_millis(100));
        } else {
            ctx.request_repaint_after(Duration::from_millis(400));
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Крестик окна сворачивает приложение в трей; выходим только через меню трея.
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            self.push_app_log("окно свёрнуто в трей");
        }

        self.poll_events(&ctx);
        self.draw(ui);
        self.draw_dialogs(&ctx);
    }

    fn on_exit(&mut self) {
        // Сохраняем текущий чат и гасим только тот llama-server, который запустили сами.
        self.save_current_chat();
        if let Ok(mut mgr) = self.server.try_lock() {
            mgr.kill_owned_blocking();
        }
    }
}

/// Текст элемента чата для поиска в сайдбаре (без мыслей, с выводами инструментов).
pub fn chat_item_search_text(item: &ChatItem) -> String {
    match item {
        ChatItem::User(s) | ChatItem::Queued(s) | ChatItem::System(s) => s.clone(),
        ChatItem::Assistant(turn) => {
            let mut out = String::new();
            for block in &turn.blocks {
                match block {
                    Block::Text(t) => {
                        out.push_str(t);
                        out.push('\n');
                    }
                    Block::Tool(t) => out.push_str(&format!("{} {}\n", t.args, t.output)),
                    Block::Thought(_) => {}
                }
            }
            out
        }
    }
}

/// Обрезает строку до max символов в одну строку (для превью аргументов/вывода).
pub fn trim(s: &str, max: usize) -> String {
    let one_line = s.replace(['\n', '\r'], " ");
    let one_line = one_line.trim();
    if one_line.chars().count() <= max {
        one_line.to_string()
    } else {
        let head: String = one_line.chars().take(max).collect();
        format!("{}…", head)
    }
}
