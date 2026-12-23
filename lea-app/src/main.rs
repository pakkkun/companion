// Лея — локальный AI-компаньон: GUI (eframe/egui) + агентский цикл поверх
// локального llama-server (OpenAI-совместимый API) с автозапуском сервера.
//
// Архитектура: config → server (жизненный цикл) → agent (цикл с тулами) → UI.
// GUI не блокируется: агентские события идут через канал и опрашиваются в update().

mod agent;
mod config;
mod persona;
mod provider;
mod server;
mod tools;

use std::sync::Arc;

use eframe::egui;
use tokio::sync::{mpsc, Mutex};

use agent::{Agent, AgentEvent};
use config::{AppConfig, ServerProfile};
use provider::ChatMessage;
use server::{ServerManager, ServerState};
use tools::ToolRegistry;

/// События менеджера сервера для UI.
#[derive(Debug, Clone)]
enum ServerEvent {
    State(ServerState),
    Note(String),
}

fn main() -> eframe::Result {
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

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([860.0, 640.0])
            .with_title("Лея"),
        ..Default::default()
    };
    eframe::run_native(
        "lea-app",
        options,
        Box::new(move |_cc| Ok(Box::new(LeaApp::new(cfg.clone(), persona_text.clone())))),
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
    drop(mgr);

    let tools = Arc::new(ToolRegistry::new(&cfg.allowed_roots));
    let agent = Agent::new(cfg, persona_text, tools);

    let (tx, mut rx) = mpsc::unbounded_channel();
    // Печатаем события в отдельном потоке, пока блок_on крутит агента.
    let printer = std::thread::spawn(move || {
        let mut ok = false;
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                AgentEvent::Content(c) => {
                    print!("{}", c);
                    let _ = std::io::stdout().flush();
                }
                AgentEvent::ToolCallStarted { name, args } => {
                    println!("\n[tool → {}({})]", name, trim(&args, 120));
                }
                AgentEvent::ToolCallFinished { name, ok: tool_ok, output } => {
                    println!(
                        "[tool {} {}] {}",
                        if tool_ok { "✓" } else { "✗" },
                        name,
                        trim(&output, 200)
                    );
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
    rt.block_on(agent.run_turn(history, tx));

    if printer.join().unwrap_or(false) {
        0
    } else {
        1
    }
}

struct LeaApp {
    cfg: AppConfig,
    agent: Agent,
    /// Общий доступ к менеджеру сервера (GUI-поток + фоновые задачи).
    server: Arc<Mutex<ServerManager>>,
    profile: ServerProfile,
    runtime: tokio::runtime::Handle,

    // Чаты: история для модели и отображение в UI.
    history: Vec<ChatMessage>,
    ui_messages: Vec<UiMessage>,
    input: String,

    // Каналы событий.
    agent_tx: mpsc::UnboundedSender<AgentEvent>,
    agent_rx: Option<mpsc::UnboundedReceiver<AgentEvent>>,
    server_tx: mpsc::UnboundedSender<ServerEvent>,
    server_rx: Option<mpsc::UnboundedReceiver<ServerEvent>>,

    busy: bool,
    server_state: ServerState,
}

#[derive(Debug, Clone)]
struct UiMessage {
    who: Who,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Who {
    User,
    Assistant,
    Tool,
    System,
}

impl LeaApp {
    fn new(cfg: AppConfig, persona_text: String) -> Self {
        let (agent_tx, agent_rx) = mpsc::unbounded_channel();
        let (server_tx, server_rx) = mpsc::unbounded_channel();

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let handle = runtime.handle().clone();
        // Держим runtime живым всё время жизни приложения.
        std::mem::forget(runtime);

        let tools = Arc::new(ToolRegistry::new(&cfg.allowed_roots));
        let agent = Agent::new(cfg.clone(), persona_text, tools);
        let server = Arc::new(Mutex::new(ServerManager::new(cfg.clone(), cfg.profile)));
        let initial_profile = cfg.profile;

        let mut app = Self {
            cfg,
            agent,
            server,
            profile: initial_profile,
            runtime: handle,
            history: Vec::new(),
            ui_messages: Vec::new(),
            input: String::new(),
            agent_tx,
            agent_rx: Some(agent_rx),
            server_tx,
            server_rx: Some(server_rx),
            busy: false,
            server_state: ServerState::Unknown,
        };

        // Автозапуск сервера при старте приложения.
        app.ensure_server();
        app
    }

    fn push_sys(&mut self, text: impl Into<String>) {
        self.ui_messages.push(UiMessage { who: Who::System, text: text.into() });
    }

    /// Останавливает свой сервер (если запускали мы) и поднимает заново —
    /// так переключение профиля реально применяется.
    fn restart_server(&mut self) {
        let manager = self.server.clone();
        let tx = self.server_tx.clone();
        let profile = self.profile;
        self.runtime.clone().spawn(async move {
            let _ = tx.send(ServerEvent::State(ServerState::Starting));
            let mut mgr = manager.lock().await;
            mgr.set_profile(profile);
            let was_alive = mgr.is_alive().await;
            let stopped = mgr.stop_owned().await;
            if !stopped && was_alive {
                // Сервер работал не от нашего приложения — мы его не тронули,
                // профиль мог не примениться. Честно сообщаем в UI.
                let _ = tx.send(ServerEvent::Note(
                    "сервер был запущен вне приложения — остановите его вручную, чтобы сменился профиль".to_string(),
                ));
            }
            let result = mgr.ensure_running().await;
            let _ = tx.send(ServerEvent::State(match result {
                Ok(()) => ServerState::Ready,
                Err(e) => ServerState::Failed(e),
            }));
        });
    }

    /// Запускает/проверяет сервер в фоне; состояние придёт событием.
    fn ensure_server(&mut self) {
        let manager = self.server.clone();
        let tx = self.server_tx.clone();
        let profile = self.profile;
        self.runtime.clone().spawn(async move {
            let _ = tx.send(ServerEvent::State(ServerState::Starting));
            let mut mgr = manager.lock().await;
            mgr.set_profile(profile);
            let result = mgr.ensure_running().await;
            let _ = tx.send(ServerEvent::State(match result {
                Ok(()) => ServerState::Ready,
                Err(e) => ServerState::Failed(e),
            }));
        });
    }

    fn send_message(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.busy {
            return;
        }
        if self.server_state != ServerState::Ready {
            self.push_sys("сервер ещё не готов — подожди запуска или нажми «Перезапустить сервер»");
            return;
        }
        self.input.clear();
        self.ui_messages.push(UiMessage { who: Who::User, text: text.clone() });
        self.history.push(ChatMessage::user(text));

        // История уходит в фоновый поток; обратно вернётся событием History.
        let history = std::mem::take(&mut self.history);
        self.busy = true;
        let agent = self.agent.clone();
        let tx = self.agent_tx.clone();
        self.runtime.clone().spawn(async move {
            agent.run_turn(history, tx).await;
        });
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        // События сервера (rx забираем на время, чтобы не держать заимствование self).
        if let Some(mut rx) = self.server_rx.take() {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    ServerEvent::State(s) => {
                        match &s {
                            ServerState::Ready => {
                                self.push_sys(format!("сервер готов (порт {})", self.cfg.port))
                            }
                            ServerState::Failed(e) => self.push_sys(format!("сервер: {}", e)),
                            ServerState::Starting | ServerState::Unknown => {}
                        }
                        self.server_state = s;
                        ctx.request_repaint();
                    }
                    ServerEvent::Note(n) => {
                        self.push_sys(n);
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
                    AgentEvent::Content(chunk) => {
                        match self.ui_messages.last_mut() {
                            Some(m) if m.who == Who::Assistant => m.text.push_str(&chunk),
                            _ => {
                                self.ui_messages.push(UiMessage { who: Who::Assistant, text: chunk })
                            }
                        }
                        ctx.request_repaint();
                    }
                    AgentEvent::ToolCallStarted { name, args } => {
                        self.ui_messages.push(UiMessage {
                            who: Who::Tool,
                            text: format!("⚙ {}({})", name, trim(&args, 120)),
                        });
                        ctx.request_repaint();
                    }
                    AgentEvent::ToolCallFinished { name, ok, output } => {
                        self.ui_messages.push(UiMessage {
                            who: Who::Tool,
                            text: format!(
                                "{} {} → {}",
                                if ok { "✓" } else { "✗" },
                                name,
                                trim(&output, 200)
                            ),
                        });
                        ctx.request_repaint();
                    }
                    AgentEvent::History(h) => {
                        self.history = h;
                    }
                    AgentEvent::TurnFinished => {
                        self.busy = false;
                        ctx.request_repaint();
                    }
                    AgentEvent::Error(e) => {
                        self.push_sys(format!("ошибка: {}", e));
                        self.busy = false;
                        ctx.request_repaint();
                    }
                }
            }
            self.agent_rx = Some(rx);
        }
        if self.busy || self.server_state == ServerState::Starting {
            ctx.request_repaint();
        }
    }
}

impl eframe::App for LeaApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_events(ui.ctx());

        // Верхняя панель: статус сервера + профиль + управление.
        egui::Panel::top("server_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Лея");
                ui.separator();
                ui.label("профиль:");
                ui.selectable_value(&mut self.profile, ServerProfile::Fast, "fast 24K");
                ui.selectable_value(&mut self.profile, ServerProfile::Long, "long 32K");
                ui.separator();
                match &self.server_state {
                    ServerState::Ready => {
                        ui.colored_label(egui::Color32::DARK_GREEN, "● сервер готов");
                    }
                    ServerState::Starting => {
                        ui.colored_label(egui::Color32::GOLD, "● запуск (~45–60 с)…");
                    }
                    ServerState::Failed(e) => {
                        ui.colored_label(egui::Color32::RED, "● сервер упал");
                        ui.label(trim(e, 60));
                    }
                    ServerState::Unknown => {
                        ui.label("● статус неизвестен");
                    }
                }
                if ui.button("Перезапустить сервер").clicked() {
                    self.restart_server();
                }
            });
        });

        // Нижняя панель: ввод.
        egui::Panel::bottom("input_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .desired_rows(2)
                        .hint_text("Напиши Лее… (Enter — отправить, Shift+Enter — новая строка)"),
                );
                // Enter без Shift при фокусе на вводе отправляет; TextEdit уже вставил
                // перевод строки — убираем его, чтобы не тащить в сообщение.
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
                if (resp.has_focus() && enter) || ui.button("Отправить").clicked() {
                    if enter {
                        if self.input.ends_with("\r\n") {
                            self.input.truncate(self.input.len() - 2);
                        } else if self.input.ends_with('\n') {
                            self.input.pop();
                        }
                    }
                    self.send_message();
                }
                if self.busy {
                    ui.spinner();
                    ui.label("Лея думает…");
                }
            });
        });

        // Центр: чат.
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for m in &self.ui_messages {
                        let (color, prefix) = match m.who {
                            Who::User => (egui::Color32::LIGHT_BLUE, "ты: "),
                            Who::Assistant => (egui::Color32::from_rgb(255, 160, 200), "Лея: "),
                            Who::Tool => (egui::Color32::GOLD, ""),
                            Who::System => (egui::Color32::GRAY, ""),
                        };
                        ui.colored_label(color, format!("{}{}", prefix, m.text));
                        ui.add_space(4.0);
                    }
                });
        });
    }
}

fn trim(s: &str, max: usize) -> String {
    let one_line = s.replace('\n', " ");
    if one_line.chars().count() <= max {
        one_line
    } else {
        let head: String = one_line.chars().take(max).collect();
        format!("{}…", head)
    }
}
