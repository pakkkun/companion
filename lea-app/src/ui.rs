// Тёмная тема и вся отрисовка: вкладки «Чат» (лента + таймлайн действий),
// «Сервер» (карточки состояния, модели, VRAM) и «Логи» (хвост лога llama-server).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use chrono::TimeZone;
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontFamily, FontId, Layout, Margin, RichText, Stroke,
    TextStyle,
};

use crate::chats::ChatMeta;
use crate::config::ServerProfile;
use crate::server::ServerState;
use crate::{Block, ChatItem, LeaApp, Tab, ThoughtBlock, ToolBlock};

/// Доступен ли жирный шрифт (загружен из Windows при старте).
static BOLD_FONT_READY: AtomicBool = AtomicBool::new(false);

/// Регистрирует жирное начертание Segoe UI, чтобы markdown **жирный** выглядел жирным.
fn setup_fonts(ctx: &egui::Context) {
    let path = r"C:\Windows\Fonts\segoeuib.ttf";
    if let Ok(bytes) = std::fs::read(path) {
        let mut fonts = egui::FontDefinitions::default();
        fonts
            .font_data
            .insert("lea_bold".to_owned(), Arc::new(egui::FontData::from_owned(bytes)));
        fonts.families.insert(
            FontFamily::Name("lea_bold".into()),
            vec!["lea_bold".to_owned()],
        );
        ctx.set_fonts(fonts);
        BOLD_FONT_READY.store(true, Ordering::Relaxed);
    }
}

// Палитра в духе OpenCode Desktop: почти чёрный фон, тонкие рамки, розовый акцент Леи.
const BG: Color32 = Color32::from_rgb(0x0f, 0x0f, 0x13);
const PANEL: Color32 = Color32::from_rgb(0x15, 0x15, 0x1c);
const CARD: Color32 = Color32::from_rgb(0x18, 0x18, 0x20);
const CARD_HOVER: Color32 = Color32::from_rgb(0x20, 0x20, 0x2b);
const BORDER: Color32 = Color32::from_rgb(0x2a, 0x2a, 0x36);
const TEXT: Color32 = Color32::from_rgb(0xe6, 0xe6, 0xee);
const DIM: Color32 = Color32::from_rgb(0x99, 0x99, 0xaa);
const FAINT: Color32 = Color32::from_rgb(0x63, 0x63, 0x74);
const ACCENT: Color32 = Color32::from_rgb(0xe8, 0x79, 0xb9);
const ACCENT_SOFT: Color32 = Color32::from_rgb(0x3a, 0x22, 0x33);
const PURPLE: Color32 = Color32::from_rgb(0x8b, 0x7c, 0xf2);
const BLUE: Color32 = Color32::from_rgb(0x5a, 0xb0, 0xe0);
const GREEN: Color32 = Color32::from_rgb(0x4a, 0xd6, 0x8a);
const GREEN_SOFT: Color32 = Color32::from_rgb(0x17, 0x33, 0x27);
const AMBER: Color32 = Color32::from_rgb(0xf0, 0xb4, 0x3c);
const AMBER_SOFT: Color32 = Color32::from_rgb(0x38, 0x2e, 0x18);
const RED: Color32 = Color32::from_rgb(0xf0, 0x5a, 0x5a);
const RED_SOFT: Color32 = Color32::from_rgb(0x3a, 0x1d, 0x22);
const USER_BUBBLE: Color32 = Color32::from_rgb(0x22, 0x22, 0x2d);
const CODE_BG: Color32 = Color32::from_rgb(0x0c, 0x0c, 0x12);
const INPUT_BG: Color32 = Color32::from_rgb(0x17, 0x17, 0x1f);

/// Тёмная тема и типографика egui.
pub fn apply_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::ThemePreference::Dark);
    setup_fonts(ctx);
    let mut v = egui::Visuals::dark();
    v.dark_mode = true;
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.extreme_bg_color = CODE_BG;
    v.faint_bg_color = CARD;
    v.override_text_color = None;

    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.weak_bg_fill = PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);

    v.widgets.inactive.bg_fill = CARD;
    v.widgets.inactive.weak_bg_fill = CARD;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.inactive.corner_radius = CornerRadius::same(8);

    v.widgets.hovered.bg_fill = CARD_HOVER;
    v.widgets.hovered.weak_bg_fill = CARD_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x3c, 0x3c, 0x4c));
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::same(8);

    v.widgets.active.bg_fill = ACCENT_SOFT;
    v.widgets.active.weak_bg_fill = ACCENT_SOFT;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.active.corner_radius = CornerRadius::same(8);

    v.widgets.open.bg_fill = CARD_HOVER;
    v.widgets.open.weak_bg_fill = CARD_HOVER;
    v.widgets.open.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.open.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.open.corner_radius = CornerRadius::same(8);

    v.selection.bg_fill = ACCENT_SOFT;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(10);
    v.text_edit_bg_color = Some(INPUT_BG);
    v.warn_fg_color = AMBER;
    v.error_fg_color = RED;

    ctx.all_styles_mut(|style| {
        style.text_styles.insert(TextStyle::Body, FontId::new(14.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Button, FontId::new(13.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Small, FontId::new(11.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Heading, FontId::new(18.0, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Monospace, FontId::new(12.5, FontFamily::Monospace));

        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(11.0, 5.0);
        style.spacing.scroll.bar_width = 8.0;
        style.spacing.scroll.floating = false;
        style.visuals = v.clone();
    });
}

impl LeaApp {
    /// Корень отрисовки: верхняя панель + активная вкладка.
    pub fn draw(&mut self, root: &mut egui::Ui) {
        egui::Panel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(Margin::symmetric(18, 10)),
            )
            .show(root, |ui| self.draw_top_bar(ui));

        match self.tab {
            Tab::Chat => self.draw_chat(root),
            Tab::Memory => self.draw_memory(root),
            Tab::Server => self.draw_server(root),
            Tab::Logs => self.draw_logs(root),
        }
    }

    fn draw_top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
            ui.painter().circle_filled(rect.center(), 5.0, ACCENT);
            ui.label(RichText::new("Лея").size(17.0).strong().color(TEXT));
            ui.add_space(12.0);

            for (tab, label) in [
                (Tab::Chat, "Чат"),
                (Tab::Memory, "Память"),
                (Tab::Server, "Сервер"),
                (Tab::Logs, "Логи"),
            ] {
                let selected = self.tab == tab;
                let btn = egui::Button::new(
                    RichText::new(label)
                        .size(13.5)
                        .color(if selected { TEXT } else { DIM })
                        .strong(),
                )
                .fill(if selected { ACCENT_SOFT } else { Color32::TRANSPARENT })
                .stroke(if selected {
                    Stroke::new(1.0, ACCENT)
                } else {
                    Stroke::NONE
                })
                .corner_radius(8);
                if ui.add(btn).clicked() {
                    self.tab = tab;
                }
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (color, label) = match &self.server_state {
                    ServerState::Ready => (GREEN, "сервер работает"),
                    ServerState::Starting => (AMBER, "запуск…"),
                    ServerState::Stopped => (FAINT, "сервер остановлен"),
                    ServerState::Failed(_) => (RED, "ошибка сервера"),
                    ServerState::Unknown => (FAINT, "статус неизвестен"),
                };
                let _ = pill(ui, color, label);
                ui.add_space(6.0);
                for (p, label) in [(ServerProfile::Long, "long 32K"), (ServerProfile::Fast, "fast 24K")] {
                    let selected = self.profile == p;
                    let btn = egui::Button::new(
                        RichText::new(label)
                            .size(12.0)
                            .color(if selected { TEXT } else { DIM }),
                    )
                    .fill(if selected { CARD_HOVER } else { Color32::TRANSPARENT })
                    .stroke(if selected {
                        Stroke::new(1.0, BORDER)
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(7);
                    if ui.add(btn).clicked() {
                        self.set_profile(p);
                    }
                }
                ui.add_space(6.0);
                let em = self.emotion.clone();
                let mood_color = if em.irritation > 0.5 || em.valence < -0.35 {
                    RED
                } else if em.valence > 0.35 && em.irritation < 0.3 {
                    GREEN
                } else if em.irritation > 0.25 {
                    AMBER
                } else {
                    ACCENT
                };
                let mood_text = format!("настроение: {}", em.label);
                let mood_resp = pill(ui, mood_color, &mood_text);
                mood_resp.on_hover_text(format!(
                    "{}\nПричина: {}\nвалентность {:+.2} · возбуждение {:.2} · раздражение {:.2} · теплота {:.2} · внимание {:.2} · энергия {:.2}",
                    em.label, em.reason, em.valence, em.arousal, em.irritation, em.closeness, em.attention, em.energy
                ));
                ui.add_space(4.0);
                if ui
                    .add(
                        egui::Button::new(RichText::new("⚙").size(15.0).color(DIM)).frame(false),
                    )
                    .on_hover_text("Настройки")
                    .clicked()
                {
                    self.open_settings();
                }
            });
        });
    }

    // ---------------------------------------------------------------- Чат

    fn draw_chat(&mut self, root: &mut egui::Ui) {
        egui::Panel::left("chat_sidebar")
            .resizable(false)
            .exact_size(232.0)
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(Margin::symmetric(12, 12)),
            )
            .show(root, |ui| self.draw_chat_sidebar(ui));

        egui::Panel::bottom("composer")
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(Margin {
                        left: 16,
                        right: 16,
                        top: 6,
                        bottom: 12,
                    }),
            )
            .show(root, |ui| self.draw_composer(ui));

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(root, |ui| self.draw_chat_list(ui));
    }

    fn draw_chat_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Чаты").size(12.5).color(DIM).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(self.chats.len().to_string()).size(11.5).color(FAINT));
            });
        });
        ui.add_space(6.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.chat_query)
                .desired_width(ui.available_width())
                .hint_text(RichText::new("Поиск по чатам…").color(FAINT).size(12.0)),
        );
        ui.add_space(8.0);

        let can_new = !self.busy;
        let new_btn = egui::Button::new(
            RichText::new("＋  Новый чат")
                .size(13.0)
                .strong()
                .color(if can_new { Color32::from_rgb(0x1a, 0x10, 0x18) } else { FAINT }),
        )
        .fill(if can_new { ACCENT } else { CARD })
        .stroke(Stroke::NONE)
        .corner_radius(8)
        .min_size(egui::vec2(ui.available_width(), 32.0));
        let resp = ui.add_enabled(can_new, new_btn);
        if resp.clicked() {
            self.new_chat();
        }
        if self.busy {
            resp.on_disabled_hover_text("Дождись, пока Лея закончит отвечать");
        }
        let can_export = self
            .chat
            .iter()
            .any(|c| !matches!(c, ChatItem::System(_)));
        if self.file_undo_available()
            && ui
                .add(
                    egui::Button::new(RichText::new("↩ Отменить правку файла").size(11.5).color(DIM))
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(7)
                        .min_size(egui::vec2(ui.available_width(), 26.0)),
                )
                .on_hover_text(
                    self.tools
                        .last_file_undo_info()
                        .unwrap_or_else(|| "Отменить последнее изменение файла".into()),
                )
                .clicked()
        {
            self.undo_file_change();
        }
        if ui
            .add_enabled(
                can_export,
                egui::Button::new(
                    RichText::new("Экспорт в .md")
                        .size(11.5)
                        .color(if can_export { DIM } else { FAINT }),
                )
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::new(1.0, BORDER))
                .corner_radius(7)
                .min_size(egui::vec2(ui.available_width(), 26.0)),
            )
            .clicked()
        {
            self.export_current_chat();
        }
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);

        let metas: Vec<ChatMeta> = self
            .chats
            .iter()
            .filter(|m| self.chat_matches(m))
            .cloned()
            .collect();
        let current_id = self.current_chat_id.clone();
        let busy = self.busy;
        let query_active = !self.chat_query.trim().is_empty();
        let mut to_open: Option<String> = None;
        let mut to_rename: Option<(String, String)> = None;
        let mut to_delete: Option<String> = None;
        egui::ScrollArea::vertical()
            .id_salt("chats_list")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if metas.is_empty() {
                    ui.label(
                        RichText::new(if query_active {
                            "Ничего не найдено"
                        } else {
                            "Сохранённых чатов пока нет"
                        })
                        .size(12.0)
                        .color(FAINT),
                    );
                }
                for m in &metas {
                    let active = m.id == current_id;
                    let title: String = if m.title.chars().count() > 22 {
                        format!("{}…", m.title.chars().take(22).collect::<String>())
                    } else {
                        m.title.clone()
                    };
                    let date = chrono::Local
                        .timestamp_millis_opt(m.updated_at)
                        .single()
                        .map(|d| d.format("%d.%m %H:%M").to_string())
                        .unwrap_or_default();
                    egui::Frame::new()
                        .fill(if active { ACCENT_SOFT } else { Color32::TRANSPARENT })
                        .stroke(if active {
                            Stroke::new(1.0, ACCENT)
                        } else {
                            Stroke::NONE
                        })
                        .corner_radius(8)
                        .inner_margin(Margin::symmetric(9, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 1.0;
                                    let title_resp = ui.add(
                                        egui::Label::new(
                                            RichText::new(title)
                                                .size(12.5)
                                                .color(if active { TEXT } else { DIM }),
                                        )
                                        .sense(egui::Sense::click()),
                                    );
                                    if title_resp.hovered() && !busy && !active {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                    if title_resp.clicked() && !active && !busy {
                                        to_open = Some(m.id.clone());
                                    }
                                    ui.label(RichText::new(date).size(10.5).color(FAINT));
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("✕").size(11.0).color(FAINT),
                                            )
                                            .frame(false)
                                            .min_size(egui::vec2(18.0, 18.0)),
                                        )
                                        .on_hover_text("Удалить чат")
                                        .clicked()
                                    {
                                        to_delete = Some(m.id.clone());
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("✎").size(11.0).color(FAINT),
                                            )
                                            .frame(false)
                                            .min_size(egui::vec2(18.0, 18.0)),
                                        )
                                        .on_hover_text("Переименовать")
                                        .clicked()
                                    {
                                        to_rename = Some((m.id.clone(), m.title.clone()));
                                    }
                                });
                            });
                        });
                    ui.add_space(4.0);
                }
            });
        if let Some((id, title)) = to_rename {
            self.renaming_chat = Some((id, title));
        }
        if let Some(id) = to_delete {
            self.confirm_delete_chat = Some(id);
        }
        if let Some(id) = to_open {
            self.open_chat(&id);
        }
    }

    // ---------------------------------------------------------- Память

    fn draw_memory(&mut self, root: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(Margin::symmetric(18, 14)),
            )
            .show(root, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("memory_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = ui.available_width();
                        let col_w = avail_w.min(920.0);
                        let pad = ((avail_w - col_w) * 0.5).max(0.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.add_space(pad);
                            ui.allocate_ui_with_layout(
                                egui::vec2(col_w, 0.0),
                                Layout::top_down(Align::Min),
                                |ui| {
                                    ui.set_width(col_w);
                                    ui.label(RichText::new("Память").size(20.0).strong().color(TEXT));
                                    ui.label(
                                        RichText::new(
                                            "Долговременные факты о пользователе и договорённостях. \
                                             Лея сохраняет их через memory_save, ищет через memory_search, \
                                             а подходящие по последнему сообщению подмешиваются в контекст сами.",
                                        )
                                        .size(12.5)
                                        .color(DIM),
                                    );
                                    ui.add_space(10.0);
                                    card(ui, "Добавить факт", |ui| {
                                        ui.horizontal(|ui| {
                                            let w = (ui.available_width() - 120.0).max(120.0);
                                            ui.add(
                                                egui::TextEdit::singleline(&mut self.memory_draft)
                                                    .desired_width(w)
                                                    .hint_text(
                                                        RichText::new(
                                                            "Например: любимый цвет — синий",
                                                        )
                                                        .color(FAINT),
                                                    ),
                                            );
                                            let can = !self.memory_draft.trim().is_empty();
                                            let btn = egui::Button::new(
                                                RichText::new("Запомнить")
                                                    .size(12.5)
                                                    .strong()
                                                    .color(if can {
                                                        Color32::from_rgb(0x1a, 0x10, 0x18)
                                                    } else {
                                                        FAINT
                                                    }),
                                            )
                                            .fill(if can { ACCENT } else { CARD })
                                            .stroke(Stroke::NONE)
                                            .corner_radius(8);
                                            if ui.add_enabled(can, btn).clicked() {
                                                let text = self.memory_draft.clone();
                                                self.add_memory_entry(&text);
                                            }
                                        });
                                    });
                                    ui.add_space(12.0);

                                    let entries = self.memory_entries.clone();
                                    if entries.is_empty() {
                                        ui.label(
                                            RichText::new("Память пока пуста").size(12.5).color(FAINT),
                                        );
                                    }
                                    let mut editing = self.memory_editing.take();
                                    let mut start_edit: Option<(String, String)> = None;
                                    let mut delete_id: Option<String> = None;
                                    let mut save: Option<(String, String)> = None;
                                    let mut cancel_edit = false;
                                    for e in &entries {
                                        egui::Frame::new()
                                            .fill(CARD)
                                            .stroke(Stroke::new(1.0, BORDER))
                                            .corner_radius(10)
                                            .inner_margin(Margin::symmetric(14, 10))
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                let is_edit = editing
                                                    .as_ref()
                                                    .map(|(id, _)| *id == e.id)
                                                    .unwrap_or(false);
                                                if is_edit {
                                                    let (_, text) = editing.as_mut().unwrap();
                                                    ui.add(
                                                        egui::TextEdit::multiline(text)
                                                            .desired_rows(2)
                                                            .desired_width(f32::INFINITY),
                                                    );
                                                    ui.horizontal(|ui| {
                                                        if ui.button("Сохранить").clicked() {
                                                            save = Some((e.id.clone(), text.clone()));
                                                        }
                                                        if ui.button("Отмена").clicked() {
                                                            cancel_edit = true;
                                                        }
                                                    });
                                                } else {
                                                    ui.horizontal(|ui| {
                                                        ui.vertical(|ui| {
                                                            ui.add(
                                                                egui::Label::new(
                                                                    RichText::new(e.text.as_str())
                                                                        .size(13.0)
                                                                        .color(TEXT),
                                                                )
                                                                .wrap(),
                                                            );
                                                            let tags = if e.tags.is_empty() {
                                                                String::new()
                                                            } else {
                                                                format!(" · {}", e.tags.join(", "))
                                                            };
                                                            ui.label(
                                                                RichText::new(format!("{}{}", e.id, tags))
                                                                    .size(10.5)
                                                                    .color(FAINT),
                                                            );
                                                        });
                                                        ui.with_layout(
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                if ui
                                                                    .add(
                                                                        egui::Button::new(
                                                                            RichText::new("✕")
                                                                                .size(12.0)
                                                                                .color(FAINT),
                                                                        )
                                                                        .frame(false),
                                                                    )
                                                                    .on_hover_text("Удалить запись")
                                                                    .clicked()
                                                                {
                                                                    delete_id = Some(e.id.clone());
                                                                }
                                                                if ui
                                                                    .add(
                                                                        egui::Button::new(
                                                                            RichText::new("✎")
                                                                                .size(12.0)
                                                                                .color(FAINT),
                                                                        )
                                                                        .frame(false),
                                                                    )
                                                                    .on_hover_text("Редактировать")
                                                                    .clicked()
                                                                {
                                                                    start_edit = Some((
                                                                        e.id.clone(),
                                                                        e.text.clone(),
                                                                    ));
                                                                }
                                                            },
                                                        );
                                                    });
                                                }
                                            });
                                        ui.add_space(8.0);
                                    }
                                    self.memory_editing = editing;
                                    if cancel_edit {
                                        self.memory_editing = None;
                                    }
                                    if let Some((id, text)) = start_edit {
                                        self.memory_editing = Some((id, text));
                                    }
                                    if let Some((id, text)) = save {
                                        self.update_memory_entry(&id, &text);
                                    }
                                    if let Some(id) = delete_id {
                                        self.delete_memory_entry(&id);
                                    }
                                },
                            );
                        });
                    });
            });
    }

    /// Модальные окна: переименование чата, подтверждение удаления и опасных действий.
    pub fn draw_dialogs(&mut self, ctx: &egui::Context) {
        // Окно подтверждения опасного инструмента от агента.
        if self.pending_confirm.is_none() {
            if let Some(req) = self.confirm_bridge.pop() {
                self.pending_confirm = Some(req);
            }
        }
        if let Some(req) = self.pending_confirm.as_ref() {
            let desc = req.description.clone();
            let mut answer: Option<bool> = None;
            let mut stop = false;
            egui::Window::new("Подтвердить действие?")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.set_width(500.0);
                    egui::ScrollArea::vertical()
                        .id_salt("confirm_scroll")
                        .max_height(380.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(desc).monospace().size(12.5).color(TEXT),
                                )
                                .wrap(),
                            );
                        });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Разрешить")
                                        .strong()
                                        .color(Color32::from_rgb(0x1a, 0x10, 0x18)),
                                )
                                .fill(ACCENT)
                                .stroke(Stroke::NONE)
                                .corner_radius(8),
                            )
                            .clicked()
                        {
                            answer = Some(true);
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Отклонить").strong().color(RED))
                                    .fill(RED_SOFT)
                                    .stroke(Stroke::new(1.0, RED))
                                    .corner_radius(8),
                            )
                            .clicked()
                        {
                            answer = Some(false);
                        }
                        if ui
                            .add(egui::Button::new(RichText::new("Стоп").color(DIM)).frame(false))
                            .on_hover_text("Остановить генерацию и отклонить действие")
                            .clicked()
                        {
                            stop = true;
                            answer = Some(false);
                        }
                    });
                });
            if stop {
                self.stop_generation();
            }
            if let Some(a) = answer {
                if let Some(req) = self.pending_confirm.take() {
                    if let Some(tx) = req.reply {
                        let _ = tx.send(a);
                    }
                }
            }
        }

        if self.show_settings {
            let mut save = false;
            let mut cancel = false;
            egui::Window::new("Настройки")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.set_width(520.0);
                    ui.label(
                        RichText::new(
                            "Параметры модели и песочницы применятся после перезапуска приложения; профиль fast/long переключается в шапке.",
                        )
                        .size(11.5)
                        .color(FAINT),
                    );
                    ui.add_space(6.0);
                    egui::Grid::new("settings_grid")
                        .num_columns(2)
                        .spacing([16.0, 6.0])
                        .show(ui, |ui| {
                            let mut row = |ui: &mut egui::Ui, label: &str, val: &mut String| {
                                ui.label(RichText::new(label).size(12.5).color(DIM));
                                ui.add(egui::TextEdit::singleline(val).desired_width(260.0));
                                ui.end_row();
                            };
                            row(ui, "Температура (0..2)", &mut self.settings_temperature);
                            row(ui, "top_p (0..1)", &mut self.settings_top_p);
                            row(ui, "top_k", &mut self.settings_top_k);
                            row(ui, "min_p (0..1)", &mut self.settings_min_p);
                            row(ui, "repeat_penalty", &mut self.settings_repeat_penalty);
                            row(ui, "max_tokens", &mut self.settings_max_tokens);
                            row(ui, "max_tool_rounds", &mut self.settings_max_tool_rounds);
                            row(ui, "compact_ratio (0.1..1)", &mut self.settings_compact_ratio);
                            ui.label(RichText::new("Корни песочницы\n(по одному в строке)").size(12.5).color(DIM));
                            ui.add(
                                egui::TextEdit::multiline(&mut self.settings_allowed_roots)
                                    .desired_width(260.0)
                                    .desired_rows(3),
                            );
                            ui.end_row();
                            ui.label(RichText::new("Профиль сервера").size(12.5).color(DIM));
                            ui.label(
                                RichText::new(match self.profile {
                                    ServerProfile::Fast => "fast · 24K",
                                    ServerProfile::Long => "long · 32K",
                                })
                                .size(12.5)
                                .color(TEXT),
                            );
                            ui.end_row();
                        });
                    if let Some(err) = &self.settings_error {
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(RichText::new(err.as_str()).size(12.0).color(RED)).wrap(),
                        );
                    }
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Сохранить")
                                        .strong()
                                        .color(Color32::from_rgb(0x1a, 0x10, 0x18)),
                                )
                                .fill(ACCENT)
                                .stroke(Stroke::NONE)
                                .corner_radius(8),
                            )
                            .clicked()
                        {
                            save = true;
                        }
                        if ui.button("Отмена").clicked()
                            || ui.input(|i| i.key_pressed(egui::Key::Escape))
                        {
                            cancel = true;
                        }
                    });
                });
            if save {
                self.apply_settings();
            } else if cancel {
                self.show_settings = false;
                self.settings_error = None;
            }
        }

        if let Some((_, title)) = &mut self.renaming_chat {
            let mut save = false;
            let mut cancel = false;
            egui::Window::new("Переименовать чат")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.set_width(340.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(title).desired_width(f32::INFINITY),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Сохранить").clicked()
                            || (resp.lost_focus()
                                && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        {
                            save = true;
                        }
                        if ui.button("Отмена").clicked()
                            || ui.input(|i| i.key_pressed(egui::Key::Escape))
                        {
                            cancel = true;
                        }
                    });
                });
            if save {
                if let Some((id, title)) = self.renaming_chat.take() {
                    self.rename_chat(&id, &title);
                }
            } else if cancel {
                self.renaming_chat = None;
            }
        }

        if let Some(id) = self.confirm_delete_chat.clone() {
            let title = self
                .chats
                .iter()
                .find(|m| m.id == id)
                .map(|m| m.title.clone())
                .unwrap_or_else(|| "этот чат".into());
            let mut yes = false;
            let mut no = false;
            egui::Window::new("Удалить чат?")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.set_width(340.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Удалить «{}»? Это действие нельзя отменить.",
                                title
                            ))
                            .size(13.0)
                            .color(TEXT),
                        )
                        .wrap(),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Удалить").strong().color(RED),
                                )
                                .fill(RED_SOFT)
                                .stroke(Stroke::new(1.0, RED))
                                .corner_radius(8),
                            )
                            .clicked()
                        {
                            yes = true;
                        }
                        if ui.button("Отмена").clicked()
                            || ui.input(|i| i.key_pressed(egui::Key::Escape))
                        {
                            no = true;
                        }
                    });
                });
            if yes {
                self.confirm_delete_chat = None;
                self.delete_chat(&id);
            } else if no {
                self.confirm_delete_chat = None;
            }
        }
    }

    fn draw_chat_list(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let col_w = avail.x.min(820.0);
        let pad = ((avail.x - col_w) * 0.5).max(0.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(pad);
            ui.allocate_ui_with_layout(
                egui::vec2(col_w, avail.y),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.set_width(col_w);
                    let mut pin_action: Option<ChatAction> = None;
                    // Панель закреплённых сообщений.
                    if !self.pinned.is_empty() {
                        let pinned_items: Vec<(usize, String)> = self
                            .pinned
                            .iter()
                            .filter_map(|&i| self.chat.get(i).map(|it| (i, pin_preview(it))))
                            .collect();
                        if !pinned_items.is_empty() {
                            egui::Frame::new()
                                .fill(PANEL)
                                .stroke(Stroke::new(1.0, BORDER))
                                .corner_radius(8)
                                .inner_margin(Margin::symmetric(10, 6))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new("Закреплённые").size(11.0).color(AMBER).strong(),
                                    );
                                    for (idx, preview) in pinned_items {
                                        ui.horizontal(|ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(preview).size(12.0).color(DIM),
                                                )
                                                .truncate(),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("✕")
                                                                    .size(11.0)
                                                                    .color(FAINT),
                                                            )
                                                            .frame(false),
                                                        )
                                                        .on_hover_text("Открепить")
                                                        .clicked()
                                                    {
                                                        pin_action =
                                                            Some(ChatAction::TogglePin(idx));
                                                    }
                                                },
                                            );
                                        });
                                    }
                                });
                            ui.add_space(6.0);
                        }
                    }
                    let pinned_now = self.pinned.clone();
                    egui::ScrollArea::vertical()
                        .id_salt("chat_scroll")
                        .auto_shrink([false, false])
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            let has_dialog = self
                                .chat
                                .iter()
                                .any(|c| !matches!(c, ChatItem::System(_)));
                            if !has_dialog {
                                empty_state(ui);
                            }
                            for (idx, item) in self.chat.iter_mut().enumerate() {
                                draw_chat_item(
                                    ui,
                                    item,
                                    idx,
                                    pinned_now.contains(&idx),
                                    &mut pin_action,
                                );
                            }
                            if self.busy {
                                ui.add_space(8.0);
                                ui.horizontal(|ui| {
                                    ui.add(egui::Spinner::new().size(13.0));
                                    ui.label(RichText::new("Лея думает…").size(13.0).color(DIM));
                                });
                            }
                        });
                    if let Some(action) = pin_action {
                        match action {
                            ChatAction::TogglePin(i) => self.toggle_pin(i),
                            ChatAction::BranchFrom(i) => self.branch_from(i),
                        }
                    }
                },
            );
        });
    }

    fn draw_composer(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_width();
        let col_w = avail.min(820.0);
        let pad = ((avail - col_w) * 0.5).max(0.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(pad);
            ui.allocate_ui_with_layout(
                egui::vec2(col_w, 0.0),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.set_width(col_w);
                    egui::Frame::new()
                        .fill(INPUT_BG)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(14)
                        .inner_margin(Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let edit_w = (ui.available_width()
                                    - if self.busy { 92.0 } else { 46.0 })
                                    .max(120.0);
                                let hint = if self.busy {
                                    "Напиши в очередь (Enter)…"
                                } else {
                                    "Напиши Лее…"
                                };
                                let mut layouter = |ui: &egui::Ui,
                                                   buf: &dyn egui::TextBuffer,
                                                   wrap_width: f32|
                                 -> Arc<egui::Galley> {
                                    let job = markdown_composer_job(buf.as_str(), TEXT, 14.5, wrap_width);
                                    ui.fonts_mut(|f| f.layout_job(job))
                                };
                                let resp = ui.add(
                                    egui::TextEdit::multiline(&mut self.input)
                                        .frame(egui::Frame::NONE)
                                        .desired_rows(2)
                                        .desired_width(edit_w)
                                        .hint_text(RichText::new(hint).color(FAINT))
                                        .layouter(&mut layouter),
                                );

                                // Кнопка «Стоп» во время генерации.
                                if self.busy {
                                    let stop = ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("■")
                                                    .size(15.0)
                                                    .strong()
                                                    .color(RED),
                                            )
                                            .fill(RED_SOFT)
                                            .stroke(Stroke::new(1.0, RED))
                                            .corner_radius(18)
                                            .min_size(egui::vec2(36.0, 36.0)),
                                        )
                                        .on_hover_text("Остановить генерацию");
                                    if stop.clicked() {
                                        self.stop_generation();
                                    }
                                }

                                // Отправка доступна и пока Лея отвечает: сообщение встанет в очередь.
                                let can_send = !self.input.trim().is_empty();
                                let send_fill = if can_send { ACCENT } else { CARD };
                                let send_fg = if can_send { Color32::from_rgb(0x1a, 0x10, 0x18) } else { FAINT };
                                let clicked = ui
                                    .add(
                                        egui::Button::new(RichText::new("↑").size(18.0).strong().color(send_fg))
                                            .fill(send_fill)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(18)
                                            .min_size(egui::vec2(36.0, 36.0)),
                                    )
                                    .on_hover_text("Отправить (Enter)")
                                    .clicked();

                                // Enter без Shift отправляет; TextEdit уже вставил перевод
                                // строки — убираем его, чтобы не тащить в сообщение.
                                let enter = resp.has_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
                                if (clicked || enter) && can_send {
                                    if enter {
                                        if self.input.ends_with("\r\n") {
                                            self.input.truncate(self.input.len() - 2);
                                        } else if self.input.ends_with('\n') {
                                            self.input.pop();
                                        }
                                    }
                                    self.send_message();
                                }
                            });
                        });
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let has_user = self
                            .chat
                            .iter()
                            .any(|c| matches!(c, ChatItem::User(_)));
                        if !self.busy && has_user {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("↻ Перегенерировать").size(11.0).color(DIM),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text("Убрать последний ответ и ответить заново")
                                .clicked()
                            {
                                self.regenerate_last();
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("✎ Изменить").size(11.0).color(DIM),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text(
                                    "Вернуть последнее сообщение в поле ввода для правки",
                                )
                                .clicked()
                            {
                                self.edit_last_message();
                            }
                        }
                        ui.label(
                            RichText::new("Enter — отправить · Shift+Enter — новая строка")
                                .size(11.0)
                                .color(FAINT),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if self.busy {
                                let label = if self.queue.is_empty() {
                                    "идёт ответ…".to_string()
                                } else {
                                    format!("идёт ответ… · в очереди: {}", self.queue.len())
                                };
                                ui.label(RichText::new(label).size(11.0).color(ACCENT));
                            }
                        });
                    });
                },
            );
        });
    }

    // ------------------------------------------------------------- Сервер

    fn draw_server(&mut self, root: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(Margin::symmetric(18, 14)),
            )
            .show(root, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("server_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = ui.available_width();
                        let col_w = avail_w.min(920.0);
                        let pad = ((avail_w - col_w) * 0.5).max(0.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.add_space(pad);
                            ui.allocate_ui_with_layout(
                                egui::vec2(col_w, 0.0),
                                Layout::top_down(Align::Min),
                                |ui| {
                                    ui.set_width(col_w);
                                    ui.label(RichText::new("Сервер").size(20.0).strong().color(TEXT));
                                    ui.label(
                                        RichText::new(format!(
                                            "локальный llama-server · порт {}",
                                            self.cfg.port
                                        ))
                                        .size(12.5)
                                        .color(DIM),
                                    );
                                    ui.add_space(8.0);

                                    ui.columns(2, |cols| {
                                        self.card_status(&mut cols[0]);
                                        self.card_model(&mut cols[1]);
                                    });
                                    ui.add_space(12.0);
                                    ui.columns(2, |cols| {
                                        self.card_context(&mut cols[0]);
                                        cols[0].add_space(12.0);
                                        self.card_ram(&mut cols[0]);
                                        self.card_vram(&mut cols[1]);
                                    });
                                    ui.add_space(12.0);
                                    self.card_log_file(ui);
                                    ui.add_space(12.0);
                                    card_tools(ui);
                                },
                            );
                        });
                    });
            });
    }

    fn card_status(&mut self, ui: &mut egui::Ui) {
        let snapshot = self.server_state.clone();
        card(ui, "Состояние", |ui| {
            let (color, title, subtitle) = match &snapshot {
                ServerState::Ready => (
                    GREEN,
                    "Работает".to_string(),
                    "сервер отвечает на /health".to_string(),
                ),
                ServerState::Starting => (
                    AMBER,
                    "Запуск…".to_string(),
                    "холодный старт занимает 45–60 с".to_string(),
                ),
                ServerState::Stopped => (
                    FAINT,
                    "Остановлен".to_string(),
                    "сервер не запущен".to_string(),
                ),
                ServerState::Failed(e) => (RED, "Ошибка".to_string(), e.clone()),
                ServerState::Unknown => (
                    FAINT,
                    "Неизвестно".to_string(),
                    "состояние ещё не получено".to_string(),
                ),
            };
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 5.0, color);
                ui.label(RichText::new(title.as_str()).size(16.0).strong().color(TEXT));
            });
            ui.add(egui::Label::new(RichText::new(subtitle.as_str()).size(12.5).color(DIM)).wrap());
            ui.add_space(4.0);
            kv(ui, "Эндпоинт", &format!("http://127.0.0.1:{}", self.cfg.port));
            ui.add_space(6.0);

            let op = self.server_op;
            let alive = self.metrics.alive || matches!(self.server_state, ServerState::Ready | ServerState::Starting);
            ui.horizontal_wrapped(|ui| {
                if btn(
                    ui,
                    "Запустить",
                    ACCENT,
                    Color32::from_rgb(0x1a, 0x10, 0x18),
                    Stroke::NONE,
                    !op && !alive,
                ) {
                    self.start_server();
                }
                if btn(
                    ui,
                    "Перезапустить",
                    CARD_HOVER,
                    TEXT,
                    Stroke::new(1.0, BORDER),
                    !op,
                ) {
                    self.restart_server();
                }
                if btn(
                    ui,
                    "Остановить",
                    RED_SOFT,
                    RED,
                    Stroke::new(1.0, RED),
                    !op && alive,
                ) {
                    self.stop_server();
                }
            });
            if op {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(13.0));
                    ui.label(RichText::new("выполняется…").size(12.5).color(DIM));
                });
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Профиль запуска:").size(12.5).color(DIM));
                for (p, label) in [
                    (ServerProfile::Fast, "fast · 24K"),
                    (ServerProfile::Long, "long · 32K"),
                ] {
                    let selected = self.profile == p;
                    let b = egui::Button::new(
                        RichText::new(label)
                            .size(12.5)
                            .color(if selected { TEXT } else { DIM }),
                    )
                    .fill(if selected { ACCENT_SOFT } else { Color32::TRANSPARENT })
                    .stroke(if selected {
                        Stroke::new(1.0, ACCENT)
                    } else {
                        Stroke::new(1.0, BORDER)
                    })
                    .corner_radius(7);
                    if ui.add(b).clicked() {
                        self.set_profile(p);
                    }
                }
            });
        });
    }

    fn card_model(&self, ui: &mut egui::Ui) {
        card(ui, "Модель", |ui| {
            match (&self.metrics.model_name, &self.metrics.model_path) {
                (Some(name), path) => {
                    ui.add(egui::Label::new(RichText::new(name.as_str()).size(13.5).color(TEXT)).wrap());
                    let ftype = self
                        .metrics
                        .model_ftype
                        .clone()
                        .unwrap_or_else(|| "—".to_string());
                    ui.label(RichText::new(ftype).size(12.0).color(ACCENT).monospace());
                    if let Some(p) = path {
                        ui.add_space(2.0);
                        ui.add(egui::Label::new(RichText::new(p.as_str()).size(11.5).color(FAINT).monospace()).wrap())
                            .on_hover_text(p.as_str());
                    }
                }
                _ => {
                    ui.add(
                        egui::Label::new(RichText::new("— сервер не отвечает").size(12.5).color(DIM))
                            .wrap(),
                    );
                }
            }
            ui.add_space(6.0);
            kv(ui, "Порт", &self.cfg.port.to_string());
            kv(
                ui,
                "Профиль",
                match self.profile {
                    ServerProfile::Fast => "fast (24K контекст)",
                    ServerProfile::Long => "long (32K контекст)",
                },
            );
        });
    }

    fn card_context(&self, ui: &mut egui::Ui) {
        card(ui, "Контекст и генерация", |ui| {
            let limit = self
                .metrics
                .n_ctx
                .unwrap_or(self.cfg.context_tokens_fallback)
                .max(1);
            let used = self.agent.context_used_tokens().min(limit);
            let frac = used as f32 / limit as f32;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("{} из {} токенов", used, limit))
                        .size(13.5)
                        .strong()
                        .color(TEXT),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("заполнено {:.0}%", frac * 100.0))
                            .size(12.0)
                            .color(DIM),
                    );
                });
            });
            ui.add_space(2.0);
            let color = if frac >= 0.9 {
                RED
            } else if frac >= self.cfg.compact_ratio {
                AMBER
            } else {
                PURPLE
            };
            progress_bar(ui, frac, color);
            ui.add_space(2.0);
            let slots = match (self.metrics.busy_slots, self.metrics.total_slots) {
                (Some(b), Some(t)) => format!("{} из {} занято", b, t),
                (None, Some(t)) => format!("{} слотов", t),
                _ => "—".to_string(),
            };
            kv(ui, "Слоты", &slots);
            kv(ui, "Макс. ответ", &format!("{} токенов", self.cfg.max_tokens));
            let threshold = (limit as f32 * self.cfg.compact_ratio) as u32;
            kv(
                ui,
                "Автосжатие",
                &format!(
                    "после ~{} токенов ({}%)",
                    threshold,
                    (self.cfg.compact_ratio * 100.0).round() as u32
                ),
            );
            kv(ui, "Температура", &format!("{:.2}", self.cfg.temperature));
        });
    }

    fn card_ram(&self, ui: &mut egui::Ui) {
        card(ui, "Оперативная память (RAM)", |ui| {
            match (
                self.metrics.ram_used_mib,
                self.metrics.ram_total_mib,
                self.metrics.ram_free_mib,
            ) {
                (Some(used), Some(total), Some(free)) if total > 0 => {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("{} из {}", gib(used), gib(total)))
                                .size(14.0)
                                .strong()
                                .color(TEXT),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("свободно {}", gib(free)))
                                    .size(12.5)
                                    .color(DIM),
                            );
                        });
                    });
                    ui.add_space(2.0);
                    let frac = (used as f32 / total as f32).clamp(0.0, 1.0);
                    let color = if frac > 0.9 {
                        RED
                    } else if frac > 0.8 {
                        AMBER
                    } else {
                        GREEN
                    };
                    progress_bar(ui, frac, color);
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("занято {:.0}% (вся система)", frac * 100.0))
                            .size(11.5)
                            .color(FAINT),
                    );
                }
                _ => {
                    ui.add(
                        egui::Label::new(
                            RichText::new("не удалось получить данные о RAM").size(12.5).color(DIM),
                        )
                        .wrap(),
                    );
                }
            }
        });
    }

    fn card_vram(&self, ui: &mut egui::Ui) {
        card(ui, "Видеопамять (VRAM)", |ui| {
            match (
                self.metrics.vram_used_mib,
                self.metrics.vram_total_mib,
                self.metrics.vram_free_mib,
            ) {
                (Some(used), Some(total), Some(free)) if total > 0 => {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("{} из {}", gib(used), gib(total)))
                                .size(15.0)
                                .strong()
                                .color(TEXT),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("свободно {}", gib(free)))
                                    .size(12.5)
                                    .color(DIM),
                            );
                        });
                    });
                    ui.add_space(4.0);
                    let frac = (used as f32 / total as f32).clamp(0.0, 1.0);
                    let color = if frac > 0.9 {
                        RED
                    } else if frac > 0.75 {
                        AMBER
                    } else {
                        GREEN
                    };
                    progress_bar(ui, frac, color);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "занято {:.0}% на карте целиком (nvidia-smi)",
                            frac * 100.0
                        ))
                        .size(11.5)
                        .color(FAINT),
                    );
                }
                _ => {
                    ui.add(
                        egui::Label::new(
                            RichText::new("nvidia-smi недоступен — данных о VRAM нет")
                                .size(12.5)
                                .color(DIM),
                        )
                        .wrap(),
                    );
                }
            }

            // Разбивка того, сколько VRAM занял именно llama-server (из его лога).
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);
            ui.label(
                RichText::new("Сколько занял llama-server")
                    .size(12.0)
                    .color(DIM)
                    .strong(),
            );
            if let Some(b) = &self.metrics.breakdown {
                let self_mib = (b.model_mib + b.context_mib + b.compute_mib).max(0);
                ui.label(
                    RichText::new(format!(
                        "{} · карта {} МиБ",
                        b.device, b.total_mib
                    ))
                    .size(12.0)
                    .color(DIM),
                );
                ui.add_space(4.0);
                // Сегменты показывают долю каждого компонента сервера от всей VRAM карты.
                stacked_bar(
                    ui,
                    b.total_mib.max(1) as f32,
                    &[
                        (b.model_mib, ACCENT),
                        (b.context_mib, PURPLE),
                        (b.compute_mib, BLUE),
                    ],
                );
                ui.add_space(6.0);
                egui::Grid::new("vram_breakdown_grid")
                    .num_columns(2)
                    .spacing([28.0, 4.0])
                    .show(ui, |ui| {
                        b_row(ui, ACCENT, "Веса модели", b.model_mib);
                        b_row(ui, PURPLE, "Контекст (KV-кэш)", b.context_mib);
                        b_row(ui, BLUE, "Вычисления (compute)", b.compute_mib);
                        b_row(ui, TEXT, "Итого сервер", self_mib);
                    });
                ui.add_space(2.0);
                ui.label(
                    RichText::new(
                        "Оценка llama.cpp на старте сервера: веса + KV-кэш + compute. \
                         Остальное на карте занимают другие программы.",
                    )
                    .size(11.0)
                    .color(FAINT),
                );
            } else {
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            "Появится после запуска сервера приложением: llama-server печатает \
                             memory breakdown в logs/lea-app/llama-server.log.",
                        )
                        .size(12.5)
                        .color(DIM),
                    )
                    .wrap(),
                );
            }
        });
    }

    fn card_log_file(&mut self, ui: &mut egui::Ui) {
        card(ui, "Лог сервера", |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(self.cfg.server_log_path().display().to_string())
                        .size(12.0)
                        .color(DIM)
                        .monospace(),
                )
                .wrap(),
            );
            ui.add_space(4.0);
            if ui
                .add(
                    egui::Button::new(RichText::new("Открыть вкладку «Логи»").size(12.5).color(TEXT))
                        .fill(CARD_HOVER)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(8),
                )
                .clicked()
            {
                self.tab = Tab::Logs;
            }
        });
    }

    // --------------------------------------------------------------- Логи

    fn draw_logs(&mut self, root: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(Margin::symmetric(18, 14)),
            )
            .show(root, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Логи").size(20.0).strong().color(TEXT));
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(self.cfg.server_log_path().display().to_string())
                            .size(11.5)
                            .color(FAINT)
                            .monospace(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("вывод llama-server + события приложения")
                                .size(12.0)
                                .color(DIM),
                        );
                    });
                });
                ui.add_space(8.0);
                let h = ui.available_height();
                egui::Frame::new()
                    .fill(CODE_BG)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(10)
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.set_min_height(h - 4.0);
                        ui.set_width(ui.available_width());
                        egui::ScrollArea::vertical()
                            .id_salt("logs_scroll")
                            .auto_shrink([false, false])
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                if self.logs.server_lines.is_empty() {
                                    ui.label(
                                        RichText::new(
                                            "лог llama-server пуст — сервер ещё не запускался приложением",
                                        )
                                        .monospace()
                                        .size(12.0)
                                        .color(FAINT),
                                    );
                                }
                                for line in &self.logs.server_lines {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(line.as_str())
                                                .monospace()
                                                .size(12.0)
                                                .color(log_line_color(line)),
                                        )
                                        .wrap(),
                                    );
                                }
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("── события приложения ──")
                                        .monospace()
                                        .size(11.5)
                                        .color(FAINT),
                                );
                                for line in &self.logs.app_lines {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(line.as_str())
                                                .monospace()
                                                .size(12.0)
                                                .color(DIM),
                                        )
                                        .wrap(),
                                    );
                                }
                            });
                    });
            });
    }
}

// ------------------------------------------------------------ Примитивы

fn card<R>(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(12)
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).size(12.0).color(DIM).strong());
            ui.add_space(4.0);
            ui.spacing_mut().item_spacing.y = 6.0;
            add(ui)
        })
        .inner
}

fn kv(ui: &mut egui::Ui, key: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(key).size(12.5).color(DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(egui::Label::new(RichText::new(value).size(12.5).color(TEXT)).wrap());
        });
    });
}

/// Карточка со списком инструментов Леи и пояснениями (из tools::catalog).
fn card_tools(ui: &mut egui::Ui) {
    card(ui, "Инструменты Леи", |ui| {
        ui.label(
            RichText::new(
                "Файловые инструменты работают только внутри разрешённых папок \
                 (allowed_roots в config.toml). Относительные пути — от корня проекта. \
                 В контексте Лея видит только имена инструментов и подгружает гайд нужного \
                 через load_tool; после использования гайд удаляется из контекста.",
            )
            .size(11.5)
            .color(FAINT),
        );
        ui.add_space(4.0);
        for (name, about) in crate::tools::catalog() {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    RichText::new(name)
                        .monospace()
                        .size(12.5)
                        .strong()
                        .color(ACCENT),
                );
                ui.add(
                    egui::Label::new(RichText::new(about).size(12.0).color(DIM)).wrap(),
                );
            });
        }
    });
}

/// Горизонтальная полоска заполнения (0..=1) шириной во всю доступную область.
fn progress_bar(ui: &mut egui::Ui, frac: f32, color: Color32) {
    let frac = frac.clamp(0.0, 1.0);
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 10.0),
        egui::Sense::hover(),
    );
    ui.painter()
        .rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(0x23, 0x23, 0x2e));
    if frac > 0.0 {
        let fill = egui::Rect::from_min_size(
            rect.min,
            egui::vec2(rect.width() * frac, rect.height()),
        );
        ui.painter().rect_filled(fill, CornerRadius::same(5), color);
    }
}

/// Сегментированная полоска: несколько компонент в долях от общего объёма.
fn stacked_bar(ui: &mut egui::Ui, total: f32, segments: &[(i64, Color32)]) {
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 10.0),
        egui::Sense::hover(),
    );
    ui.painter()
        .rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(0x23, 0x23, 0x2e));
    let mut x = rect.min.x;
    for &(mib, color) in segments {
        let w = rect.width() * (mib.max(0) as f32 / total.max(1.0));
        if w > 0.0 && x < rect.max.x {
            let clamped = w.min(rect.max.x - x);
            let r = egui::Rect::from_min_size(
                egui::pos2(x, rect.min.y),
                egui::vec2(clamped, rect.height()),
            );
            ui.painter().rect_filled(r, CornerRadius::same(2), color);
            x += clamped;
        }
    }
}

fn b_row(ui: &mut egui::Ui, color: Color32, label: &str, mib: i64) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 4.0, color);
        ui.label(RichText::new(label).size(12.5).color(DIM));
    });
    ui.label(
        RichText::new(format!("{} МиБ", mib))
            .size(12.5)
            .color(TEXT)
            .monospace(),
    );
    ui.end_row();
}

fn pill(ui: &mut egui::Ui, color: Color32, text: &str) -> egui::Response {
    egui::Frame::new()
        .fill(Color32::from_rgb(0x1b, 0x1b, 0x24))
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(20)
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let (rect, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.5, color);
                ui.label(RichText::new(text).size(12.0).color(TEXT));
            });
        })
        .response
}

fn badge(ui: &mut egui::Ui, bg: Color32, fg: Color32, text: &str) {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(6)
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).color(fg).strong());
        });
}

fn btn(
    ui: &mut egui::Ui,
    text: &str,
    fill: Color32,
    fg: Color32,
    stroke: Stroke,
    enabled: bool,
) -> bool {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(text).size(13.0).strong().color(fg))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(8)
            .min_size(egui::vec2(0.0, 32.0)),
    )
    .clicked()
}

fn arrow_button(ui: &mut egui::Ui, arrow: &str) -> bool {
    ui.add(
        egui::Button::new(RichText::new(arrow).color(DIM).size(12.0))
            .frame(false)
            .min_size(egui::vec2(14.0, 14.0)),
    )
    .clicked()
}

fn empty_state(ui: &mut egui::Ui) {
    ui.add_space(140.0);
    ui.vertical_centered(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(56.0, 56.0), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 28.0, ACCENT_SOFT);
        ui.painter().circle_stroke(rect.center(), 28.0, Stroke::new(1.5, ACCENT));
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Л",
            FontId::new(26.0, FontFamily::Proportional),
            ACCENT,
        );
        ui.add_space(12.0);
        ui.label(RichText::new("Лея на связи").size(18.0).strong().color(TEXT));
        ui.add_space(2.0);
        ui.label(
            RichText::new("Напиши сообщение или попроси что-нибудь сделать с файлами в проекте.")
                .size(13.0)
                .color(DIM),
        );
    });
}

enum ChatAction {
    TogglePin(usize),
    BranchFrom(usize),
}

fn pin_preview(item: &ChatItem) -> String {
    let text = crate::chat_item_search_text(item);
    let one_line = text.replace(['\n', '\r'], " ");
    let t = one_line.trim();
    if t.is_empty() {
        "(пусто)".into()
    } else if t.chars().count() > 120 {
        format!("{}…", t.chars().take(120).collect::<String>())
    } else {
        t.to_string()
    }
}

fn draw_chat_item(
    ui: &mut egui::Ui,
    item: &mut ChatItem,
    idx: usize,
    pinned: bool,
    action: &mut Option<ChatAction>,
) {
    match item {
        ChatItem::User(text) => {
            ui.add_space(6.0);
            ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                let max_w = (ui.available_width() * 0.74).max(140.0);
                egui::Frame::new()
                    .fill(USER_BUBBLE)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(12)
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_max_width(max_w);
                        draw_markdown(ui, text, TEXT, 14.5);
                    });
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(if pinned { "★" } else { "☆" })
                                .size(12.0)
                                .color(if pinned { AMBER } else { FAINT }),
                        )
                        .frame(false)
                        .min_size(egui::vec2(18.0, 18.0)),
                    )
                    .on_hover_text("Закрепить / открепить сообщение")
                    .clicked()
                {
                    *action = Some(ChatAction::TogglePin(idx));
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("↳").size(12.0).color(FAINT))
                            .frame(false)
                            .min_size(egui::vec2(18.0, 18.0)),
                    )
                    .on_hover_text("Ответвить чат от этого сообщения")
                    .clicked()
                {
                    *action = Some(ChatAction::BranchFrom(idx));
                }
            });
            ui.add_space(6.0);
        }
        ChatItem::Queued(text) => {
            ui.add_space(6.0);
            ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                let max_w = (ui.available_width() * 0.74).max(140.0);
                // Один Label с двумя абзацами: иначе вложенный layout в bubble растягивается.
                let mut job = egui::text::LayoutJob::default();
                job.wrap.max_width = max_w;
                job.append(
                    text.as_str(),
                    0.0,
                    egui::TextFormat {
                        font_id: FontId::proportional(14.5),
                        color: DIM,
                        ..Default::default()
                    },
                );
                job.append(
                    "\nв очереди",
                    0.0,
                    egui::TextFormat {
                        font_id: FontId::proportional(11.0),
                        color: FAINT,
                        ..Default::default()
                    },
                );
                egui::Frame::new()
                    .fill(CARD)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(12)
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(job));
                    });
            });
            ui.add_space(6.0);
        }
        ChatItem::Assistant(turn) => {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 14.0, ACCENT_SOFT);
                ui.painter()
                    .circle_stroke(rect.center(), 14.0, Stroke::new(1.0, ACCENT));
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Л",
                    FontId::new(14.0, FontFamily::Proportional),
                    ACCENT,
                );
                ui.vertical(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = 6.0;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Лея").size(12.5).color(ACCENT).strong());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(if pinned { "★" } else { "☆" })
                                            .size(12.0)
                                            .color(if pinned { AMBER } else { FAINT }),
                                    )
                                    .frame(false)
                                    .min_size(egui::vec2(18.0, 18.0)),
                                )
                                .on_hover_text("Закрепить / открепить ответ")
                                .clicked()
                            {
                                *action = Some(ChatAction::TogglePin(idx));
                            }
                        });
                    });
                    for block in &mut turn.blocks {
                        draw_block(ui, block);
                    }
                });
            });
            ui.add_space(6.0);
        }
        ChatItem::System(text) => {
            ui.add_space(4.0);
            ui.vertical_centered(|ui| {
                ui.add(
                    egui::Label::new(RichText::new(text.as_str()).size(12.0).color(FAINT)).wrap(),
                );
            });
            ui.add_space(4.0);
        }
    }
}

fn draw_block(ui: &mut egui::Ui, block: &mut Block) {
    match block {
        Block::Text(text) => {
            draw_markdown(ui, text, TEXT, 14.5);
        }
        Block::Thought(t) => draw_thought(ui, t),
        Block::Tool(t) => draw_tool(ui, t),
    }
}

// --------------------------------------------------------- Markdown

#[derive(Clone, Copy, Default)]
struct MdStyle {
    bold: bool,
    italic: bool,
    underline: bool,
    strike: bool,
    code: bool,
    /// Служебный маркер разметки (в поле ввода показывается приглушённо).
    marker: bool,
}

fn md_font(size: f32, style: MdStyle) -> FontId {
    if style.code {
        FontId::monospace((size - 0.5).max(8.0))
    } else if style.bold && BOLD_FONT_READY.load(Ordering::Relaxed) {
        FontId::new(size, FontFamily::Name("lea_bold".into()))
    } else {
        FontId::proportional(size)
    }
}

/// Разбирает инлайн-markdown (*курсив*, **жирный**, `код`, __подчёркивание__,
/// ~~зачёркивание~~) в список фрагментов со стилями. Незакрытые маркеры
/// остаются как обычный текст — поэтому текст можно рендерить прямо во время печати.
fn parse_inline_into(s: &str, style: MdStyle, out: &mut Vec<(String, MdStyle)>) {
    const MARKERS: [(&str, u8); 7] = [
        ("***", 0),
        ("**", 1),
        ("__", 2),
        ("~~", 3),
        ("*", 4),
        ("_", 5),
        ("`", 6),
    ];
    let mut pos = 0usize;
    let mut buf = String::new();
    while pos < s.len() {
        let rest = &s[pos..];
        if let Some(after) = rest.strip_prefix('\\') {
            if let Some(ch) = after.chars().next() {
                buf.push(ch);
                pos += 1 + ch.len_utf8();
                continue;
            }
        }
        let mut matched = None;
        for (m, kind) in MARKERS {
            if rest.starts_with(m) {
                let after = &rest[m.len()..];
                if let Some(end_rel) = after.find(m) {
                    matched = Some((kind, &after[..end_rel], m.len() + end_rel + m.len()));
                    break;
                }
            }
        }
        if let Some((kind, inner, total)) = matched {
            if !buf.is_empty() {
                out.push((std::mem::take(&mut buf), style));
            }
            let mut inner_style = style;
            match kind {
                0 => {
                    inner_style.bold = true;
                    inner_style.italic = true;
                }
                1 => inner_style.bold = true,
                2 => inner_style.underline = true,
                3 => inner_style.strike = true,
                4 | 5 => inner_style.italic = true,
                6 => inner_style.code = true,
                _ => {}
            }
            if kind == 6 {
                out.push((inner.to_string(), inner_style));
            } else {
                parse_inline_into(inner, inner_style, out);
            }
            pos += total;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        buf.push(ch);
        pos += ch.len_utf8();
    }
    if !buf.is_empty() {
        out.push((buf, style));
    }
}

/// То же, что parse_inline_into, но сохраняет маркеры в тексте (нужно для
/// поля ввода: количество символов обязано совпадать с буфером TextEdit,
/// иначе поедет курсор). Маркеры получают стиль marker и рисуются приглушённо.
fn parse_inline_keep_markers(s: &str, style: MdStyle, out: &mut Vec<(String, MdStyle)>) {
    const MARKERS: [(&str, u8); 7] = [
        ("***", 0),
        ("**", 1),
        ("__", 2),
        ("~~", 3),
        ("*", 4),
        ("_", 5),
        ("`", 6),
    ];
    let marker_style = MdStyle { marker: true, ..Default::default() };
    let mut pos = 0usize;
    let mut buf = String::new();
    while pos < s.len() {
        let rest = &s[pos..];
        if rest.starts_with('\\') && rest.len() > 1 {
            let mut it = rest.chars();
            let bs = it.next().unwrap();
            if let Some(ch) = it.next() {
                buf.push(bs);
                buf.push(ch);
                pos += bs.len_utf8() + ch.len_utf8();
                continue;
            }
        }
        let mut matched = None;
        for (m, kind) in MARKERS {
            if rest.starts_with(m) {
                let after = &rest[m.len()..];
                if let Some(end_rel) = after.find(m) {
                    matched = Some((m, kind, &after[..end_rel], m.len() + end_rel + m.len()));
                    break;
                }
            }
        }
        if let Some((m, kind, inner, total)) = matched {
            if !buf.is_empty() {
                out.push((std::mem::take(&mut buf), style));
            }
            out.push((m.to_string(), marker_style));
            let mut inner_style = style;
            match kind {
                0 => {
                    inner_style.bold = true;
                    inner_style.italic = true;
                }
                1 => inner_style.bold = true,
                2 => inner_style.underline = true,
                3 => inner_style.strike = true,
                4 | 5 => inner_style.italic = true,
                6 => inner_style.code = true,
                _ => {}
            }
            if kind == 6 {
                out.push((inner.to_string(), inner_style));
            } else {
                parse_inline_keep_markers(inner, inner_style, out);
            }
            out.push((m.to_string(), marker_style));
            pos += total;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        buf.push(ch);
        pos += ch.len_utf8();
    }
    if !buf.is_empty() {
        out.push((buf, style));
    }
}

/// LayoutJob для поля ввода: живое оформление markdown прямо во время печати,
/// с сохранением всех символов (маркеры остаются приглушёнными).
fn markdown_composer_job(
    text: &str,
    base_color: Color32,
    size: f32,
    max_width: f32,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = max_width.max(60.0);
    let mut spans: Vec<(String, MdStyle)> = Vec::new();
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            spans.push(("\n".to_string(), MdStyle::default()));
        }
        parse_inline_keep_markers(line, MdStyle::default(), &mut spans);
    }
    for (txt, st) in spans {
        if st.marker {
            job.append(
                &txt,
                0.0,
                egui::TextFormat {
                    font_id: FontId::proportional(size),
                    color: FAINT,
                    ..Default::default()
                },
            );
            continue;
        }
        let color = if st.code {
            Color32::from_rgb(0xf2, 0xc4, 0x8a)
        } else if st.bold {
            Color32::WHITE
        } else {
            base_color
        };
        let mut fmt = egui::TextFormat {
            font_id: md_font(size, st),
            color,
            italics: st.italic,
            ..Default::default()
        };
        if st.code {
            fmt.background = CODE_BG;
        }
        if st.underline {
            fmt.underline = Stroke::new(1.0, color);
        }
        if st.strike {
            fmt.strikethrough = Stroke::new(1.0, color);
        }
        job.append(&txt, 0.0, fmt);
    }
    job
}

fn markdown_job(
    text: &str,
    base_color: Color32,
    size: f32,
    base_style: MdStyle,
    max_width: f32,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = max_width.max(60.0);
    let mut spans = Vec::new();
    parse_inline_into(text, base_style, &mut spans);
    for (txt, st) in spans {
        let color = if st.code {
            Color32::from_rgb(0xf2, 0xc4, 0x8a)
        } else if st.bold {
            Color32::WHITE
        } else {
            base_color
        };
        let mut fmt = egui::TextFormat {
            font_id: md_font(size, st),
            color,
            italics: st.italic,
            ..Default::default()
        };
        if st.code {
            fmt.background = CODE_BG;
        }
        if st.underline {
            fmt.underline = Stroke::new(1.0, color);
        }
        if st.strike {
            fmt.strikethrough = Stroke::new(1.0, color);
        }
        job.append(&txt, 0.0, fmt);
    }
    job
}

/// Рисует markdown-текст сообщения (инлайн-стили, списки, цитаты, заголовки,
/// блоки кода). Вызывается каждый кадр, поэтому во время стриминга разметка
/// оформляется вживую, как только закрывается маркер.
fn draw_markdown(ui: &mut egui::Ui, text: &str, base_color: Color32, size: f32) {
    let max_width = ui.available_width().max(80.0);
    let lines: Vec<&str> = text.split('\n').collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();

        // Блок кода ```...``` (в том числе незакрытый во время печати).
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.trim().to_string();
            let mut code_lines: Vec<&str> = Vec::new();
            i += 1;
            while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                code_lines.push(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            let code = code_lines.join("\n");
            egui::Frame::new()
                .fill(CODE_BG)
                .stroke(Stroke::new(1.0, BORDER))
                .corner_radius(6)
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if !lang.is_empty() {
                        ui.label(RichText::new(lang).size(10.0).color(FAINT).monospace());
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(code)
                                .monospace()
                                .size(12.0)
                                .color(Color32::from_rgb(0xd0, 0xd0, 0xdc)),
                        )
                        .wrap(),
                    );
                });
            continue;
        }
        if trimmed.is_empty() {
            ui.add_space(4.0);
            i += 1;
            continue;
        }
        if trimmed == "---" || trimmed == "***" || trimmed == "___" {
            ui.add_space(2.0);
            ui.separator();
            i += 1;
            continue;
        }

        // Заголовки #..######
        let mut heading_level = 0usize;
        let mut content = line;
        for (prefix, lvl) in [
            ("###### ", 6),
            ("##### ", 5),
            ("#### ", 4),
            ("### ", 3),
            ("## ", 2),
            ("# ", 1),
        ] {
            if let Some(r) = trimmed.strip_prefix(prefix) {
                heading_level = lvl;
                content = r;
                break;
            }
        }
        if heading_level > 0 {
            let hsize = match heading_level {
                1 => size + 4.0,
                2 => size + 2.5,
                3 => size + 1.2,
                _ => size + 0.4,
            };
            let job = markdown_job(
                content,
                Color32::WHITE,
                hsize,
                MdStyle { bold: true, ..Default::default() },
                max_width,
            );
            ui.add(egui::Label::new(job));
            i += 1;
            continue;
        }

        // Цитаты > ...
        if let Some(rest) = trimmed.strip_prefix("> ") {
            egui::Frame::new()
                .fill(Color32::from_rgb(0x13, 0x13, 0x1a))
                .inner_margin(Margin { left: 10, right: 6, top: 2, bottom: 2 })
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let job = markdown_job(
                        rest,
                        DIM,
                        size,
                        MdStyle::default(),
                        (max_width - 22.0).max(60.0),
                    );
                    ui.add(egui::Label::new(job));
                });
            i += 1;
            continue;
        }

        // Маркированный список
        let bullet_rest = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "));
        if let Some(rest) = bullet_rest {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(RichText::new("•").color(ACCENT).size(size));
                let job = markdown_job(
                    rest,
                    base_color,
                    size,
                    MdStyle::default(),
                    (max_width - 24.0).max(60.0),
                );
                ui.add(egui::Label::new(job));
            });
            i += 1;
            continue;
        }

        // Нумерованный список
        let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            let rest = &trimmed[digits.len()..];
            if let Some(r) = rest
                .strip_prefix(". ")
                .or_else(|| rest.strip_prefix(") "))
            {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(RichText::new(format!("{}.", digits)).color(DIM).size(size));
                    let job = markdown_job(
                        r,
                        base_color,
                        size,
                        MdStyle::default(),
                        (max_width - 28.0).max(60.0),
                    );
                    ui.add(egui::Label::new(job));
                });
                i += 1;
                continue;
            }
        }

        // Обычная строка
        let job = markdown_job(line.trim_end(), base_color, size, MdStyle::default(), max_width);
        ui.add(egui::Label::new(job));
        i += 1;
    }
}

fn timeline_frame(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(8)
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 4.0;
            add(ui);
        });
}

fn draw_thought(ui: &mut egui::Ui, t: &mut ThoughtBlock) {
    timeline_frame(ui, |ui| {
        ui.horizontal(|ui| {
            if arrow_button(ui, if t.open { "▾" } else { "▸" }) {
                t.open = !t.open;
            }
            let label = ui.add(
                egui::Label::new(
                    RichText::new("Мысль")
                        .color(if t.active { ACCENT } else { DIM })
                        .size(13.0),
                )
                .sense(egui::Sense::click()),
            );
            if label.clicked() {
                t.open = !t.open;
            }
            if t.active {
                ui.label(RichText::new("· думает").size(12.0).color(FAINT));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if t.active {
                    ui.add(egui::Spinner::new().size(12.0));
                } else {
                    ui.label(
                        RichText::new(fmt_secs(t.secs))
                            .size(12.0)
                            .color(FAINT)
                            .monospace(),
                    );
                }
            });
        });
        if t.open {
            detail_box(ui, ("thought_detail", t.uid), |ui| {
                let text = if t.text.is_empty() { "…" } else { t.text.as_str() };
                ui.add(egui::Label::new(RichText::new(text).color(DIM).size(12.5)).wrap());
            });
        }
    });
}

fn draw_tool(ui: &mut egui::Ui, t: &mut ToolBlock) {
    timeline_frame(ui, |ui| {
        ui.horizontal(|ui| {
            if arrow_button(ui, if t.open { "▾" } else { "▸" }) {
                t.open = !t.open;
            }
            ui.label(RichText::new("⚙").color(DIM).size(13.0));
            let name = ui.add(
                egui::Label::new(RichText::new(t.name.as_str()).color(TEXT).monospace().size(12.5))
                    .sense(egui::Sense::click()),
            );
            if name.clicked() {
                t.open = !t.open;
            }
            if !t.args.is_empty() {
                let preview = crate::trim(&t.args, 48);
                ui.label(
                    RichText::new(format!("({})", preview))
                        .color(FAINT)
                        .monospace()
                        .size(12.0),
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if t.running {
                    ui.add(egui::Spinner::new().size(12.0));
                    badge(ui, AMBER_SOFT, AMBER, "выполняется");
                } else {
                    let (bg, fg, label) = if t.ok {
                        (GREEN_SOFT, GREEN, "готово".to_string())
                    } else if let Some(c) = t.exit_code {
                        (RED_SOFT, RED, format!("Код выхода {}", c))
                    } else {
                        (RED_SOFT, RED, "ошибка".to_string())
                    };
                    badge(ui, bg, fg, &label);
                    ui.label(
                        RichText::new(fmt_secs(t.secs))
                            .size(12.0)
                            .color(FAINT)
                            .monospace(),
                    );
                }
            });
        });
        if t.open {
            detail_box(ui, ("tool_detail", t.uid), |ui| {
                if !t.args.is_empty() {
                    ui.label(RichText::new("аргументы").size(11.0).color(FAINT));
                    ui.add(
                        egui::Label::new(
                            RichText::new(t.args.as_str())
                                .monospace()
                                .size(12.0)
                                .color(DIM),
                        )
                        .wrap(),
                    );
                }
                if !t.output.is_empty() {
                    ui.add_space(4.0);
                    ui.label(RichText::new("результат").size(11.0).color(FAINT));
                    let color = if t.ok {
                        TEXT
                    } else {
                        Color32::from_rgb(0xff, 0x9a, 0x9a)
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(t.output.as_str())
                                .monospace()
                                .size(12.0)
                                .color(color),
                        )
                        .wrap(),
                    );
                }
            });
        }
    });
}

/// Вложенный блок деталей со своим уникальным id и ограничением высоты.
fn detail_box(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    add: impl FnOnce(&mut egui::Ui),
) {
    egui::Frame::new()
        .fill(CODE_BG)
        .corner_radius(6)
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical()
                .id_salt(id_salt)
                .max_height(220.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    add(ui);
                });
        });
}

fn fmt_secs(secs: f32) -> String {
    if secs < 1.0 {
        format!("{:.1} с", secs.max(0.0))
    } else {
        format!("{:.0} с", secs)
    }
}

fn gib(mib: u64) -> String {
    format!("{:.1} ГБ", mib as f64 / 1024.0)
}

fn log_line_color(line: &str) -> Color32 {
    let lower = line.to_ascii_lowercase();
    if line.starts_with("=== lea-app") {
        ACCENT
    } else if lower.contains("error") || lower.contains("err ") || lower.contains("failed") {
        Color32::from_rgb(0xe0, 0x80, 0x80)
    } else if lower.contains("warn") {
        Color32::from_rgb(0xd8, 0xb0, 0x60)
    } else {
        Color32::from_rgb(0xb4, 0xb4, 0xc4)
    }
}
