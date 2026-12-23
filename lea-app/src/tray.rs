// Иконка в системном трее: «Открыть Лею» / «Закрыть полностью».
// Закрытие окна крестиком сворачивает приложение в трей (см. LeaApp::ui),
// полностью выходит только пункт меню «Закрыть полностью».

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use eframe::egui;

use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem};
use tray_icon::{Icon, MouseButton, TrayIcon, TrayIconBuilder, TrayIconEvent};

const MENU_SHOW: &str = "lea.show";
const MENU_NEW_CHAT: &str = "lea.new_chat";
const MENU_QUIT: &str = "lea.quit";

static SHOW_REQUESTED: AtomicBool = AtomicBool::new(false);
static NEW_CHAT_REQUESTED: AtomicBool = AtomicBool::new(false);
static QUIT_REQUESTED: AtomicBool = AtomicBool::new(false);
static CONTEXT: OnceLock<egui::Context> = OnceLock::new();

/// Запоминает egui-контекст, чтобы обработчики трея могли разбудить UI-поток.
pub fn attach_ctx(ctx: egui::Context) {
    let _ = CONTEXT.set(ctx);
}

fn nudge_ui() {
    if let Some(ctx) = CONTEXT.get() {
        ctx.request_repaint();
    }
}

/// Было ли запрошено показать окно из трея (флаг сбрасывается).
pub fn take_show_request() -> bool {
    SHOW_REQUESTED.swap(false, Ordering::SeqCst)
}

/// Было ли запрошено начать новый чат из трея (флаг сбрасывается).
pub fn take_new_chat_request() -> bool {
    NEW_CHAT_REQUESTED.swap(false, Ordering::SeqCst)
}

/// Было ли запрошено полностью закрыть приложение (флаг сбрасывается).
pub fn take_quit_request() -> bool {
    QUIT_REQUESTED.swap(false, Ordering::SeqCst)
}

/// Создаёт иконку в трее с контекстным меню. Держать возвращённый TrayIcon живым.
pub fn build_tray() -> anyhow::Result<TrayIcon> {
    let rgba = include_bytes!("../assets/icon_64.rgba").to_vec();
    let icon = Icon::from_rgba(rgba, 64, 64)
        .map_err(|e| anyhow::anyhow!("иконка трея: {:?}", e))?;

    let show = MenuItem::with_id(MenuId::new(MENU_SHOW), "Открыть Лею", true, None::<tray_icon::menu::accelerator::Accelerator>);
    let new_chat = MenuItem::with_id(MenuId::new(MENU_NEW_CHAT), "Новый чат", true, None::<tray_icon::menu::accelerator::Accelerator>);
    let quit = MenuItem::with_id(MenuId::new(MENU_QUIT), "Закрыть полностью", true, None::<tray_icon::menu::accelerator::Accelerator>);
    let menu = Menu::with_items(&[&show, &new_chat, &quit])?;

    MenuEvent::set_event_handler(Some(Arc::new(|event: MenuEvent| match event.id().0.as_str() {
        MENU_SHOW => {
            SHOW_REQUESTED.store(true, Ordering::SeqCst);
            nudge_ui();
        }
        MENU_NEW_CHAT => {
            NEW_CHAT_REQUESTED.store(true, Ordering::SeqCst);
            nudge_ui();
        }
        MENU_QUIT => {
            QUIT_REQUESTED.store(true, Ordering::SeqCst);
            nudge_ui();
        }
        _ => {}
    })));

    // Левый клик по иконке — показать окно (меню только по правому клику).
    TrayIconEvent::set_event_handler(Some(|event: TrayIconEvent| {
        if let TrayIconEvent::Click { button: MouseButton::Left, button_state: tray_icon::MouseButtonState::Up, .. } = event {
            SHOW_REQUESTED.store(true, Ordering::SeqCst);
            nudge_ui();
        }
    }));

    let tray = TrayIconBuilder::new()
        .with_icon(icon)
        .with_tooltip("Лея")
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(false)
        .with_menu_on_right_click(true)
        .build()?;
    Ok(tray)
}
