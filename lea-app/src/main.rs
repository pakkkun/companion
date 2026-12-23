// Minimal GUI smoke test: does eframe/egui build AND run on this machine?
// eframe 0.38 API: App::ui(&mut self, ui: &mut egui::Ui, frame); panels via Panel::*/CentralPanel::show(ui, ..).
// Full app (config/server/provider/agent/tools) is layered on after this is green.

use eframe::egui;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([820.0, 600.0])
            .with_title("Лея"),
        ..Default::default()
    };
    eframe::run_native(
        "lea-app",
        options,
        Box::new(|_cc| Ok(Box::new(SmokeApp::default()))),
    )
}

#[derive(Default)]
struct SmokeApp {
    name: String,
    counter: i32,
}

impl eframe::App for SmokeApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("top").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Лея — smoke test GUI");
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.label("Если это окно открылось и кнопки нажимаются — egui работает на GNU-тулчейне.");
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label("Имя:");
                ui.text_edit_singleline(&mut self.name);
            });
            ui.horizontal(|ui| {
                if ui.button("Кликнуть").clicked() {
                    self.counter += 1;
                }
                ui.label(format!("счётчик: {}", self.counter));
            });
        });
    }
}
