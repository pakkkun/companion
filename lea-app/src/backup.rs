// Резервные копии чатов и памяти при запуске приложения.
// Копируем только личные JSON-данные (chats/*.json, chats/plans/*.json, memory/*.json)
// в backups/<timestamp>/ и оставляем последние N копий.

use std::fs;
use std::path::{Path, PathBuf};

pub fn run_backups(chats_dir: &Path, memory_dir: &Path, backups_dir: &Path, keep: usize) {
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
    let dest = backups_dir.join(&stamp);
    let mut copied = 0usize;

    copied += copy_matching(chats_dir, &dest.join("chats"), true);
    copied += copy_matching(&chats_dir.join("plans"), &dest.join("chats/plans"), false);
    copied += copy_matching(memory_dir, &dest.join("memory"), false);

    // Пустую копию (нечего сохранять) не оставляем.
    if copied == 0 {
        let _ = fs::remove_dir(&dest);
        let _ = fs::remove_dir_all(&dest);
        return;
    }

    // Чистим старые копии, оставляя keep самых свежих (имена сортируются по времени).
    let Ok(rd) = fs::read_dir(backups_dir) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    let keep = keep.max(1);
    if dirs.len() > keep {
        for old in &dirs[..dirs.len() - keep] {
            let _ = fs::remove_dir_all(old);
        }
    }
}

fn copy_matching(src: &Path, dst: &Path, top_level_only: bool) -> usize {
    let Ok(rd) = fs::read_dir(src) else {
        return 0;
    };
    let mut copied = 0usize;
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() {
            if top_level_only {
                // chats/exports и прочие подпапки не бэкапим здесь.
                continue;
            }
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if fs::create_dir_all(dst).is_err() {
            return copied;
        }
        if let Some(name) = path.file_name() {
            if fs::copy(&path, dst.join(name)).is_ok() {
                copied += 1;
            }
        }
    }
    copied
}
