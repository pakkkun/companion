// Загрузка персоны: тело lea.md без YAML-frontmatter.
// Файл лежит вне репозитория (личные данные), путь задаётся в config.toml.

use std::path::Path;

/// Читает файл персоны и возвращает тело без frontmatter-блока `--- ... ---`.
pub fn load(path: &Path) -> anyhow::Result<String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("не удалось прочитать персону {}: {}", path.display(), e))?;
    let body = strip_frontmatter(&raw);
    if body.trim().is_empty() {
        anyhow::bail!("персона пуста: {}", path.display());
    }
    Ok(body.trim().to_string())
}

fn strip_frontmatter(s: &str) -> String {
    let mut lines = s.lines();
    if lines.next().map(str::trim) != Some("---") {
        return s.to_string();
    }
    // Ищем закрывающий `---`; всё после него — тело персоны.
    let mut idx = 1;
    let mut body_start = None;
    for line in s.lines().skip(1) {
        if line.trim() == "---" {
            body_start = Some(idx + 1);
            break;
        }
        idx += 1;
    }
    match body_start {
        Some(i) => s.lines().skip(i).collect::<Vec<_>>().join("\n"),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::strip_frontmatter;

    #[test]
    fn strips_frontmatter() {
        let src = "---\nmode: primary\nmodel: x\n---\nПривет, я Лея.\nВторая строка.\n";
        assert_eq!(strip_frontmatter(src), "Привет, я Лея.\nВторая строка.");
    }

    #[test]
    fn no_frontmatter_passthrough() {
        let src = "Просто текст.\n";
        assert_eq!(strip_frontmatter(src), "Просто текст.\n");
    }

    #[test]
    fn unterminated_frontmatter_passthrough() {
        let src = "---\nmode: x\n";
        assert_eq!(strip_frontmatter(src), "---\nmode: x\n");
    }
}
