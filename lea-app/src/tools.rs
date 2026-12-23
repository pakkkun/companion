// Реестр инструментов агента. Стартовый набор — безопасный и полезный:
// get_time, read_file, list_dir. Все файловые операции ограничены
// корнями песочницы из config.allowed_roots (защита машины).
//
// Каждый инструмент: JSON-схема для OpenAI tools + функция исполнения.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

pub struct ToolRegistry {
    roots: Vec<PathBuf>,
    /// База для относительных путей: корень репозитория, а не cwd процесса.
    base: PathBuf,
}

/// Результат вызова инструмента: текст для модели (+ признак ошибки).
pub struct ToolOutput {
    pub text: String,
    pub is_error: bool,
    /// Код выхода, если инструмент его вернул (для бейджа в таймлайне).
    pub exit_code: Option<i32>,
}

impl ToolRegistry {
    pub fn new(roots: &[PathBuf]) -> Self {
        Self {
            roots: roots.to_vec(),
            base: crate::config::repo_root(),
        }
    }

    /// Схемы инструментов в формате OpenAI `tools`.
    pub fn schemas(&self) -> Vec<Value> {
        vec![
            json!({
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Текущие дата и время на машине пользователя (локальный часовой пояс).",
                    "parameters": { "type": "object", "properties": {} }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Прочитать текстовый файл по абсолютному или относительному пути. Доступ только внутри разрешённых папок.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Путь к файлу" }
                        },
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "Список файлов и папок в каталоге. Доступ только внутри разрешённых папок.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Путь к каталогу" }
                        },
                        "required": ["path"]
                    }
                }
            }),
        ]
    }

    /// Выполнить инструмент по имени и аргументам (JSON).
    pub fn execute(&self, name: &str, args: &Value) -> ToolOutput {
        match name {
            "get_time" => self.get_time(),
            "read_file" => self.read_file(args),
            "list_dir" => self.list_dir(args),
            other => ToolOutput {
                text: format!("инструмент '{}' не найден", other),
                is_error: true,
                exit_code: None,
            },
        }
    }

    fn get_time(&self) -> ToolOutput {
        let now = chrono::Local::now();
        // День недели включаем явно: модель иначе путает даты (известный каприз).
        ToolOutput {
            text: now.format("%Y-%m-%d %H:%M:%S %A %Z").to_string(),
            is_error: false, exit_code: None,
        }
    }

    fn read_file(&self, args: &Value) -> ToolOutput {
        let Some(path) = args.get("path").and_then(Value::as_str) else {
            return err("аргумент 'path' обязателен");
        };
        let resolved = match self.resolve(Path::new(path)) {
            Ok(p) => p,
            Err(e) => return err(&e),
        };
        match std::fs::read_to_string(&resolved) {
            Ok(text) => {
                // Обрезаем gigantic файлы, чтобы не раздуть контекст.
                const MAX_CHARS: usize = 20_000;
                if text.chars().count() > MAX_CHARS {
                    let head: String = text.chars().take(MAX_CHARS).collect();
                    ToolOutput {
                        text: format!("{}…\n[обрезано: файл больше {} символов]", head, MAX_CHARS),
                        is_error: false, exit_code: None,
                    }
                } else {
                    ToolOutput { text, is_error: false, exit_code: None }
                }
            }
            Err(e) => err(&format!("не удалось прочитать {}: {}", resolved.display(), e)),
        }
    }

    fn list_dir(&self, args: &Value) -> ToolOutput {
        let Some(path) = args.get("path").and_then(Value::as_str) else {
            return err("аргумент 'path' обязателен");
        };
        let resolved = match self.resolve(Path::new(path)) {
            Ok(p) => p,
            Err(e) => return err(&e),
        };
        match std::fs::read_dir(&resolved) {
            Ok(rd) => {
                let mut lines: Vec<String> = rd
                    .filter_map(|e| e.ok())
                    .map(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        if e.path().is_dir() {
                            format!("{}/", name)
                        } else {
                            name
                        }
                    })
                    .collect();
                lines.sort();
                if lines.is_empty() {
                    ToolOutput { text: "(пусто)".into(), is_error: false, exit_code: None }
                } else {
                    ToolOutput { text: lines.join("\n"), is_error: false, exit_code: None }
                }
            }
            Err(e) => err(&format!("не удалось открыть {}: {}", resolved.display(), e)),
        }
    }

    /// Разрешает путь и проверяет, что он внутри одного из корней песочницы.
    fn resolve(&self, path: &Path) -> Result<PathBuf, String> {
        if self.roots.is_empty() {
            return Err("песочница не настроена (allowed_roots пуст)".into());
        }
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.base.join(path)
        };
        // canonicalize требует существования; для read_file/list_dir это нормально.
        let canonical = absolute
            .canonicalize()
            .map_err(|e| format!("путь не разрешается (существует?): {}", e))?;
        let inside = self.roots.iter().any(|root| {
            root.canonicalize()
                .map(|r| canonical.starts_with(r))
                .unwrap_or(false)
        });
        if inside {
            Ok(canonical)
        } else {
            Err(format!(
                "доступ запрещён: {} вне разрешённых папок",
                canonical.display()
            ))
        }
    }
}

fn err(msg: &str) -> ToolOutput {
    ToolOutput { text: msg.to_string(), is_error: true, exit_code: None }
}
