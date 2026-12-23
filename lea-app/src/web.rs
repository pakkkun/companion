// Простые веб-инструменты без внешних зависимостей: загрузка страницы с
// очисткой HTML и поиск через HTML-версию DuckDuckGo.

use std::time::Duration;

const UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36";

pub async fn fetch_page(client: &reqwest::Client, url: &str, max_chars: usize) -> Result<String, String> {
    let url = url.trim();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("нужен http:// или https:// адрес".into());
    }
    let resp = client
        .get(url)
        .header(reqwest::header::USER_AGENT, UA)
        .header(reqwest::header::ACCEPT, "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5")
        .header(reqwest::header::ACCEPT_LANGUAGE, "ru,en;q=0.7")
        .timeout(Duration::from_secs(25))
        .send()
        .await
        .map_err(|e| format!("не удалось загрузить {}: {}", url, e))?;
    let status = resp.status();
    let final_url = resp.url().to_string();
    let body = resp.text().await.map_err(|e| format!("ошибка чтения ответа: {}", e))?;
    if !status.is_success() {
        return Err(format!("сервер вернул {} для {}", status, url));
    }
    let title = extract_title(&body);
    let text = strip_html(&body);
    let mut out = String::new();
    if let Some(t) = &title {
        out.push_str(&format!("Заголовок: {}\n", t));
    }
    out.push_str(&format!("URL: {}\n\n", final_url));
    out.push_str(&text);
    let total = out.chars().count();
    if total > max_chars {
        let head: String = out.chars().take(max_chars).collect();
        out = format!("{}\n\n…[обрезано: всего {} символов]", head, total);
    }
    Ok(out)
}

pub async fn search_ddg(client: &reqwest::Client, query: &str, limit: usize) -> Result<String, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("пустой запрос".into());
    }
    let url = format!("https://html.duckduckgo.com/html/?q={}", percent_encode(q));
    let resp = client
        .get(&url)
        .header(reqwest::header::USER_AGENT, UA)
        .header(reqwest::header::ACCEPT_LANGUAGE, "ru,en;q=0.7")
        .timeout(Duration::from_secs(25))
        .send()
        .await
        .map_err(|e| format!("поиск не удался: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("DuckDuckGo вернул {}", resp.status()));
    }
    let html = resp.text().await.map_err(|e| format!("ошибка чтения: {}", e))?;
    let mut results: Vec<String> = Vec::new();
    let mut rest = html.as_str();
    while results.len() < limit {
        let Some(pos) = rest.find("class=\"result__a\"") else {
            break;
        };
        rest = &rest[pos + "class=\"result__a\"".len()..];
        // href="..."
        let Some(hpos) = rest.find("href=\"") else { break };
        rest = &rest[hpos + 6..];
        let Some(hend) = rest.find('"') else { break };
        let href_raw = &rest[..hend];
        rest = &rest[hend..];
        let Some(gt) = rest.find('>') else { break };
        rest = &rest[gt + 1..];
        let Some(close) = rest.find("</a>") else { break };
        let title = html_unescape(&strip_tags(&rest[..close]));
        rest = &rest[close + 4..];
        let snippet = if let Some(sp) = rest.find("class=\"result__snippet\"") {
            let after = &rest[sp..];
            if let (Some(a), Some(b)) = (after.find('>'), after.find("</a>")) {
                if b > a {
                    Some(html_unescape(&strip_tags(&after[a + 1..b])))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let url = decode_ddg_link(href_raw);
        if !title.trim().is_empty() && !url.is_empty() {
            let mut item = format!("{}. {}\n   {}", results.len() + 1, title.trim(), url);
            if let Some(s) = snippet {
                let s: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
                if !s.is_empty() {
                    item.push_str(&format!("\n   {}", s.chars().take(240).collect::<String>()));
                }
            }
            results.push(item);
        }
    }
    if results.is_empty() {
        Ok(format!("DuckDuckGo: ничего не найдено по запросу «{}»", q))
    } else {
        Ok(results.join("\n\n"))
    }
}

fn decode_ddg_link(href: &str) -> String {
    let href = html_unescape(href);
    if let Some(pos) = href.find("uddg=") {
        let rest = &href[pos + 5..];
        let end = rest.find('&').unwrap_or(rest.len());
        return percent_decode(&rest[..end]);
    }
    if href.starts_with("//") {
        return format!("https:{}", href);
    }
    href
}

fn extract_title(html: &str) -> Option<String> {
    let lower = html.to_lowercase();
    let start = lower.find("<title")?;
    let gt = lower[start..].find('>')? + start + 1;
    let end = lower[gt..].find("</title>")? + gt;
    let title = html_unescape(&strip_tags(&html[gt..end]));
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    if title.is_empty() {
        None
    } else {
        Some(title)
    }
}

fn strip_html(html: &str) -> String {
    let mut cleaned = String::with_capacity(html.len());
    let lower = html.to_lowercase();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if lower[i..].starts_with("<script") || lower[i..].starts_with("<style") {
            let tag = if lower[i..].starts_with("<script") { "</script>" } else { "</style>" };
            if let Some(end) = lower[i..].find(tag) {
                i += end + tag.len();
                continue;
            }
        }
        if bytes[i] == b'<' {
            if let Some(end) = html[i..].find('>') {
                // Блочные теги превращаем в пробел/перевод строки, остальные — в пробел.
                let tag = &lower[i..i + end + 1];
                if tag.starts_with("<br") || tag.starts_with("</p") || tag.starts_with("</div") || tag.starts_with("</li") || tag.starts_with("</h") {
                    cleaned.push('\n');
                } else {
                    cleaned.push(' ');
                }
                i += end + 1;
                continue;
            }
        }
        let ch = html[i..].chars().next().unwrap();
        cleaned.push(ch);
        i += ch.len_utf8();
    }
    let cleaned = html_unescape(&cleaned);
    let mut out = String::new();
    let mut blank = 0usize;
    for line in cleaned.lines() {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        let line = line.trim();
        if line.is_empty() {
            blank += 1;
            if blank <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank = 0;
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(line);
        }
    }
    out.trim().to_string()
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn html_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let Some(semi) = after.find(';').filter(|&i| i <= 10) else {
            out.push('&');
            rest = &after[1..];
            continue;
        };
        let entity = &after[1..semi];
        let replacement = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                u32::from_str_radix(&entity[2..], 16).ok().and_then(char::from_u32)
            }
            _ if entity.starts_with('#') => {
                entity[1..].parse::<u32>().ok().and_then(char::from_u32)
            }
            _ => None,
        };
        if let Some(ch) = replacement {
            out.push(ch);
        } else {
            out.push_str(&after[..=semi]);
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    out
}

fn percent_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_tags_and_entities() {
        let html = "<html><head><title>Тест &amp; Дом</title><style>p{}</style></head><body><p>Привет&nbsp;<b>мир</b></p><script>x()</script></body></html>";
        assert_eq!(extract_title(html).as_deref(), Some("Тест & Дом"));
        let text = strip_html(html);
        assert!(text.contains("Привет мир"));
        assert!(!text.contains("x()"));
        assert!(!text.contains("<b>"));
    }

    #[test]
    fn percent_roundtrip() {
        let enc = percent_encode("привет мир");
        assert_eq!(percent_decode(&enc), "привет мир");
    }
}
