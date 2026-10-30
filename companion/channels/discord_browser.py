"""Discord через настоящий браузер, а не через API.

Почему так: Discord хорошо отличает запросы от аккаунта, которые идут не из
браузера, и закрывает отправку («private messages restricted», капча). Настоящий
веб-клиент с настоящим отпечатком — это ровно то, чем Discord не возмущается.

Окно браузера **видимое**. Если Discord потребует капчу, её решает человек, а не
код: обходить проверки автоматизации не нужно — достаточно один раз подтвердить
аккаунт в обычном окне. Ни пароля, ни кодов двухфакторной аутентификации сервис
не знает и не хранит: вход делает человек.

Профиль браузера — отдельный каталог в data/, поэтому сессия переживает
перезапуск сервиса, а аккаунт не смешивается с личными вкладками.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

APP_URL = "https://discord.com/app"
CHAT_URL = "https://discord.com/channels/@me/{channel_id}"
GUILD_URL = "https://discord.com/channels/{guild_id}/{channel_id}"
# Сервер без канала: Discord сам откроет первый канал, а список каналов
# в боковой полосе станет виден.
GUILD_HOME_URL = "https://discord.com/channels/{guild_id}"
COMPOSER = (
    "div[contenteditable='true'][role='textbox'], "
    "div[contenteditable='true'][aria-label='Message'], "
    "form div[contenteditable='true']"
)
MESSAGE_ITEM = "[data-list-item-id]"
CHANNEL_ITEM = '[data-list-item-id^="channels___"]'
MESSAGE_LIST = '[data-list-item-id^="chat-messages___chat-messages-"]'
CAPTCHA_FRAME = "iframe[src*='hcaptcha'], iframe[title*='captcha' i]"
# Панель «Друзья» в боковой полосе личных сообщений: у каждой строки есть
# id пользователя (people___<id>), а имя и статус лежат текстом рядом.
FRIENDS_URL = "https://discord.com/channels/@me"
FRIENDS_ITEM = '[data-list-item-id^="people___"]'
FRIENDS_NAV = '[data-list-item-id$="___friends"]'
# Личные переписки в боковой полосе: у каждой свой id беседы.
DMS_ITEM = '[data-list-item-id^="private-channels-uid_"]'

# Кнопка вложения в поле ввода. Discord подписывает её по-английски и
# по-русски, и названия меняются от версии к версии — поэтому ищем по
# нескольким словам сразу.
ATTACH_LABELS = (
    "attach a file",
    "upload a file",
    "attach file",
    "прикрепить файл",
    "загрузить файл",
    "добавить файл",
    "attach",
    "upload",
)
# Скрипт: найти кнопку вложения в поле ввода и нажать её.
ATTACH_CLICK_JS = """
(labels) => {
    const wanted = labels.map((s) => s.toLowerCase());
    const scope = document.querySelector('form') || document;
    const nodes = [...scope.querySelectorAll('button, [role="button"]')];
    for (const node of nodes) {
        const label = (node.getAttribute('aria-label') || node.getAttribute('title') || '').toLowerCase();
        if (!label) continue;
        if (wanted.some((w) => label.includes(w))) {
            node.click();
            return label;
        }
    }
    return '';
}
"""
# Скрипт: нажать пункт меню с файлом (кнопка «+» сперва открывает меню).
ATTACH_MENU_JS = """
(labels) => {
    const wanted = labels.map((s) => s.toLowerCase());
    const items = [...document.querySelectorAll('[role="menuitem"], [role="menu"] [role="button"], [role="menu"] div')];
    for (const item of items) {
        const text = (item.innerText || item.textContent || '').trim().toLowerCase();
        if (!text || text.length > 40) continue;
        if (wanted.some((w) => text.includes(w))) {
            item.click();
            return text;
        }
    }
    return '';
}
"""
# Скрипт: ждём, пока вложение появится в поле ввода под своим именем.
ATTACH_READY_JS = """
(name) => {
    const form = document.querySelector('form');
    if (!form) return false;
    const text = (form.innerText || '');
    if (text.includes(name)) return true;
    return !!form.querySelector('a[href*="/attachments/"], img[src*="cdn.discordapp.com"]');
}
"""
# Скрипт: появилось ли сообщение с вложением.
ATTACH_SENT_JS = """
(name) => {
    const items = [...document.querySelectorAll('[data-list-item-id^="chat-messages___chat-messages-"]')];
    const last = items[items.length - 1];
    if (!last) return false;
    const text = (last.innerText || '');
    if (text.includes(name)) return true;
    return !!last.querySelector('a[href*="/attachments/"]');
}
"""

# Сколько ждать, пока отрисуется канал сервера.
SERVER_PAGE_TIMEOUT_MS = 20000
# Сколько ждать, пока страница отдаст содержимое.
PAGE_TIMEOUT_MS = 25000
# Типы каналов, куда можно писать: текстовый и объявления.
TEXT_CHANNEL_TYPES = (0, 5)

# Наблюдение за окном. Скрипт живёт в странице и следит за появлением новых
# сообщений: Discord показывает их как новые элементы списка, у каждого в
# data-list-item-id лежит id сообщения, а рядом — автор, текст и время.
# Всё, что было до «взведения», считается историей и не перескакивает в диалог.
WATCH_SCRIPT = r"""
(() => {
    if (window.__companionWatch) return 'уже слежу';
    const PREFIX = 'chat-messages___chat-messages-';
    const seen = new Set();
    let armed = false;
    let maxId = 0n;

    const readIds = (listId) => {
        const parts = listId.split('-');
        return {channel: parts[parts.length - 2] || '', message: parts[parts.length - 1] || ''};
    };

    // Адрес канала: /channels/@me/<id> — личка, /channels/<сервер>/<канал> — нет.
    const guildOf = (pathname) => {
        const match = /^\/channels\/(\d+)\//.exec(pathname || '');
        return match ? match[1] : '';
    };

    const authorOf = (el) => {
        // Discord рисует имя только у первого сообщения в группе: у следующих
        // его нет, но ссылка на него остаётся в aria-labelledby. Без этого
        // половина сообщений приходит с пустым автором.
        const own = el.querySelector('[id^="message-username-"]');
        if (own) {
            const text = (own.innerText || own.textContent || '').trim();
            if (text) return text;
        }
        const labelled = el.getAttribute('aria-labelledby') || '';
        for (const ref of labelled.split(/\s+/)) {
            if (!ref.startsWith('message-username-')) continue;
            const node = document.getElementById(ref);
            if (!node) continue;
            const text = (node.innerText || node.textContent || '').trim();
            if (text) return text;
        }
        // Запасной путь: ближайшее сообщение выше, у которого имя есть.
        const item = el.closest('li') || el;
        let above = item.previousElementSibling;
        while (above) {
            const name = above.querySelector('[id^="message-username-"]');
            if (name) {
                const text = (name.innerText || name.textContent || '').trim();
                if (text) return text;
            }
            above = above.previousElementSibling;
        }
        return '';
    };

    // Аватарка отправителя. В отличие от картинок вложений, у неё адрес
    // /avatars/<id>/<hash>. По ней одного человека можно узнать: ник можно
    // сменить, аватарку — нет. У сообщений в группе аватарки нет (она у
    // первого сообщения группы) — тогда никого и не опознаём.
    const avatarOf = (el) => {
        const img = el.querySelector('img[src*="/avatars/"]');
        if (img) return img.getAttribute('src') || '';
        const item = el.closest('li') || el;
        let above = item.previousElementSibling;
        while (above) {
            const found = above.querySelector('img[src*="/avatars/"]');
            if (found) return found.getAttribute('src') || '';
            above = above.previousElementSibling;
        }
        return '';
    };

    const mentionCfg = () => {
        const cfg = window.__companionMentions || {};
        return {
            ids: Array.isArray(cfg.ids) ? cfg.ids.map(String) : [],
            names: Array.isArray(cfg.names) ? cfg.names.map((n) => String(n).toLowerCase()) : [],
        };
    };

    // Упомянули ли её. Точный признак — упоминание по id (у него в разметке
    // есть data-id); запасной — «@Имя» в тексте, если id не известен.
    const mentionsHer = (el) => {
        const cfg = mentionCfg();
        if (!cfg.ids.length && !cfg.names.length) return false;
        for (const span of el.querySelectorAll('span.mention, span[data-id]')) {
            const id = span.getAttribute('data-id') || '';
            if (id && cfg.ids.includes(id)) return true;
        }
        const body = el.querySelector('[id^="message-content-"]');
        const text = ((body && body.innerText) || '').toLowerCase();
        for (const name of cfg.names) {
            if (!name) continue;
            // Граница после имени: «@Zera» — это она, «@Zeratov» — нет.
            const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
            if (new RegExp('@' + escaped + '(?![\\w])').test(text)) return true;
        }
        return false;
    };

    // Что было до этого сообщения: без этого не понять, к кому вообще
    // обратились. Берём соседей выше, новые в конец. Картинки — тоже: в
    // серверном канале «посмотри картинку» и сама картинка — разные
    // сообщения, и без неё она не поймёт, о какой речь.
    const contextBefore = (el, limit) => {
        const out = [];
        let node = el.previousElementSibling;
        while (node && out.length < limit) {
            const listId = node.getAttribute('data-list-item-id') || '';
            if (listId.startsWith(PREFIX)) {
                const body = node.querySelector('[id^="message-content-"]');
                const text = body ? (body.innerText || '').trim() : '';
                const images = imagesOf(node);
                if (text || images.length) {
                    const time = node.querySelector('time');
                    out.push({
                        author: authorOf(node),
                        content: text.slice(0, 400),
                        images: images,
                        ts: time ? (time.getAttribute('datetime') || '') : '',
                    });
                }
            }
            node = node.previousElementSibling;
        }
        return out.reverse();
    };

    // Картинки в сообщении: у вложений адрес содержит /attachments/, у
    // внешних вставок — /external/ на прокси Discord, а аватарки и эмодзи
    // живут по другим путям. Без этого фильтра она бы «посмотрела» на
    // аватарку отправителя.
    const absoluteUrl = (raw) => {
        if (!raw) return '';
        try { return new URL(raw, location.href).href; } catch (e) { return ''; }
    };
    const attachmentUrl = (raw) => {
        const url = absoluteUrl(raw);
        if (!url) return '';
        let parsed;
        try { parsed = new URL(url); } catch (e) { return ''; }
        if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return '';
        const host = parsed.hostname.toLowerCase();
        if (host !== 'cdn.discordapp.com' && host !== 'media.discordapp.net'
            && !host.endsWith('.discordapp.com') && !host.endsWith('.discordapp.net')) return '';
        const path = parsed.pathname;
        if (path.includes('/avatars/') || path.includes('/emojis/') || path.includes('/icons/')) return '';
        if (path.includes('/attachments/') || path.includes('/stickers/') || path.includes('/external/')) return url;
        return '';
    };
    const imagesOf = (el) => {
        const out = [];
        const add = (raw) => {
            const url = attachmentUrl(raw);
            if (url && !out.includes(url)) out.push(url);
        };
        // Ссылка вокруг картинки: адрес есть сразу, даже если src ещё пустой
        // — Discord подставляет его лениво, когда картинка попала в экран.
        el.querySelectorAll('a[href]').forEach((a) => add(a.getAttribute('href')));
        el.querySelectorAll('img').forEach((img) => {
            add(img.currentSrc || img.src || img.getAttribute('src'));
            (img.getAttribute('srcset') || '').split(',').forEach((part) => {
                add((part || '').trim().split(/\s+/)[0]);
            });
        });
        return out;
    };
    // Есть ли в сообщении что-то похожее на картинку, даже если адрес ещё
    // не подставился. Тогда его можно добрать через API, а не потерять.
    const hasMedia = (el) => {
        for (const img of el.querySelectorAll('img')) {
            const src = (img.currentSrc || img.src || img.getAttribute('src') || '').toLowerCase();
            if (src.includes('/avatars/') || src.includes('/emojis/') || src.includes('/icons/')) continue;
            return true;
        }
        for (const a of el.querySelectorAll('a[href]')) {
            if (attachmentUrl(a.getAttribute('href'))) return true;
        }
        return false;
    };

    const publish = (el, ids) => {
        const content = el.querySelector('[id^="message-content-"]');
        const time = el.querySelector('time');
        const author = authorOf(el);
        const text = content ? (content.innerText || '').trim() : '';
        const images = imagesOf(el);
        const media = hasMedia(el);
        // Сообщение без текста, но с картинкой — тоже сообщение. Картинка
        // могла ещё не загрузиться, поэтому смотрим и на само место под неё.
        if (!text && !images.length && !media) return;
        const mentioned = mentionsHer(el);
        const payload = {
            id: ids.message,
            channel_id: ids.channel,
            author: author,
            avatar: avatarOf(el),
            content: text,
            images: images,
            // Картинка могла быть в сообщении, но её адрес ещё не подставлен.
            has_media: media,
            ts: time ? (time.getAttribute('datetime') || '') : '',
            // Где это написано: личная переписка или серверный канал.
            // В чат пересылается только личка, поэтому канал известен сразу.
            guild: guildOf(location.pathname),
            // Тегнули её: тогда сообщение адресовано ей, а не просто лежит
            // рядом, и перед ним нужен контекст.
            mentioned: mentioned,
            before: mentioned ? contextBefore(el, 12) : [],
        };
        try { window.__companionMessage(payload); } catch (e) { /* страница могла уйти */ }
    };

    const scan = () => {
        document.querySelectorAll('[data-list-item-id]').forEach((el) => {
            const listId = el.getAttribute('data-list-item-id') || '';
            if (!listId.startsWith(PREFIX)) return;
            if (seen.has(listId)) return;
            seen.add(listId);
            const ids = readIds(listId);
            let num = 0n;
            try { num = BigInt(ids.message); } catch (e) { return; }
            if (!armed) { if (num > maxId) maxId = num; return; }
            // Старое сообщение: id в Discord растёт, значит порядок известен.
            if (num <= maxId) return;
            maxId = num;
            publish(el, ids);
        });
    };

    window.__companionWatch = {
        arm: (lastSeen) => {
            const limit = BigInt(lastSeen || 0);
            if (limit <= 0n) {
                // Ничего не читали: всё, что на экране, — просто история.
                document.querySelectorAll('[data-list-item-id]').forEach((el) => {
                    const listId = el.getAttribute('data-list-item-id') || '';
                    if (!listId.startsWith(PREFIX)) return;
                    const ids = readIds(listId);
                    try {
                        const num = BigInt(ids.message);
                        if (num > maxId) maxId = num;
                    } catch (e) { /* не сообщение */ }
                });
                armed = true;
                return true;
            }
            // Всё, что она уже читала, — история. А то, что пришло, пока
            // никто не смотрел, — новое: его надо доставить, а не потерять.
            const pending = [];
            document.querySelectorAll('[data-list-item-id]').forEach((el) => {
                const listId = el.getAttribute('data-list-item-id') || '';
                if (!listId.startsWith(PREFIX)) return;
                const ids = readIds(listId);
                let num = 0n;
                try { num = BigInt(ids.message); } catch (e) { return; }
                if (num > limit) pending.push({el: el, ids: ids, num: num, listId: listId});
            });
            armed = true;
            maxId = limit;
            pending.sort((a, b) => (a.num < b.num ? -1 : 1));
            for (const item of pending) {
                if (item.num <= maxId) continue;
                maxId = item.num;
                seen.add(item.listId);
                publish(item.el, item.ids);
            }
            return true;
        },
    };

    new MutationObserver(scan).observe(document.body, {childList: true, subtree: true});
    setInterval(scan, 500);
    return 'слежу';
})()
"""

# Что страница расскажет о себе. Значения сессии не выгружаются: только длина
# токена и имена ключей — этого хватает, чтобы понять, где он лежит.
_PAGE_PROBES = {
    "origin": "() => location.origin",
    "local_storage_type": "() => typeof window.localStorage",
    "session_storage_type": "() => typeof window.sessionStorage",
    "in_frame": "() => (window.frameElement ? 'в фрейме' : 'верхнее окно')",
    "storage_props": (
        "() => Object.getOwnPropertyNames(window).filter(k => /storage/i.test(k)).join(',')"
    ),
    "token_len": (
        "() => { try { return String(window.localStorage.getItem('token') || '').length; }"
        " catch (e) { return 'err: ' + e.message; } }"
    ),
    "storage_keys": (
        "() => { try { return Object.keys(window.localStorage).join(','); }"
        " catch (e) { return 'err: ' + e.message; } }"
    ),
    "cookie_names": (
        "() => { try { return document.cookie.split(';').map(c => c.split('=')[0].trim())"
        ".join(','); } catch (e) { return 'err: ' + e.message; } }"
    ),
    "last_messages": (
        "() => Array.from(document.querySelectorAll("
        "'[data-list-item-id^=\"chat-messages___chat-messages-\"]')).slice(-6).map((el) => {"
        "const c = el.querySelector('[id^=\"message-content-\"]');"
        "const u = el.querySelector('[id^=\"message-username-\"]');"
        "return {id: el.getAttribute('data-list-item-id'),"
        " user: u ? (u.innerText || '').trim() : '',"
        " text: (c ? c.innerText : '').slice(0, 60)};})"
    ),
}

# Запрос к API Discord изнутри страницы. Так он выглядит как запрос самого
# веб-клиента: тот же адрес, тот же токен из localStorage, тот же браузер.
# Снаружи такие запросы Discord метит как спам — внутри страницы нет.
API_GET_JS = r"""
async (path) => {
    let token = '';
    try { token = window.localStorage.getItem('token') || ''; } catch (e) { token = ''; }
    const headers = token ? {Authorization: token} : {};
    const resp = await fetch('/api/v10' + path, {headers: headers});
    if (!resp.ok) return {ok: false, status: resp.status};
    try { return {ok: true, status: resp.status, data: await resp.json()}; }
    catch (e) { return {ok: false, status: resp.status}; }
}
"""

# Серверы в левой полосе Discord: у каждого значка свой id.
# В id есть «guildsnav_» и лишние подчёркивания, а кнопки интерфейса
# («Добавить сервер», «Путешествие») лежат рядом с настоящими серверами.
# Настоящий сервер отличается тем, что его id — число.
GUILDS_JS = r"""
() => {
  const out = [];
  for (const el of document.querySelectorAll('[data-list-item-id^="guildsnav_"]')) {
    const raw = el.getAttribute('data-list-item-id') || '';
    const id = raw.replace('guildsnav_', '').replace(/^_+/, '');
    if (!/^\d+$/.test(id)) continue;   // кнопки интерфейса, а не серверы
    // Имя сервера лежит в скрытом span, рядом — аббревиатура (иконка).
    const hidden = el.querySelector('span:not([aria-hidden="true"])');
    const name = ((hidden ? hidden.innerText : el.innerText) || '').trim();
    out.push({id: id, name: name});
  }
  return out;
}
"""

# Каналы сервера в боковой полосе. Текстовый канал — это ссылка на
# /channels/<сервер>/<канал>; категории и голосовые каналы ссылок не имеют.
CHANNELS_JS = r"""
() => {
  const out = [];
  for (const el of document.querySelectorAll('a[data-list-item-id^="channels___"]')) {
    const href = el.getAttribute('href') || '';
    const parts = /\/channels\/(\d+)\/(\d+)/.exec(href);
    if (!parts) continue;   // голосовой канал или категория
    const nameEl = el.querySelector('div[class*="name__"]');
    const label = el.getAttribute('aria-label') || '';
    const name = ((nameEl ? nameEl.innerText : label) || '').trim();
    out.push({id: parts[2], name: name, label: label});
  }
  return out;
}
"""

# Сообщения открытого канала: то, что видно в окне.
MESSAGES_JS = r"""
() => {
  const nameOf = (el) => {
    const own = el.querySelector('[id^="message-username-"]');
    if (own) {
      const text = (own.innerText || own.textContent || '').trim();
      if (text) return text;
    }
    const labelled = el.getAttribute('aria-labelledby') || '';
    for (const ref of labelled.split(/\s+/)) {
      if (!ref.startsWith('message-username-')) continue;
      const node = document.getElementById(ref);
      if (!node) continue;
      const text = (node.innerText || node.textContent || '').trim();
      if (text) return text;
    }
    return '';
  };
  const out = [];
  // Картинки в сообщении: у вложений адрес содержит /attachments/, у
  // внешних вставок — /external/ на прокси Discord, а аватарки и эмодзи
  // живут по другим путям.
  const absoluteUrl = (raw) => {
    if (!raw) return '';
    try { return new URL(raw, location.href).href; } catch (e) { return ''; }
  };
  const attachmentUrl = (raw) => {
    const url = absoluteUrl(raw);
    if (!url) return '';
    let parsed;
    try { parsed = new URL(url); } catch (e) { return ''; }
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return '';
    const host = parsed.hostname.toLowerCase();
    if (host !== 'cdn.discordapp.com' && host !== 'media.discordapp.net'
        && !host.endsWith('.discordapp.com') && !host.endsWith('.discordapp.net')) return '';
    const path = parsed.pathname;
    if (path.includes('/avatars/') || path.includes('/emojis/') || path.includes('/icons/')) return '';
    if (path.includes('/attachments/') || path.includes('/stickers/') || path.includes('/external/')) return url;
    return '';
  };
  const imagesOf = (el) => {
    const found = [];
    const add = (raw) => {
      const url = attachmentUrl(raw);
      if (url && !found.includes(url)) found.push(url);
    };
    // Ссылка вокруг картинки: адрес есть сразу, даже если src ещё пустой
    // — Discord подставляет его лениво, когда картинка попала в экран.
    el.querySelectorAll('a[href]').forEach((a) => add(a.getAttribute('href')));
    el.querySelectorAll('img').forEach((img) => {
      add(img.currentSrc || img.src || img.getAttribute('src'));
      (img.getAttribute('srcset') || '').split(',').forEach((part) => {
        add((part || '').trim().split(/\s+/)[0]);
      });
    });
    return found;
  };
  document.querySelectorAll('[data-list-item-id^="chat-messages___chat-messages-"]')
    .forEach((el) => {
      const body = el.querySelector('[id^="message-content-"]');
      const text = body ? (body.innerText || '').trim() : '';
      const images = imagesOf(el);
      // Сообщение без слов, но с картинкой — тоже сообщение.
      if (!text && !images.length) return;
      const time = el.querySelector('time');
      out.push({
        author: nameOf(el),
        text: text,
        images: images,
        ts: time ? (time.getAttribute('datetime') || '') : '',
      });
    });
  return out;
}
"""

# Поднять переписку выше: сообщения перед тегом могут быть не видны.
#
# Прокручиваемый контейнер ищем сами: сообщения лежат в списке, а прокрутка
# — на ближайшем предке, у которого высота больше видимой.
SCROLL_UP_JS = r"""
() => {
    const first = document.querySelector(
        '[data-list-item-id^="chat-messages___chat-messages-"]'
    );
    if (!first) return {ok: false, reason: 'нет сообщений'};
    let node = first.parentElement;
    for (let i = 0; i < 8 && node; i++) {
        if (node.scrollHeight > node.clientHeight + 40) {
            const before = node.scrollTop;
            node.scrollTop = Math.max(0, before - 700);
            return {ok: true, moved: before - node.scrollTop};
        }
        node = node.parentElement;
    }
    return {ok: false, reason: 'не нашла прокручиваемый список'};
}
"""

# Список друзей из панели «Друзья».
#
# У строки панели есть id пользователя (people___<id>), а имя и статус лежат
# текстом рядом — но не обязательно в самом элементе с id. Поэтому скрипт
# идёт от элемента вверх и берёт первую строку с видимым текстом: это и есть
# имя друга, вторая строка — его статус («В сети»).
FRIENDS_JS = r"""
() => {
  const seen = new Set();
  const out = [];
  const linesOf = (el) => {
    let node = el;
    for (let i = 0; i < 6 && node; i++) {
      const text = (node.innerText || '').trim();
      const parts = text.split('\n').map((s) => s.trim()).filter(Boolean);
      if (parts.length) return parts;
      node = node.parentElement;
    }
    return [];
  };
  for (const el of document.querySelectorAll('[data-list-item-id^="people___"]')) {
    const id = (el.getAttribute('data-list-item-id') || '').replace('people___', '');
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const lines = linesOf(el);
    out.push({
      id: id,
      name: lines[0] || '',
      status: lines[1] || '',
      raw: lines.join(' / '),
    });
  }
  return out;
}
"""

# Личные переписки и групповые беседы из боковой полосы.
#
# Под тем же префиксом лежат и кнопки навигации («Друзья», «Nitro», «Магазин»):
# у них нет адреса беседы, поэтому настоящей считается только ссылка вида
# /channels/@me/<число> — id беседы всегда число.
DMS_JS = r"""
() => {
  const out = [];
  const seen = new Set();
  for (const el of document.querySelectorAll('[data-list-item-id^="private-channels-uid_"]')) {
    const href = el.getAttribute('href') || '';
    const match = href.match(/^\/channels\/@me\/(\d+)/);
    if (!match) continue;
    const id = match[1];
    if (seen.has(id)) continue;
    seen.add(id);
    const lines = (el.innerText || '').split('\n').map((s) => s.trim()).filter(Boolean);
    out.push({id: id, name: lines[0] || '', note: lines[1] || ''});
  }
  return out;
}
"""

# Поиск друга по имени в панели «Друзья».
#
# Нажатие делается по метке, которую скрипт ставит прямо в странице: так
# Playwright кликает именно найденную строку, а не первую похожую надпись
# в интерфейсе (в боковой полосе имя друга тоже есть).
FRIEND_FIND_JS = r"""
(name) => {
  const wanted = (name || '').trim().toLowerCase();
  document.querySelectorAll('[data-companion-friend]').forEach((el) => {
    el.removeAttribute('data-companion-friend');
  });
  if (!wanted) return {ok: false, reason: 'не указано имя друга'};
  const seen = new Set();
  const found = [];
  for (const el of document.querySelectorAll('[data-list-item-id^="people___"]')) {
    const id = (el.getAttribute('data-list-item-id') || '').replace('people___', '');
    if (!id || seen.has(id)) continue;
    seen.add(id);
    let node = el;
    let lines = [];
    for (let i = 0; i < 6 && node; i++) {
      const text = (node.innerText || '').trim();
      const parts = text.split('\n').map((s) => s.trim()).filter(Boolean);
      if (parts.length) { lines = parts; break; }
      node = node.parentElement;
    }
    const rowName = (lines[0] || '').trim();
    if (!rowName) continue;
    found.push({id: id, name: rowName, status: lines[1] || '', node: node, el: el});
  }
  const exact = found.find((f) => f.name.toLowerCase() === wanted);
  const pick = exact || found.find((f) => f.name.toLowerCase().indexOf(wanted) !== -1);
  if (!pick) return {ok: false, reason: 'нет друга с именем «' + name + '»'};
  // Кнопка «написать сообщение» рядом с именем открывает личку.
  const button = pick.node && pick.node.querySelector ? pick.node.querySelector('button') : null;
  const target = button || pick.el;
  target.setAttribute('data-companion-friend', '1');
  return {ok: true, id: pick.id, name: pick.name, status: pick.status};
}
"""

# Куда искать установленный Chrome, если путь не задан в конфиге.
CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(
        r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
    ),
)


class DiscordBrowserError(RuntimeError):
    """Что-то в окне браузера пошло не так."""


class DiscordBrowserCaptcha(DiscordBrowserError):
    """Discord показал проверку — её должен решить человек в окне."""


class DiscordMessageNotDelivered(DiscordBrowserError):
    """Discord показал сообщение, но не доставил его: аккаунт ограничен."""


def find_chrome() -> str:
    """Путь к установленному Chrome; пустая строка — если браузера нет."""
    for path in CHROME_PATHS:
        if path and Path(path).exists():
            return path
    return ""


# Невидимые символы, которыми Discord помечает пустое поле: для сверки это
# то же самое, что пусто.
_INVISIBLE = "\ufeff\u200b\u200c\u200d\u00a0"


def _clean_field(text: str) -> str:
    """Убирает невидимые символы и хвостовые пробелы из текста поля."""
    for mark in _INVISIBLE:
        text = text.replace(mark, "")
    return text.strip()


def _file_ready(path: str) -> Path | None:
    """Файл для отправки: есть и это файл. Иначе — None.

    Отдельная функция, а не проверка прямо в async-коде: путь на диске
    трогать из асинхронной функции нельзя.
    """
    target = Path(path)
    if not target.exists() or not target.is_file():
        return None
    return target


def _same_text(got: str, want: str) -> bool:
    """Один и тот же ли текст, без оглядки на пробелы.

    Discord может вставить свои невидимые пробелы или переносы, а человек их
    не видит. Сравнивать без пробелов — иначе проверка ругается на верный
    текст и сообщение не уходит вовсе.
    """
    return "".join(got.split()) == "".join(want.split())


def _same_spacing(got: str, want: str) -> bool:
    """Тот же текст, но и пробелы на месте."""
    return " ".join(got.split()) == " ".join(want.split())


def _name_matches(reference: str, name: str) -> bool:
    """Нашли ли имя в названии беседы: и полное совпадение, и вхождение.

    «Nozeru» подходит и под беседу с Nozeru, и под групповую «Nozeru,
    notzer0puck» — но сначала всегда берётся полное совпадение.
    """
    left = " ".join(str(reference or "").split()).casefold()
    right = " ".join(str(name or "").split()).casefold()
    if not left or not right:
        return False
    return right in left


def _pick_chat(chats: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """Беседа по имени: сначала точное совпадение, потом вхождение."""
    wanted = " ".join(str(name or "").split()).casefold()
    if not wanted:
        return None
    exact = [chat for chat in chats if " ".join(str(chat.get("name") or "").split()).casefold() == wanted]
    if exact:
        return exact[0]
    for chat in chats:
        if _name_matches(str(chat.get("name") or ""), wanted):
            return chat
    return None


def _describe_difference(got: str, want: str) -> str:
    """Где именно разошлись тексты: с этого и видно, что набор сбился."""
    flat_got = "".join(got.split())
    flat_want = "".join(want.split())
    for index, (left, right) in enumerate(zip(flat_got, flat_want, strict=False)):
        if left != right:
            return (
                f"разница с {index}-го знака: в поле {left!r}, ждали {right!r}; "
                f"в поле начало {flat_got[:60]!r}"
            )
    return (
        f"в поле {len(flat_got)} знаков, ждали {len(flat_want)}; "
        f"начало {flat_got[:60]!r}"
    )


class DiscordBrowser:
    """Видимый Chrome, в котором она живёт в Discord.

    Окно одно на весь сервис: в нём она читает и пишет сама. Человек заходит
    туда только чтобы войти в аккаунт и, если попросят, подтвердить его.
    """

    def __init__(
        self,
        profile_dir: Path,
        executable_path: str | None = None,
        headless: bool = False,
        typing_delay_ms: int = 49,
        typing_speed_factor: float = 1.5,
        typing_jitter: float = 0.7,
        word_pause_ms: int = 280,
        message_pause_seconds: float = 6.0,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.executable_path = executable_path or find_chrome()
        self.headless = headless
        # Ритм набора: медленный и с разбросом. Быстрый ровный набор Discord
        # читает как автоматизацию, а аккаунт за это метит.
        self.typing_delay_ms = max(1, int(typing_delay_ms))
        self.typing_speed_factor = max(1.0, float(typing_speed_factor))
        self.typing_jitter = max(0.0, float(typing_jitter))
        self.word_pause_ms = max(0, int(word_pause_ms))
        self.message_pause_seconds = max(0.0, float(message_pause_seconds))
        # Поле ввода в окне одно на всех: два набора одновременно перепутали бы
        # текст. Поэтому отправка — под замком.
        self._send_lock = asyncio.Lock()
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        # Вторая вкладка: в ней она ходит по серверам. Личная переписка живёт
        # в первой: пока она смотрит сервер, входящие в личку не теряются.
        self._free_page: Any = None
        self.logged_in = False
        self.last_error = ""
        self._token = ""
        # Кто слушает окно: обработчик входящих сообщений из страницы.
        self._message_handler: Any = None
        # Какие беседы уже слушаются: канал -> вкладка. Вторая вкладка на ту же
        # беседу дала бы дубликаты входящих.
        self._watched: dict[str, Any] = {}
        # Беседа, которой закреплена первая вкладка: её нельзя вытеснить.
        self._main_chat: str = ""
        # Имена друзей по их id: в боковой полосе у лички название — имя
        # собеседника, а id там не видно. Заглядываем в «Друзей» один раз.
        self._friend_names: dict[str, str] = {}
        # Как её узнают в тегах: id и имена. По ним она замечает упоминания.
        self._mention_ids: set[str] = set()
        self._mention_names: set[str] = set()
        # Как узнать номер последнего прочитанного сообщения в беседе.
        self._last_seen: Any = None

    # --- запуск --------------------------------------------------------------

    @property
    def context(self) -> Any:
        """Контекст браузера — им же читают страницы (companion/browser.py)."""
        return self._context

    @property
    def main_chat(self) -> str:
        """Беседа, закреплённая за первой вкладкой (его личка)."""
        return self._main_chat

    async def start(self) -> bool:
        """Поднять окно браузера и открыть Discord."""
        if not self.executable_path:
            self.last_error = "не найден установленный Chrome"
            log.error("Discord: браузер не запущен — %s", self.last_error)
            return False
        from playwright.async_api import async_playwright

        await asyncio.to_thread(self.profile_dir.mkdir, parents=True, exist_ok=True)
        self._playwright = await async_playwright().start()
        self._context = await self._playwright.chromium.launch_persistent_context(
            str(self.profile_dir),
            executable_path=self.executable_path,
            headless=self.headless,
            viewport={"width": 1400, "height": 900},
            # Playwright по умолчанию добавляет --no-sandbox: на Windows он не нужен,
            # а Chrome показывает из-за него предупреждение о неподдерживаемом флаге.
            ignore_default_args=["--no-sandbox"],
            args=["--no-first-run"],
        )
        pages = self._context.pages
        self._page = pages[0] if pages else await self._context.new_page()
        await self._page.goto(APP_URL, wait_until="domcontentloaded")
        log.info("Discord: окно браузера открыто (%s)", self.profile_dir)
        return True

    async def close(self) -> None:
        try:
            if self._context is not None:
                await self._context.close()
        except Exception as exc:  # noqa: BLE001 - закрытие не должно ронять сервис
            log.debug("Discord: окно браузера не закрылось: %s", exc)
        try:
            if self._playwright is not None:
                await self._playwright.stop()
        except Exception as exc:  # noqa: BLE001 - playwright мог не остановиться
            log.debug("Discord: playwright не остановился: %s", exc)
        self._context = None
        self._playwright = None
        self._page = None
        self._free_page = None

    # --- беседы: первая вкладка — под его личку, рабочая — под остальное ------

    async def chat_page(self, channel_id: str, focus: bool = True) -> Any:
        """Вкладка для беседы: первая — под его личку, рабочая — под остальное.

        Первая вкладка занята личкой с ним: он должен слышать её, пока она
        занята кем-то другим. Остальные беседы живут в рабочей вкладке, и
        переключается она между ними так же, как человек, — нажимая слева.
        Возвращает вкладку или None, если её нет.
        """
        channel_id = str(channel_id or "")
        # Живость вкладки тут не проверяется: если окно закрыли, пусть об этом
        # скажет сама отправка — «окно закрыто», а не «нет беседы».
        if channel_id and self.current_location(self._page) == ("", channel_id):
            return self._page
        if channel_id and channel_id == self._main_chat:
            # Его личка закреплена за первой вкладкой: переводить её в рабочую
            # нельзя, иначе входящие перестанут приходить.
            return self._page
        page = await self.free_page()
        if page is not None and focus:
            await self._focus(page)
        return page

    async def _page_alive(self, page: Any) -> bool:
        if page is None:
            return False
        try:
            return not page.is_closed()
        except Exception:  # noqa: BLE001 - вкладка могла закрыться
            return False

    async def _listener_alive(self, page: Any, channel_id: str) -> bool:
        """Вкладка ещё живая и всё ещё показывает эту беседу.

        Если она ушла в другую переписку, прежнюю она уже не слышит — её место
        должен занять тот, кто откроет беседу следующим.
        """
        if not await self._page_alive(page):
            return False
        return self.current_location(page)[1] == str(channel_id)

    async def _focus(self, page: Any) -> None:
        """Показать вкладку человеку: она должна видеть, где она сейчас."""
        if page is None:
            return
        try:
            await page.bring_to_front()
        except Exception as exc:  # noqa: BLE001 - окно могло уйти в фон
            log.debug("Discord: не показала вкладку: %s", exc)

    async def adopt_pages(self) -> None:
        """Найти в окне новые вкладки Discord и включить за ними наблюдение.

        Вкладку может открыть и сама (через browser.open) — тогда входящие из
        неё тоже должны долетать до диалога, иначе переключение на другую
        беседу означало бы, что она перестала слышать её.

        Серверные каналы тоже слушаем: из них в чат идёт только призыв по
        имени, но если вкладка уже открыта, упоминание в ней должно её
        дозвать. Раньше такие призывы приносил опрос по API; теперь, когда
        он выключен, это единственный способ их услышать.
        """
        if self._message_handler is None:
            return
        for page in self._pages():
            try:
                url = str(page.url or "")
            except Exception:  # noqa: BLE001 - вкладку могли закрыть
                continue
            if "discord.com/channels" not in url:
                continue
            if not self.current_location(page)[1]:
                continue  # список бесед, а не переписка: слушать нечего
            if await page.evaluate("() => Boolean(window.__companionWatch)") is True:
                continue  # уже слежу
            log.info("Discord: беру под наблюдение вкладку %s", url[:90])
            await self.watch_chat(page)

    async def list_dms(self) -> list[dict[str, Any]]:
        """Личные переписки и групповые беседы — из боковой полосы."""
        for page in (self._page, self._free_page):
            if page is None:
                continue
            dms = await self._dom_list(DMS_JS, page=page)
            if dms:
                return dms
        # Ни одна вкладка не показывает боковую полосу: заходим в личные сообщения.
        page = await self.free_page()
        if page is None:
            return []
        try:
            await page.goto(FRIENDS_URL, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            await page.wait_for_timeout(800)
        except Exception as exc:  # noqa: BLE001 - личные сообщения могли не открыться
            log.debug("Discord: не открылись личные сообщения: %s", exc)
            return []
        return await self._dom_list(DMS_JS, page=page)

    async def dm_for_user(self, user_id: str) -> str:
        """Беседа с человеком по его id.

        В панели «Друзья» у строки есть id, а имя лежит рядом текстом: так
        собеседник опознаётся точно, без догадок. Имя нужно, чтобы найти его
        беседу в боковой полосе — там у лички название это имя собеседника.
        """
        user_id = str(user_id or "").strip()
        if not user_id:
            return ""
        name = self._friend_names.get(user_id, "")
        if not name:
            # Список друзей ещё не смотрели: заглядываем один раз.
            await self.list_friends()
            name = self._friend_names.get(user_id, "")
        if not name:
            return ""
        chat = _pick_chat(await self.list_dms(), name)
        if chat is None:
            return ""
        return str(chat.get("id") or "")

    async def open_main_chat(self, user_id: str) -> str:
        """Закрепить первую вкладку за личкой с человеком.

        Его личка всегда стоит в первой вкладке: её нельзя вытеснить другой
        беседой — иначе входящие в неё перестанут доходить.
        """
        user_id = str(user_id or "").strip()
        if not user_id or self._page is None:
            return ""
        channel_id = await self.dm_for_user(user_id)
        if not channel_id:
            log.info("Discord: не нашла беседу с %s", user_id)
            return ""
        try:
            await self._page.goto(
                CHAT_URL.format(channel_id=channel_id),
                wait_until="domcontentloaded",
                timeout=PAGE_TIMEOUT_MS,
            )
        except Exception as exc:  # noqa: BLE001 - беседа могла не открыться
            log.debug("Discord: не открыла личку %s: %s", channel_id, exc)
            return ""
        if not await self._wait_composer(self._page, 15000):
            log.info("Discord: личка %s открылась, но поля ввода нет", channel_id)
            return ""
        self._main_chat = channel_id
        await self.watch_chat(self._page, channel_id)
        log.info("Discord: первая вкладка закреплена за личкой %s", channel_id)
        return channel_id

    async def open_chat(self, channel_id: str) -> bool:
        """Открыть беседу в рабочей вкладке и слушать её.

        Если беседа — его личка, её слушает первая вкладка: тогда просто
        показываем её человеку, ничего не переключая.
        """
        channel_id = str(channel_id or "")
        if not channel_id:
            return False
        page = await self.chat_page(channel_id, focus=False)
        if page is None:
            return False
        try:
            if self.current_location(page) != ("", channel_id):
                await page.goto(
                    CHAT_URL.format(channel_id=channel_id),
                    wait_until="domcontentloaded",
                    timeout=PAGE_TIMEOUT_MS,
                )
        except Exception as exc:  # noqa: BLE001 - беседа могла не открыться
            log.debug("Discord: не открылась беседа %s: %s", channel_id, exc)
            return False
        await self.watch_chat(page, channel_id)
        await self._focus(page)
        return True

    # --- вкладка для «свободной навигации» -----------------------------------

    async def free_page(self) -> Any:
        """Отдельная вкладка, в которой она ходит по серверам.

        Личная переписка остаётся в первой вкладке: пока она смотрит сервер,
        входящие в личку продолжают приходить. Эта вкладка ей нужна, чтобы
        читать и писать в серверные каналы — и она же показывает человеку,
        где она сейчас.
        """
        if self._free_page is not None:
            try:
                if not self._free_page.is_closed():
                    return self._free_page
            except Exception as exc:  # noqa: BLE001 - вкладку могли закрыть
                log.debug("Discord: вкладка навигации закрыта: %s", exc)
            self._free_page = None
        if self._context is None:
            return None
        try:
            self._free_page = await self._context.new_page()
        except Exception as exc:  # noqa: BLE001 - окно могли закрыть
            log.debug("Discord: не открылась вкладка навигации: %s", exc)
            return None
        return self._free_page

    # --- вход и токен ---------------------------------------------------------

    async def token(self) -> str:
        """Токен аккаунта из окна: он свежий, его не нужно копировать руками.

        Не у всех версий веб-клиента он лежит в localStorage, поэтому пустой
        результат — не беда: главное в окне — это вход, а не токен.
        """
        if self._page is None:
            return self._token
        try:
            value = await self._page.evaluate(
                "() => window.localStorage.getItem('token') || ''"
            )
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: не прочитала токен из окна: %s", exc)
            return self._token
        token = str(value or "")
        if token:
            self._token = token
        return token

    async def check_login(self) -> bool:
        """Вошла ли она в аккаунт: страница приложения, а не страница входа.

        Проверяем адрес, а не токен: токен нужен только шлюзу, а работать
        через окно она может и без него.

        Смотрим все вкладки, а не только первую: вход один на весь браузер,
        и рабочая вкладка может стоять на беседе, пока первая ещё на
        служебной странице. Раньше из-за этого окно считалось «не
        авторизованным» и отправка молча уходила в никуда.
        """
        for page in self._pages():
            try:
                url = str(page.url or "")
            except Exception:  # noqa: BLE001 - вкладка могла закрыться
                continue
            if "discord.com/channels" in url and "/login" not in url:
                self.logged_in = True
                return True
        self.logged_in = False
        return False

    def _pages(self) -> list[Any]:
        """Все живые вкладки окна: первая, рабочая и те, что открыли сами."""
        pages: list[Any] = []
        if self._context is not None:
            pages.extend(self._context.pages)
        for page in (self._page, self._free_page):
            if page is not None and page not in pages:
                pages.append(page)
        return pages

    async def ensure_ready(self) -> bool:
        """Готово ли окно к отправке прямо сейчас.

        Флаг `logged_in` живёт долго и может устареть: окно перевели в
        другую беседу, страница перезагрузилась, вкладку закрыли. Поэтому
        перед отправкой состояние проверяется на живо.
        """
        if self._page is None:
            self.logged_in = False
            return False
        return await self.check_login()

    async def wait_for_login(self, wait_seconds: float = 300.0) -> bool:
        """Ждёт, пока человек войдёт в аккаунт в открытом окне.

        Возвращает True, если вход случился. Если нет — сервис продолжает
        работать: веб-канал и автономия от Discord не зависят.
        """
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if await self.check_login():
                log.info("Discord: вошла в аккаунт в окне браузера")
                return True
            await asyncio.sleep(2)
        self.last_error = "не вошла в аккаунт"
        return False

    # --- чтение входящих из окна ------------------------------------------------

    async def watch_messages(self, handler: Any, page: Any = None) -> None:
        """Включает наблюдение за новыми сообщениями прямо в окне.

        handler получает словарь: id, channel_id, author, content, ts. Это
        замена шлюзу: токен не нужен, а сообщения приходят из настоящего
        веб-клиента.

        Страницу можно указать: личная переписка живёт в первой вкладке, а
        беседа с другом — в отдельной, и обе надо слушать.
        """
        target = page if page is not None else self._page
        if target is None:
            return
        self._message_handler = handler
        try:
            await target.expose_function("__companionMessage", handler)
        except Exception as exc:  # noqa: BLE001 - уже навешано или страница ушла
            log.debug("Discord: не получилось подписаться на окно: %s", exc)
        await self.install_watch(target)

    async def install_watch(self, page: Any = None) -> None:
        """Вешает наблюдение в страницу (после каждой перезагрузки — заново)."""
        target = page if page is not None else self._page
        if target is None:
            return
        try:
            await target.evaluate(WATCH_SCRIPT)
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: наблюдение за окном не поставилось: %s", exc)
        # Упоминания живут в той же странице: после перехода их надо передать
        # заново, иначе теги перестанут замечаться.
        await self._apply_mentions(target)

    async def set_mentions(self, ids: Any = (), names: Any = ()) -> None:
        """Как её тегают: id и имена. По ним она замечает упоминания.

        Имена нужны и тогда, когда id неизвестен: в переписке может быть
        «@Zera» без всякой привязки к аккаунту.
        """
        self._mention_ids = {str(i).strip() for i in (ids or ()) if str(i).strip()}
        self._mention_names = {
            str(n).strip().casefold() for n in (names or ()) if str(n).strip()
        }
        if self._mention_ids or self._mention_names:
            log.info(
                "Discord: замечаю упоминания: %s",
                ", ".join(
                    [f"id {i}" for i in sorted(self._mention_ids)]
                    + [f"@{n}" for n in sorted(self._mention_names)]
                ),
            )
        await self._apply_mentions()

    async def _apply_mentions(self, page: Any = None) -> None:
        """Передать открытым вкладкам, кого она замечает."""
        payload = {"ids": sorted(self._mention_ids), "names": sorted(self._mention_names)}
        targets = [page] if page is not None else [self._page, self._free_page]
        for target in targets:
            if target is None:
                continue
            try:
                await target.evaluate(
                    "(cfg) => { window.__companionMentions = cfg; }", payload
                )
            except Exception as exc:  # noqa: BLE001 - страница могла переехать
                log.debug("Discord: не передала имена для упоминаний: %s", exc)

    async def arm_watch(
        self, max_wait_ms: int = 15000, page: Any = None, last_seen_id: int = 0
    ) -> None:
        """Отмечает всё, что видно на экране, как историю.

        Сначала ждём, пока переписка перестанет меняться: значит, история
        доехала и её можно принять за прошлое. Дальше в диалог попадает
        только то, что пришло после.

        Ждать надо именно непустую переписку: если взвести наблюдение, пока
        сообщения ещё не отрисовались, вся история потом придёт как новые
        сообщения — и она ответит на каждое.

        last_seen_id — номер последнего прочитанного сообщения. Всё, что
        новее него и уже видно на экране, пришло мимо наблюдения: его надо
        доставить, а не списать в историю.
        """
        target = page if page is not None else self._page
        if target is None:
            return
        try:
            stable = 0
            last = -1
            waited = 0
            while waited < max_wait_ms:
                count = await target.evaluate(
                    "() => document.querySelectorAll("
                    "'[data-list-item-id^=\"chat-messages___chat-messages-\"]').length"
                )
                if count > 0 and count == last:
                    stable += 1
                    if stable >= 2:
                        break
                else:
                    stable = 0
                last = count
                await target.wait_for_timeout(400)
                waited += 400
            await target.evaluate(
                "() => window.__companionWatch && "
                f"window.__companionWatch.arm({int(last_seen_id)})"
            )
        except Exception as exc:  # noqa: BLE001 - наблюдение не взвелось
            log.debug("Discord: не получилось взвести наблюдение: %s", exc)

    def set_last_seen(self, lookup: Any) -> None:
        """Как узнать номер последнего прочитанного сообщения в беседе.

        Без этого при взведении наблюдения нельзя отличить старую историю от
        того, что пришло мимо.
        """
        self._last_seen = lookup

    def current_location(self, page: Any = None) -> tuple[str, str]:
        """Где она сейчас смотрит: (сервер, канал).

        В личной переписке сервер пустой — адрес выглядит как /channels/@me/<id>.
        """
        page = page or self._page
        if page is None:
            return ("", "")
        try:
            url = page.url
        except Exception:  # noqa: BLE001 - страница могла закрыться
            return ("", "")
        marker = "/channels/"
        if marker not in url:
            return ("", "")
        tail = url.split(marker, 1)[1]
        parts = [part for part in tail.split("/") if part]
        if not parts:
            return ("", "")
        guild = parts[0]
        channel = parts[1] if len(parts) > 1 else ""
        if guild == "@me":
            guild = ""
        return (guild, channel.split("?", 1)[0])

    def current_channel_id(self) -> str:
        """Какая беседа сейчас открыта в окне (по адресу)."""
        return self.current_location()[1]

    # --- серверы: открыть, прочитать, написать --------------------------------

    async def open_server_channel(self, guild_id: str, channel_id: str) -> bool:
        """Открыть канал сервера в отдельной вкладке."""
        page = await self.free_page()
        if page is None:
            return False
        url = GUILD_URL.format(guild_id=guild_id, channel_id=channel_id)
        try:
            if page.url != url:
                await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - канал мог не открыться
            log.debug("Discord: не открылся канал сервера %s: %s", channel_id, exc)
            return False
        try:
            await page.wait_for_selector(
                f"{MESSAGE_LIST}, {CHANNEL_ITEM}", timeout=SERVER_PAGE_TIMEOUT_MS
            )
        except Exception as exc:  # noqa: BLE001 - канал мог быть пустым
            log.debug("Discord: канал сервера не отрисовался: %s", exc)
        await page.wait_for_timeout(600)
        # Наблюдатель в канале: иначе она открывает серверный канал, но
        # не замечает ни слова в нём — а значит, не отвечает и на призыв.
        await self.watch_chat(page, channel_id)
        return True

    async def list_guilds(self) -> list[dict[str, Any]]:
        """Серверы, к которым у неё есть доступ."""
        data = await self._api_get("/users/@me/guilds")
        out: list[dict[str, Any]] = []
        if isinstance(data, dict) and data.get("ok"):
            for guild in data.get("data") or []:
                if not isinstance(guild, dict):
                    continue
                guild_id = str(guild.get("id") or "")
                if guild_id:
                    out.append({"id": guild_id, "name": str(guild.get("name") or "")})
        if out:
            return out
        return await self._dom_list(GUILDS_JS)

    async def list_channels(self, guild_id: str) -> list[dict[str, Any]]:
        """Текстовые каналы сервера.

        Список каналов виден только у открытого сервера, поэтому сначала
        открываем его в отдельной вкладке и уже потом читаем полосу.
        """
        data = await self._api_get(f"/guilds/{guild_id}/channels")
        out: list[dict[str, Any]] = []
        if isinstance(data, dict) and data.get("ok"):
            for channel in data.get("data") or []:
                if not isinstance(channel, dict):
                    continue
                if int(channel.get("type") or 0) not in TEXT_CHANNEL_TYPES:
                    continue
                channel_id = str(channel.get("id") or "")
                if channel_id:
                    out.append({"id": channel_id, "name": str(channel.get("name") or "")})
        if out:
            return out
        page = await self.open_guild(guild_id)
        if page is None:
            return []
        return await self._dom_list(CHANNELS_JS, page=page)

    async def open_guild(self, guild_id: str) -> Any:
        """Открыть сервер (без указания канала) и дождаться его полосы."""
        page = await self.free_page()
        if page is None:
            return None
        url = GUILD_HOME_URL.format(guild_id=guild_id)
        try:
            if page.url != url:
                await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - страница могла не открыться
            log.debug("Discord: не открылся сервер %s: %s", guild_id, exc)
            return None
        try:
            await page.wait_for_selector(CHANNEL_ITEM, timeout=SERVER_PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - полоса могла не отрисоваться
            log.debug("Discord: сервер %s не отрисовался: %s", guild_id, exc)
        await page.wait_for_timeout(600)
        return page

    async def read_messages(self, limit: int = 20) -> list[dict[str, Any]]:
        """Последние сообщения в открытом канале — как она их видит."""
        page = await self.free_page()
        if page is None:
            return []
        try:
            found = await page.evaluate(MESSAGES_JS)
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: не прочитала сообщения канала: %s", exc)
            return []
        messages = [msg for msg in (found or []) if isinstance(msg, dict)]
        if limit > 0:
            return messages[-limit:]
        return messages

    async def read_above(
        self, limit: int = 10, channel_id: str = "", guild_id: str = ""
    ) -> list[dict[str, Any]]:
        """Подняться по переписке выше и прочитать, что там было.

        Когда её тегнули, а что было до тега — непонятно, она поднимает
        список сообщений и читает то, что выше. Так она понимает, к кому
        вообще обратились.
        """
        page = self._page
        watched = self._watched.get(str(channel_id)) if channel_id else None
        if watched is not None:
            # Читать надо там, где висит беседа с тегом: в другой вкладке
            # переписки может не быть вовсе.
            page = watched
        elif guild_id and channel_id and await self.open_server_channel(guild_id, channel_id):
            # Серверный канал: своей вкладки у него нет, открываем и читаем
            # там, а в личной переписке ничего не трогаем.
            page = await self.free_page()
        if page is None:
            page = await self.free_page()
        if page is None:
            return []
        before = await self._dom_list(MESSAGES_JS, page=page)
        try:
            await page.evaluate(SCROLL_UP_JS)
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: не подняла переписку: %s", exc)
            return []
        await page.wait_for_timeout(1200)
        after = await self._dom_list(MESSAGES_JS, page=page)
        known = {str(msg.get("text") or "") for msg in before}
        # Всё, чего раньше не было видно, — это и есть «выше». Порядок
        # документа: от старых к новым, так её проще читать.
        fresh = [msg for msg in after if str(msg.get("text") or "") not in known]
        if limit > 0:
            return fresh[:limit]
        return fresh

    # --- друзья: список и личка -------------------------------------------------

    async def friends_page(self) -> Any:
        """Открывает панель «Друзья» и возвращает вкладку, где она видна.

        Панель живёт в боковой полосе личных сообщений, поэтому вкладка
        навигации уходит в личные сообщения и там открывает «Друзья».
        """
        page = await self.free_page()
        if page is None:
            return None
        try:
            await page.goto(FRIENDS_URL, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            await page.wait_for_selector(FRIENDS_NAV, timeout=SERVER_PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - список друзей мог не открыться
            log.debug("Discord: не открылся список друзей: %s", exc)
            return None
        await self._click_friends_nav(page)
        await self._click_all_friends_tab(page)
        try:
            await page.wait_for_selector(FRIENDS_ITEM, timeout=SERVER_PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - список друзей не отрисовался
            log.debug("Discord: список друзей не отрисовался: %s", exc)
        await page.wait_for_timeout(600)
        return page

    async def list_friends(self) -> list[dict[str, Any]]:
        """Друзья в панели «Друзья»: кому она может написать в личку."""
        page = await self.friends_page()
        if page is None:
            return []
        friends = await self._dom_list(FRIENDS_JS, page=page)
        for friend in friends:
            name = str(friend.get("name") or "").strip()
            if not name:
                log.info("Discord: друг без имени: %s", friend.get("raw") or friend.get("id"))
                continue
            user_id = str(friend.get("id") or "").strip()
            if user_id:
                self._friend_names[user_id] = name
        return friends

    async def _click_friends_nav(self, page: Any) -> None:
        """Нажать «Друзья» в боковой полосе личных сообщений."""
        try:
            await page.locator(FRIENDS_NAV).first.click(timeout=8000)
            return
        except Exception as exc:  # noqa: BLE001 - пункт «Друзья» мог не нажаться
            log.debug("Discord: не нажала «Друзья»: %s", exc)
        # Запасной путь: пункт меню виден по надписи.
        for label in ("Друзья", "Friends"):
            try:
                await page.get_by_text(label, exact=True).first.click(timeout=4000)
                return
            except Exception:  # noqa: BLE001 - подпись могла не совпасть
                continue

    async def _click_all_friends_tab(self, page: Any) -> None:
        """Включить «Все»: по умолчанию панель показывает только тех, кто онлайн.

        Без этого офлайн-друг в списке не виден, а написать ему всё равно можно.
        """
        for label in ("Все", "All"):
            try:
                await page.get_by_role("tab", name=label, exact=True).first.click(timeout=4000)
                await page.wait_for_timeout(500)
                return
            except Exception:  # noqa: BLE001 - вкладка могла не найтись
                continue
        for label in ("Все", "All"):
            try:
                await page.get_by_text(label, exact=True).first.click(timeout=4000)
                await page.wait_for_timeout(500)
                return
            except Exception:  # noqa: BLE001 - подпись могла не совпасть
                continue
        try:
            await page.locator('[role="tab"]').nth(1).click(timeout=4000)
            await page.wait_for_timeout(500)
        except Exception as exc:  # noqa: BLE001 - вкладка не переключилась
            log.debug("Discord: не переключила вкладку друзей: %s", exc)

    async def open_friend_dm(self, name: str) -> dict[str, Any]:
        """Открыть личку с другом: из списка бесед, а если её нет — из «Друзей»."""
        # Довольно часто беседа уже есть в списке — тогда её открываем своей
        # вкладкой и панель друзей не трогаем.
        chat = _pick_chat(await self.list_dms(), name)
        if chat is not None:
            channel_id = str(chat.get("id") or "")
            page = await self.chat_page(channel_id)
            if page is not None:
                return {"ok": True, "id": channel_id, "friend": str(chat.get("name") or name)}
        # Беседы нет: ищем друга в панели «Друзья» и открываем личку оттуда.
        return await self._open_friend_from_panel(name)

    async def _open_friend_from_panel(self, name: str) -> dict[str, Any]:
        """Открыть личку с другом через панель «Друзья» в окне."""
        page = await self.friends_page()
        if page is None:
            return {"ok": False, "reason": "окно браузера не открыто"}
        found = await page.evaluate(FRIEND_FIND_JS, name)
        if not isinstance(found, dict) or not found.get("ok"):
            reason = "не нашла друга с таким именем"
            if isinstance(found, dict) and found.get("reason"):
                reason = str(found["reason"])
            return {"ok": False, "reason": reason}
        try:
            await page.locator('[data-companion-friend="1"]').click(timeout=8000)
        except Exception as exc:  # noqa: BLE001 - друг мог не нажаться
            log.debug("Discord: не нажала на друга: %s", exc)
        if not await self._wait_composer(page, 8000):
            # Запасной путь: беседа открывается и по id пользователя.
            user_id = str(found.get("id") or "")
            if not user_id:
                return {"ok": False, "reason": "не открылась беседа с другом"}
            try:
                await page.goto(
                    CHAT_URL.format(channel_id=user_id),
                    wait_until="domcontentloaded",
                    timeout=PAGE_TIMEOUT_MS,
                )
            except Exception as exc:  # noqa: BLE001 - беседа могла не открыться
                log.debug("Discord: не открыла беседу с другом: %s", exc)
                return {"ok": False, "reason": f"не открылась беседа: {exc}"}
            if not await self._wait_composer(page, 15000):
                return {"ok": False, "reason": "не открылась беседа с другом"}
        channel_id = self.current_location(page)[1]
        # Вкладка открылась в беседе: слушать её, если ещё не слушается.
        await self.watch_chat(page, channel_id)
        return {
            "ok": True,
            "id": channel_id,
            "friend": str(found.get("name") or name),
            "user_id": str(found.get("id") or ""),
        }

    async def watch_chat(self, page: Any, channel_id: str = "") -> None:
        """Следить за беседой в вкладке: её ответ должен прийти в диалог.

        Одна беседа — один слушатель. Вторая вкладка на ту же переписку дала бы
        дубликаты: одно и то же сообщение приходило бы в диалог дважды.
        """
        if page is None or self._message_handler is None:
            return
        channel_id = str(channel_id or "") or self.current_location(page)[1]
        if not channel_id:
            return
        listener = self._watched.get(channel_id)
        if listener is not None and listener is not page and not await self._listener_alive(
            listener, channel_id
        ):
            listener = None
        if listener is not None and listener is not page:
            log.info("Discord: беседа %s уже слушается", channel_id)
            return
        self._watched[channel_id] = page
        try:
            await page.expose_function("__companionMessage", self._message_handler)
        except Exception as exc:  # noqa: BLE001 - подписка на беседу не вышла
            log.debug("Discord: не подписалась на беседу: %s", exc)
        # Наблюдение живёт в самой странице и умирает при переходе на другой
        # адрес, поэтому ставим его заново каждый раз: скрипт сам понимает,
        # если уже стоит, а взвод отмечает видимое как историю.
        await self.install_watch(page)
        await self.arm_watch(8000, page=page, last_seen_id=self._last_seen_id(channel_id))
        log.info("Discord: слежу за беседой %s", channel_id)

    def _last_seen_id(self, channel_id: str) -> int:
        """Номер последнего прочитанного сообщения в беседе (0 — не знаем)."""
        if self._last_seen is None:
            return 0
        try:
            return int(self._last_seen(channel_id) or 0)
        except Exception as exc:  # noqa: BLE001 - номер не прочитался
            log.debug("Discord: не узнала номер прочитанного: %s", exc)
            return 0

    async def _wait_composer(self, page: Any, timeout_ms: int = 15000) -> bool:
        """Появилось ли поле ввода: значит, беседа открылась."""
        if page is None:
            return False
        try:
            await page.wait_for_selector(COMPOSER, timeout=timeout_ms)
            return True
        except Exception:  # noqa: BLE001 - просто не дождались
            return False

    async def _api_get(self, path: str) -> Any:
        """Запрос к API Discord изнутри окна."""
        page = self._page
        if page is None:
            return None
        try:
            return await page.evaluate(API_GET_JS, path)
        except Exception as exc:  # noqa: BLE001 - запрос мог не пройти
            log.debug("Discord: запрос %s не удался: %s", path, exc)
            return None

    async def message_from_api(
        self, channel_id: str, message_id: str
    ) -> dict[str, Any] | None:
        """Сообщение из API: запасной путь, если в окне не разобрался адрес.

        В разметке картинка может быть ещё не загружена, а в ответе API у
        вложения всегда есть настоящий адрес. Запрос идёт из самой страницы,
        поэтому выглядит как действие веб-клиента, а не стороннего бота.
        """
        channel_id = str(channel_id or "").strip()
        message_id = str(message_id or "").strip()
        if not channel_id or not message_id:
            return None
        result = await self._api_get(f"/channels/{channel_id}/messages/{message_id}")
        if not isinstance(result, dict) or not result.get("ok"):
            status = result.get("status") if isinstance(result, dict) else "?"
            log.info(
                "Discord: API сообщения %s ответил %s",
                message_id,
                status,
            )
            return None
        message = result.get("data")
        if not isinstance(message, dict):
            log.info("Discord: API сообщения %s вернул пустой ответ", message_id)
            return None
        return message

    async def _dom_list(self, script: str, page: Any = None) -> list[dict[str, Any]]:
        """Список прямо из разметки окна: запасной путь, если API не ответил."""
        target = page if page is not None else self._page
        if target is None:
            return []
        try:
            found = await target.evaluate(script)
        except Exception as exc:  # noqa: BLE001 - разметка могла поменяться
            log.debug("Discord: не разобрала список в окне: %s", exc)
            return []
        return [item for item in (found or []) if isinstance(item, dict)]

    async def someone_typing(self, page: Any = None) -> bool:
        """Печатает ли сейчас собеседник.

        Индикатор Discord виден прямо в окне, и он честнее любого таймера:
        человек дробит ответ на части — и между частями он печатает. Увидев
        это, она понимает, что контекст неполон, и ждёт, а не отвечает в пустоту.
        """
        target = page or self._page
        if target is None:
            return False
        try:
            return bool(
                await target.evaluate(
                    """() => {
                        const el = document.querySelector(
                            '[data-testid="channel-typing-indicator"], '
                            + '[data-testid="typing-indicator"]'
                        );
                        return !!(el && (el.innerText || '').trim());
                    }"""
                )
            )
        except Exception as exc:  # noqa: BLE001 - вкладку могли переключить
            log.debug("Discord: не поняла, печатает ли собеседник: %s", exc)
            return False

    async def show_typing(self, channel_id: str) -> bool:
        """Показать «печатает…» как человек: просто коснуться поля ввода.

        Discord показывает индикатор по событиям ввода, поэтому настоящий
        пробел с последующим удалением — ровно то, что делает человек.
        """
        page = self._page
        if page is None or not self.logged_in:
            return False
        if self.current_channel_id() != str(channel_id):
            return False  # не будем уводить окно в другую беседу
        try:
            composer = page.locator(COMPOSER).last
            await composer.click(timeout=5000)
            await page.keyboard.type(" ")
            await page.keyboard.press("Backspace")
            return True
        except Exception as exc:  # noqa: BLE001 - индикатор не показался
            log.debug("Discord: не показала «печатает…»: %s", exc)
            return False

    # --- отправка -------------------------------------------------------------

    async def send(
        self, channel_id: str, chunks: list[str], dedupe: bool = False
    ) -> dict[str, Any]:
        """Написать в личку как человек: открыть беседу, напечатать, отправить.

        dedupe — повторная отправка: если такое сообщение уже в беседе, оно
        не отправляется заново.

        Возвращает id отправленного сообщения — по нему потом можно поставить
        реакцию «принято» через обычный API.
        """
        async with self._send_lock:
            page = await self.chat_page(channel_id)
            if page is None:
                raise DiscordBrowserError("не открылась беседа")
            try:
                return await self._send(page, "", channel_id, chunks, dedupe=dedupe)
            except DiscordBrowserError:
                raise
            except Exception as exc:
                # Окно могли закрыть посреди набора. Это не «ошибка отправки»,
                # а «писать нечем» — так и и говорим, иначе панель решит,
                # будто реплика ушла.
                self._note_window_gone(exc)
                raise DiscordBrowserError(f"окно браузера не справилось: {exc}") from exc

    async def send_to(
        self, guild_id: str, channel_id: str, chunks: list[str], dedupe: bool = False
    ) -> dict[str, Any]:
        """Написать в серверный канал — в отдельной вкладке.

        Личная переписка от этого не страдает: она остаётся в первой вкладке.
        """
        async with self._send_lock:
            page = await self.free_page()
            if page is None:
                raise DiscordBrowserError("окно браузера не открыто")
            try:
                return await self._send(page, guild_id, channel_id, chunks, dedupe=dedupe)
            except DiscordBrowserError:
                raise
            except Exception as exc:
                self._note_window_gone(exc)
                raise DiscordBrowserError(f"окно браузера не справилось: {exc}") from exc

    async def send_to_friend(self, name: str, chunks: list[str]) -> dict[str, Any]:
        """Написать другу в личку — открыть беседу и напечатать как человек.

        Друг может быть и в списке бесед, и только в списке друзей: сначала
        она ищет беседу, потом панель «Друзья». Писать при этом она идёт в
        вкладку беседы — так её ответ никуда не сбивается.
        """
        async with self._send_lock:
            opened = await self.open_friend_dm(name)
            if not opened.get("ok"):
                raise DiscordBrowserError(
                    str(opened.get("reason") or "не открылась беседа с другом")
                )
            channel_id = str(opened.get("id") or "")
            page = await self.chat_page(channel_id)
            if page is None or not channel_id:
                raise DiscordBrowserError("не открылась беседа с другом")
            try:
                return await self._send(page, "", channel_id, chunks)
            except DiscordBrowserError:
                raise
            except Exception as exc:
                self._note_window_gone(exc)
                raise DiscordBrowserError(f"окно браузера не справилось: {exc}") from exc

    async def send_file(
        self,
        channel_id: str,
        path: str,
        caption: str = "",
        guild_id: str = "",
    ) -> dict[str, Any]:
        """Отправить файл в беседу: снимок экрана, картинку, документ.

        Файл кладётся в поле ввода как вложение, подпись набирается рядом,
        и всё уходит одним сообщением — как человек отправляет картинку.
        """
        target = _file_ready(path)
        if target is None:
            raise DiscordBrowserError("файла нет")
        async with self._send_lock:
            page = await self.chat_page(channel_id) if not guild_id else await self.free_page()
            if page is None:
                raise DiscordBrowserError("окно браузера не открыто")
            try:
                return await self._send_file(page, guild_id, channel_id, target, caption)
            except DiscordBrowserError:
                raise
            except Exception as exc:
                self._note_window_gone(exc)
                log.error("Discord: не отправила файл: %s", exc, exc_info=True)
                raise DiscordBrowserError(f"окно браузера не справилось: {exc}") from exc

    async def _send_file(
        self,
        page: Any,
        guild_id: str,
        channel_id: str,
        target: Path,
        caption: str,
    ) -> dict[str, Any]:
        await self._prepare_chat(page, guild_id, channel_id)
        await self._attach_file(page, target)
        name = target.name
        # Вложение должно появиться в поле ввода и догрузиться.
        try:
            await page.wait_for_function(ATTACH_READY_JS, arg=name, timeout=30000)
        except Exception as exc:  # не дождались
            raise DiscordBrowserError("файл не прикрепился") from exc
        text = str(caption or "").strip()
        if text:
            await self._type_and_verify(page, text)
            await self._pause(int(self.message_pause_seconds * 500))
        await page.keyboard.press("Enter")
        message_id = await self._wait_for_attachment(page, name)
        if not message_id:
            # Поле очистилось — значит, Enter сработал, а сообщение просто
            # не отрисовалось сразу.
            left = _clean_field(await self._composer_text(page)).strip()
            if left:
                raise DiscordBrowserError("сообщение с файлом не появилось в беседе")
            message_id = await self._last_message_id(page)
        log.info("Discord: отправила файл %s", name)
        return {"id": message_id, "file": name, "caption": text}

    async def _prepare_chat(self, page: Any, guild_id: str, channel_id: str) -> None:
        """Открыть нужную беседу и дождаться поля ввода."""
        if page is None:
            raise DiscordBrowserError("окно браузера не открыто")
        if not self.logged_in and not await self.check_login():
            raise DiscordBrowserError("в окне нет входа в аккаунт")
        target = (str(guild_id or ""), str(channel_id))
        if self.current_location(page) != target:
            url = (
                GUILD_URL.format(guild_id=guild_id, channel_id=channel_id)
                if guild_id
                else CHAT_URL.format(channel_id=channel_id)
            )
            await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            if not guild_id:
                # В личке ещё и наблюдение: входящие не должны потеряться.
                await self.watch_chat(page, channel_id)
        try:
            await page.wait_for_selector(COMPOSER, timeout=30000)
        except Exception as exc:
            if await self._captcha_visible(page):
                raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера") from exc
            if self._note_window_gone(exc):
                raise DiscordBrowserError("окно браузера закрыто") from exc
            raise DiscordBrowserError("не нашлось поле ввода в беседе") from exc

    async def _attach_file(self, page: Any, target: Path) -> None:
        """Положить файл в поле ввода.

        Сначала пробуем поле для файла, если оно уже есть в странице: так
        файл уходит сразу. Иначе — кнопка вложения и диалог выбора файла.
        """
        if await self._set_file_input(page, target):
            return
        chooser = None
        for attempt in range(3):
            try:
                async with page.expect_file_chooser(timeout=8000) as info:
                    await page.evaluate(ATTACH_CLICK_JS, list(ATTACH_LABELS))
                chooser = await info.value
                break
            except Exception:  # noqa: BLE001 - диалог не открылся
                # Кнопка «+» сперва открывает меню: там отдельный пункт про файл.
                await page.evaluate(ATTACH_MENU_JS, list(ATTACH_LABELS))
                if attempt == 2:
                    break
        if chooser is None:
            raise DiscordBrowserError("не получилось открыть выбор файла")
        await chooser.set_files(str(target))

    async def _set_file_input(self, page: Any, target: Path) -> bool:
        """Положить файл прямо в поле выбора файла, если оно есть на странице."""
        try:
            inputs = page.locator("input[type=file]")
            # count() в async-API Playwright — ожидание: без await вернётся
            # coroutine, и любое сравнение с числом упадёт.
            count = await inputs.count()
        except Exception:  # noqa: BLE001 - страница могла закрыться
            return False
        for index in range(min(count, 4)):
            try:
                await inputs.nth(index).set_input_files(str(target), timeout=8000)
                return True
            except Exception:  # noqa: BLE001 - это не то поле
                continue
        return False

    async def _wait_for_attachment(self, page: Any, name: str, timeout_ms: int = 25000) -> str:
        """Дождаться сообщения с файлом и вернуть его id."""
        try:
            await page.wait_for_function(ATTACH_SENT_JS, arg=name, timeout=timeout_ms)
        except Exception:  # noqa: BLE001 - просто не дождались
            return ""
        last = page.locator(MESSAGE_ITEM).last
        list_id = str(await last.get_attribute("data-list-item-id") or "")
        return list_id.rsplit("-", 1)[-1] if list_id else ""

    def _note_window_gone(self, exc: Exception) -> bool:
        """Окно закрыли или оно упало: дальше писать нечем.

        Сервис продолжает работать, но Discord для неё замолкает, пока окно
        не откроют заново.
        """
        text = str(exc).lower()
        if "closed" not in text and "target page" not in text:
            return False
        self._page = None
        self.logged_in = False
        self.last_error = "окно браузера закрыто"
        log.error("Discord: окно браузера закрыто — писать пока нечем")
        return True

    async def _send(
        self,
        page: Any,
        guild_id: str,
        channel_id: str,
        chunks: list[str],
        dedupe: bool = False,
    ) -> dict[str, Any]:
        await self._prepare_chat(page, guild_id, channel_id)

        if dedupe:
            # Повторная отправка: если такое сообщение уже в беседе, второй раз
            # не пишем — иначе в чате появляются дубли.
            existing = await self._existing_message_id(page, chunks)
            if existing:
                log.info("Discord: такое сообщение уже в беседе — повторно не отправляю")
                return {
                    "id": existing.rsplit("-", 1)[-1],
                    "chunks": list(chunks),
                    "duplicate": True,
                }

        for index, chunk in enumerate(chunks):
            await self._type_and_verify(page, chunk)
            # Перед отправкой — пауза: человек не жмёт Enter мгновенно.
            await self._pause(int(self.message_pause_seconds * 500))
            await page.keyboard.press("Enter")
            list_id = await self._wait_for_message(page, chunk)
            if not list_id:
                if await self._captcha_visible(page):
                    raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера")
                # Сообщение могло уйти, а список беседы — не показать его:
                # Discord рисует отправленное не мгновенно. Раньше это читалось
                # как «не дошло», и реплику клали в очередь на повтор — так
                # она уходила вторым, третьим и пятым сообщением.
                # Если поле ввода опустело, значит Enter сработал и текст ушёл.
                left = _clean_field(await self._composer_text(page)).strip()
                if left:
                    raise DiscordBrowserError("сообщение не появилось в беседе")
                log.warning(
                    "Discord: сообщение не отрисовалось, но поле очистилось — считаю отправленным"
                )
                list_id = await self._last_message_id(page)
            if await self._message_failed(page, list_id):
                # Discord показал сообщение, но отправить не смог: аккаунт
                # ограничен. Правду говорим — «доставлено» здесь неправда.
                raise DiscordMessageNotDelivered(
                    "Discord не доставил сообщение: аккаунт ограничен"
                )
            sent = await self._sent_text(page, list_id)
            if sent and not _same_text(sent, chunk):
                log.warning(
                    "Discord: отправленное отличается от задуманного: %s",
                    _describe_difference(sent, chunk),
                )
            if index + 1 < len(chunks):
                # Между частями одного сообщения — пауза, как у человека.
                await asyncio.sleep(self.message_pause_seconds)

        last = page.locator(MESSAGE_ITEM).last
        list_id = str(await last.get_attribute("data-list-item-id") or "")
        # В списке id выглядит как chat-messages___chat-messages-<канал>-<сообщение>
        message_id = list_id.rsplit("-", 1)[-1] if list_id else ""
        return {"id": message_id, "chunks": list(chunks)}

    async def _type_and_verify(self, page: Any, chunk: str, attempts: int = 2) -> None:
        """Набирает текст и сверяет, что в поле он целый.

        Discord хранит черновик: если набор оборвался (окно закрыли, сеть
        отвалилась), текст остаётся в поле, и следующий набор ложится поверх
        него — получается перепутанная реплика. Поэтому перед набором поле
        чистим, а после — сверяем. Отправить перепутанное хуже, чем не
        отправить вовсе.

        Быстрый набор теряет буквы: в логе видно, как из живой реплики
        пропадают символы, и она не уходит вовсе. Поэтому вторая попытка
        медленнее, а последняя — вставка целиком: сообщение важнее способа.
        """
        for attempt in range(attempts + 1):
            await self._clear_composer(page)
            if attempt < attempts:
                await self._type_text(page, chunk, slow=2.0**attempt)
            else:
                # Последний шанс: вставить одним куском. Так буквы не теряются.
                await self._paste_text(page, chunk)
            full = _clean_field(await self._composer_text(page))
            visible = _clean_field(await self._composer_visible_text(page))
            if _same_text(full, chunk) or _same_text(visible, chunk):
                # Текст тот же. Но если пробелы съехали — реплика выйдет кривой.
                if len(visible) >= len(chunk) and not _same_spacing(visible, chunk):
                    log.warning(
                        "Discord: в тексте съехали пробелы: %s",
                        _describe_difference(visible, chunk),
                    )
                return
            log.warning(
                "Discord: в поле не то, что задумано (попытка %d из %d): %s",
                attempt + 1,
                attempts + 1,
                _describe_difference(full, chunk),
            )
        raise DiscordBrowserError("текст в поле не совпал с задуманным — не отправляю")

    async def _paste_text(self, page: Any, text: str) -> None:
        """Вставить текст целиком, без посимвольного набора.

        Discord принимает вставку одним куском: буквы не теряются, а переносы
        остаются переносами. Это запасной путь на случай, когда набор теряет
        символы, а не обычный: обычно она печатает как человек.
        """
        await page.keyboard.insert_text(text)

    async def _clear_composer(self, page: Any) -> None:
        """Опустошает поле ввода: там может лежать чужой черновик."""
        try:
            composer = page.locator(COMPOSER).last
            await composer.click(timeout=5000)
            await page.keyboard.press("Control+A")
            await page.keyboard.press("Delete")
            await page.wait_for_timeout(200)
        except Exception as exc:  # noqa: BLE001 - поле не очистилось
            log.debug("Discord: не получилось очистить поле ввода: %s", exc)
            return
        left = _clean_field(await self._composer_text(page)).strip()
        if left:
            log.warning("Discord: поле ввода не опустело: %r", left[:80])

    async def _composer_text(self, page: Any) -> str:
        """Что сейчас в поле ввода.

        Именно textContent, а не innerText: innerText отдаёт только видимую
        часть длинного текста, и сверка сломалось бы на длинных репликах.
        """
        try:
            return str(
                await page.evaluate(
                    """(sel) => {
                        const els = document.querySelectorAll(sel);
                        const last = els[els.length - 1];
                        return last ? (last.textContent || '') : '';
                    }""",
                    COMPOSER,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001 - поле не прочиталось
            log.debug("Discord: не прочитала поле ввода: %s", exc)
            return ""

    async def _composer_visible_text(self, page: Any) -> str:
        """Текст поля так, как его видно: с переносами строк.

        innerText отдаёт переносы (Shift+Enter) и невидимые пробелы Discord
        вместо обычных — по нему видно, съехал ли пробел.
        """
        try:
            return str(
                await page.evaluate(
                    """(sel) => {
                        const els = document.querySelectorAll(sel);
                        const last = els[els.length - 1];
                        return last ? (last.innerText || '') : '';
                    }""",
                    COMPOSER,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001 - текст поля не прочитался
            log.debug("Discord: не прочитала видимый текст поля: %s", exc)
            return ""

    async def _sent_text(self, page: Any, list_id: str) -> str:
        """Текст уже отправленного сообщения: что Discord показал в переписке."""
        if page is None or not list_id:
            return ""
        try:
            return str(
                await page.evaluate(
                    """(id) => {
                        const el = document.querySelector('[data-list-item-id="' + id + '"]');
                        if (!el) return '';
                        const body = el.querySelector('[id^="message-content-"]');
                        return body ? (body.innerText || '') : '';
                    }""",
                    list_id,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001 - последнее сообщение не прочиталось
            log.debug("Discord: не прочитала отправленное сообщение: %s", exc)
            return ""

    async def _type_text(self, page: Any, text: str, slow: float = 1.0) -> None:
        """Печатает как человек: посимвольно, с разной паузой и паузами между словами.

        Discord смотрит на ритм клавиш: ровный быстрый набор выглядит как
        автоматизация, и аккаунт за это метит. Поэтому пауза между символами
        всякая разная, а средняя скорость набора — как у живого человека.
        slow — во сколько раз медленнее печатать (вторая попытка после сбоя).
        """
        for line_index, line in enumerate(text.split("\n")):
            if line_index:
                # Обычный Enter отправляет сообщение, поэтому перенос строки —
                # это Shift+Enter.
                await page.keyboard.press("Shift+Enter")
                await self._pause(self.word_pause_ms * slow)
            words = line.split(" ")
            for word_index, word in enumerate(words):
                if word:
                    await self._type_word(page, word, slow=slow)
                if word_index < len(words) - 1:
                    await page.keyboard.press("Space")
                    await self._pause(self.word_pause_ms * slow)

    async def _type_word(self, page: Any, word: str, slow: float = 1.0) -> None:
        """Одно слово посимвольно: у человека пауза между буквами всякая разная."""
        for char in word:
            await page.keyboard.type(char)
            await asyncio.sleep(self._char_delay_ms() * slow / 1000)

    def _char_delay_ms(self) -> float:
        """Пауза перед очередной буквой, мс: разброс вокруг средней.

        Средняя берётся с поправкой на скорость: typing_delay_ms — это база,
        а typing_speed_factor говорит, во сколько раз набор быстрее неё.
        """
        mean = self.typing_delay_ms / self.typing_speed_factor
        spread = mean * self.typing_jitter
        return max(1.0, mean + random.uniform(-spread, spread))

    async def _pause(self, base_ms: float) -> None:
        """Пауза с разбросом: одинаковые интервалы выдают автоматизацию."""
        if base_ms <= 0:
            return
        await asyncio.sleep(base_ms * random.uniform(0.5, 1.6) / 1000)

    async def _wait_for_message(self, page: Any, chunk: str, timeout_ms: int = 20000) -> str:
        """Ждёт, пока отправленное сообщение появится в списке беседы.

        Проверяем все видимые сообщения, а не только последнее: он успевает
        написать в ответ, и тогда наше сообщение — предпоследнее. Проверка
        «только последнего» выглядела бы как «сообщение не дошло», и реплику
        брали бы в очередь на повтор — а она уже ушла.

        Возвращает id элемента.
        """
        if page is None:
            return ""
        needle = " ".join(chunk.split())[:60]
        try:
            await page.wait_for_function(
                """(text) => {
                    const items = document.querySelectorAll('[data-list-item-id]');
                    for (const el of items) {
                        const body = el.querySelector('[id^="message-content-"]') || el;
                        if ((body.innerText || '').replace(/\\s+/g, ' ').includes(text)) {
                            return true;
                        }
                    }
                    return false;
                }""",
                arg=needle,
                timeout=timeout_ms,
            )
        except Exception:  # noqa: BLE001 - просто не дождались
            return ""
        try:
            return str(
                await page.evaluate(
                    """(text) => {
                        const items = document.querySelectorAll(
                            '[data-list-item-id^="chat-messages___chat-messages-"]');
                        for (const el of items) {
                            const body = el.querySelector('[id^="message-content-"]') || el;
                            if ((body.innerText || '').replace(/\\s+/g, ' ').includes(text)) {
                                return el.getAttribute('data-list-item-id') || '';
                            }
                        }
                        return '';
                    }""",
                    needle,
                )
                or ""
            )
        except Exception:  # noqa: BLE001 - текст сообщения не прочитался
            return ""

    async def _last_message_id(self, page: Any) -> str:
        """Id последнего сообщения в беседе (пусто, если списка нет)."""
        try:
            last = page.locator(MESSAGE_ITEM).last
            return str(await last.get_attribute("data-list-item-id") or "")
        except Exception as exc:  # noqa: BLE001 - id последнего сообщения не взялся
            log.debug("Discord: не получилось взять id последнего сообщения: %s", exc)
            return ""

    async def _existing_message_id(self, page: Any, chunks: list[str]) -> str:
        """Есть ли в беседе уже такое же сообщение.

        Нужно для повторной отправки: если сообщение ушло, а подтверждения мы
        не дождались, отправлять его снова нельзя — получится дубль.
        """
        needles = [" ".join(chunk.split())[:60] for chunk in chunks if chunk.strip()]
        if not needles:
            return ""
        try:
            return str(
                await page.evaluate(
                    """(needles) => {
                        const items = document.querySelectorAll('[data-list-item-id]');
                        for (let i = items.length - 1; i >= 0; i--) {
                            const el = items[i];
                            const body = el.querySelector('[id^="message-content-"]') || el;
                            const text = (body.innerText || '').replace(/\\s+/g, ' ');
                            for (const needle of needles) {
                                if (text.includes(needle)) {
                                    return el.getAttribute('data-list-item-id') || '';
                                }
                            }
                        }
                        return '';
                    }""",
                    needles,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001 - сообщение не нашлось
            log.debug("Discord: не получилось проверить, есть ли такое сообщение: %s", exc)
            return ""

    async def _message_failed(self, page: Any, list_id: str, wait_ms: int = 2000) -> bool:
        """Не доставил ли Discord сообщение: он красит такие красным (isFailed).

        Пока сообщение только нарисовано, ответа от сервера ещё нет — поэтому
        ждём и смотрим, не пометил ли его Discord.
        """
        if page is None or not list_id:
            return False
        try:
            await page.wait_for_timeout(wait_ms)
            return bool(
                await page.evaluate(
                    """(id) => {
                        const el = document.querySelector('[data-list-item-id="' + id + '"]');
                        if (!el) return false;
                        const body = el.querySelector('[id^="message-content-"]');
                        return !!(body && body.className.includes('isFailed'));
                    }""",
                    list_id,
                )
            )
        except Exception as exc:  # noqa: BLE001 - доставку не проверить
            log.debug("Discord: не получилось проверить доставку: %s", exc)
            return False

    async def _captcha_visible(self, page: Any = None) -> bool:
        """Показана ли проверка: капча живёт в отдельном фрейме."""
        page = page or self._page
        if page is None:
            return False
        try:
            return await page.locator(CAPTCHA_FRAME).count() > 0
        except Exception:  # noqa: BLE001 - капчу не посчитать
            return False

    # --- состояние ------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Состояние окна для панели."""
        return {
            "running": self._context is not None and self._page is not None,
            "logged_in": self.logged_in,
            "error": self.last_error,
            "profile": str(self.profile_dir),
        }

    async def screenshot(self) -> bytes:
        """Снимок окна: видно, что она видит сама и куда смотрит."""
        page = self._page
        if page is None:
            return b""
        try:
            return await page.screenshot(type="png")
        except Exception as exc:  # noqa: BLE001 - снимок не критичен
            log.debug("Discord: не получилось снять окно: %s", exc)
            return b""

    async def describe(self) -> dict[str, Any]:
        """Состояние окна плюс страница: видно, куда он сейчас смотрит."""
        data = self.status()
        page = self._page
        if page is None:
            return data
        await self.check_login()
        data["logged_in"] = self.logged_in
        try:
            data["url"] = page.url
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            data["url_error"] = str(exc)[:120]
        try:
            data["title"] = await page.title()
        except Exception as exc:  # noqa: BLE001 - заголовок не прочитался
            data["title_error"] = str(exc)[:120]
        for name, expr in _PAGE_PROBES.items():
            try:
                data[name] = await page.evaluate(expr)
            except Exception as exc:  # noqa: BLE001 - проба не выполнилась
                data[f"{name}_error"] = str(exc)[:120]
        return data


__all__ = [
    "DiscordBrowser",
    "DiscordBrowserCaptcha",
    "DiscordBrowserError",
    "DiscordMessageNotDelivered",
    "find_chrome",
]
