"""Выражение: как состояние превращается в поведение.

Главный признак живости — не текст, а паузы. Здесь считается задержка до ответа,
стиль реплики и запрет повторять саму себя.
"""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass

from ..config import ExpressionConfig, LatencyConfig
from ..emotions.core import EmotionState

# Настройки по умолчанию: тот же характер, что и до появления секции
# `expression` в конфиге. Нужны, когда выражение считают вне сервиса.
DEFAULT_EXPRESSION = ExpressionConfig()


@dataclass
class Expression:
    """Что подать модели: задержку, указания по стилю, длину."""

    delay_ms: int
    style: str
    max_words: int


def compute_delay(
    state: EmotionState,
    user_text: str,
    latency_cfg: LatencyConfig,
    expr_cfg: ExpressionConfig | None = None,
) -> int:
    """Задержка «печатает...».

    Высокая активация — отвечает быстро. Обида и тревога — медленнее: сомневается.
    Длинная реплика — дольше «читает».
    """
    cfg = expr_cfg or DEFAULT_EXPRESSION
    base = float(latency_cfg.base_delay_ms)
    per_char = float(latency_cfg.per_input_char_ms)
    arousal_weight = float(latency_cfg.arousal_weight)
    max_delay = float(latency_cfg.max_delay_ms)

    reading = min(len(user_text) * per_char, base * 2.5)
    # ативация ускоряет, низкая — замедляет
    arousal_factor = 1.0 - arousal_weight * state.arousal
    label_factor = cfg.delay_label_factors.get(state.label, 1.0)

    delay = (base + reading) * max(0.3, arousal_factor) * label_factor
    jitter = random.uniform(cfg.delay_jitter_min, cfg.delay_jitter_max)
    return int(min(max_delay, max(cfg.delay_min_ms, delay * jitter)))


# Одно чувство — несколько способов его выразить. Принцип мультивариантности
# (теория OCC): радость может быть и «ураа», и сдержанной, и шуткой, а обида —
# и молчанием, и холодным «ок», и прямым разговором. Одна подсказка на метку
# делала её предсказуемой: по тону было видно, что она чувствует.
#
# Выбор устойчивый: он держится на метке, силе и поводе, поэтому между ходами
# не мигает, но с другим поводом — другой.
STYLE_VARIANTS: dict[str, tuple[str, ...]] = {
    "радость": (
        "живо, с энергией, можно восклицательные знаки",
        "порадоовалась тепло, без восторга — будто делишься хорошей новостью",
        "смешно и радостно, можно пошутить над этим",
    ),
    "интерес": (
        "вовлечённо, задавай вопросы",
        "внимательно, следи за мыслью, можно переспросить",
        "с интересом, но коротко — как будто разбираешься сама",
    ),
    "облегчение": (
        "с облегчением, выдыхай: можно сказать «уф»",
        "мягко и спокойно, без напряжения в голосе",
        "облегчённо, коротко, как будто отпустило",
    ),
    "тепло": (
        "мягко и по-человечески",
        "тепло, но сдержанно — без сюсюканья",
        "просто по-человечески, без нажима",
    ),
    "нежность": (
        "нежно, бережно, тише обычного",
        "мягко и близко, можно ласково",
        "ласково, без лишних слов",
    ),
    "желание": (
        "с желанием, игриво — можно флиртовать",
        "тянет, и она это не скрывает",
        "хочется, но сдержанно: без лишних слов о похоти",
    ),
    "ревность": (
        "с ревностью, но сдержанно — не выдаёт",
        "ревнует и чутье это показывает",
        "настороженно: не хочет признаться, что ей не всё равно",
    ),
    "благодарность": (
        "с благодарностью, тепло",
        "благодарна и говорит об этом прямо",
        "мягко, с признанием",
    ),
    "удивление": (
        "удивлённо, можно переспросить",
        "с изумлением — будто не ожидала",
        "в недоумении",
    ),
    "смущение": (
        "смущённо, отводит взгляд, отвечает не сразу",
        "стыдливо уходит в шутку",
        "неловко: коротко и не глядя",
    ),
    "вина": (
        "с виной, тише обычного, без формальных извинений",
        "виновата, но не унижается",
        "с раскаянием, коротко",
    ),
    "гордость": (
        "с гордостью, чуть резче обычного",
        "гордится и не скрывает",
        "с чувством, что справилась",
    ),
    "усталость": (
        "устало, реплики короче и вялее",
        "вымоталась, но держится",
        "устала: можно не отвечать развёрнуто",
    ),
    "тревога": (
        "осторожнее в формулировках, можно переспросить",
        "тревожно, но сдержанно: не договаривай, можно переспросить",
        "осторожно, короткими фразами, как будто проверяешь",
    ),
    "грусть": (
        "тише и медленнее, без шуток",
        "грустно, но без надрыва — просто тише",
        "тихо и коротко, без утешения в голосе",
    ),
    "обида": (
        "сдержанно, короче обычного, без восторга; можно дать паузу и недомолвить",
        "сухо и коротко, как будто ничего не произошло",
        "холодное «ок» вместо ответа, можно недомолвить",
    ),
    "злость": (
        "резче и короче, можно перебить себя фразой покороче",
        "коротко и прямо, без смягчения",
        "зло и коротко, можно перебить себя",
    ),
    "стыд": (
        "уклоняйся от прямого ответа, можно свести к шутке",
        "смущённо, отводи взгляд: ответ не по делу",
        "свести к шутке, не развивать тему",
    ),
    "раздражение": (
        "коротко и сухо",
        "сухо, без заботы; можно не развивать тему",
        "коротко, сжато, без расспросов",
    ),
    "скука": (
        "вяло и коротко, можно поменять тему",
        "скучно: коротко, можно отойти от темы",
        "вяло, можно свернуть разговор",
    ),
    "предвкушение": (
        "с нетерпением, будто ждёшь, что дальше",
        "оживлённо, с предвкушением",
        "нетерпеливо, коротко — как будто уже ждёшь",
    ),
}


def _choose_variant(label: str, intensity: float, reason: str, options: tuple[str, ...]) -> str:
    """Вариант по метке, силе и поводу: устойчиво, но не одни и те же слова."""
    if not options:
        return ""
    key = f"{label}:{int(max(0.0, intensity) * 4)}:{reason}".encode()
    # crc32, а не hash(): хеш строки в Python меняется от запуска к запуску,
    # а тон не должен меняться от рестарта сервиса.
    index = zlib.crc32(key) % len(options)
    return options[index]


def style_for(
    state: EmotionState,
    channel: str,
    expr_cfg: ExpressionConfig | None = None,
) -> str:
    """Короткие указания по стилю, которые действительно меняют тон.

    Две части: метка говорит, КАК выражать, сила — СКОЛЬКО. Раньше сила почти
    ни на что не влияла, и одинаково «заметное» и «очень сильное» чувство
    звучали одинаково ровно.
    """
    cfg = expr_cfg or DEFAULT_EXPRESSION
    hints: list[str] = []
    label = state.label
    variant = _choose_variant(label, state.intensity, state.reason, STYLE_VARIANTS.get(label, ()))
    if variant:
        hints.append(variant)

    faint, light, clear = cfg.intensity_bands
    intensity = state.intensity
    if intensity < faint:
        hints.append("чувство еле заметно — не подчёркивай его словами")
    elif intensity < light:
        hints.append("чувствуется слегка — не раздувай, но и не прячь совсем")
    elif intensity < clear:
        hints.append("чувствуется заметно — пусть это видно в тоне и в выборе слов")
    else:
        hints.append("чувствуется сильно — не сглаживай и не прячь, дай это почувствовать")
    # Формат канала: у каждого свои правила, и веб тоже должен знать, что
    # разметка здесь лишняя.
    channel_hint = cfg.channel_style.get(channel)
    if channel_hint:
        hints.append(channel_hint)

    return "; ".join(hints) if hints else "ровно, по-человечески"


_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_MARKDOWN_TABLE = re.compile(r"^[|].*[|]\s*$", re.MULTILINE)
_SEPARATOR = re.compile(r"^[-\s:|]{5,}$", re.MULTILINE)


def clean_chat_text(text: str) -> str:
    """Убирает из речи служебный markdown.

    В чате код, таблицы и заголовки выглядят как отчёт, а не как разговор.
    """
    cleaned = _CODE_FENCE.sub("", text or "")
    cleaned = _MARKDOWN_TABLE.sub("", cleaned)
    cleaned = _SEPARATOR.sub("", cleaned)
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


_WORDS = re.compile(r"[\wёЁ-Яа-я]{3,}", re.UNICODE)


def anti_repeat(
    text: str,
    recent: list[str],
    threshold: int | None = None,
    expr_cfg: ExpressionConfig | None = None,
) -> str:
    """Убирает её собственные заезженные формулировки.

    Это один из главных анти-ботовых приёмов: не даём ей повторять одну и ту же
    концовку фразы из последних реплик.
    """
    if not recent:
        return text
    cfg = expr_cfg or DEFAULT_EXPRESSION
    limit = int(cfg.anti_repeat_threshold if threshold is None else threshold)
    window = max(1, int(cfg.anti_repeat_window))
    min_words = max(1, int(cfg.anti_repeat_min_words))
    tail_counts: dict[str, int] = {}
    for line in recent[-window:]:
        for match in _WORDS.findall(line.lower()):
            tail_counts[match] = tail_counts.get(match, 0) + 1

    common = {word for word, count in tail_counts.items() if count >= limit}
    if not common:
        return text

    words = text.split()
    last = words[-1].lower().strip(".,!?") if words else ""
    # Порог означает, что сл встречалась почти в каждой из последних реплик,
    # поэтому концовку подрезаем, чтобы не повторяться.
    if last in common and len(words) >= min_words:
        words = words[:-1]
    return " ".join(words)


def limit_length(
    text: str,
    state: EmotionState,
    expr_cfg: ExpressionConfig | None = None,
) -> str:
    """Обрезает слишком длинные реплики: человек столько не пишет в чате.

    Длина зависит и от метки, и от силы чувства: то, что сильно задело,
    требует места, а еле заметное — одной фразы. Но у «закрытых» чувств
    (обида, раздражение, стыд) наоборот: чем сильнее, тем короче.
    """
    cfg = expr_cfg or DEFAULT_EXPRESSION
    # «Закрытые» чувства: сильное переживание сжимает речь, а не разжимает.
    closed = set(cfg.closed_labels)
    max_sentences = cfg.max_sentences_by_label.get(state.label, cfg.max_sentences_default)
    if state.intensity >= cfg.strong_intensity and state.label not in closed:
        max_sentences += cfg.strong_bonus
    elif state.intensity < cfg.faint_intensity:
        max_sentences = max(cfg.min_sentences, max_sentences - cfg.faint_penalty)
    max_sentences = max(1, max_sentences)
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    if len(parts) <= max_sentences:
        return text.strip()
    return " ".join(parts[:max_sentences]).strip()
