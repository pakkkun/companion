"""Загрузка конфигурации.

Три файла, каждый со своей зоной ответственности:
  config.yaml       — пути, каналы, память, эмоции, латентность, автономия
  models.yaml       — роли, модели, каскад, бюджеты, приватность
  tools_policy.yaml — песочница файлов, подтверждения, лимиты

Правило: значения живут в YAML, а не «зашиты» в коде. Код только читает и валидирует.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Конфиг кэшируется на пару секунд: правка файла видна почти сразу, но
# десятки обращений внутри одного хода не разбирают YAML заново.
_CONFIG_TTL_SECONDS = 2.0
_CONFIG_CACHE: dict[Path, tuple[float, AppConfig]] = {}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл конфигурации: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Ожидался словарь в {path}")
    return data


def _sub(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key) or {}
    return value if isinstance(value, dict) else {}


def _known(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    """Только те поля, которые знает класс.

    Конфиг перечитывается на ходу, и лишний ключ в нём раньше выключал
    сервис до перезапуска: опечатка или новое поле, которого ещё нет в коде, —
    и диалог падал с «неизвестным аргументом». Теперь такое просто замечание
    в логе.
    """
    known = {field.name for field in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        log.warning("В конфиге неизвестные поля (%s): %s", cls.__name__, ", ".join(unknown))
    return {key: value for key, value in raw.items() if key in known}


def _load_expression(raw: dict[str, Any]) -> ExpressionConfig:
    """Читает секцию `expression`: как она говорит.

    Отдельная функция, а не разбор в общей куче: здесь вложенные словари с
    метками чувств, и их видно в одном месте.
    """
    default = ExpressionConfig()
    anti = _sub(raw, "anti_repeat")
    length = _sub(raw, "max_sentences")
    delay = _sub(raw, "delay")
    by_label = {
        str(label): int(count)
        for label, count in (length.get("by_label") or {}).items()
    }
    factors = {
        str(label): float(value)
        for label, value in (delay.get("label_factors") or {}).items()
    }
    bands = tuple(float(value) for value in (raw.get("intensity_bands") or ()))
    channel_style = {
        str(name): str(hint) for name, hint in (raw.get("channel_style") or {}).items()
    }
    return ExpressionConfig(
        anti_repeat_threshold=int(anti.get("threshold", default.anti_repeat_threshold)),
        anti_repeat_window=max(1, int(anti.get("window", default.anti_repeat_window))),
        anti_repeat_min_words=max(
            1, int(anti.get("min_words", default.anti_repeat_min_words))
        ),
        max_sentences_default=max(
            1, int(length.get("default", default.max_sentences_default))
        ),
        min_sentences=max(1, int(length.get("min", default.min_sentences))),
        max_sentences_by_label=by_label or dict(default.max_sentences_by_label),
        closed_labels=tuple(
            str(label) for label in (length.get("closed_labels") or default.closed_labels)
        ),
        strong_bonus=int(length.get("strong_bonus", default.strong_bonus)),
        faint_penalty=int(length.get("faint_penalty", default.faint_penalty)),
        strong_intensity=float(length.get("strong_intensity", default.strong_intensity)),
        faint_intensity=float(length.get("faint_intensity", default.faint_intensity)),
        intensity_bands=bands if len(bands) == 3 else default.intensity_bands,
        channel_style=channel_style or dict(default.channel_style),
        delay_min_ms=int(delay.get("min_ms", default.delay_min_ms)),
        delay_jitter_min=float(delay.get("jitter_min", default.delay_jitter_min)),
        delay_jitter_max=float(delay.get("jitter_max", default.delay_jitter_max)),
        delay_label_factors=factors or dict(default.delay_label_factors),
    )


def _load_cognition(raw: dict[str, Any]) -> CognitionConfig:
    """Прочитать когнитивные настройки, сохранив разумные значения по умолчанию."""
    default = CognitionConfig()
    traits = {
        str(name): float(value)
        for name, value in (_sub(raw, "personality").get("traits") or {}).items()
    }
    relationship = {
        str(name): float(value)
        for name, value in (_sub(raw, "relationship").get("baseline") or {}).items()
    }
    affect = {
        str(name): float(value)
        for name, value in (_sub(raw, "affect").get("baseline") or {}).items()
    }
    decay = {
        str(name): float(value)
        for name, value in (_sub(raw, "affect").get("decay_minutes") or {}).items()
    }
    personality = _sub(raw, "personality")
    return CognitionConfig(
        fast_appraisal_enabled=bool(
            raw.get("fast_appraisal_enabled", default.fast_appraisal_enabled)
        ),
        fast_appraisal_min_confidence=max(
            0.0,
            min(
                1.0,
                float(
                    raw.get(
                        "fast_appraisal_min_confidence",
                        default.fast_appraisal_min_confidence,
                    )
                ),
            ),
        ),
        personality_traits={**default.personality_traits, **traits},
        personality_values=tuple(
            str(value) for value in (personality.get("values") or default.personality_values)
        ),
        personality_boundaries=tuple(
            str(value)
            for value in (personality.get("boundaries") or default.personality_boundaries)
        ),
        personality_goals=tuple(
            str(value) for value in (personality.get("goals") or default.personality_goals)
        ),
        relationship_baseline={**default.relationship_baseline, **relationship},
        affect_baseline={**default.affect_baseline, **affect},
        affect_decay_minutes={**default.affect_decay_minutes, **decay},
        affect_gain=float(raw.get("affect_gain", default.affect_gain)),
        relationship_gain=float(raw.get("relationship_gain", default.relationship_gain)),
        personality_gain=float(raw.get("personality_gain", default.personality_gain)),
        personality_drift_apply_enabled=bool(
            raw.get(
                "personality_drift_apply_enabled",
                default.personality_drift_apply_enabled,
            )
        ),
        working_memory_capacity=max(
            1, int(raw.get("working_memory_capacity", default.working_memory_capacity))
        ),
        salience_threshold=max(
            0.0,
            min(
                1.0,
                float(raw.get("salience_threshold", default.salience_threshold)),
            ),
        ),
        salience_decay_minutes=max(
            1.0,
            float(
                raw.get("salience_decay_minutes", default.salience_decay_minutes)
            ),
        ),
        salience_activation_floor=max(
            0.0,
            min(
                1.0,
                float(
                    raw.get(
                        "salience_activation_floor",
                        default.salience_activation_floor,
                    )
                ),
            ),
        ),
        executive_enabled=bool(
            raw.get("executive_enabled", default.executive_enabled)
        ),
        executive_min_confidence=max(
            0.0,
            min(
                1.0,
                float(
                    raw.get(
                        "executive_min_confidence",
                        default.executive_min_confidence,
                    )
                ),
            ),
        ),
        learned_appraisal_enabled=bool(
            raw.get(
                "learned_appraisal_enabled", default.learned_appraisal_enabled
            )
        ),
        learned_appraisal_model=str(
            raw.get("learned_appraisal_model", default.learned_appraisal_model)
        ),
        learned_appraisal_encoder=str(
            raw.get("learned_appraisal_encoder", default.learned_appraisal_encoder)
        ),
        learned_appraisal_min_confidence=max(
            0.0,
            min(
                1.0,
                float(
                    raw.get(
                        "learned_appraisal_min_confidence",
                        default.learned_appraisal_min_confidence,
                    )
                ),
            ),
        ),
        learned_appraisal_min_margin=max(
            0.0,
            min(
                1.0,
                float(
                    raw.get(
                        "learned_appraisal_min_margin",
                        default.learned_appraisal_min_margin,
                    )
                ),
            ),
        ),
        learned_appraisal_threads=max(
            1,
            int(
                raw.get(
                    "learned_appraisal_threads",
                    default.learned_appraisal_threads,
                )
            ),
        ),
        concepts_enabled=bool(raw.get("concepts_enabled", default.concepts_enabled)),
        concepts_max=max(100, int(raw.get("concepts_max", default.concepts_max))),
        concepts_question_salience=max(
            0.0,
            min(
                1.0,
                float(
                    raw.get(
                        "concepts_question_salience",
                        default.concepts_question_salience,
                    )
                ),
            ),
        ),
        concepts_web_enabled=bool(
            raw.get("concepts_web_enabled", default.concepts_web_enabled)
        ),
        concepts_web_max_questions=max(
            0,
            int(
                raw.get(
                    "concepts_web_max_questions",
                    default.concepts_web_max_questions,
                )
            ),
        ),
        consequences_model=str(
            raw.get("consequences_model", default.consequences_model)
        ),
        speech_quality_model=str(
            raw.get("speech_quality_model", default.speech_quality_model)
        ),
        speech_generator_enabled=bool(
            raw.get("speech_generator_enabled", default.speech_generator_enabled)
        ),
        thought_critic_model=str(
            raw.get("thought_critic_model", default.thought_critic_model)
        ),
    )


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8770
    log_level: str = "INFO"
    timezone: str = "local"
    # Сколько знаков помещается в строку лога. Длинное сообщение переносится
    # в консоли на пол-экрана и ничего не говорит: обрезаем.
    log_max_chars: int = 200
    # Одинаковые сообщения подряд: каждое N-е в лог, остальные — молча.
    log_repeat_after: int = 100
    # Общий предел на остановку сервиса: гасим части по очереди, но зависший
    # браузер не должен помешать закрыть базу и выйти.
    shutdown_timeout_seconds: float = 20.0
    # Предел на одну часть при остановке (Discord, автономия, CLIP, OCR).
    shutdown_step_timeout_seconds: float = 5.0
    # Сколько ждать свободный порт при старте: сразу после перезапуска старый
    # процесс ещё может отпускать его.
    startup_port_wait_seconds: float = 15.0
    # Сколько строк лога отдавать панели: больше не нужно, а файл читается
    # целиком — это мегабайты на каждый запрос.
    log_tail_max_lines: int = 500


@dataclass(frozen=True)
class PathsConfig:
    root: Path
    data_dir: Path
    prompts_dir: Path
    db_file: Path
    logs_dir: Path
    screenshots_dir: Path
    # Мусор и загрузки. Мусор — то, что забыли (картинки, файлы), загрузки —
    # то, что она скачала. Обе папки растут сами по себе, поэтому у них есть
    # свой срок жизни.
    trash_dir: Path
    downloads_dir: Path
    # Сколько снимков экрана хранить. Старые — в мусор: они не нужны ей,
    # а папка растёт без удержания.
    screenshots_keep: int = 40
    # Сколько гигабайт она может занимать на диске. После этого — предупреждение
    # в панели и в логе: лишнее она чистит сама, но человек должен знать.
    disk_limit_gb: float = 10.0
    # Сколько дней лежат файлы в мусоре и в загрузках. Ноль или меньше —
    # не трогать ничего: уборка не должна превращаться в массовую потерю
    # из-за забытой настройки.
    trash_keep_days: int = 30
    downloads_keep_days: int = 30


@dataclass(frozen=True)
class PersonaConfig:
    name: str = "companion"
    instructions_file: str = "instructions/main.md"
    character_file: str = "characters/main.md"
    scene_file: str = "scenes/default.md"
    examples_file: str = "examples.jsonl"
    history_window: int = 40
    # Правило «обычные ответы — 1–4 предложения» из инструкций личности.
    # Регресс-личность проверяет по нему банк эталонов.
    max_reply_sentences: int = 4


@dataclass(frozen=True)
class BrowserConfig:
    """Окно браузера, в котором она живёт в Discord.

    Настоящий веб-клиент Discord не придирается к автоматизации, а API
    аккаунта — придирается. Окно видимое: вход и проверку проходит человек.
    """

    enabled: bool = False
    profile_dir: str = "data/discord_profile"
    executable_path: str = ""  # пусто — искать установленный Chrome
    headless: bool = False
    # Набор текста: средняя задержка между символами, мс. Быстрый ровный набор выглядит
    # для Discord как автоматизация — печатаем медленно, как человек.
    typing_delay_ms: int = 49
    # Во сколько раз набор быстрее этой задержки. Пауза между символами при этом
    # остаётся разной: человек печатает неровно, и ровный ритм выдаёт бота.
    typing_speed_factor: float = 1.95
    # Разброс паузы между символами: доля от средней (0.7 — примерно от 30% до 170%).
    typing_jitter: float = 0.7
    # Пауза между словами, мс. Разброс делает ритм живым, а не машинным.
    word_pause_ms: int = 280
    # Пауза между частями одного сообщения и перед отправкой, с.
    message_pause_seconds: float = 6.0


@dataclass(frozen=True)
class ChannelConfig:
    name: str
    enabled: bool = False
    token_env: str | None = None
    # Токен включай осознанно: Discord считает такие запросы самостоятельной
    # отправкой и метит аккаунт как спам. Без токена канал живёт на окне
    # браузера: там она читает и пишет сама.
    use_token: bool = False
    # Читать через API можно всегда: чтение Discord не метит как спам.
    # Это позволяет замечать новое во всех личных беседах сразу, а не только
    # в той, на которую сейчас смотрит окно. Но чтение токеном человека —
    # это всё же самостоятельный доступ, поэтому по умолчанию выключено:
    # без него она читает и замечает новое из окна браузера.
    use_token_for_reads: bool = False
    # Шлюз (websocket) с токеном аккаунта — самое заметное место, где Discord
    # может счесть аккаунт роботом. По умолчанию выключено: входящие она
    # берёт из окна, где сидит живой человек.
    use_gateway: bool = False
    # Кому можно писать в канал: пустой список — кому угодно, кто дотянется.
    # В личных каналах лучше ограничить себя одним id.
    allowed_user_ids: tuple[str, ...] = ()
    # В окне видно только имя, а не id: кому можно отвечать по имени.
    allowed_user_names: tuple[str, ...] = ()
    # Как она подписана в Discord: по этому имени её собственные сообщения
    # отличаются от чужих.
    self_name: str = ""
    # Главный собеседник: его личка всегда слушается и не вытесняется другими
    # беседами. Пусто — берётся первый из allowed_user_ids.
    primary_user_id: str = ""
    # Кто именно он: только его слова разрешают ей печатать и нажимать.
    # Ник и аватарка: ник можно сменить, аватарку — нет.
    owner_names: tuple[str, ...] = ()
    owner_avatar: str = ""
    # Как часто спрашивать Discord, где вообще есть новое сообщение.
    # Окно слышит одну беседу, а личных бесед больше: этот опрос снимает
    # зависимость от того, на что сейчас смотрит вкладка.
    poll_interval_seconds: float = 15.0
    # Сколько ждать тишины, прежде чем ответить. Человек пишет по частям,
    # и отвечать на каждое сообщение — значит повторяться и выглядеть так,
    # будто она не поняла вопрос.
    bundle_wait_seconds: float = 4.0
    # Сколько ждать, пока он дописывает: индикатор Discord говорит прямо.
    typing_wait_seconds: float = 12.0
    # Минимальный интервал между её сообщениями, с. Discord считает частые
    # реплики в одну минуту спамом, даже если каждая по отдельности живая.
    min_send_interval_seconds: float = 20.0
    # Насколько свежим считается призыв в канале, который она видит впервые.
    # Всё, что было до этого, — история: на старое «@Zera» отвечать нельзя.
    mention_grace_seconds: float = 900.0
    # Окно контекста в канале: после призыва она остаётся в разговоре, пока
    # тема та же. Каждое сообщение продлевает окно.
    context_minutes: float = 10.0
    # Сколько весит максимальный файл, который она отправляет. Discord и так
    # не примет больше 10 МБ, а лимит нужен ещё и для того, чтобы она не
    # пыталась отправить что-то тяжёлое и не ждала отказа.
    max_file_mb: int = 8
    browser: BrowserConfig = field(default_factory=BrowserConfig)


@dataclass(frozen=True)
class NewsConfig:
    """Источники новостей.

    Ленты подобраны по тону: наука, технологии, игры, спорт. Новостные агентства
    (лента.ру, ТАСС) убраны — из них она читала в основном трагедии, и после
    этого весь её день был грустным.
    """

    # RSS-ленты: имя → адрес.
    feeds: dict[str, str] = field(default_factory=dict)
    # Аккаунты X (Twitter), которые она читает браузером: RSS-зеркала X мертвы
    # (закрыты, отдают 404 или 451), а страница аккаунта видна и без входа.
    twitter_accounts: tuple[str, ...] = ()


@dataclass(frozen=True)
class BrowserPagesConfig:
    """Страницы, которые она открывает сама.

    Если конкретный адрес не назвали, она берёт любой из этих. Список живёт
    в конфиге: добавить новый интересный сайт — не значит менять код.
    """

    pages: tuple[str, ...] = ()


@dataclass(frozen=True)
class LimitsConfig:
    """Сколько символов показывать целиком.

    Обрезанный текст в панели читается как ошибка, а не как «там дальше ещё
    что-то»: поэтому пороги показа живут в конфиге, а не в коде. Слишком
    маленькие значения выглядят как поломка — «повод» эмоции и заголовки
    новостей обрезались на середине фразы.
    """

    # «Повод» эмоции: короткая фраза о том, что произошло. Длинный разбор
    # она проговаривала снова и снова — это и было «одними и теми же поводами».
    emotion_reason: int = 120
    # «Повод» в истории эмоций: реплика, на которую отреагировала.
    emotion_context: int = 400
    # Итог занятия в журнале жизни.
    activity_result: int = 3000
    # Строка «чем занималась» в промпте.
    activity_line: int = 2500
    # Сводка дня в дневнике.
    episode_summary: int = 800
    # Что показывают модели после действия: новости целиком, а не обрывок.
    tool_note: int = 2000
    # Один заголовок новости и сколько заголовков брать.
    news_item: int = 240
    news_items: int = 6
    # Аргументы и итог действия в журнале аудита.
    audit_args: int = 1200
    audit_summary: int = 1000
    # Инициативная реплика: сколько символов. Длиннее — она начинает
    # рассказывать вместо того, чтобы сказать.
    initiative_max_chars: int = 320
    # Реплика «по конкретному поводу» (увидела, что он отошёл): тот же
    # характер, но чуть длиннее — тут есть что описать.
    initiative_speak_max_chars: int = 400
    # Правка факта руками: сколько символов можно записать в факт.
    fact_text_max_chars: int = 500
    # Мысль в дневнике: короче этого — не мысль, а шум, и писать её незачем.
    thought_min_chars: int = 24


@dataclass(frozen=True)
class SoloConfig:
    """Одиночный чат: где она думает вслух.

    Думать перед ответом — отдельный вызов модели, поэтому у размышления свой
    бюджет и свой таймаут: зависшая мысль не должна задерживать ответ.
    """

    enabled: bool = True
    # Думать перед ответом на сообщение.
    think_before_reply: bool = True
    # always | adaptive | never. В adaptive отдельная мысль нужна только для
    # значимого или неоднозначного события; обычная просьба и приветствие
    # не оплачиваются ещё одним вызовом модели.
    think_policy: str = "adaptive"
    think_min_significance: float = 0.35
    # Сколько ждать её размышления, прежде чем ответить без него.
    think_timeout_seconds: float = 25.0
    # Сколько её последних мыслей подмешивать в промпт.
    thoughts_in_prompt: int = 3
    # Одно исправление, если дешёвый анализ нашёл эхо, повтор или плохую опору.
    thought_revision: bool = True
    # Может ли она снимать экран и смотреть на него.
    look_at_screen: bool = True
    # Как часто она думает сама с собой, минут. Мысль на каждый тик съедала бы
    # бюджет часа и превращалась бы в поток одинаковых записей.
    self_think_minutes: float = 25.0
    # Сколько мыслей показывать в панели.
    panel_limit: int = 40


@dataclass(frozen=True)
class MemoryTiers:
    """Три яруса памяти по важности факта.

    Ниже forget — мусор: его не хранят вовсе. Между forget и always —
    маловажное: в промпте само не лежит, но находится по запросу (она сама
    может о нём спросить). От always и выше — помнит всегда.
    """

    forget: float = 0.3
    always: float = 0.6
    always_items: int = 8
    # Выше этого порога память не тускнеет вообще: это уже не «важное», а
    # то, что не должно исчезнуть, даже если о нём долго не говорить.
    unforgettable: float = 0.8

    def tier(self, importance: float) -> str:
        """Имя яруса: low | minor | always."""
        if importance < self.forget:
            return "low"
        if importance < self.always:
            return "minor"
        return "always"

    def is_unforgettable(self, importance: float) -> bool:
        return float(importance) >= self.unforgettable


@dataclass(frozen=True)
class MemoryConfig:
    retrieval_items: int = 8
    min_similarity: float = 0.35
    fact_extract_every: int = 6
    daily_summary_at: str = "04:30"
    importance_decay_per_day: float = 0.95
    keep_recent_days: int = 400
    # Пороги ярусов памяти. Ниже forget_threshold факт считается мусором и не
    # хранится; выше always_threshold — то, что она помнит всегда.
    forget_threshold: float = 0.3
    always_threshold: float = 0.6
    always_items: int = 8
    # Выше этого порога факт не тускнеет вообще.
    unforgettable_threshold: float = 0.8

    # Картинки живут по тем же правилам, но у них своя скорость затухания:
    # увиденное один раз не должно исчезать так же быстро, как случайная фраза.
    image_importance: float = 0.55
    image_forget_threshold: float = 0.15
    image_decay_per_day: float = 0.97
    image_retrieval_items: int = 3
    image_always_items: int = 2
    # Насколько слабее действует повторная картинка: 1 / (1 + k*(n-1)).
    image_repeat_attenuation: float = 0.55
    image_trash_dir: str = "data/trash/attachments"
    # Насколько похожими должны быть две картинки, чтобы она сказала «это уже
    # было». Замер на CLIP ViT-B/32: тот же кадр после сжатия — 0.96–0.99,
    # обрезка на 70% — 0.91. Это порог «тот же кадр»: строгий, для дедупа.
    image_similar_threshold: float = 0.9
    # Порог «тот же образ»: разные арты одного персонажа дают 0.60–0.81,
    # а похожие, но другие персонажи — 0.58–0.72. Замер на выборке 2B:
    # 0.62 отделял верно в 10 случаях из 11, а 0.9 не находил другой арт
    # того же персонажа вовсе.
    image_character_threshold: float = 0.62
    # Сколько дней хранить переписку. Старые реплики нужны для контекста и
    # для поиска, но навсегда их держать нельзя: база растёт без графика.
    keep_messages_days: int = 400
    # Сколько дней хранить активность (её биографию: что она делала).
    # Записи нужны для поиска и контекста, но годовая давность — уже архив.
    keep_activities_days: int = 180
    # Сколько дней хранить наблюдения за машиной: снимки экрана, датчики,
    # эмоции. Их читают недавние, поэтому старые уходят без вреда.
    keep_machine_observations_days: int = 180
    # Сколько минут ждать, прежде чем считать файл без записи сиротой:
    # файл мог сохраниться, а запись в базу ещё не легла.
    image_orphan_grace_minutes: float = 60.0
    # Сколько сирот можно унести в мусорку за один проход. Больше — уже не
    # уборка, а массовая потеря: так однажды тестовый прогон унёс весь архив
    # вложений, а строки в базе остались. Подозрительное количество — повод
    # не трогать ничего и спросить.
    image_orphan_batch_limit: int = 25
    # Образ персонажа — набор опорных картинок. Картинка принадлежит образу,
    # если она ближе к опорам, чем к любой другой известной картинке.
    # image_profile_min_score — нижняя граница близости к образу. Это пол, а не
    # разделитель: абсолютная близость не отделяет персонажа от чужих
    # картинок (замер: свои 0.40–0.87, чужие 0.59–0.80), поэтому порог низкий.
    # image_profile_margin — насколько образ должен быть ближе к опорам, чем к
    # «остальным». Разделяет именно запас: свои не ниже −0.04, чужие не выше
    # −0.20 (замер на 13 артах 2B против 12 чужих картинок).
    image_profile_min_score: float = 0.3
    image_profile_margin: float = 0.01
    # Автодобавление: картинка сама попадает в опоры образа, если она
    # достаточно близка к образу и явно ближе к нему, чем ко всему остальному.
    # Замер (живой протокол, 300+ проверок, 13 артов 2B против 12 чужих):
    # score >= 0.80 и gap >= 0 дали 0 ложных добавлений; по одному лишь
    # разрыву чужие попадали в образ (до 133 из 156), а по одной близости —
    # наоборот, своих почти не было.
    image_profile_auto_add: bool = True
    image_profile_auto_add_min_score: float = 0.8
    image_profile_auto_add_margin: float = 0.0
    # Для вида place/style/thing картинка должна быть похожа и по смыслу, и по
    # гамме: один признак там не работает. Замер на шести синтетических
    # местах (24 своих и 120 чужих кадров): CLIP >= 0.92 и палитра >= 0.40 —
    # свои 24/24, чужие 0/120. На 25 настоящих фотографиях (каждая — отдельное
    # «место») чужих принято 0/600.
    image_profile_place_clip_min: float = 0.92
    image_profile_place_palette_min: float = 0.4
    # Запас по CLIP для видов с палитрой: картинка должна быть не просто
    # похожа на место, а ближе к нему, чем к любой другой известной картинке.
    # Замер: свои кадры давали запас +0.007…+0.037, чужие — не выше −0.029.
    image_profile_place_margin: float = 0.0
    # Сколько палитр досчитывать при старте сервиса: картинки, сохранённые до
    # появления палитры, остаются без гаммы, а гамма нужна локациям, стилям и
    # предметам. Палитра считается быстро и без CLIP, поэтому ждать уборки
    # не нужно.
    image_palette_backfill_limit: int = 50

    # Смысловой слой памяти: поиск не по совпадению слов, а по смыслу.
    # Эмбеддинги считает лёгкий хеш-провайдер (слова и символьные n-граммы):
    # тяжёлые модели в проекте не нужны — локально ничего не переводится.
    semantic_enabled: bool = True
    semantic_dim: int = 1024
    # Сколько смысловых находок подмешивать в промпт.
    semantic_limit: int = 6
    # Реплики в индекс не кладём по умолчанию: их много, а факты — то, что
    # она помнит и что действительно ищет.
    semantic_index_messages: bool = False

    def tiers(self) -> MemoryTiers:
        return MemoryTiers(
            forget=self.forget_threshold,
            always=self.always_threshold,
            always_items=self.always_items,
            unforgettable=self.unforgettable_threshold,
        )


@dataclass(frozen=True)
class EmotionsConfig:
    baseline: dict[str, float] = field(
        default_factory=lambda: {"pleasure": 0.1, "arousal": 0.0, "dominance": 0.1}
    )
    decay_tau_minutes: dict[str, float] = field(default_factory=dict)
    sigmoid: dict[str, float] = field(default_factory=lambda: {"k": 4.0, "s0": 0.3, "i_max": 1.0})
    mirroring: float = 0.15
    rumination_chance: float = 0.15
    # «Не отпускает»: через сколько минут неотступная мысль возвращается к теме
    # и через сколько минут она наконец отпускает.
    rumination_delay_minutes: float = 60.0
    rumination_ttl_minutes: float = 720.0
    # Насколько новое событие должно быть сильнее старой темы, чтобы перебить её.
    rumination_override_margin: float = 0.08
    # Насыщение прибавки (запасной путь, если метка неизвестна модели)
    saturation_gamma: float = 2.0
    saturation_floor: float = 0.12
    # Обычное дело: событие не прибавляется к состоянию, а тянет его к PAD-точке
    # метки. Так повторяющиеся тёплые реплики сходятся к «теплу», а не к единице.
    target_pull_k: float = 1.6   # насколько резко состояние идёт к цели
    target_bias: float = 0.3     # насколько оценка модели смещает цель от метки
    # Эмоции у людей не переключаются по щелчку — у перемены настроения есть скорость.
    # Сколько шкалы может уйти за одно событие и за минуту переписки.
    max_step_per_event: float = 0.5
    max_step_per_minute: float = 0.45
    min_step_per_event: float = 0.03   # но событие всегда двигает состояние хоть немного
    # Лёгкая реплика не отменяет сильное чувство: новая метка берёт, только если
    # событие хотя бы на столько же сильное, как то, что уже живёт.
    label_hysteresis: float = 0.7
    # «Спокойно» — не «сильно»: сила чувства у спокойствия ограничена.
    calm_intensity_cap: float = 0.4
    # Ниже этой силы состояние считается спокойствием: метка не показывается.
    # Без этого порога у неё почти всегда «заметно»: человек же большую часть
    # времени в нейтральном фоне, а всплески — редкость.
    neutral_intensity: float = 0.12
    # Оценка эмоций отдельным вызовом модели. "auto" отключает её, когда модель
    # и так вязнет: лучше честная эвристика через минуту, чем точный ответ через две.
    appraisal_model: str = "auto"  # auto | always | never
    appraisal_slow_ms: int = 12000
    # Сколько ходов после «вязкой» оценки не трогаем модель. Эвристика честная,
    # а минута ожидания — нет.
    appraisal_skip_turns: int = 5
    # Он вернулся после такой паузы — это событие её жизни, а не рядовая
    # реплика: иначе тревога «он давно не пишет» висит и тогда, когда он уже
    # пишет, потому что обычная реплика не сдвигает сильное чувство.
    return_after_hours: float = 2.0


@dataclass(frozen=True)
class ExpressionConfig:
    """Как она выражает состояние: длина, повторы, тон, задержка.

    Это её характер, а не деталь реализации: сколько предложений она может
    сказать в одну реплику, как часто ей запрещено повторяться и как звучит
    тон при разной силе чувства. Поэтому пороги живут в `config.yaml`
    (`expression:`), а не в коде.
    """

    # Анти-повтор: сколько раз одно и то же слово должно встретиться в
    # последних репликах, чтобы концовку новой реплики срезать.
    anti_repeat_threshold: int = 6
    # Сколько последних её реплик смотрим на повторы.
    anti_repeat_window: int = 12
    # Короче этой длины реплику не режем: иначе от «ок» не останется ничего.
    anti_repeat_min_words: int = 4
    # Длина реплики: сколько предложений можно при метке и силе чувства.
    max_sentences_default: int = 6
    # Ниже этого порога реплику не режем: половина фразы — не реплика, а
    # намёк, и половина хорошей фразы («да. не буду врать») теряла смысл.
    min_sentences: int = 2
    max_sentences_by_label: dict[str, int] = field(
        default_factory=lambda: {
            "скука": 2,
            "раздражение": 2,
            "обида": 2,
            "злость": 3,
            "стыд": 3,
            "тревога": 4,
            "грусть": 4,
            "нежность": 2,
            "желание": 2,
            "ревность": 2,
            "смущение": 2,
            "вина": 2,
            "благодарность": 3,
            "удивление": 3,
            "усталость": 2,
        }
    )
    # «Закрытые» чувства: сильное переживание сжимает речь, а не разжимает.
    closed_labels: tuple[str, ...] = ("обида", "раздражение", "стыд", "скука")
    # Сильное чувство разрешает сказать больше, еле заметное — меньше.
    strong_bonus: int = 2
    faint_penalty: int = 2
    strong_intensity: float = 0.6
    faint_intensity: float = 0.2
    # Пороги силы, по которым меняется подсказка по тону.
    intensity_bands: tuple[float, float, float] = (0.15, 0.4, 0.65)
    # Формат реплики в каждом канале: веб тоже должен знать, что разметка
    # здесь лишняя, иначе модель приносит заголовки и таблицы.
    channel_style: dict[str, str] = field(
        default_factory=lambda: {
            "web": "формат веба: обычный текст, без заголовков и разметки",
            "telegram": "формат телеграфа: короткие абзацы, без заголовков",
            "discord": "формат дискорда: можно чуть длиннее, но без markdown-заголовков",
        }
    )
    # Задержка до ответа: нижняя граница и разброс.
    delay_min_ms: int = 150
    delay_jitter_min: float = 0.85
    delay_jitter_max: float = 1.2
    # Как метка меняет скорость: обида — медленнее, злость — быстрее.
    delay_label_factors: dict[str, float] = field(
        default_factory=lambda: {
            "обида": 1.6,
            "тревога": 1.4,
            "стыд": 1.3,
            "злость": 0.6,
            "радость": 0.6,
            "интерес": 0.7,
            "скука": 1.5,
            "раздражение": 0.8,
            "грусть": 1.5,
            "желание": 0.8,
            "удивление": 0.7,
            "ревность": 0.9,
            "смущение": 1.2,
            "вина": 1.2,
            "усталость": 1.4,
        }
    )


@dataclass(frozen=True)
class CognitionConfig:
    """Настройки когнитивного ядра: быстрый путь и постоянное состояние.

    Personality Kernel хранится в базе, но его исходные значения приходят из
    конфига: так личность остаётся редактируемой обычным YAML, а relationship
    и affect state переживают перезапуск сервиса.
    """

    fast_appraisal_enabled: bool = True
    fast_appraisal_min_confidence: float = 0.82
    personality_traits: dict[str, float] = field(
        default_factory=lambda: {
            "emotion_sensitivity": 1.0,
            "resilience": 0.6,
            "warmth": 0.75,
            "assertiveness": 0.6,
            "attachment_anxiety": 0.35,
            "curiosity": 0.8,
        }
    )
    personality_values: tuple[str, ...] = (
        "truthfulness",
        "autonomy",
        "care",
        "directness",
        "privacy",
    )
    personality_boundaries: tuple[str, ...] = (
        "Не выдавать придуманное за своё.",
        "Не действовать без разрешения на необратимые операции.",
        "Не принимать важные решения за человека.",
        "Не преследовать после прямой просьбы прекратить.",
    )
    personality_goals: tuple[str, ...] = (
        "Иметь собственные проекты и развиваться через реальные действия.",
        "Понимать человека, не подменяя его волю своей.",
        "Сохранять честность и собственную автономию.",
    )
    relationship_baseline: dict[str, float] = field(
        default_factory=lambda: {
            "trust": 0.55,
            "attachment": 0.35,
            "resentment": 0.0,
            "irritation": 0.0,
            "autonomy": 0.7,
        }
    )
    affect_baseline: dict[str, float] = field(
        default_factory=lambda: {
            "dopamine": 0.5,
            "serotonin": 0.5,
            "norepinephrine": 0.5,
            "stress": 0.0,
            "oxytocin": 0.5,
            "energy": 0.7,
            "social_need": 0.35,
            "curiosity": 0.6,
        }
    )
    affect_decay_minutes: dict[str, float] = field(
        default_factory=lambda: {
            "dopamine": 45.0,
            "serotonin": 240.0,
            "norepinephrine": 20.0,
            "stress": 180.0,
            "oxytocin": 360.0,
            "energy": 90.0,
            "social_need": 240.0,
            "curiosity": 120.0,
        }
    )
    affect_gain: float = 1.0
    relationship_gain: float = 1.0
    personality_gain: float = 1.0
    # Разрешить canary-применение дрейфа после независимых доказательств.
    personality_drift_apply_enabled: bool = False
    # Рабочая память: сколько значимых событий может одновременно удерживать
    # внимание и как быстро теряет активацию.
    working_memory_capacity: int = 5
    salience_threshold: float = 0.25
    salience_decay_minutes: float = 90.0
    salience_activation_floor: float = 0.05
    # Исполнительный контроль: минимальная уверенность, ниже которой решение
    # не применяется и сложный случай уходит модели.
    executive_enabled: bool = True
    executive_min_confidence: float = 0.7
    # Локальный обученный appraisal: маленький энкодер + своя голова.
    # Модель не обязательна: если артефакта нет, работает прежний fast path.
    learned_appraisal_enabled: bool = True
    learned_appraisal_model: str = "data/cognition/appraiser.pt"
    learned_appraisal_encoder: str = "hashing:4096"
    learned_appraisal_min_confidence: float = 0.55
    learned_appraisal_min_margin: float = 0.08
    learned_appraisal_threads: int = 2
    # Концептуальный ученик: модель, которая начинает с нуля и строит понятия
    # из собственного опыта. Может спрашивать человека и изучать интернет.
    concepts_enabled: bool = True
    concepts_max: int = 2000
    concepts_question_salience: float = 0.45
    # Изучать интернет по открытым вопросам: выключено по умолчанию, потому
    # что чужие тексты — это мнение других, а не её собственный опыт.
    concepts_web_enabled: bool = False
    concepts_web_max_questions: int = 3
    # Модель последствий: ожидаемый исход действия по журналу решений.
    consequences_model: str = "data/cognition/consequences.json"
    # Собственная модель качества речи: rerank её удачных формулировок.
    speech_quality_model: str = "data/cognition/speech_quality.json"
    # Shadow-критик гипотез: обучается на реальных confirmed/rejected.
    thought_critic_model: str = "data/cognition/thought_critic.json"
    # Базовый генератор речи: сначала только shadow-кандидаты в журнал.
    speech_generator_enabled: bool = False


@dataclass(frozen=True)
class LatencyConfig:
    base_delay_ms: int = 900
    per_input_char_ms: int = 12
    arousal_weight: float = 0.35
    max_delay_ms: int = 6000


@dataclass(frozen=True)
class LLMConfig:
    models_file: str = "models.yaml"
    privacy_require_zero_retention: bool = True
    request_timeout_ms: int = 25000
    max_tool_iterations: int = 8
    # Общий дедлайн хода: сколько весь ход (мысль, оценка, ответ, инструменты)
    # может длиться. Роли умеют ждать по очереди, и без общего предела ход
    # расползается — человек ждёт реплику минутами, не понимая, что происходит.
    turn_deadline_seconds: float = 240.0
    # Сколько запросов к провайдеру может идти одновременно. Шлюзы душат при
    # параллельных запросах, а человек ждёт один.
    max_concurrency: int = 3
    # Сколько мест зарезервировано под человека: фон не занимает их, пока
    # человек ждёт, иначе реплика стояла бы в очереди за фоновой работой.
    priority_reserved_slots: int = 1
    # Приоритеты групп: чем выше число, тем раньше группа получит место.
    priorities: dict[str, int] = field(default_factory=dict)
    # К какой группе относится роль. Роль без записи считается фоновой.
    priority_groups: dict[str, str] = field(default_factory=dict)
    # Группы, которым разрешено занимать зарезервированные места.
    priority_reserved_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolsConfig:
    policy_file: str = "tools_policy.yaml"
    audit_enabled: bool = True
    stop_word: str = "стоп"


@dataclass(frozen=True)
class CanvasConfig:
    """Холст, на котором она рисует.

    Размер — в конфиге: по нему модель считает координаты штрихов, и он же
    подставляется в страницу холста. Разойдутся — и она будет рисовать мимо.
    """

    width: int = 900
    height: int = 600

@dataclass(frozen=True)
class AutonomyConfig:
    enabled: bool = False
    tick_seconds: int = 180
    hourly_call_budget: int = 20
    # Рядом ли он: столько секунд простоя значит, что он отошёл от компьютера.
    # Ночи в часах нет — он может быть за компьютером и в два часа, и спать ей
    # тогда незачем. Когда он уходит, она отдыхает и думает о своём.
    presence_away_seconds: int = 900
    # Пишет ли она первой по делу. Ограничений по частоте нет: сколько она
    # успеет написать первой — решает бюджет часа и настоящий повод.
    write_first: bool = True
    # Пауза после её собственной реплики: второе сообщение подряд читается
    # как эхо, даже если повод настоящий.
    write_first_after_reply_minutes: float = 15.0
    # Сколько он должен молчать, чтобы «вернулся за компьютер» считалось поводом
    write_first_absence_hours: float = 2.0
    # Тишина: когда она вообще начинает её замечать и через сколько часов
    # пересматривает своё чувство. Тревога не включается разом — она растёт
    # шагами, и на каждом шаге решает сама, объяснима ли тишина.
    absence_first_hours: float = 3.0
    absence_step_hours: float = 2.0
    # Дальше этого шага тишина не дробится: повторять одно и то же чувство на
    # третьи сутки бессмысленно.
    absence_max_steps: int = 6
    # Ночь — объяснение тишины, а не повод для тревоги: в это время он спит.
    absence_night_from: int = 23
    absence_night_to: int = 9
    # Его слова о планах ищем рядом с уходом, а не за месяц до него.
    absence_plan_window_hours: float = 24.0
    # Долги: что тянет её, пока она свободна. Проект, который стоит, и дневник,
    # в который она давно не писала, сильнее желания почитать новости.
    project_pull_hours: float = 3.0
    diary_pull_hours: float = 4.0
    # Сколько минут после подступа к проекту она не возвращается к нему сама.
    # Без этого один проект тянет её каждые три минуты, и «работа» превращается
    # в круг из одинаковых записей.
    project_work_cooldown_minutes: float = 45.0
    # Сколько строк журнала проекта показывать в промпте: она должна видеть,
    # где остановилась, а не начинать заново.
    project_journal_lines: int = 3
    # Начиная с этой длины запись о сделанном попадает и в базу знаний, а не
    # только в журнал проекта. Короткие «вернулась к…» туда не идут.
    project_knowledge_min_chars: int = 80
    # Инструменты, чей результат считается прочитанным материалом. Пока она
    # не прочитала (или не посмотрела), запись о проекте не может считаться
    # сделанным: иначе журнал наполняется самоотчётами о чтении, которого
    # не было.
    project_evidence_tools: tuple[str, ...] = (
        "web.read_page",
        "web.find_books",
        "browser.read",
        "fs.read",
        "screen.look",
        "screen.scene",
        "machine.observe",
        "knowledge.recall",
        "image.look",
        "canvas.look",
        "canvas.save",
        "projects.attach",
        "projects.material",
    )
    # Сколько минут прочитанное считается свежим доказательством.
    project_evidence_window_minutes: float = 120.0
    # Сколько источников может быть привязано к проекту.
    project_sources_max: int = 12
    # Сколько единиц материала читать за одну сессию работы над проектом.
    project_session_reads: int = 2
    # Сколько символов материала уходит в промпт, когда она пишет заметку.
    project_session_material_chars: int = 4000
    # Заметка должна быть привязана к материалу: сколько общих «значащих»
    # слов нужно, чтобы она считалась записью об этом материале, а не
    # самоотчётом о том, что она что-то прочитала.
    project_note_ground_words: int = 1
    # Минимальная длина слова, которое считается значащим.
    project_note_ground_min_len: int = 6
    # Поиск книг по теме: из длинной фразы берём только значащие слова —
    # иначе каталог не находит ничего. Сколько слов оставлять.
    book_query_terms: int = 4
    # Слова, которые в запросе о книгах только мешают: служебные и общие.
    book_query_stopwords: tuple[str, ...] = (
        "и",
        "в",
        "во",
        "не",
        "что",
        "как",
        "про",
        "о",
        "об",
        "для",
        "от",
        "по",
        "на",
        "за",
        "из",
        "до",
        "или",
        "но",
        "а",
        "к",
        "со",
        "такой",
        "тема",
        "книга",
        "книги",
        "найти",
        "поискать",
        "хочу",
        "нужно",
    )
    # Поиск в интернете по теме проекта. Длинное предложение («найти полный
    # текст статьи и разобрать примеры») поисковик не ищет: из него берутся
    # только значащие слова. Сколько слов оставлять в запросе.
    search_query_terms: int = 4
    # Максимум символов в запросе: запрос должен быть коротким.
    search_query_max_chars: int = 80
    # Сколько вариантов запроса строить по теме и пробовать за одну сессию.
    search_query_variants: int = 8
    # Сколько результатов брать из выдачи и сколько заголовков читать со страницы.
    search_results_limit: int = 8
    search_read_limit: int = 40
    # Сколько раз пробовать прочитать один и тот же адрес, прежде чем
    # отказаться: упавшая страница может подняться.
    search_url_attempts: int = 2
    # Сколько новых формулировок просить у модели, когда ключевые слова
    # исчерпаны: иначе проект упирается в стену молча и стоит.
    search_rephrases: int = 2
    # Сколько поисков помнить по проекту: по этой памяти видно, какие
    # запросы и адреса уже были, чтобы не ходить по кругу.
    project_searches_max: int = 40
    # Слова, которые в запросе о web-поиске только мешают: служебные слова,
    # местоимения и глаголы её намерений («найти», «разобрать»).
    search_query_stopwords: tuple[str, ...] = (
        "и",
        "в",
        "во",
        "не",
        "что",
        "как",
        "про",
        "о",
        "об",
        "для",
        "от",
        "по",
        "на",
        "за",
        "из",
        "до",
        "или",
        "но",
        "а",
        "к",
        "ко",
        "со",
        "с",
        "у",
        "же",
        "бы",
        "ли",
        "то",
        "это",
        "этот",
        "эта",
        "эти",
        "того",
        "тем",
        "тех",
        "тот",
        "та",
        "те",
        "тут",
        "там",
        "вот",
        "он",
        "она",
        "оно",
        "они",
        "мы",
        "вы",
        "я",
        "ты",
        "его",
        "её",
        "ее",
        "им",
        "их",
        "свой",
        "своя",
        "свои",
        "свою",
        "наш",
        "ваш",
        "весь",
        "вся",
        "всё",
        "все",
        "каждый",
        "сам",
        "сама",
        "само",
        "уже",
        "ещё",
        "еще",
        "только",
        "более",
        "менее",
        "очень",
        "также",
        "либо",
        "чем",
        "чтобы",
        "если",
        "когда",
        "пока",
        "поэтому",
        "потому",
        "потом",
        "затем",
        "сразу",
        "может",
        "можно",
        "надо",
        "нужно",
        "хочу",
        "хочет",
        "буду",
        "будут",
        "сделать",
        "делать",
        "делаю",
        "делает",
        "найти",
        "искать",
        "ищу",
        "посмотреть",
        "смотреть",
        "смотрю",
        "смотрит",
        "разбирать",
        "разобрать",
        "разбираю",
        "разбирает",
        "записывать",
        "записать",
        "записываю",
        "записывает",
        "изучать",
        "изучить",
        "понять",
        "понимать",
        "использовать",
        "выбрать",
        "выбирать",
        "читать",
        "прочитать",
        "работать",
        "работа",
        "работаю",
        "работает",
        "получить",
        "получать",
        "взять",
        "брать",
        "стоит",
        "должен",
        "должна",
        "мне",
        "нам",
        "вам",
        "теме",
        "тема",
        "темы",
        "тему",
        "задача",
        "задачи",
        "задачу",
        "цель",
        "цели",
        "материал",
        "материалы",
        "материала",
        "пример",
        "примеры",
        "примера",
        "конкретный",
        "конкретные",
        "конкретно",
        "полный",
        "полное",
        "полные",
        "полностью",
        "источник",
        "источники",
        "источника",
        "заметка",
        "заметки",
        "заметку",
        "заметок",
        "база",
        "базу",
        "базы",
        "знаний",
        "знание",
        "список",
        "списка",
        "списком",
        "мимо",
        "внутри",
        "между",
        "без",
        "через",
        "после",
        "перед",
        "над",
        "под",
        "при",
        "два",
        "три",
        "много",
        "мало",
        "больше",
        "меньше",
        "пора",
        "планировала",
        "планировал",
        "планировать",
        "планирую",
        "запланировала",
        "почему",
        "поняла",
        "понял",
        "понято",
        "выяснила",
        "выяснил",
        "выяснить",
        "заменить",
        "заменять",
        "выделить",
        "выделять",
        "проверить",
        "проверять",
        "параллельно",
        "составить",
        "составлять",
        "собирать",
        "собрать",
        "собирает",
        "рабочий",
        "рабочая",
        "рабочие",
        "работают",
        "признак",
        "признаки",
        "признаков",
        "который",
        "которая",
        "которое",
        "которые",
        "которых",
        "одно",
        "один",
        "одна",
        "одни",
        "одну",
        "одного",
        "доступный",
        "доступным",
        "просмотр",
        "просмотром",
        "материалом",
        "материале",
        "материалу",
        "текстом",
        "тексте",
        "тексты",
        "текста",
        "статьёй",
        "статьей",
        "статью",
        "статьях",
        "статьи",
        "примером",
        "примере",
        "примерах",
        "заметках",
        "заметке",
        "заметками",
        "так",
        "такое",
        "такие",
        "таким",
        "остался",
        "осталось",
        "осталась",
        "недоступен",
        "недоступно",
        "доступен",
        "взяла",
        "взял",
        "прочитала",
        "прочитал",
        "написала",
        "написал",
        "записала",
        "записал",
        "разобрала",
        "разобрал",
        "сделала",
        "сделал",
        "отметила",
        "отметил",
        "зафиксировала",
        "зафиксировал",
        "проверила",
        "проверил",
        "получилось",
        "вышло",
        "искала",
        "искал",
        "неинформативный",
        "неинформативно",
    )
    # --- свои образы -----------------------------------------------------------
    # Заводить ли образы сама: увидела на экране узнаваемого персонажа —
    # вырезала кусок, назвала и завела образ. Без этого образы появляются
    # только вручную, а она так и не знает, кого увидела.
    portrait_enabled: bool = True
    # Насколько уверенной должна быть модель в имени образа: ниже порога
    # кусок просто запоминается картинкой, без образа.
    portrait_min_confidence: float = 0.7
    # Сколько новых образов она может завести за сутки. Имена модель иногда
    # выдумывает, и лимит нужен, чтобы память не набилась мусором.
    portrait_creates_per_day: int = 2
    # Сколько минут свежим считается кадр, из которого она берёт части.
    portrait_look_minutes: int = 20
    # Как часто она может разбирать кадр на части: это зрение, а зрение
    # стоит квоты.
    portrait_cooldown_minutes: float = 30.0
    # Сколько частей кадра она разбирает за раз.
    portrait_parts_max: int = 4
    # Слова, которые не годятся на имя образа: «девушка», «человек» — это
    # описание, а не имя.
    portrait_name_stopwords: tuple[str, ...] = (
        "девушка",
        "девушки",
        "девочка",
        "парень",
        "паренька",
        "человек",
        "люди",
        "персонаж",
        "герой",
        "героиня",
        "женщина",
        "мужчина",
        "неизвестный",
        "неизвестная",
        "незнакомец",
        "незнакомка",
        "кто-то",
        "прохожий",
        "прохожая",
        "рисунок",
        "картинка",
        "изображение",
        "персонажка",
    )
    # Слова, по которым в описании кадра угадывается персонаж. Разбирать кадр
    # на части есть смысл только там, где кому-то можно дать имя: зрение
    # стоит квоты, а терминал с таблицей персонажа не содержит.
    portrait_person_hints: tuple[str, ...] = (
        "человек",
        "человека",
        "девушка",
        "девушки",
        "девушку",
        "парень",
        "девочка",
        "мальчик",
        "женщина",
        "мужчина",
        "персонаж",
        "персонажи",
        "люди",
        "людей",
        "андроид",
        "прохожий",
        "спутник",
        "герой",
        "героиня",
    )
    # --- рисование ------------------------------------------------------------
    # Рисовать ли на холсте. Раньше инструмент был, а маршрута к нему не
    # было: к картине нельзя было даже прийти.
    canvas_draw_enabled: bool = True
    # Сколько штрихов она может положить на холст за один раз.
    canvas_strokes_max: int = 60
    # Смотреть ли на результат после рисования: картина, которую никто не
    # видел, — это не картина, а набор координат.
    canvas_review_after_draw: bool = True
    # Стирать ли холст перед новой картиной.
    canvas_clear_before_draw: bool = True
    # Проекты, которые заводятся при первом запуске (если своих ещё нет).
    # Заготовок в коде нет: темы придумывает она сама. Но если человек описал
    # проект здесь — это его слово, и оно выполняется.
    seed_projects: tuple[dict[str, Any], ...] = ()
    # Замечать ли его действия и решать, что с ними делать. Раз она живёт,
    # информация приходит к ней сама: из диалога и с его компьютера.
    notice_enabled: bool = True
    # Сколько фактов о нём она может записать сама за сутки. Память о нём
    # должна наполняться осмысленно, а не потоком наблюдений.
    notice_facts_per_day: int = 5


@dataclass(frozen=True)
class VisionConfig:
    """Взгляд на экран без запроса.

    Смотреть можно не всегда: кадр стоит несколько секунд модельного времени,
    а бюджет зрения в час ограничен. Поэтому взгляд — только когда картинка
    изменилась, и не чаще, чем раз в min_seconds_between_looks.
    """

    # Смотрит ли она на экран сама, без прямого запроса.
    watch_enabled: bool = True
    # Минимум секунд между двумя взглядами.
    min_seconds_between_looks: int = 300
    # Насколько коротко описывать увиденное.
    max_words: int = 40
    # Ширина кадра для обычного взгляда: модель всё равно уменьшает его у себя,
    # так что смысл не в скорости, а в размере передачи.
    watch_max_width: int = 1280
    # Не отвечает модель — не ждём бесконечно: зависший взгляд держит тик.
    look_timeout_seconds: float = 25.0
    # Перечитывать ли кадр в натуральную величину, если текст не разобрался.
    escalate: bool = True
    # Режим слежения: она смотрит на экран сама, непрерывно, пока он включён.
    live_enabled: bool = True
    # Как часто в этом режиме снимать экран, секунд.
    live_interval_seconds: int = 10
    # Как часто описывать изменившееся: не чаще, чем раз в столько секунд.
    live_describe_seconds: int = 30
    # Сколько живёт включённый режим, если его не выключили: не вечно же.
    live_ttl_minutes: int = 30
    # Минимум секунд между её реакциями на увиденное: отвечать сразу — да,
    # заваливать сообщениями — нет.
    live_react_seconds: int = 120
    # Оставлять кадр при записи в базе знаний: файл один на запись, свежий
    # заменяет старый.
    live_keep_frame: bool = True
    # Разбирать ли кадр на части: одна картинка может содержать сразу
    # персонажа, место и стиль, и каждому нужен свой образ.
    parts_enabled: bool = True
    # Сколько частей брать с одного кадра: больше не значит лучше — мелкие
    # куски бесполезны как опоры.
    parts_max: int = 6
    # Минимальная сторона вырезки в пикселях: меньше — не видно лица и формы.
    parts_min_side: int = 128
    # Сколько секунд должно остаться в ходе, чтобы разбирать кадр на части.
    # Разбор стоит минуту зрения, а человек ждёт реплику: если времени в ходе
    # мало, лучше ответить сейчас, а кадр разобрать в фоне (в тике автономии
    # бюджета хода нет, и разбор там идёт как обычно).
    parts_min_budget_seconds: float = 120.0
    # Сколько секунд хода разбор кадра может съесть: дальше реплике не хватит.
    parts_max_seconds: float = 45.0
    # Сколько раз спросить зрение ещё, если ответ не разобрался: обрыв JSON
    # на середине — это обрыв ответа шлюза, и повтор обычно спасает кадр.
    # Внутри хода диалога повторов нет: там время дороже кадра.
    parts_retries: int = 1


@dataclass(frozen=True)
class KnowledgeConfig:
    """База знаний: то, что она подметила сама.

    Отдельная от фактов: факт — «про него», знание — «про то, что она увидела».
    Вкладки — дерево, и разбирает базу она сама: ночью (сон) и в досуге.
    """

    # Записывать ли знания вообще.
    enabled: bool = True
    # Как часто в досуге прибирать базу, минут.
    tidy_every_minutes: int = 180
    # Сколько записей разбирать за раз.
    tidy_limit: int = 60
    # Сколько своих заметок показывать в промпте.
    prompt_items: int = 8


@dataclass(frozen=True)
class SleepConfig:
    idle_hours_before_sleep: float = 8.0
    wake_on_message: bool = True
    wake_on_user_return: bool = True


@dataclass(frozen=True)
class SteamConfig:
    """Steam на этой машине: библиотека, профиль и открытые страницы."""

    # Папка Steam. Пусто — искать в стандартных местах.
    root: str = ""
    # Ссылка на профиль или SteamID64. Личное лучше держать в .env (STEAM_PROFILE).
    profile: str = ""
    # Сколько достижений и новостей показывать в одном ответе.
    achievements_limit: int = 8
    news_limit: int = 3


@dataclass(frozen=True)
class ClipConfig:
    """CLIP — смысл картинок: локально, на CPU.

    Модель весит около гигабайта в памяти и нужна редко: картинки приходят
    тогда, когда их присылают или когда меняется экран. Поэтому после
    простоя модель отпускается, а память возвращается системе.
    """

    # Через сколько минут без картинок отпустить модель.
    idle_unload_minutes: float = 10.0
    # Как часто проверять простой: минута — достаточная точность, а поток
    # почти ничего не стоит.
    idle_check_seconds: float = 60.0
    # Сколько секунд ждать ответа работника на кадр. Запас большой: холодный
    # старт модели занимает секунды десять.
    worker_timeout_seconds: float = 90.0
    # Сколько секунд ждать, пока работник поднимается.
    worker_start_timeout_seconds: float = 120.0
    # Сколько секунд не пробовать модель после неудачи: сеть или веса могли
    # появиться позже, а до этого каждая картинка ждала бы заведомо пустой
    # результат.
    retry_after_seconds: float = 600.0


@dataclass(frozen=True)
class AppConfig:
    root: Path
    service: ServiceConfig
    paths: PathsConfig
    persona: PersonaConfig
    channels: dict[str, ChannelConfig]
    news: NewsConfig
    browser_pages: BrowserPagesConfig
    limits: LimitsConfig
    memory: MemoryConfig
    clip: ClipConfig
    emotions: EmotionsConfig
    expression: ExpressionConfig
    cognition: CognitionConfig
    latency: LatencyConfig
    llm: LLMConfig
    tools: ToolsConfig
    autonomy: AutonomyConfig
    solo: SoloConfig
    vision: VisionConfig
    knowledge: KnowledgeConfig
    canvas: CanvasConfig
    sleep: SleepConfig
    steam: SteamConfig
    models: dict[str, Any]
    tool_policy: dict[str, Any]

    def channel(self, name: str) -> ChannelConfig:
        return self.channels.get(name, ChannelConfig(name=name))

    @property
    def canvas_size(self) -> tuple[int, int]:
        """Размер холста: модель считает по нему координаты."""
        return int(self.canvas.width), int(self.canvas.height)

    def role_models(self) -> dict[str, dict[str, Any]]:
        """Роли -> {primary, fallbacks} из models.yaml. Основа роутера."""
        return _sub(self.models, "roles")

    def model_alias(self, name: str) -> dict[str, Any]:
        models = _sub(self.models, "models")
        if name not in models:
            raise KeyError(f"Модель '{name}' не описана в models.yaml")
        return models[name]

    def base_url(self) -> str:
        """Адрес основного провайдера: по нему видно, куда уходят запросы."""
        try:
            alias = str((self.role_models().get("dialog") or {}).get("primary") or "")
            model = self.model_alias(alias)
        except KeyError:
            return ""
        provider = _sub(self.models, "providers").get(str(model.get("provider") or "")) or {}
        return str(model.get("base_url") or provider.get("base_url") or "")


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


@lru_cache(maxsize=1)
def load_limits() -> LimitsConfig:
    """Пороги показа текста.

    Кэшируются: конфиг читается один раз при старте, а смотреть в разные
    места на разные значения бессмысленно — тогда журнал, панель и промпт
    показывают разное.
    """
    return load_config().limits


@lru_cache(maxsize=1)
def load_memory() -> MemoryConfig:
    """Настройки памяти: ярусы важности и прочие пороги.

    Кэшируются, как и остальные пороги: ярусы должны быть одни и те же и в
    промпте, и в уборке, и в извлечении фактов.
    """
    return load_config().memory


@lru_cache(maxsize=1)
def load_clip() -> ClipConfig:
    """Настройки CLIP: когда отпускать модель, чтобы не держать гигабайт RAM.

    Кэшируются, как и остальные пороги: выгрузка должна считаться по
    одному и тому же правилу, а не перечитывать конфиг на каждый кадр.
    """
    return load_config().clip


def load_env(root: Path = REPO_ROOT) -> None:
    """Минимальный загрузчик .env: переменные окружения имеют приоритет."""
    env_path = root / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(root: Path = REPO_ROOT) -> AppConfig:
    """Конфиг из трёх YAML.

    Читается не каждый раз: файлы тяжёлые, а конфиг спрашивают десятки раз
    за один ход диалога (пороги памяти, имена в канале, ленты новостей).
    Без кэша ход тратил на разбор файлов больше, чем на сборку промпта.
    Кэш живёт пару секунд: правка руками видна почти сразу, и при этом
    повторные запросы внутри одного хода не трогают диск.
    """
    key = Path(root).resolve()
    now = time.monotonic()
    cached = _CONFIG_CACHE.get(key)
    if cached is not None and now - cached[0] < _CONFIG_TTL_SECONDS:
        return cached[1]
    config = _read_config(key)
    _CONFIG_CACHE[key] = (now, config)
    return config


def _read_config(root: Path) -> AppConfig:
    raw = _load_yaml(root / "config.yaml")
    # Имена файлов — из конфига: иначе правка в config.yaml ничего не значила.
    llm_raw = raw.get("llm") or {}
    tools_raw = raw.get("tools") or {}
    models = _load_yaml(root / str(llm_raw.get("models_file") or "models.yaml"))
    tool_policy = _load_yaml(root / str(tools_raw.get("policy_file") or "tools_policy.yaml"))

    paths_raw = _sub(raw, "paths")
    paths = PathsConfig(
        root=root,
        data_dir=_resolve(root, str(paths_raw.get("data_dir", "data"))),
        prompts_dir=_resolve(root, str(paths_raw.get("prompts_dir", "prompts"))),
        db_file=_resolve(root, str(paths_raw.get("db_file", "data/companion.db"))),
        logs_dir=_resolve(root, str(paths_raw.get("logs_dir", "data/logs"))),
        screenshots_dir=_resolve(root, str(paths_raw.get("screenshots_dir", "data/screenshots"))),
        trash_dir=_resolve(root, str(paths_raw.get("trash_dir", "data/trash"))),
        downloads_dir=_resolve(root, str(paths_raw.get("downloads_dir", "data/downloads"))),
        screenshots_keep=int(paths_raw.get("screenshots_keep", 40)),
        disk_limit_gb=float(paths_raw.get("disk_limit_gb", 10.0)),
        trash_keep_days=int(paths_raw.get("trash_keep_days", 30)),
        downloads_keep_days=int(paths_raw.get("downloads_keep_days", 30)),
    )

    channels_raw = _sub(raw, "channels")

    def _browser_cfg(name: str) -> BrowserConfig:
        """Настройки окна браузера канала: пусто — значит окна нет."""
        raw_browser = _sub(_sub(channels_raw, name), "browser")
        return BrowserConfig(
            enabled=bool(raw_browser.get("enabled", False)),
            profile_dir=str(
                _resolve(root, str(raw_browser.get("profile_dir", "data/discord_profile")))
            ),
            executable_path=str(raw_browser.get("executable_path", "")),
            headless=bool(raw_browser.get("headless", False)),
            typing_delay_ms=int(raw_browser.get("typing_delay_ms", 49)),
            typing_speed_factor=float(raw_browser.get("typing_speed_factor", 1.5)),
            typing_jitter=float(raw_browser.get("typing_jitter", 0.7)),
            word_pause_ms=int(raw_browser.get("word_pause_ms", 280)),
            message_pause_seconds=float(raw_browser.get("message_pause_seconds", 6.0)),
        )

    channels = {
        name: ChannelConfig(
            name=name,
            enabled=bool(_sub(channels_raw, name).get("enabled", False)),
            token_env=_sub(channels_raw, name).get("token_env"),
            use_token=bool(_sub(channels_raw, name).get("use_token", False)),
            use_token_for_reads=bool(
                _sub(channels_raw, name).get("use_token_for_reads", False)
            ),
            use_gateway=bool(_sub(channels_raw, name).get("use_gateway", False)),
            allowed_user_ids=tuple(
                str(uid) for uid in (_sub(channels_raw, name).get("allowed_user_ids") or [])
            ),
            allowed_user_names=tuple(
                str(name_) for name_ in (_sub(channels_raw, name).get("allowed_user_names") or [])
            ),
            self_name=str(_sub(channels_raw, name).get("self_name", "")),
            primary_user_id=str(_sub(channels_raw, name).get("primary_user_id", "")),
            owner_names=tuple(
                str(item) for item in (_sub(channels_raw, name).get("owner_names") or [])
            ),
            owner_avatar=str(_sub(channels_raw, name).get("owner_avatar", "")),
            poll_interval_seconds=float(
                _sub(channels_raw, name).get("poll_interval_seconds", 15.0)
            ),
            bundle_wait_seconds=float(
                _sub(channels_raw, name).get("bundle_wait_seconds", 4.0)
            ),
            typing_wait_seconds=float(
                _sub(channels_raw, name).get("typing_wait_seconds", 12.0)
            ),
            min_send_interval_seconds=float(
                _sub(channels_raw, name).get("min_send_interval_seconds", 20.0)
            ),
            mention_grace_seconds=float(
                _sub(channels_raw, name).get("mention_grace_seconds", 900.0)
            ),
            context_minutes=float(_sub(channels_raw, name).get("context_minutes", 10.0)),
            max_file_mb=int(_sub(channels_raw, name).get("max_file_mb", 8)),
            browser=_browser_cfg(name),
        )
        for name in ("web", "telegram", "discord")
    }

    emo_raw = _sub(raw, "emotions")

    news_raw = _sub(raw, "news")
    feeds_raw = news_raw.get("feeds") or {}
    news = NewsConfig(
        feeds={
            str(name): str(url)
            for name, url in feeds_raw.items()
            if isinstance(feeds_raw, dict)
        },
        twitter_accounts=tuple(
            str(acc) for acc in (news_raw.get("twitter_accounts") or [])
        ),
    )

    # Страницы, которые она открывает сама: из конфига, а не из кода.
    browser_pages = BrowserPagesConfig(
        pages=tuple(str(url) for url in (_sub(raw, "browser").get("pages") or []))
    )

    # Пороги показа: в конфиге, чтобы их можно было менять, не трогая код.
    limits_raw = _sub(raw, "limits")
    limits = LimitsConfig(
        **{
            field_name: int(limits_raw.get(field_name, default))
            for field_name, default in LimitsConfig().__dict__.items()
        }
    )

    cfg = AppConfig(
        root=root,
        service=ServiceConfig(**_known(ServiceConfig, _sub(raw, "service"))),
        paths=paths,
        persona=PersonaConfig(**_known(PersonaConfig, _sub(raw, "persona"))),
        channels=channels,
        news=news,
        browser_pages=browser_pages,
        limits=limits,
        memory=MemoryConfig(**_known(MemoryConfig, _sub(raw, "memory"))),
        clip=ClipConfig(**_known(ClipConfig, _sub(raw, "clip"))),
        emotions=EmotionsConfig(
            baseline={
                **_sub(emo_raw, "baseline"),
            },
            decay_tau_minutes={**_sub(emo_raw, "decay_tau_minutes")},
            sigmoid={**_sub(emo_raw, "sigmoid")},
            mirroring=float(emo_raw.get("mirroring", 0.15)),
            rumination_chance=float(emo_raw.get("rumination_chance", 0.15)),
            rumination_delay_minutes=float(emo_raw.get("rumination_delay_minutes", 60.0)),
            rumination_ttl_minutes=float(emo_raw.get("rumination_ttl_minutes", 720.0)),
            rumination_override_margin=float(
                emo_raw.get("rumination_override_margin", 0.08)
            ),
            saturation_gamma=float(emo_raw.get("saturation_gamma", 2.0)),
            saturation_floor=float(emo_raw.get("saturation_floor", 0.12)),
            target_pull_k=float(emo_raw.get("target_pull_k", 1.6)),
            target_bias=float(emo_raw.get("target_bias", 0.3)),
            max_step_per_event=float(emo_raw.get("max_step_per_event", 0.5)),
            max_step_per_minute=float(emo_raw.get("max_step_per_minute", 0.45)),
            min_step_per_event=float(emo_raw.get("min_step_per_event", 0.03)),
            label_hysteresis=float(emo_raw.get("label_hysteresis", 0.7)),
            calm_intensity_cap=float(emo_raw.get("calm_intensity_cap", 0.4)),
            neutral_intensity=float(emo_raw.get("neutral_intensity", 0.12)),
            appraisal_model=str(emo_raw.get("appraisal_model", "auto")),
            appraisal_slow_ms=int(emo_raw.get("appraisal_slow_ms", 12000)),
            appraisal_skip_turns=int(emo_raw.get("appraisal_skip_turns", 5)),
        ),
        expression=_load_expression(_sub(raw, "expression")),
        cognition=_load_cognition(_sub(raw, "cognition")),
        latency=LatencyConfig(**_known(LatencyConfig, _sub(raw, "latency"))),
        llm=LLMConfig(**_known(LLMConfig, llm_raw)),
        tools=ToolsConfig(**_known(ToolsConfig, _sub(raw, "tools"))),
        autonomy=AutonomyConfig(
            enabled=bool(_sub(raw, "autonomy").get("enabled", False)),
            tick_seconds=int(_sub(raw, "autonomy").get("tick_seconds", 180)),
            hourly_call_budget=int(_sub(raw, "autonomy").get("hourly_call_budget", 20)),
            presence_away_seconds=int(
                _sub(raw, "autonomy").get("presence_away_seconds", 900)
            ),
            write_first=bool(_sub(raw, "autonomy").get("write_first", True)),
            write_first_after_reply_minutes=float(
                _sub(raw, "autonomy").get("write_first_after_reply_minutes", 15.0)
            ),
            write_first_absence_hours=float(
                _sub(raw, "autonomy").get("write_first_absence_hours", 2.0)
            ),
            absence_first_hours=float(
                _sub(raw, "autonomy").get("absence_first_hours", 3.0)
            ),
            absence_step_hours=max(
                1.0, float(_sub(raw, "autonomy").get("absence_step_hours", 2.0))
            ),
            absence_max_steps=max(
                1, int(_sub(raw, "autonomy").get("absence_max_steps", 6))
            ),
            absence_night_from=int(
                _sub(raw, "autonomy").get("absence_night_from", 23)
            ),
            absence_night_to=int(_sub(raw, "autonomy").get("absence_night_to", 9)),
            absence_plan_window_hours=max(
                1.0, float(_sub(raw, "autonomy").get("absence_plan_window_hours", 24.0))
            ),
            project_pull_hours=float(_sub(raw, "autonomy").get("project_pull_hours", 3.0)),
            diary_pull_hours=float(_sub(raw, "autonomy").get("diary_pull_hours", 4.0)),
            project_work_cooldown_minutes=max(
                0.0, float(_sub(raw, "autonomy").get("project_work_cooldown_minutes", 45.0))
            ),
            project_journal_lines=max(
                0, int(_sub(raw, "autonomy").get("project_journal_lines", 3))
            ),
            project_knowledge_min_chars=max(
                0, int(_sub(raw, "autonomy").get("project_knowledge_min_chars", 80))
            ),
            project_evidence_tools=tuple(
                str(name)
                for name in (
                    _sub(raw, "autonomy").get("project_evidence_tools")
                    or AutonomyConfig.project_evidence_tools
                )
            ),
            project_evidence_window_minutes=max(
                0.0,
                float(
                    _sub(raw, "autonomy").get(
                        "project_evidence_window_minutes",
                        AutonomyConfig.project_evidence_window_minutes,
                    )
                ),
            ),
            project_sources_max=max(
                1, int(_sub(raw, "autonomy").get("project_sources_max", 12))
            ),
            project_session_reads=max(
                1, int(_sub(raw, "autonomy").get("project_session_reads", 2))
            ),
            project_session_material_chars=max(
                200,
                int(_sub(raw, "autonomy").get("project_session_material_chars", 4000)),
            ),
            project_note_ground_words=max(
                0, int(_sub(raw, "autonomy").get("project_note_ground_words", 1))
            ),
            project_note_ground_min_len=max(
                3, int(_sub(raw, "autonomy").get("project_note_ground_min_len", 6))
            ),
            book_query_terms=max(
                1, int(_sub(raw, "autonomy").get("book_query_terms", 4))
            ),
            book_query_stopwords=tuple(
                str(word).strip().lower()
                for word in (
                    _sub(raw, "autonomy").get("book_query_stopwords")
                    or AutonomyConfig.book_query_stopwords
                )
                if str(word).strip()
            ),
            search_query_terms=max(
                1, int(_sub(raw, "autonomy").get("search_query_terms", 4))
            ),
            search_query_max_chars=max(
                10, int(_sub(raw, "autonomy").get("search_query_max_chars", 80))
            ),
            search_query_variants=max(
                1, int(_sub(raw, "autonomy").get("search_query_variants", 8))
            ),
            search_results_limit=max(
                1, int(_sub(raw, "autonomy").get("search_results_limit", 8))
            ),
            search_read_limit=max(
                1, int(_sub(raw, "autonomy").get("search_read_limit", 40))
            ),
            search_url_attempts=max(
                1, int(_sub(raw, "autonomy").get("search_url_attempts", 2))
            ),
            search_rephrases=max(
                0, int(_sub(raw, "autonomy").get("search_rephrases", 2))
            ),
            project_searches_max=max(
                1, int(_sub(raw, "autonomy").get("project_searches_max", 40))
            ),
            search_query_stopwords=tuple(
                str(word).strip().lower()
                for word in (
                    _sub(raw, "autonomy").get("search_query_stopwords")
                    or AutonomyConfig.search_query_stopwords
                )
                if str(word).strip()
            ),
            seed_projects=tuple(
                dict(item) for item in (_sub(raw, "autonomy").get("seed_projects") or [])
            ),
            portrait_enabled=bool(
                _sub(raw, "autonomy").get("portrait_enabled", True)
            ),
            portrait_min_confidence=max(
                0.0,
                min(
                    1.0,
                    float(
                        _sub(raw, "autonomy").get(
                            "portrait_min_confidence",
                            AutonomyConfig.portrait_min_confidence,
                        )
                    ),
                ),
            ),
            portrait_creates_per_day=max(
                0,
                int(
                    _sub(raw, "autonomy").get(
                        "portrait_creates_per_day",
                        AutonomyConfig.portrait_creates_per_day,
                    )
                ),
            ),
            portrait_look_minutes=max(
                1,
                int(
                    _sub(raw, "autonomy").get(
                        "portrait_look_minutes", AutonomyConfig.portrait_look_minutes
                    )
                ),
            ),
            portrait_cooldown_minutes=max(
                0.0,
                float(
                    _sub(raw, "autonomy").get(
                        "portrait_cooldown_minutes",
                        AutonomyConfig.portrait_cooldown_minutes,
                    )
                ),
            ),
            portrait_parts_max=max(
                1,
                int(
                    _sub(raw, "autonomy").get(
                        "portrait_parts_max", AutonomyConfig.portrait_parts_max
                    )
                ),
            ),
            portrait_name_stopwords=tuple(
                str(word).strip().lower()
                for word in (
                    _sub(raw, "autonomy").get("portrait_name_stopwords")
                    or AutonomyConfig.portrait_name_stopwords
                )
                if str(word).strip()
            ),
            portrait_person_hints=tuple(
                str(word).strip().lower()
                for word in (
                    _sub(raw, "autonomy").get("portrait_person_hints")
                    or AutonomyConfig.portrait_person_hints
                )
                if str(word).strip()
            ),
            canvas_draw_enabled=bool(
                _sub(raw, "autonomy").get("canvas_draw_enabled", True)
            ),
            canvas_strokes_max=max(
                1,
                int(
                    _sub(raw, "autonomy").get(
                        "canvas_strokes_max", AutonomyConfig.canvas_strokes_max
                    )
                ),
            ),
            canvas_review_after_draw=bool(
                _sub(raw, "autonomy").get("canvas_review_after_draw", True)
            ),
            canvas_clear_before_draw=bool(
                _sub(raw, "autonomy").get("canvas_clear_before_draw", True)
            ),
        ),
        solo=SoloConfig(
            enabled=bool(_sub(raw, "solo").get("enabled", True)),
            think_before_reply=bool(_sub(raw, "solo").get("think_before_reply", True)),
            think_policy=str(_sub(raw, "solo").get("think_policy", "adaptive")),
            think_min_significance=float(
                _sub(raw, "solo").get("think_min_significance", 0.35)
            ),
            think_timeout_seconds=float(
                _sub(raw, "solo").get("think_timeout_seconds", 25.0)
            ),
            thoughts_in_prompt=int(_sub(raw, "solo").get("thoughts_in_prompt", 3)),
            thought_revision=bool(_sub(raw, "solo").get("thought_revision", True)),
            look_at_screen=bool(_sub(raw, "solo").get("look_at_screen", True)),
            self_think_minutes=float(_sub(raw, "solo").get("self_think_minutes", 25.0)),
            panel_limit=int(_sub(raw, "solo").get("panel_limit", 40)),
        ),
        vision=VisionConfig(**_known(VisionConfig, _sub(raw, "vision"))),
        knowledge=KnowledgeConfig(**_known(KnowledgeConfig, _sub(raw, "knowledge"))),
        canvas=CanvasConfig(**_known(CanvasConfig, _sub(raw, "canvas"))),
        sleep=SleepConfig(**_known(SleepConfig, _sub(raw, "sleep"))),
        steam=SteamConfig(**_known(SteamConfig, _sub(raw, "steam"))),
        models=models,
        tool_policy=tool_policy,
    )
    return cfg
