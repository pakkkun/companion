"""Эмоциональное ядро.

Эмоция здесь — не строка в промпте, а состояние: непрерывное ядро PAD
(приятность / активация / доминантность) плюс дискретная метка, которая из него выводится.
У состояния есть инерция, затухание со своими постоянными времени и руминация.
Генеративная модель отвечает только за выражение — за состояние отвечает этот модуль.
"""

from __future__ import annotations

import logging
import math
import random
import re
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import EmotionsConfig

log = logging.getLogger(__name__)

STATE_KEY = "emotions:state"

# Метки, которые вообще возможны. Значения — параметры поведения, а не украшение.
#
# Базовые тринадцать — «учебные»: радость, страх, гнев и прочие. Рядом —
# те, что делают человека рядом живым: желание, ревность, нежность, вина,
# благодарность, смущение, удивление, гордость, усталость. Без них она
# умеет радоваться и сердиться, но не хотеть и не стыдеться.
EMOTIONS: dict[str, dict[str, Any]] = {
    "спокойно": {"pad": (0.1, 0.0, 0.1), "tau": 120},
    "радость": {"pad": (0.7, 0.5, 0.4), "tau": 90},
    "интерес": {"pad": (0.4, 0.6, 0.1), "tau": 25},
    "облегчение": {"pad": (0.5, -0.2, 0.3), "tau": 30},
    "тепло": {"pad": (0.8, -0.1, 0.0), "tau": 240},
    "нежность": {"pad": (0.75, -0.15, 0.1), "tau": 240},
    "желание": {"pad": (0.55, 0.5, 0.0), "tau": 60},
    "тревога": {"pad": (-0.3, 0.6, -0.4), "tau": 720},
    "грусть": {"pad": (-0.7, -0.3, -0.4), "tau": 900},
    "обида": {"pad": (-0.4, 0.1, -0.7), "tau": 100000},
    "злость": {"pad": (-0.6, 0.9, 0.5), "tau": 360},
    "стыд": {"pad": (-0.6, 0.3, -0.7), "tau": 600},
    "смущение": {"pad": (0.1, 0.45, -0.55), "tau": 120},
    "вина": {"pad": (-0.35, 0.25, -0.5), "tau": 240},
    "ревность": {"pad": (-0.3, 0.55, -0.45), "tau": 300},
    "раздражение": {"pad": (-0.3, 0.3, 0.2), "tau": 120},
    "благодарность": {"pad": (0.65, 0.05, 0.1), "tau": 120},
    "удивление": {"pad": (0.25, 0.75, 0.0), "tau": 25},
    "гордость": {"pad": (0.6, 0.25, 0.55), "tau": 180},
    "усталость": {"pad": (-0.15, -0.55, -0.15), "tau": 180},
    "скука": {"pad": (-0.1, -0.4, -0.1), "tau": 480},
    "предвкушение": {"pad": (0.3, 0.4, 0.0), "tau": 45},
}


# Явное примирение — не «мне стало легче», а закрытие темы. Шаблоны короткие:
# проверяются только когда «не отпускает» уже есть, поэтому редкие ложные
# срабатывания не создают, а снимают напряжение.
_RESOLUTION_PATTERNS = (
    r"(?<!\w)(извин|прости)",
    r"(?<!\w)(?:я\s+)?(?:был|была)\s+неправ",
    r"(?<!\w)я\s+не\s+хотел",
    r"(?<!\w)(перегнул|перегнула|погорячил|погорячила)",
    r"(?<!\w)(забудем|забудь|проехали|замяли)",
    r"(?<!\w)(помирил|помирились|поговорили)",
    r"(?<!\w)(?:всё|все)\s+(?:решили|понял|поняла|хорошо|в\s+порядке)",
    r"(?<!\w)вопрос\s+закрыт",
    r"(?<!\w)решено(?!\w)",
    r"(?<!\w)больше\s+не\s+повторится",
    r"(?<!\w)ты\s+прав(?:а)?(?!\w)",
    r"(?<!\w)(согласен|согласна)(?!\w)",
    r"(?<!\w)не\s+(?:злись|обижайся)",
)


def detects_resolution(text: str) -> bool:
    """Есть ли в его словах явное «тема закрыта»: извинение, примирение, итог."""
    low = str(text or "").lower()
    return any(re.search(pattern, low) for pattern in _RESOLUTION_PATTERNS)


@dataclass
class EmotionState:
    """Текущее состояние. Значения ядра лежат в диапазоне -1..1."""

    pleasure: float = 0.1
    arousal: float = 0.0
    dominance: float = 0.1
    label: str = "спокойно"
    intensity: float = 0.0
    reason: str = ""
    updated_at: float = 0.0
    rumination: str | None = None
    rumination_at: float = 0.0
    # Насколько сильным было событие, оставившее тему. Нужно, чтобы новое
    # событие могло честно перебить старое, а не тонуло в нём.
    rumination_strength: float = 0.0
    # Возвращалась ли она к этой теме уже. Возврат бывает один: иначе сильное
    # чувство поджигает состояние на каждом ходу и не даёт ей успокоиться.
    rumination_fired: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmotionState:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    def pad(self) -> tuple[float, float, float]:
        return (self.pleasure, self.arousal, self.dominance)

    def intensity_label(self) -> str:
        if self.intensity < 0.15:
            return "едва заметно"
        if self.intensity < 0.45:
            return "заметно"
        if self.intensity < 0.75:
            return "сильно"
        return "очень сильно"

    def describe(self) -> str:
        """Описание состояния словами — именно оно попадает в промпт."""
        parts = [f"настроение: {self.label}, чувствуется {self.intensity_label()}"]
        # Повод показываем, только когда чувство заметно: мелкий повод в промпте
        # только провоцировал её возвращаться к нему раз за разом.
        if self.reason and self.intensity >= 0.2:
            parts.append(f"повод: {self.reason}")
        if self.rumination:
            parts.append(f"не отпускает: {self.rumination}")
        return "; ".join(parts)


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class EmotionCore:
    """Все формулы эмоций собраны здесь: их можно крутить в конфиге, а не в коде."""

    def __init__(self, config: EmotionsConfig) -> None:
        self.config = config
        self.sigmoid_k = float(config.sigmoid.get("k", 4.0))
        self.sigmoid_s0 = float(config.sigmoid.get("s0", 0.3))
        self.sigmoid_max = float(config.sigmoid.get("i_max", 1.0))
        self.mirroring = float(config.mirroring)
        self.rumination_chance = float(config.rumination_chance)
        # Через сколько минут неотступная мысль возвращается к теме...
        self.rumination_delay_minutes = float(
            getattr(config, "rumination_delay_minutes", 60.0)
        )
        # ...и через сколько минут тема наконец отпускает.
        self.rumination_ttl_minutes = float(getattr(config, "rumination_ttl_minutes", 720.0))
        # Новое событие перебивает старую тему, только если оно заметно сильнее.
        self.rumination_override_margin = float(
            getattr(config, "rumination_override_margin", 0.08)
        )
        self.baseline = config.baseline
        self.saturation_gamma = float(getattr(config, "saturation_gamma", 2.0))
        self.saturation_floor = float(getattr(config, "saturation_floor", 0.12))
        self.target_pull_k = float(getattr(config, "target_pull_k", 1.6))
        self.target_bias = float(getattr(config, "target_bias", 0.3))
        self.max_step_per_event = float(getattr(config, "max_step_per_event", 0.5))
        self.max_step_per_minute = float(getattr(config, "max_step_per_minute", 0.45))
        self.min_step_per_event = float(getattr(config, "min_step_per_event", 0.03))
        self.label_hysteresis = float(getattr(config, "label_hysteresis", 0.7))
        self.calm_intensity_cap = float(getattr(config, "calm_intensity_cap", 0.4))
        # Ниже этой силы — нейтраль: метка не показывается, состояние «спокойно».
        self.neutral_intensity = float(getattr(config, "neutral_intensity", 0.12))

    # --- базовая линия ------------------------------------------------------

    def baseline_for_hour(self, hour: int) -> tuple[float, float, float]:
        """Базовая линия не ноль, а «спокойное состояние» — и она зависит от времени суток."""
        p = float(self.baseline.get("pleasure", 0.1))
        a = float(self.baseline.get("arousal", 0.0))
        d = float(self.baseline.get("dominance", 0.1))
        if hour < 6:  # ночь
            a -= 0.25
            d -= 0.05
        elif hour < 11:  # утро
            a += 0.20
            p += 0.05
        elif hour < 17:  # день
            a += 0.10
        elif hour < 23:  # вечер
            a -= 0.05
            p += 0.05
        return _clamp(p), _clamp(a), _clamp(d)

    # --- кинетика -----------------------------------------------------------

    def intensity_for(self, significance: float) -> float:
        """Сиглоид отклика: мелочь почти не трогает, крупное событие — крутая реакция."""
        s = _clamp(significance, 0.0, 1.0)
        return self.sigmoid_max / (1.0 + math.exp(-self.sigmoid_k * (s - self.sigmoid_s0)))

    def tau_for(self, label: str) -> float:
        configured = self.config.decay_tau_minutes.get(label)
        if configured:
            return float(configured)
        return float(EMOTIONS.get(label, {}).get("tau", 120))

    def _expire_rumination(self, state: EmotionState, now: float) -> None:
        """Тема, которую отпустило, больше не занимает голову.

        Раньше «не отпускает» ставилось один раз и не снималось никогда: тема
        висела в панели сутками, а состояние поджигалось на каждом ходу.
        """
        if not state.rumination:
            return
        age_min = (now - state.rumination_at) / 60.0
        if age_min < self.rumination_ttl_minutes:
            return
        state.rumination = None
        state.rumination_at = 0.0
        state.rumination_strength = 0.0
        state.rumination_fired = False

    def release_rumination(
        self, state: EmotionState, *, reason: str = "", now: float | None = None
    ) -> EmotionState:
        """Закрыть тему: он извинился, вопрос решили или действие выполнено.

        reason не попадает в состояние — это только повод для решения, а не
        новая мысль. Тема снимается целиком, чтобы она не возвращалась к ней
        через час после того, как всё уже сказано.
        """
        if not state.rumination:
            return state
        state.rumination = None
        state.rumination_at = 0.0
        state.rumination_strength = 0.0
        state.rumination_fired = False
        if now is not None:
            state.updated_at = max(state.updated_at, float(now))
        return state

    def decay(self, state: EmotionState, now: float) -> EmotionState:
        """Возврат к базовой линии. Обида не затухает сама — для неё tau огромный."""
        self._expire_rumination(state, now)
        elapsed_min = max(0.0, (now - state.updated_at) / 60.0)
        if elapsed_min <= 0:
            return state
        # Час берём из того же момента, что и затухание: иначе состояние
        # тянется к ночной базовой линии в полдень (и наоборот).
        hour = datetime.fromtimestamp(now).hour
        bp, ba, bd = self.baseline_for_hour(hour)
        tau = self.tau_for(state.label)
        factor = math.exp(-elapsed_min / max(tau, 1.0))

        intensity = state.intensity * factor
        # ядро тянется к базовой линии, но не мгновенно
        state.pleasure = _clamp(bp + (state.pleasure - bp) * factor)
        state.arousal = _clamp(ba + (state.arousal - ba) * factor)
        state.dominance = _clamp(bd + (state.dominance - bd) * factor)
        state.intensity = _clamp(intensity, 0.0, 1.0)
        state.updated_at = now
        if state.intensity < self.neutral_intensity:
            # Нейтральный фон: силы нет — значит, и метки нет. Раньше порог был
            # 0.05, и она почти всегда оставалась «заметно»: человек же большую
            # часть времени в спокойствии, а эмоция — всплеск.
            state.label = "спокойно"
            state.reason = ""
        return state

    def _headroom(self, value: float) -> float:
        """Насыщение прибавки: у края шкалы событие почти не двигает состояние."""
        return max(self.saturation_floor, 1.0 - abs(value) ** self.saturation_gamma)

    def _target_for(
        self, label: str, deltas: tuple[float, float, float]
    ) -> tuple[float, float, float] | None:
        """Куда событие тянет состояние.

        У каждой метки своя PAD-точка («тепло» — это 0.8 / -0.1 / 0.0), и оценка
        модели смещает её, но не ломает: без такой цели повторяющиеся тёплые
        реплики просто копятся и прижимают удовольствие к единице, где все
        эмоции сливаются в одно «хорошо».
        """
        spec = EMOTIONS.get(label)
        if not spec:
            return None
        pad = spec.get("pad", (0.0, 0.0, 0.0))
        return tuple(
            _clamp(base + self.target_bias * delta, -0.95, 0.95)
            for base, delta in zip(pad, deltas, strict=False)
        )

    def apply_event(
        self,
        state: EmotionState,
        deltas: tuple[float, float, float],
        label: str,
        significance: float,
        reason: str,
        now: float,
        phrase: str = "",
    ) -> EmotionState:
        """Событие сдвигает состояние — со скоростью, а не по щелчку.

        Малое событие почти не видно — это и делает её живой. А крупное не может
        перекрашивать всё разом: сколько шкалы уйдёт, решает бюджет шага.

        phrase — короткая фраза «что не отпускает». Если её нет, берётся повод.
        """
        # минуты от последнего события — до decay, он обновляет метку времени
        elapsed_min = max(0.0, (now - state.updated_at) / 60.0)
        state = self.decay(state, now)
        intensity = self.intensity_for(significance)
        dp, da, dd = deltas
        # чем сильнее событие, тем быстрее состояние идёт к своей точке
        alpha = 1.0 - math.exp(-intensity * self.target_pull_k)
        # Бюджет шага: за минуту переписки не больше max_step_per_minute, за один
        # рывок — не больше max_step_per_event, но любое событие двигает хоть немного.
        budget = max(
            self.min_step_per_event,
            min(self.max_step_per_event, self.max_step_per_minute * elapsed_min),
        )

        def step(current: float, wanted: float) -> float:
            delta = wanted - current
            delta = max(-budget, min(budget, delta))
            return _clamp(current + delta)

        target = self._target_for(label, deltas)
        if target is None:
            # метка неизвестна — простое прибавление, пусть с насыщением
            state.pleasure = step(
                state.pleasure, state.pleasure + dp * intensity * self._headroom(state.pleasure)
            )
            state.arousal = step(
                state.arousal, state.arousal + da * intensity * self._headroom(state.arousal)
            )
            state.dominance = step(
                state.dominance, state.dominance + dd * intensity * self._headroom(state.dominance)
            )
        else:
            state.pleasure = step(state.pleasure, state.pleasure + (target[0] - state.pleasure) * alpha)
            state.arousal = step(state.arousal, state.arousal + (target[1] - state.arousal) * alpha)
            state.dominance = step(
                state.dominance, state.dominance + (target[2] - state.dominance) * alpha
            )

        if intensity >= 0.12:
            # Гистерезис: лёгкая реплика не снимает сильное чувство.
            strong_enough = intensity >= state.intensity * self.label_hysteresis
            if label in EMOTIONS and (label == state.label or strong_enough):
                if label != state.label:
                    # Метка сменилась — старый повод под ней был бы ложью
                    # («облегчение; повод: он давно не пишет»). Пусто честнее.
                    state.reason = reason
                else:
                    state.reason = reason or state.reason
                state.label = label
            # Сила тоже сходится к силе события, а не только растёт. Иначе после
            # одной сильной реплики она навсегда остаётся «очень сильно».
            state.intensity = _clamp(state.intensity + (intensity - state.intensity) * alpha)
            state.updated_at = now

        # «Спокойно (сильно)» — внутреннее противоречие в промпте. Правило
        # действует всегда, а не только когда событие сильное: иначе слабый
        # ход оставлял состояние с сильной эмоцией под спокойной меткой.
        if state.label == "спокойно":
            state.intensity = min(state.intensity, self.calm_intensity_cap)

        # Новая сильная тема перебивает старую. Это не «забыла» — просто
        # случившееся важнее, и старая мысль больше не держит.
        if state.rumination:
            old_strength = float(state.rumination_strength or 0.0)
            if significance >= max(0.6, old_strength + self.rumination_override_margin):
                state = self.release_rumination(state, reason="перебило", now=now)

        # руминация: сильная эмоция может не отпустить и вернуться позже
        if significance >= 0.6 and random.random() < self.rumination_chance:
            # Своя короткая фраза, а не разбор события: «не отпускает» должно
            # быть названием темы, а не пересказом диалога.
            state.rumination = phrase or reason or label
            state.rumination_at = now
            state.rumination_strength = significance
            # Новая тема — новый незакрытый гештальт, к ней можно вернуться.
            state.rumination_fired = False

        return state

    def mirror(
        self, state: EmotionState, user_arousal: float, user_valence: float, now: float
    ) -> EmotionState:
        """Лёгкое заражение: тон собеседника сдвигает её, но она не становится его копией."""
        state = self.decay(state, now)
        state.arousal = _clamp(
            state.arousal + self.mirroring * (user_arousal - state.arousal) * 0.5
        )
        state.pleasure = _clamp(
            state.pleasure + self.mirroring * (user_valence - state.pleasure) * 0.3
        )
        state.updated_at = now
        return state

    def maybe_ruminate(self, state: EmotionState, now: float) -> EmotionState:
        """«Не отпускает» возвращается к теме — и возвращается один раз.

        Незакрытый гештальт: через час после сильного чувства она сама
        возвращается к нему. Но возврат не бесконечный: поджигать состояние на
        каждом ходу — значит, не дать ей успокоиться никогда.
        """
        self._expire_rumination(state, now)
        if not state.rumination or state.rumination_fired:
            return state
        age_min = (now - state.rumination_at) / 60.0
        if age_min < self.rumination_delay_minutes:
            return state
        state.pleasure = _clamp(state.pleasure - 0.05)
        state.arousal = _clamp(state.arousal + 0.05)
        state.intensity = _clamp(state.intensity + 0.08)
        state.rumination_fired = True
        # Отсчёт от нового момента: тема живёт дальше, но второй раз не поджигает.
        state.rumination_at = now
        state.updated_at = now
        return state

    # --- хранение -----------------------------------------------------------

    def load(self, conn: sqlite3.Connection) -> EmotionState:
        """Читает состояние из kv. Значение там — JSON-строка, а не готовый объект."""
        import json

        from ..core.failures import is_technical_failure
        from ..db.db import get_kv

        raw = get_kv(conn, STATE_KEY)
        if not raw:
            return EmotionState()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("Повреждённое состояние эмоций в kv, начинаю с нуля")
            return EmotionState()
        state = EmotionState.from_dict(data) if isinstance(data, dict) else EmotionState()
        # Сбой модели или инструмента не должен оставлять её раздражённой:
        # это была техническая причина, а не событие её жизни.
        if is_technical_failure(state.reason):
            return EmotionState()
        return state

    def save(self, conn: sqlite3.Connection, state: EmotionState) -> None:
        import json

        from ..db.db import set_kv

        set_kv(conn, STATE_KEY, json.dumps(state.as_dict(), ensure_ascii=False))

    def log(self, conn: sqlite3.Connection, state: EmotionState, context: str = "") -> None:
        """История состояний — по ней рисуется график эмоций в панели."""
        from ..core.failures import is_technical_failure

        if is_technical_failure(context):
            # Технические провалы не должны выглядеть как её чувства.
            return
        conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'emotion', ?)",
            (
                __import__("json").dumps(
                    {
                        "label": state.label,
                        "intensity": round(state.intensity, 3),
                        "context": context,
                    },
                    ensure_ascii=False,
                ),
            ),
        )


def _pick(options: tuple[str, ...]) -> str:
    """Выбрать одну формулировку из нескольких.

    Один и тот же повод из хода в ход читался как заевшая пластинка: в промпте
    он появлялся одинаковым, и она возвращалась к нему снова.
    """
    return random.choice(options)


def heuristic_deltas(text: str) -> tuple[tuple[float, float, float], str, float, str]:
    """Грубая эвристика на случай, если модель оценки недоступна.

    Возвращает (дельты, метка, значимость, повод). Это запасной путь, а не основной:
    настоящая оценка делается моделью (emotions/appraisal.py). Но когда апстрим в
    вязкой полосе, именно эвристика отвечает за то, увидит ли она горе — поэтому
    ключевые поводы (потеря, страх, скука, усталость) распознаются явно.
    """
    lowered = text.lower()
    greeting = ("привет", "здравствуй", "доброе утро", "добрый день", "добрый вечер", "хай", "прив")
    affection = ("люблю тебя", "мне тепло", "скучаю по тебе", "обнимаю", "целую")
    positive = ("спасибо", "люблю", "круто", "хорошо", "рад", "ура", "смешно", "отлично")
    grief = (
        "умер", "умерла", "ушла навсегда", "ушёл навсегда", "кошка ушла", "питомец",
        "тяжело", "плачу", "слёзы", "скучаю", "тоска", "потеря", "расставани", "больно",
        "плохо", "дурно", "хоронил", "похорон",
    )
    anxiety = (
        "боюсь", "страшно", "тревожно", "волнуюсь", "паника", "не сплю", "нервничаю",
        "стресс", "экзамен", "собеседовани",
    )
    boredom = ("скучно", "нечего делать", "ничем не хочется", "нудно", "рутин")
    fatigue = ("устал", "вымотан", "хочу спать", "измотал", "не выспал")
    insult = (
        "ненавижу", "бесишь", "отстой", "заткнись", "надоел", "дурак", "тупая", "глупая",
        "злюсь", "замолчи", "закройся", "наорал", "орал", "кричал", "хамит", "унижал",
        "злост", "злоб",
    )
    teasing = ("ха-ха", "лол", "ржу", "шучу", "хохочу", "смеял", "уморил", "ржач")
    if any(word in lowered for word in grief):
        result = (-0.55, -0.2, -0.3), "грусть", 0.65, _pick(("ему тяжело", "у него плохо", "его что-то задело"))
    elif any(word in lowered for word in anxiety):
        result = (-0.3, 0.6, -0.4), "тревога", 0.6, _pick(("он волнуется", "он нервничает", "у него тревога"))
    elif any(word in lowered for word in insult):
        result = (-0.45, 0.4, -0.1), "раздражение", 0.55, _pick(("он грубит", "он задел", "он сказал резко"))
    elif any(word in lowered for word in greeting):
        # приветствие — тёплое, но мелкое событие: состояние не перекрашиваем
        result = (0.15, 0.10, 0.05), "спокойно", 0.15, _pick(("он поздоровался", "привет от него", "он заглянул"))
    elif any(word in lowered for word in affection):
        result = (0.5, -0.1, 0.1), "тепло", 0.55, _pick(("он выразил теплоту", "он был мил", "он сказал что-то приятное"))
    elif any(word in lowered for word in positive):
        result = (0.35, 0.25, 0.15), "радость", 0.45, _pick(("он сказал что-то приятное", "он похвалил", "он порадовал"))
    elif any(word in lowered for word in fatigue):
        result = (0.0, -0.15, 0.05), "спокойно", 0.3, _pick(("он устал", "он выдохся", "он не спал"))
    elif any(word in lowered for word in boredom):
        result = (-0.1, -0.4, -0.1), "скука", 0.35, _pick(("ему скучно", "ему нечем заняться", "он скучает"))
    elif any(word in lowered for word in teasing):
        result = (0.25, 0.35, 0.1), "интерес", 0.35, _pick(("он пошутил", "он рассмешил", "он шутил"))
    elif len(text.strip()) < 3:
        result = (0.0, 0.05, 0.0), "спокойно", 0.1, _pick(("почти ничего не сказал", "почти пусто", "он коротко"))
    else:
        result = (0.0, 0.1, 0.0), "спокойно", 0.2, _pick(("обычная реплика", "ничего особенного", "он ни о чём", "просто реплика"))
    return result
