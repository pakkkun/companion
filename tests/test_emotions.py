"""Проверки эмоционального ядра: кинетика должна быть предсказуемой."""

from __future__ import annotations

import time
from datetime import datetime

from companion.config import load_config
from companion.emotions.appraisal import heuristic_deltas
from companion.emotions.core import (
    EMOTIONS,
    EmotionCore,
    EmotionState,
    detects_resolution,
)

REPO_ROOT = load_config().root


def make_core() -> EmotionCore:
    return EmotionCore(load_config(REPO_ROOT).emotions)


def test_small_event_does_not_change_state():
    """Мелочь не должна перекрашивать состояние: для этого есть порог интенсивности."""
    core = make_core()
    now = time.time()
    tiny = core.apply_event(
        EmotionState(label="спокойно"), (0.9, 0.9, 0.9), "радость", 0.05, "он чихнул", now
    )
    huge = core.apply_event(
        EmotionState(label="спокойно"),
        (0.9, 0.9, 0.9),
        "радость",
        0.9,
        "он сказал что гордится ею",
        now,
    )

    assert tiny.label == "спокойно", "мелочь не должна менять метку"
    assert huge.label == "радость"
    # и сдвигает состояние заметно слабее, чем крупное событие
    assert (huge.pleasure - tiny.pleasure) > 0.4


def test_response_curve_is_monotonic():
    core = make_core()
    values = [core.intensity_for(s) for s in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert values == sorted(values)
    assert values[-1] > values[0]


def test_a_faint_state_is_neutral():
    """Человек большую часть времени в нейтральном фоне: метки быть не должно."""
    core = make_core()
    now = time.time()
    state = EmotionState(label="интерес", intensity=0.2, updated_at=now)
    state.updated_at = now - 3600
    settled = core.decay(state, now)
    assert settled.intensity < core.neutral_intensity
    assert settled.label == "спокойно"


def test_a_routine_ask_is_not_an_event():
    """Просьба «найди что-нибудь» не должна поднимать состояние."""
    from companion.emotions.appraisal import _cap_routine

    assert _cap_routine("просьба", 0.6) <= 0.3
    assert _cap_routine("обычное", 0.55) <= 0.3
    # а настоящее событие — может
    assert _cap_routine("комплимент", 0.6) == 0.6


def test_big_event_is_strong():
    core = make_core()
    assert core.intensity_for(0.95) > 0.8


def test_decay_pulls_state_to_baseline():
    core = make_core()
    state = EmotionState(pleasure=1.0, arousal=1.0, dominance=1.0, label="радость", intensity=1.0)
    state.updated_at = time.time() - 3600  # час назад
    decayed = core.decay(state, time.time())
    assert decayed.pleasure < 1.0
    assert decayed.intensity < 1.0


def test_grudge_does_not_decay_by_time():
    core = make_core()
    state = EmotionState(label="обида", intensity=0.6)
    state.updated_at = time.time() - 3600 * 24 * 5  # пять дней
    decayed = core.decay(state, time.time())
    assert decayed.intensity > 0.5, "обида не должна сама по себе отпускать"


def test_apply_event_moves_state_in_expected_direction():
    core = make_core()
    now = time.time()
    moved = core.apply_event(EmotionState(), (0.5, 0.4, 0.2), "радость", 0.8, "он похвалил её", now)
    assert moved.pleasure > 0.1
    assert moved.label == "радость"


def test_repeated_warm_events_do_not_pin_her_at_the_ceiling():
    """Без насыщения пара тёплых фраз прижимает удовольствие к единице навсегда."""
    core = make_core()
    state = EmotionState()
    now = time.time()
    steps: list[float] = []
    for i in range(12):
        before = state.pleasure
        state = core.apply_event(state, (0.4, -0.3, 0.5), "тепло", 0.5, f"реплика {i}", now + i)
        steps.append(state.pleasure - before)

    assert state.pleasure > 0.4, "тёплые события всё же должны её поднимать"
    assert state.pleasure < 0.95, "но не прижимать к краю шкалы"
    assert steps[0] > steps[-1], "отклик должен убывать, а не быть постоянным"


def test_saturation_keeps_the_first_reaction_visible():
    core = make_core()
    state = core.apply_event(EmotionState(), (0.5, 0.4, 0.2), "радость", 0.8, "похвалил", time.time())
    assert state.pleasure > 0.3, "первая же хорошая новость должна быть заметна"


def test_bad_news_still_bites_from_a_high_state():
    """Насыщение симметрично, но обидное всё равно должно пробивать хорошее настроение."""
    core = make_core()
    now = time.time()
    state = EmotionState(pleasure=0.8, arousal=0.2, dominance=0.3, label="тепло", updated_at=now)
    after = core.apply_event(state, (-0.6, 0.5, -0.3), "раздражение", 0.7, "он сказал грубость", now)
    assert after.pleasure < 0.8
    assert after.label == "раздражение"


def test_intensity_calms_down_after_a_strong_moment():
    """Сила чувства тоже должна отпускать, иначе всё всегда «очень сильно»."""
    core = make_core()
    now = time.time()
    state = core.apply_event(EmotionState(), (0.5, 0.4, 0.2), "радость", 0.9, "он похвалил", now)
    loud = state.intensity
    state = core.apply_event(state, (0.0, 0.1, 0.0), "спокойно", 0.15, "просто привет", now + 120)
    assert loud > 0.7
    assert state.intensity < loud, "мелочь не должна звучать так же сильно, как хорошая новость"


def test_a_new_label_does_not_keep_the_old_reason():
    """Сменилась метка — старый повод под ней был бы ложью.

    Живой случай: «облегчение; повод: он давно не пишет» — модель вернула
    новую метку без повода, а старый повод остался как факт.
    """
    core = make_core()
    now = time.time()
    state = EmotionState(
        label="тревога", intensity=0.3, reason="он давно не пишет: молчит 3 ч", updated_at=now
    )
    after = core.apply_event(state, (0.4, -0.05, 0.1), "облегчение", 0.6, "", now)
    assert after.label == "облегчение"
    assert after.reason == ""


def test_the_same_label_keeps_the_reason_when_there_is_no_new_one():
    """Метка та же — старый повод ничем не опровергнут и остаётся."""
    core = make_core()
    now = time.time()
    state = EmotionState(label="тревога", intensity=0.3, reason="он давно не пишет", updated_at=now)
    after = core.apply_event(state, (0.0, 0.1, 0.0), "тревога", 0.5, "", now)
    assert after.label == "тревога"
    assert after.reason == "он давно не пишет"


def test_mirroring_moves_but_does_not_copy():
    core = make_core()
    # Полдень: ночью базовая линия сонная, и проверка ломалась бы после полуночи.
    noon = datetime.now().replace(hour=14, minute=0, second=0, microsecond=0).timestamp()
    mirrored = core.mirror(EmotionState(), user_arousal=1.0, user_valence=1.0, now=noon)
    assert mirrored.arousal > 0.0
    assert mirrored.arousal < 1.0, "она не должна становиться копией собеседника"


def test_night_baseline_is_calmer():
    core = make_core()
    _, night, _ = core.baseline_for_hour(3)
    _, morning, _ = core.baseline_for_hour(8)
    assert night < morning


def test_heuristics_cover_common_cases():
    assert heuristic_deltas("спасибо, ты классная")[1] == "радость"
    assert heuristic_deltas("бесишь меня уже")[1] == "раздражение"


def test_heuristics_recognise_grief_anxiety_and_boredom():
    """Когда модель оценки недоступна, горе не должно читаться как «спокойно»."""
    assert heuristic_deltas("сегодня ушла моя старая кошка, мне тяжело")[1] == "грусть"
    assert heuristic_deltas("завтра экзамен, я боюсь и не сплю")[1] == "тревога"
    assert heuristic_deltas("мне скучно, ничего не происходит")[1] == "скука"
    assert heuristic_deltas("начальник наорал на меня, я злюсь")[1] == "раздражение"
    assert heuristic_deltas("я устал, вымотан")[1] == "спокойно"


def test_one_event_cannot_flip_the_whole_scale():
    """Одно сообщение двигает состояние с ограниченной скоростью — без щелчков."""
    core = make_core()
    now = time.time()
    state = EmotionState(pleasure=-0.8, updated_at=now - 3600)
    decayed = core.decay(state, now).pleasure  # decay мутирует состояние на месте
    moved = core.apply_event(state, (0.9, 0.4, 0.3), "радость", 0.95, "большая новость", now)
    assert moved.pleasure > decayed, "событие всё же должно быть заметным"
    assert moved.pleasure - decayed <= core.max_step_per_event + 1e-9, "рывок ограничен бюджетом"


def test_rapid_events_share_a_budget():
    """Вторая реплика через десять секунд двигает меньше, чем первая."""
    core = make_core()
    now = time.time()
    state = EmotionState(pleasure=-0.5, updated_at=now - 3600)
    before_first = state.pleasure
    first = core.apply_event(state, (0.9, 0.4, 0.3), "радость", 0.95, "новость", now)
    before_second = first.pleasure
    second = core.apply_event(first, (0.9, 0.4, 0.3), "радость", 0.95, "ещё новость", now + 10)
    assert first.pleasure - before_first > second.pleasure - before_second


def test_minor_message_does_not_cancel_a_strong_feeling():
    """Гистерезис: мелочь не снимает сильное чувство, но сила потихоньку сходит."""
    core = make_core()
    now = time.time()
    state = core.apply_event(
        EmotionState(updated_at=now - 3600), (-0.6, 0.5, -0.3), "злость", 0.9, "он накричал", now
    )
    assert state.label == "злость"
    loud = state.intensity
    state = core.apply_event(state, (0.0, 0.1, 0.0), "спокойно", 0.2, "обычная реплика", now + 30)
    assert state.label == "злость", "мелочь не снимает сильное чувство"
    assert state.intensity < loud, "сила всё равно сходит"


def test_strong_event_overrides_stale_emotion():
    """Сравнимо сильное событие переключает метку."""
    core = make_core()
    now = time.time()
    state = core.apply_event(
        EmotionState(updated_at=now - 3600), (-0.6, 0.5, -0.3), "злость", 0.9, "он накричал", now
    )
    state = core.apply_event(state, (0.9, 0.4, 0.3), "радость", 0.95, "большая новость", now + 3600)
    assert state.label == "радость"


def test_calm_never_reads_as_strong():
    """«Спокойно (сильно)» — внутреннее противоречие в промпте."""
    core = make_core()
    now = time.time()
    state = EmotionState(label="спокойно", intensity=0.9, updated_at=now - 3600)
    state = core.apply_event(state, (0.0, 0.0, 0.0), "спокойно", 0.2, "тишина", now)
    assert state.label == "спокойно"
    assert state.intensity <= core.calm_intensity_cap + 1e-9


def test_all_emotions_have_parameters():
    assert "обида" in EMOTIONS
    assert all("pad" in spec and "tau" in spec for spec in EMOTIONS.values())


# --- «не отпускает» ----------------------------------------------------------


def _forced_rumination(core, monkeypatch, *, now):
    """Сильное событие, после которого тема точно остаётся в голове."""
    monkeypatch.setattr("companion.emotions.core.random.random", lambda: 0.0)
    return core.apply_event(
        EmotionState(updated_at=now - 3600),
        (-0.6, 0.5, -0.3),
        "обида",
        0.9,
        "он сказал грубость",
        now,
    )


def test_rumination_returns_to_the_topic_once(monkeypatch):
    """Незакрытый гештальт возвращается к теме — и возвращается один раз."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    assert state.rumination == "он сказал грубость"

    later = now + (core.rumination_delay_minutes + 5) * 60
    before = state.arousal
    fired = core.maybe_ruminate(state, later)
    assert fired.arousal > before, "возврат к теме должен поджигать состояние"

    # Второй раз поджигать уже нечего: состояние должно наконец успокоиться.
    before = fired.arousal
    again = core.maybe_ruminate(fired, later + 60)
    assert again.arousal <= before + 1e-9, "возврат не должен повторяться каждый ход"


def test_rumination_releases_itself(monkeypatch):
    """Тема отпускает: «не отпускает» не висит в панели сутками."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    assert state.rumination

    late = now + (core.rumination_ttl_minutes + 5) * 60
    released = core.maybe_ruminate(state, late)
    assert released.rumination is None, "пора отпустить тему"
    assert "не отпускает" not in released.describe()


def test_expired_rumination_leaves_the_prompt(monkeypatch):
    """Даже без руминации тема уходит из состояния — по ttl, а не по воле случая."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    late = now + (core.rumination_ttl_minutes + 5) * 60
    decayed = core.decay(state, late)
    assert decayed.rumination is None


def test_new_theme_can_be_returned_to(monkeypatch):
    """Новая сильная тема — новый незакрытый гештальт: к ней можно вернуться."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    later = now + (core.rumination_delay_minutes + 5) * 60
    fired = core.maybe_ruminate(state, later)
    assert fired.rumination_fired is True

    fresh = core.apply_event(
        fired,
        (0.5, 0.4, 0.2),
        "радость",
        0.9,
        "он извинился",
        later + 60,
    )
    assert fresh.rumination == "он извинился"
    assert fresh.rumination_fired is False


def test_explicit_resolution_releases_the_topic(monkeypatch):
    """Извинение или «вопрос закрыт» снимает тему, а не оставляет её на потом."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    released = core.release_rumination(state, reason="он извинился", now=now + 5)
    assert released.rumination is None
    assert released.rumination_strength == 0.0
    assert "не отпускает" not in released.describe()


def test_stronger_event_overrides_the_old_topic(monkeypatch):
    """Событие сильнее старой темы перебивает её, даже если новая не зацепилась."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    state.rumination_strength = 0.4
    monkeypatch.setattr("companion.emotions.core.random.random", lambda: 1.0)
    fresh = core.apply_event(
        state,
        (0.3, 0.2, 0.2),
        "радость",
        0.9,
        "он сделал что-то важное",
        now + 10,
    )
    assert fresh.rumination is None
    assert fresh.rumination_strength == 0.0


def test_weaker_event_does_not_override_the_topic(monkeypatch):
    """Слабая реплика не должна стирать то, что действительно не отпускает."""
    core = make_core()
    now = time.time()
    state = _forced_rumination(core, monkeypatch, now=now)
    monkeypatch.setattr("companion.emotions.core.random.random", lambda: 1.0)
    fresh = core.apply_event(
        state,
        (0.0, 0.0, 0.0),
        "спокойно",
        0.2,
        "короткая реплика",
        now + 10,
    )
    assert fresh.rumination == "он сказал грубость"


def test_resolution_cues_are_recognised_but_not_everything():
    assert detects_resolution("Прости, я был неправ")
    assert detects_resolution("Давай забудем это, всё хорошо")
    assert detects_resolution("Ты права, вопрос закрыт")
    assert not detects_resolution("Я правда не понимаю, что случилось")
    assert not detects_resolution("Расскажи, что нового")

