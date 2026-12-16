"""Клиенты моделей.

Протоколы провайдеров сводятся к двум клиентам: OpenAI-совместимый и SystemOne (Jev).
Модель — сменяемая деталь: роутер знает только про эти интерфейсы.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger(__name__)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class LLMError(Exception):
    """Базовая ошибка LLM-слоя."""


class LLMAuthError(LLMError):
    """Ключ не принят: 401/403."""


class LLMUnavailable(LLMError):
    """Модель недоступна: 429, 5xx, таймаут."""


class LLMQuotaExceeded(LLMUnavailable):
    """Бесплатная квота провайдера исчерпана, а не временный rate limit.

    Отдельный тип нужен, чтобы в логе и в тексте ошибки было видно, что
    модель упёрлась в квоту, а не в обычный 429.
    """


class LLMTimeout(LLMUnavailable):
    """Модель не ответила вовремя.

    Отдельный тип нужен для диагностики: молчание модели и обрыв связи —
    разные поломки, и в одном счётчике «недоступна» их не различить.
    """


# Фразы, по которым провайдер прямо говорит, что бесплатный лимит кончился.
# Обычные "429 Too Many Requests" и "rate limit" сюда не входят: это может
# быть временное ограничение, и путать его с квотой нельзя.
_QUOTA_MARKERS = (
    "free limit",
    "free-limit",
    "free usage",
    # Провайдеры иногда отдают тип ошибки с подчёркиваниями:
    # free_usage_limit_error, а не «Free usage limit».
    "free_usage",
    "usage limit reached",
    "usage limit exceeded",
    "quota exceeded",
    "quota reached",
    "quota exhausted",
    "provider.quota",
    "out of credits",
    "credit limit",
)


def is_quota_message(text: str) -> bool:
    """Похоже ли сообщение на исчерпанную бесплатную квоту."""
    value = (text or "").lower()
    return any(marker in value for marker in _QUOTA_MARKERS)


class LLMBadOutput(LLMError):
    """Ответ не прошёл валидацию (например, не разобрался JSON)."""


def _transport_failure(exc: Exception, spec_id: str) -> LLMUnavailable:
    """Сетевой сбой — это отказ модели, а не падение программы.

    httpx на таймауте отдаёт исключение с пустым текстом, и оно не является
    OSError: без этой обёртки каскад обрывался на первой модели, запасные
    не пробовались, а в лог попадала пустая строка вместо причины.
    """
    if isinstance(exc, httpx.TimeoutException):
        return LLMTimeout(f"{spec_id}: не ответила вовремя ({type(exc).__name__})")
    return LLMUnavailable(
        f"{spec_id}: ошибка связи ({type(exc).__name__}: {exc or 'без подробностей'})"
    )


@dataclass
class _StreamState:
    """Что пришло в потоке: нужно, чтобы понять, молчала модель или нет."""

    pieces: int = 0
    thinking: int = 0
    chunks: int = 0
    finish: str = ""
    usage: str = ""
    tools_seen: bool = False
    shapes: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ModelSpec:
    """Модель с её протоколом, транспортом, приватностью и заявленными возможностями."""

    alias: str
    id: str
    protocol: str
    privacy: str
    base_url: str
    caps: dict[str, Any] = field(default_factory=dict)
    transport: str = "http"
    api_key_env: str | None = None
    api_key_default: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # Платная ли модель: цена за тысячу токенов. Пусто — бесплатная.
    cost_hint: dict[str, Any] = field(default_factory=dict)

    @property
    def is_paid(self) -> bool:
        """Платная модель: в бесплатные роли ей нельзя."""
        return bool(self.cost_hint)

    @property
    def supports_stream(self) -> bool:
        return self.protocol in {"openai_chat", "openai_responses", "anthropic_messages"}

    @property
    def supports_vision(self) -> bool:
        return bool(self.caps.get("vision"))

    @property
    def is_personal_safe(self) -> bool:
        """Можно ли пускать в личные каналы: личные данные не должны попадать к непрозрачным провайдерам."""
        return self.privacy == "zero_retention"


class BaseClient:
    def __init__(self, spec: ModelSpec, api_key: str, timeout_ms: int = 25000) -> None:
        self.spec = spec
        self.api_key = api_key
        self.timeout = httpx.Timeout(timeout_ms / 1000, connect=10.0)
        # Шлюз может тихо отдать другую модель и назвать её запрошенным
        # именем. Настоящее имя приходит только в zen_served_by; роутер
        # сверяет его и не принимает чужой отказ за ответ запрошенной модели.
        self.last_served_by = ""
        # Сколько запросов реально ушло провайдеру. Роутер считает по этому
        # счётчику: внутри клиента бывают свои повторы (невалидный JSON,
        # ответ съеден размышлениями), и они тоже тратят квоту — считать
        # только удачные ответы нельзя.
        self.requests = 0

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    async def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        # Тело ошибки — единственный источник, по которому можно отличить
        # исчерпанную бесплатную квоту от обычного 429/5xx. В потоке тело ещё
        # не прочитано: без aread() обращение к .text падает с ResponseNotRead.
        await resp.aread()
        body = resp.text[:300].strip()
        detail = f": {body}" if body else ""
        if resp.status_code in (401, 403):
            if is_quota_message(body):
                raise LLMQuotaExceeded(f"Квота исчерпана ({resp.status_code}){detail}")
            raise LLMAuthError(f"Ключ отклонён ({resp.status_code}){detail}")
        if resp.status_code == 429:
            if is_quota_message(body):
                raise LLMQuotaExceeded(f"Модель недоступна (429){detail}")
            raise LLMUnavailable(f"Модель недоступна (429){detail}")
        if resp.status_code >= 500:
            raise LLMUnavailable(f"Модель недоступна ({resp.status_code}){detail}")
        raise LLMError(f"Ошибка модели ({resp.status_code}){detail}")

    async def complete(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> str:
        raise NotImplementedError

    async def structured(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        params: dict[str, Any] | None = None,
        retries: int = 1,
    ) -> dict[str, Any]:
        """Ответ -> JSON -> проверка схемы.

        Общая реализация для всех транспортов: free-модели не всегда умеют
        json_schema, поэтому схема идёт в текст промпта, а результат валидируется
        вручную. Повтор отдаёт модели её же ошибку — второй раз она обычно чинит сама.
        """
        conversation = _with_json_instruction(messages, schema)
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            raw = await self.complete(conversation, params)
            try:
                return validate_json(raw, schema)
            except LLMBadOutput as exc:
                last_error = exc
                log.debug("JSON не прошёл валидацию (%s/%s): %s", attempt + 1, retries + 1, exc)
                conversation = [
                    *conversation,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"Это был неверный JSON ({exc}). Исправь и верни только JSON.",
                    },
                ]
        raise LLMBadOutput(str(last_error) if last_error else "не удалось получить валидный JSON")


class OpenAICompatClient(BaseClient):
    """OpenAI-совместимый эндпоинт: /chat/completions, с потоком и без."""

    def _payload(
        self, messages: list[dict[str, Any]], params: dict[str, Any], stream: bool
    ) -> dict[str, Any]:
        payload = {
            "model": self.spec.id,
            "messages": messages,
            "stream": stream,
        }
        # conversation — наш служебный ключ для CLI-сессий, провайдеру он не нужен
        extra = {k: v for k, v in params.items() if v is not None and k != "conversation"}
        # OpenAI-совместимые шлюзы знают только max_tokens. max_output_tokens —
        # имя из других протоколов, и на незнакомый параметр приходит 400
        # «Unsupported parameter(s)» ещё до того, как модель начнёт отвечать.
        if "max_output_tokens" in extra:
            extra.setdefault("max_tokens", extra.pop("max_output_tokens"))
        payload.update(extra)
        return payload

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        *,
        on_chunk: Callable[[], None] | None = None,
    ) -> AsyncIterator[str]:
        """Поток чанков. Роутер переключится на следующую модель, если поток не пошёл.

        on_chunk зовётся на каждый чанк, в том числе на размышления: по нему
        видно, что модель жива, даже когда текста ещё нет.

        Рассуждения модели иногда съедают весь ответ: текста не приходит вовсе,
        и каскад считает модель сломанной. Тогда повторяем запрос с большим
        лимитом — как это уже делает запрос без потока.
        """
        params = params or {}
        for attempt in range(2):
            state = _StreamState()
            async for piece in self._stream_once(messages, params, state, on_chunk):
                yield piece
            if state.pieces or not state.thinking or attempt == 1:
                return
            log.info(
                "Модель %s съела ответ размышлениями — повторяю с лимитом побольше",
                self.spec.id,
            )
            params = _wider(params)

    async def _stream_once(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        state: _StreamState,
        on_chunk: Callable[[], None] | None = None,
    ) -> AsyncIterator[str]:
        """Один проход потока. Что пришло — пишем в state."""
        url = f"{self.spec.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                self.requests += 1
                async with client.stream(
                    "POST", url, headers=self._headers(), json=self._payload(messages, params, True)
                ) as resp:
                    await self._raise_for_status(resp)
                    async for line in resp.aiter_lines():
                        done, pieces = self._handle_line(line, state, on_chunk)
                        if done:
                            break
                        for piece in pieces:
                            yield piece
            except httpx.HTTPError as exc:
                raise _transport_failure(exc, self.spec.id) from exc
        self._warn_empty_stream(state)

    def _handle_line(
        self,
        line: str,
        state: _StreamState,
        on_chunk: Callable[[], None] | None,
    ) -> tuple[bool, list[str]]:
        """Разобрать одну строку потока.

        Возвращает (поток окончен, куски текста). Строка может быть мусором,
        служебной отметкой или куском ответа — решение принимается здесь.
        """
        if not line or not line.startswith("data:"):
            return False, []
        data = line[5:].strip()
        if data == "[DONE]":
            return True, []
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            return False, []
        state.chunks += 1
        if on_chunk is not None:
            on_chunk()
        if chunk.get("usage"):
            state.usage = str(chunk.get("usage"))
        for key in chunk:
            state.shapes.add(f"chunk:{key}")
        pieces: list[str] = []
        for choice in chunk.get("choices") or []:
            piece = self._handle_choice(choice, state)
            if piece:
                pieces.append(piece)
        return False, pieces

    def _handle_choice(self, choice: dict[str, Any], state: _StreamState) -> str:
        """Разобрать один choice потока: вернуть кусок текста, если он есть."""
        reason = str(choice.get("finish_reason") or "")
        if reason:
            state.finish = reason
        delta = choice.get("delta") or {}
        for key in delta:
            state.shapes.add(f"delta:{key}")
        piece = delta.get("content")
        if piece:
            state.pieces += 1
            return str(piece)
        if delta.get("tool_calls"):
            # Модель позвала инструмент в родном формате: текста
            # в ответе нет, и каскад решит, что модель молчит.
            state.tools_seen = True
        if delta.get("reasoning_content"):
            state.thinking += 1
        return ""

    def _warn_empty_stream(self, state: _StreamState) -> None:
        """Поток был, а текста нет — записать, что на самом деле пришло."""
        if state.pieces:
            return
        # Текста нет, а поток был: модель отвечала размышлениями, звала
        # инструмент или молча оборвалась. Без этой записи каскад выглядит
        # как «модель сломана», и мы не понимаем, что на самом деле пришло.
        log.warning(
            "Модель %s вернула поток без текста (finish=%s, tool_calls=%s, "
            "кусков=%d, размышлений=%d, поля=%s, usage=%s)",
            self.spec.id,
            state.finish or "?",
            state.tools_seen,
            state.chunks,
            state.thinking,
            ",".join(sorted(state.shapes)),
            state.usage[-120:],
        )

    async def complete(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> str:
        params = params or {}
        content, thinking = await self._chat(messages, params)
        if content.strip() or not thinking:
            return content
        # Весь ответ ушёл на размышления, а сама реплика не поместилась.
        # У reasoning-моделей это обычное дело: даём больше места и повторяем один раз.
        content, _ = await self._chat(messages, {**params, "max_tokens": _more_tokens(params)})
        return content

    async def _chat(
        self, messages: list[dict[str, Any]], params: dict[str, Any]
    ) -> tuple[str, int]:
        """Один запрос без потока: (текст ответа, длина размышлений)."""
        url = f"{self.spec.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                self.requests += 1
                resp = await client.post(
                    url, headers=self._headers(), json=self._payload(messages, params, False)
                )
            except httpx.HTTPError as exc:
                raise _transport_failure(exc, self.spec.id) from exc
            await self._raise_for_status(resp)
            try:
                data = resp.json()
            except ValueError as exc:
                # Ответ без JSON — это отказ модели, а не падение программы:
                # иначе каскад обрывался на первой модели.
                raise LLMBadOutput(f"Модель вернула не JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise LLMBadOutput("Модель вернула не объект")
            # Шлюз может прислать, кого он реально обслужил. Поле не
            # стандартное, поэтому читаем оба имени и не падаем без него.
            self.last_served_by = str(data.get("served_by") or data.get("zen_served_by") or "")
            choices = data.get("choices") or []
            if not choices:
                raise LLMBadOutput("Пустой ответ модели")
            message = choices[0].get("message") or {}
            return message.get("content") or "", len(message.get("reasoning_content") or "")

    async def structured(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        params: dict[str, Any] | None = None,
        retries: int = 2,
    ) -> dict[str, Any]:
        """Та же схема-в-промпт, но без попытки включить json_schema у провайдера:
        у бесплатных тарифов она либо не поддержана, либо молча ломает ответ."""
        params = dict(params or {})
        if self.spec.caps.get("json_schema"):
            # Локальный llama.cpp умеет guided JSON. Внешние free-tier шлюзы
            # по-прежнему получают схему только текстом: там response_format
            # либо не поддержан, либо молча ломает ответ.
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "strict": True,
                    "schema": schema,
                },
            }
        else:
            params.pop("response_format", None)
        return await super().structured(messages, schema, params, retries=retries)


def _more_tokens(params: dict[str, Any]) -> int:
    """Во сколько раз расширить ответ, если его съели размышления модели."""
    current = int(params.get("max_tokens") or params.get("max_output_tokens") or 800)
    return min(current * 3, 64_000)


def _wider(params: dict[str, Any]) -> dict[str, Any]:
    """Параметры запроса с увеличенным лимитом ответа.

    Лимит задаётся двумя именами: часть провайдеров смотрит на max_tokens,
    часть — на max_output_tokens. Меняем оба, иначе один останется прежним
    и модель снова не уложится в реплику.
    """
    wider = dict(params)
    limit = _more_tokens(params)
    if "max_output_tokens" in wider:
        wider["max_output_tokens"] = limit
    wider["max_tokens"] = limit
    return wider


class SystemOneClient(BaseClient):
    """Jev: не генерирует текст, а оценивает состояние по типизированным вопросам.

    Возвращает значения с вероятностями — идеальный «аппарат эмоций»: дешёвый,
    быстрый и предсказуемый, в отличие от свободного текста от генеративной модели.
    """

    def __init__(self, spec: ModelSpec, api_key: str, timeout_ms: int = 6000) -> None:
        super().__init__(spec, api_key, timeout_ms)
        # У SystemOne своя ветка эндпоинтов: /inference/<protocol>/v1/...
        # Базовый URL приходит от OpenAI-совместимого провайдера, поэтому берём корень.
        root = spec.base_url.split("/inference/")[0]
        self.url = f"{root}/inference/systemone/v1/systemone"

    async def evaluate(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        payload = {"model": self.spec.id, "state": state, "questions": questions}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                self.requests += 1
                resp = await client.post(self.url, headers=self._headers(), json=payload)
            except httpx.HTTPError as exc:
                raise _transport_failure(exc, self.spec.id) from exc
            await self._raise_for_status(resp)
            return resp.json()


def _with_json_instruction(
    messages: list[dict[str, Any]], schema: dict[str, Any]
) -> list[dict[str, Any]]:
    """Дописать требование вернуть JSON строго по схеме.

    Единый хелпер для обоих транспортов: через CLI модель тоже должна знать схему,
    иначе она отвечает живой речью, а не объектом.
    """
    return [
        *messages,
        {
            "role": "user",
            "content": (
                "Ответь ТОЛЬКО одним JSON-объектом без пояснений и без markdown-обёрток.\n"
                f"Требуемая структура:\n{json.dumps(schema, ensure_ascii=False)}\n"
                "Все поля обязательны, лишних полей не добавляй."
            ),
        },
    ]


def validate_json(raw: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Достать JSON-объект из ответа и проверить, что все требуемые ключи на месте."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    match = _JSON_BLOCK.search(text)
    if not match:
        raise LLMBadOutput("В ответе нет JSON-объекта")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMBadOutput(f"JSON не разбирается: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMBadOutput("Ожидался объект")
    required = schema.get("required") or []
    missing = [key for key in required if key not in data]
    if missing:
        raise LLMBadOutput(f"Нет обязательных полей: {', '.join(missing)}")
    return data


def build_client(spec: ModelSpec, api_key: str, timeout_ms: int = 25000) -> BaseClient:
    """Фабрика по транспорту — единственное место, где живёт знание о разных путях к модели."""
    if spec.protocol == "systemone":
        return SystemOneClient(spec, api_key, timeout_ms)
    return OpenAICompatClient(spec, api_key, timeout_ms)
