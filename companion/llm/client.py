"""Клиенты моделей.

Пять протоколов из Console сводятся к двум клиентам: OpenAI-совместимый и SystemOne (Jev).
Модель — сменяемая деталь: роутер знает только про эти интерфейсы.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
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

    Отдельный тип нужен, чтобы автоматика не путала исчерпанную квоту с
    обычным 429: сброс внешнего лимита помогает только в первом случае.
    """


# Фразы, по которым провайдер прямо говорит, что бесплатный лимит кончился.
# Обычные "429 Too Many Requests" и "rate limit" сюда не входят: это может
# быть временное ограничение, и внешний сброс для него не нужен.
_QUOTA_MARKERS = (
    "free limit",
    "free-limit",
    "free usage",
    # zen-proxy отдаёт тип ошибки с подчёркиваниями:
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
        return LLMUnavailable(f"{spec_id}: не ответила вовремя ({type(exc).__name__})")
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
        # Прокси может тихо отдать другую модель и назвать её запрошенным
        # именем. Настоящее имя приходит только в zen_served_by; роутер
        # сверяет его и не принимает чужой отказ за ответ deepseek.
        self.last_served_by = ""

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
        payload.update({k: v for k, v in params.items() if v is not None and k != "conversation"})
        return payload

    async def stream_chat(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> AsyncIterator[str]:
        """Поток чанков. Роутер переключится на следующую модель, если поток не пошёл.

        Рассуждения модели иногда съедают весь ответ: текста не приходит вовсе,
        и каскад считает модель сломанной. Тогда повторяем запрос с большим
        лимитом — как это уже делает запрос без потока.
        """
        params = params or {}
        for attempt in range(2):
            state = _StreamState()
            async for piece in self._stream_once(messages, params, state):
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
    ) -> AsyncIterator[str]:
        """Один проход потока. Что пришло — пишем в state."""
        url = f"{self.spec.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                async with client.stream(
                    "POST", url, headers=self._headers(), json=self._payload(messages, params, True)
                ) as resp:
                    await self._raise_for_status(resp)
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        state.chunks += 1
                        if chunk.get("usage"):
                            state.usage = str(chunk.get("usage"))
                        for key in chunk:
                            state.shapes.add(f"chunk:{key}")
                        for choice in chunk.get("choices") or []:
                            reason = str(choice.get("finish_reason") or "")
                            if reason:
                                state.finish = reason
                            delta = choice.get("delta") or {}
                            for key in delta:
                                state.shapes.add(f"delta:{key}")
                            piece = delta.get("content")
                            if piece:
                                state.pieces += 1
                                yield piece
                            elif delta.get("tool_calls"):
                                # Модель позвала инструмент в родном формате: текста
                                # в ответе нет, и каскад решит, что модель молчит.
                                state.tools_seen = True
                            if delta.get("reasoning_content"):
                                state.thinking += 1
            except httpx.HTTPError as exc:
                raise _transport_failure(exc, self.spec.id) from exc
        if not state.pieces:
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
            self.last_served_by = str(data.get("zen_served_by") or "")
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


class OpenCodeCliClient(BaseClient):
    """Транспорт через локальный сервер OpenCode (CLI).

    Нужен потому, что бесплатный пул Console напрямую по API недоступен:
    провайдер отвечает 403 "free tier can only be used from within OpenCode".
    Через сам OpenCode те же модели работают бесплатно, поэтому это запасной путь,
    когда лимиты прямых провайдеров исчерпаны.

    Особенность: запрос уходит агенту OpenCode, поэтому история диалога живёт в его сессии.
    Долговременная память при этом остаётся у нас — она подаётся в текст запроса.
    """

    def __init__(self, spec: ModelSpec, api_key: str = "", timeout_ms: int = 120000) -> None:
        super().__init__(spec, api_key, timeout_ms)
        self._cli = _find_opencode_cli()
        self._sessions: dict[str, str] = {}
        self._model_set: dict[str, str] = {}

    # --- работа с CLI ---------------------------------------------------------

    def _api(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        import json
        import subprocess

        cmd = [str(self._cli), "api", method, path]
        if body is not None:
            cmd += ["--data", json.dumps(body, ensure_ascii=False)]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
            )
        except subprocess.TimeoutExpired as exc:
            # Зависший CLI — это отказ модели: иначе он обрывал всю цепочку.
            raise LLMUnavailable(f"{self.spec.id}: OpenCode CLI не ответил вовремя") from exc
        except OSError as exc:
            raise LLMUnavailable(f"{self.spec.id}: не запустился OpenCode CLI: {exc}") from exc
        out = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            if is_quota_message(out):
                raise LLMQuotaExceeded(f"{self.spec.id}: {out[:200]}")
            if "quota" in out.lower() or "429" in out:
                raise LLMUnavailable(f"{self.spec.id}: {out[:200]}")
            raise LLMError(f"OpenCode CLI вернул ошибку: {out[:200]}")
        out = out.strip()
        if not out:
            # Некоторые эндпоинты (например, смена модели) отвечают пустым телом
            return None
        try:
            payload = json.loads(out)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Не разобрал ответ OpenCode: {out[:200]}") from exc
        if not isinstance(payload, dict):
            raise LLMError("OpenCode CLI вернул не объект")
        return payload.get("data", payload)

    def _session_for(self, conversation: str) -> str:
        if conversation not in self._sessions:
            data = self._api("post", "/api/session", {"title": f"companion:{conversation}"})
            session_id = (data or {}).get("id")
            if not session_id:
                raise LLMError("OpenCode CLI вернул сессию без id")
            self._sessions[conversation] = str(session_id)
        sid = self._sessions[conversation]
        if self._model_set.get(sid) != self.spec.id:
            self._api(
                "post",
                f"/api/session/{sid}/model",
                {"model": {"providerID": "opencode", "id": self.spec.id}},
            )
            self._model_set[sid] = self.spec.id
        return sid

    @staticmethod
    def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get("type") == "assistant":
                parts = message.get("content") or []
                text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
                if text.strip():
                    return text
        return ""

    @staticmethod
    def _session_error(context: list[dict[str, Any]]) -> str:
        """Причина, по которой ассистент не ответил.

        Без неё провайдерская ошибка (квота, 429, отказ) выглядит как «пустой ответ»,
        и по логам невозможно понять, что вообще произошло.
        """
        for message in reversed(context):
            error = message.get("error") or {}
            text = str(error.get("message") or "").strip()
            if text:
                return f"{error.get('type', 'error')}: {text}"
            if message.get("outcome") == "failed" and message.get("finish") != "error":
                return "сессия прервалась без ответа"
        return "OpenCode вернул сессию без ответа ассистента"

    # --- интерфейс клиента ----------------------------------------------------

    async def complete(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> str:
        import asyncio

        conversation = (params or {}).get("conversation", "default")
        prompt = messages[-1]["content"] if messages else ""

        def run() -> str:
            sid = self._session_for(conversation)
            self._api("post", f"/api/session/{sid}/prompt", {"text": prompt})
            self._api("post", f"/api/experimental/session/{sid}/wait", {})
            context = self._api("get", f"/api/session/{sid}/context")
            text = self._last_assistant_text(context or [])
            if not text:
                reason = self._session_error(context or [])
                if is_quota_message(reason):
                    raise LLMQuotaExceeded(f"{self.spec.id}: {reason}")
                if "quota" in reason or "429" in reason:
                    raise LLMUnavailable(f"{self.spec.id}: {reason}")
                raise LLMError(f"{self.spec.id}: {reason}")
            return text

        return await asyncio.to_thread(run)

    async def stream_chat(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> AsyncIterator[str]:
        """Поток собирается опросом сессии: OpenCode отдаёт сообщение целиком."""
        import asyncio

        text = await self.complete(messages, params)
        # Режем на куски, чтобы канал получал текст постепенно, а не одним блоком
        step = 24
        for index in range(0, len(text), step):
            yield text[index : index + step]
            await asyncio.sleep(0.04)


def _find_opencode_cli() -> Path:
    """Ищем CLI: сперва переменная окружения, потом комплект десктоп-приложения, потом PATH."""
    import shutil

    env_path = os.environ.get("COMPANION_OPENCODE_CLI")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    appdata = Path(os.environ.get("APPDATA", "")) / "ai.opencode.desktop" / "cli"
    if appdata.exists():
        candidates = sorted(appdata.glob("*/opencode-cli.exe"), reverse=True)
        if candidates:
            return candidates[0]

    found = shutil.which("opencode")
    if found:
        return Path(found)
    raise LLMError("Не найден opencode CLI (COMPANION_OPENCODE_CLI не задан)")


def build_client(spec: ModelSpec, api_key: str, timeout_ms: int = 25000) -> BaseClient:
    """Фабрика по транспорту — единственное место, где живёт знание о разных путях к модели."""
    if spec.transport == "opencode_cli":
        return OpenCodeCliClient(spec, timeout_ms=timeout_ms)
    if spec.protocol == "systemone":
        return SystemOneClient(spec, api_key, timeout_ms)
    return OpenAICompatClient(spec, api_key, timeout_ms)
