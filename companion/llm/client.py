"""Клиенты моделей.

Пять протоколов из Console сводятся к двум клиентам: OpenAI-совместимый и SystemOne (Jev).
Модель — сменяемая деталь: роутер знает только про эти интерфейсы.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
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


class LLMBadOutput(LLMError):
    """Ответ не прошёл валидацию (например, не разобрался JSON)."""


@dataclass(frozen=True)
class ModelSpec:
    """Модель с её протоколом, приватностью и заявленными возможностями."""

    alias: str
    id: str
    protocol: str
    privacy: str
    base_url: str
    caps: dict[str, Any] = field(default_factory=dict)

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

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code in (401, 403):
            raise LLMAuthError(f"Ключ отклонён ({resp.status_code})")
        if resp.status_code == 429 or resp.status_code >= 500:
            raise LLMUnavailable(f"Модель недоступна ({resp.status_code})")
        if resp.status_code >= 400:
            raise LLMError(f"Ошибка модели ({resp.status_code}): {resp.text[:200]}")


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
        payload.update({k: v for k, v in params.items() if v is not None})
        return payload

    async def stream_chat(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> AsyncIterator[str]:
        """Поток чанков. Роутер переключится на следующую модель, если поток не пошёл."""
        params = params or {}
        url = f"{self.spec.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", url, headers=self._headers(), json=self._payload(messages, params, True)
            ) as resp:
                self._raise_for_status(resp)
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
                    for choice in chunk.get("choices") or []:
                        piece = (choice.get("delta") or {}).get("content")
                        if piece:
                            yield piece

    async def complete(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None
    ) -> str:
        params = params or {}
        url = f"{self.spec.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                url, headers=self._headers(), json=self._payload(messages, params, False)
            )
            self._raise_for_status(resp)
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise LLMBadOutput("Пустой ответ модели")
            return (choices[0].get("message") or {}).get("content") or ""

    async def structured(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        params: dict[str, Any] | None = None,
        retries: int = 2,
    ) -> dict[str, Any]:
        """JSON по схеме.

        Free-модели не всегда умеют json_schema, поэтому схема идёт в текст промпта,
        а результат валидируется вручную: это надёжнее и одинаково для всех моделей.
        """
        params = dict(params or {})
        params.pop("response_format", None)
        messages = [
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
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            raw = await self.complete(messages, params)
            try:
                return validate_json(raw, schema)
            except LLMBadOutput as exc:
                last_error = exc
                log.debug("JSON не прошёл валидацию (%s/%s): %s", attempt + 1, retries + 1, exc)
                # Скормили модели её же ошибку — второй раз она обычно чинит сама
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"Это был неверный JSON ({exc}). Исправь и верни только JSON.",
                    },
                ]
        raise LLMBadOutput(str(last_error) if last_error else "не удалось получить валидный JSON")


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
            resp = await client.post(self.url, headers=self._headers(), json=payload)
            self._raise_for_status(resp)
            return resp.json()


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
    """Фабрика по протоколу — единственное место, где живёт знание о разных API."""
    if spec.protocol == "systemone":
        return SystemOneClient(spec, api_key, timeout_ms)
    return OpenAICompatClient(spec, api_key, timeout_ms)
