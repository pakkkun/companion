"""Работник CLIP: считает отпечатки в отдельном процессе.

Протокол простой: на входе — длина кадра (4 байта) и сам кадр, на выходе —
длина ответа (4 байта) и JSON с вектором. Никаких лишних слов: картинка
может весить мегабайты, а лишние байты в протоколе — это лишние копии.

Зачем отдельный процесс: Torch и веса занимают около гигабайта. В процессе
сервиса им делать нечего, а закончить процесс — значит вернуть память
системе целиком, а не «по-хорошему» оставить в куче.
"""

from __future__ import annotations

import json
import sys

from . import clip_model


def _read_exact(stream: object, size: int) -> bytes:
    """Прочитать ровно size байт: труба отдаёт их по частям."""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)  # type: ignore[attr-defined]
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main() -> int:
    """Читать кадры, пока родитель не закроет трубу."""
    # Под pythonw (без консоли) sys.stdout может быть пустым — тогда работать
    # не с чем, и честнее выйти, чем писать в никуда.
    stdin = getattr(sys.stdin, "buffer", None)
    stdout = getattr(sys.stdout, "buffer", None)
    if stdin is None or stdout is None:
        return 1
    while True:
        try:
            header = _read_exact(stdin, 4)
            if len(header) < 4:
                return 0
            size = int.from_bytes(header, "little")
            payload = _read_exact(stdin, size)
            if len(payload) < size:
                return 0
            vector = clip_model.embed(payload)
            reply = json.dumps({"vector": vector}).encode("utf-8")
            stdout.write(len(reply).to_bytes(4, "little"))
            stdout.write(reply)
            stdout.flush()
        except Exception as exc:  # noqa: BLE001 - падение должно быть видно
            # Раньше работник просто умирал, а stderr уходил в никуда: отказ
            # выглядел как «CLIP молчит». Теперь причина видна в логе сервиса.
            print(f"Работник CLIP упал: {exc}", file=sys.stderr, flush=True)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
