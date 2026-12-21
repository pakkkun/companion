"""int8-квантование эмбеддингов Qwen3.5 для QLoRA на 8-гиговой карте.

Зачем: tied nn.Embedding не покрывается 4-bit квантованием bnb и живёт в bf16 —
для Qwen3.5 (248320×2560) это ≈1.18 ГиБ VRAM. Пер-рядочный симметричный int8
даёт ≈0.59 ГиБ. Эмбеддинги заморожены на обучении, а ошибка квантования
(≤ row_amax/254 на элемент) на порядок меньше ошибки 4-bit NF4 весов.

Два потребителя делят одно хранилище (weight tie: lm_head.weight — это
embed_tokens.weight):
- embedding — сборка строк по id и деквантизация в compute dtype;
- lm_head — matmul чанками по vocab, где backward пересчитывает деквантизацию
  из int8 (_ChunkedHeadMatmul): bf16-копии чанков не должны переживать
  backward в графе, иначе экономия была бы фикцией.

Замена обязательна для обоих модулей одновременно: иначе старый bf16-тензор
останется жив через lm_head и экономия будет нулевой. После замены не вызывать
tie_weights() — связь здесь структурная (общие тензоры), а не через Parameter.
"""

from __future__ import annotations

from typing import Any

import torch

# Размер чанка matmul'а lm_head: 16384 строки × hidden 2560 × bf16 ≈ 80 МиБ
# временного пространства. Чанки не сохраняются в backward (деквантизация
# пересчитывается), поэтому в графе они не накапливаются.
HEAD_CHUNK_ROWS = 16384


def _tensor_bytes(tensor: Any) -> int:
    return tensor.numel() * tensor.element_size()


def quantize_embedding_int8(weight: Any) -> tuple[Any, Any]:
    """Пер-рядочный симметричный int8: scale = row_amax / 127, нулевые строки → scale 1.

    Считается на CPU: fp32-промежуточный для 248k×2560 — это ≈2.5 ГиБ RAM,
    который на 8-гиговой карте в VRAM столкнулся бы с моделью и уронил процесс
    в OOM в самый неподходящий момент. Возвращает (int8-значения, fp32-масштабы)
    — оба на CPU.
    """
    matrix = weight.detach().to("cpu", torch.float32)
    amax = matrix.abs().amax(dim=1)
    scales = amax / 127.0
    scales[amax == 0] = 1.0
    values = torch.round(matrix / scales.unsqueeze(1)).clamp_(-127, 127).to(torch.int8)
    return values, scales


class Int8RowEmbedding(torch.nn.Module):
    """Замена nn.Embedding: int8-хранилище + деквантизация строк по lookup.

    weight/scales держатся обычными атрибутами (не buffers): они делятся с
    Int8RowHead (одно хранилище на двоих) и не должны попадать в state_dict.
    """

    def __init__(self, weight_int8: Any, row_scales: Any, dtype: Any) -> None:
        super().__init__()
        self.weight = weight_int8
        self.scales = row_scales
        self.dtype = dtype
        self.hidden_size = weight_int8.shape[1]

    def forward(self, input_ids: Any) -> Any:
        flat = input_ids.reshape(-1)
        rows = self.weight.index_select(0, flat)
        row_scales = self.scales.index_select(0, flat).to(self.dtype).unsqueeze(1)
        dequantized = rows.to(self.dtype) * row_scales
        return dequantized.reshape(*input_ids.shape, self.hidden_size)


def _dequantize_rows(weight: Any, scales: Any, start: int, stop: int, dtype: Any) -> Any:
    rows = weight[start:stop].to(dtype)
    return rows * scales[start:stop].to(dtype).unsqueeze(1)


def _head_logits(hidden2d: Any, weight: Any, scales: Any, chunk: int, dtype: Any) -> Any:
    outputs = []
    for start in range(0, weight.shape[0], chunk):
        stop = min(start + chunk, weight.shape[0])
        rows = _dequantize_rows(weight, scales, start, stop, dtype)
        outputs.append(hidden2d @ rows.t())
    return torch.cat(outputs, dim=-1)


class _ChunkedHeadMatmul(torch.autograd.Function):
    """Matmul с деквантизацией; backward пересчитывает деквантизацию из int8.

    save_for_backward держит ссылки на уже существующие тензоры (weight, scales)
    и не создаёт копий; hidden2d мал и сохранён для grad_input. bf16-чанки в
    backward не сохраняются — они пересоздаются чанк за чанком, поэтому граф
    не удерживает копию полного веса lm_head.
    """

    @staticmethod
    def forward(ctx: Any, hidden2d: Any, weight: Any, scales: Any, chunk: int) -> Any:
        ctx.save_for_backward(hidden2d, weight, scales)
        ctx.chunk = chunk
        return _head_logits(hidden2d, weight, scales, chunk, hidden2d.dtype)

    @staticmethod
    def backward(ctx: Any, grad_logits: Any) -> tuple[Any, None, None, None]:
        hidden2d, weight, scales = ctx.saved_tensors
        chunk = ctx.chunk
        grad_hidden = torch.zeros(
            grad_logits.shape[0],
            weight.shape[1],
            dtype=hidden2d.dtype,
            device=hidden2d.device,
        )
        for start in range(0, weight.shape[0], chunk):
            stop = min(start + chunk, weight.shape[0])
            rows = _dequantize_rows(weight, scales, start, stop, hidden2d.dtype)
            grad_hidden += grad_logits[:, start:stop] @ rows
        return grad_hidden, None, None, None


class Int8RowHead(torch.nn.Module):
    """Замена lm_head (nn.Linear без bias): тот же matmul, но вес — int8.

    Под grad (обучение) идёт через _ChunkedHeadMatmul с пересчётом backward;
    под inference_mode/no_grad — прямой чанковый matmul без Function (инференс-
    тензоры в save_for_backward не сохраняются, а backward при генерации не нужен).
    """

    def __init__(self, weight_int8: Any, row_scales: Any, chunk: int = HEAD_CHUNK_ROWS) -> None:
        super().__init__()
        self.weight = weight_int8
        self.scales = row_scales
        self.vocab_size = weight_int8.shape[0]
        self.chunk = min(chunk, weight_int8.shape[0])

    def forward(self, hidden: Any) -> Any:
        hidden2d = hidden.reshape(-1, hidden.shape[-1])
        if torch.is_grad_enabled() and hidden2d.requires_grad:
            logits = _ChunkedHeadMatmul.apply(hidden2d, self.weight, self.scales, self.chunk)
        else:
            logits = _head_logits(hidden2d, self.weight, self.scales, self.chunk, hidden2d.dtype)
        return logits.reshape(*hidden.shape[:-1], self.vocab_size)


def apply_int8_embeddings(
    model: Any, *, head_chunk_rows: int = HEAD_CHUNK_ROWS
) -> dict[str, Any]:
    """Заменяет tied embed_tokens+lm_head на int8-хранилище; возвращает статистику экономии.

    Раскладка зафиксирована под Qwen3_5ForConditionalGeneration:
    model.model.language_model.embed_tokens и model.lm_head. Если tie разорван
    (два разных тензора) — падаем громко: замена одной стороны оставила бы
    старый bf16-вес живым на другой стороне, и экономия была бы нулевой.
    """
    import gc

    text_model = model.model.language_model
    embedding = text_model.embed_tokens
    head = model.lm_head
    if not isinstance(embedding, torch.nn.Embedding):
        raise TypeError(f"embed_tokens не nn.Embedding: {type(embedding).__name__}")
    if not isinstance(head, torch.nn.Linear):
        raise TypeError(f"lm_head не nn.Linear: {type(head).__name__}")
    if embedding.weight.data_ptr() != head.weight.data_ptr():
        raise ValueError("embed_tokens и lm_head не связаны (tie) — замена небезопасна")
    device = embedding.weight.device
    dtype = embedding.weight.dtype
    saved_bytes = _tensor_bytes(embedding.weight)
    weight_int8, scales = quantize_embedding_int8(embedding.weight)
    weight_int8 = weight_int8.to(device)
    scales = scales.to(device)
    used_bytes = _tensor_bytes(weight_int8) + _tensor_bytes(scales)
    text_model.embed_tokens = Int8RowEmbedding(weight_int8, scales, dtype)
    model.lm_head = Int8RowHead(weight_int8, scales, chunk=head_chunk_rows)
    # Старый bf16-вес умрёт только когда исчезнут все ссылки: локальные имена
    # старых модулей — последние после замены, отсюда del + gc.
    del embedding, head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "vocab_size": weight_int8.shape[0],
        "hidden_size": weight_int8.shape[1],
        "saved_gib": round((saved_bytes - used_bytes) / 1024**3, 3),
    }
