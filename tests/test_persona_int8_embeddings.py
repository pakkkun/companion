"""CPU-тесты int8-эмбеддингов: квантование, forward/backward, замена tied-пары."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from companion.persona.int8_embeddings import (
    HEAD_CHUNK_ROWS,
    Int8RowEmbedding,
    Int8RowHead,
    apply_int8_embeddings,
    quantize_embedding_int8,
)
from companion.persona.training import load_persona_settings


class _MiniTextModel(torch.nn.Module):
    """Минимальный двойник Qwen3_5TextModel: только embed_tokens."""

    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)


class _MiniModel(torch.nn.Module):
    """Минимальный двойник раскладки Qwen3_5ForConditionalGeneration с tied lm_head."""

    def __init__(self, vocab: int = 512, hidden: int = 64) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = _MiniTextModel(vocab, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight


def _dequantized_reference(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float32) * scales.unsqueeze(1)


def test_quantize_per_row_error_bound() -> None:
    torch.manual_seed(7)
    # Строки с разными нормами: пер-рядочный масштаб обязан их отражать.
    weight = torch.randn(128, 32) * torch.linspace(0.05, 4.0, 128).unsqueeze(1)
    values, scales = quantize_embedding_int8(weight)
    assert values.dtype == torch.int8
    assert values.device.type == "cpu"
    assert scales.dtype == torch.float32
    expected = weight.abs().amax(dim=1) / 127.0
    assert torch.allclose(scales, expected, rtol=1e-5)
    error = (_dequantized_reference(values, scales) - weight).abs()
    # Пер-рядочный симметричный int8: ошибка не больше половины шага (scale/2).
    assert (error <= scales.unsqueeze(1) * 0.5 + 1e-6).all()


def test_quantize_zero_rows_stay_zero() -> None:
    torch.manual_seed(5)
    weight = torch.zeros(8, 16)
    weight[3] = torch.randn(16)
    values, scales = quantize_embedding_int8(weight)
    zero_rows = [0, 1, 2, 4, 5, 6, 7]
    assert (scales[zero_rows] == 1.0).all()
    dequantized = _dequantized_reference(values, scales)
    assert (dequantized[0] == 0).all()
    assert dequantized[3].abs().max() > 0


def test_embedding_forward_matches_dequantized_reference() -> None:
    torch.manual_seed(11)
    values, scales = quantize_embedding_int8(torch.randn(64, 24))
    embedding = Int8RowEmbedding(values, scales, torch.float32)
    reference = _dequantized_reference(values, scales)

    batched = torch.tensor([[3, 17, 63], [0, 1, 2]])
    output = embedding(batched)
    assert output.shape == (2, 3, 24)
    assert output.dtype == torch.float32
    assert torch.allclose(output, torch.nn.functional.embedding(batched, reference), atol=1e-6)

    flat = torch.tensor([5, 40, 41])
    assert torch.allclose(embedding(flat), torch.nn.functional.embedding(flat, reference), atol=1e-6)


def test_embedding_output_allows_requires_grad() -> None:
    # Контракт хука enable_input_require_grads: output.requires_grad_(True)
    # не должен падать — выход эмбеддинга обязан быть leaf-тензором.
    values, scales = quantize_embedding_int8(torch.randn(16, 8))
    embedding = Int8RowEmbedding(values, scales, torch.float32)
    output = embedding(torch.tensor([[1, 2, 3]]))
    output.requires_grad_(True)
    assert output.requires_grad


def test_head_forward_matches_linear_reference() -> None:
    torch.manual_seed(13)
    values, scales = quantize_embedding_int8(torch.randn(96, 32))
    head = Int8RowHead(values, scales, chunk=16)
    hidden = torch.randn(2, 5, 32)
    logits = head(hidden)
    reference = torch.nn.functional.linear(
        hidden, _dequantized_reference(values, scales)
    )
    assert logits.shape == (2, 5, 96)
    assert torch.allclose(logits, reference, atol=1e-4)


def test_head_chunk_invariance() -> None:
    torch.manual_seed(17)
    values, scales = quantize_embedding_int8(torch.randn(96, 32))
    hidden = torch.randn(3, 32)
    small = Int8RowHead(values, scales, chunk=7)(hidden)
    large = Int8RowHead(values, scales, chunk=HEAD_CHUNK_ROWS)(hidden)
    assert torch.allclose(small, large, atol=1e-5)


def test_head_backward_matches_reference() -> None:
    torch.manual_seed(19)
    values, scales = quantize_embedding_int8(torch.randn(96, 32))
    reference_weight = _dequantized_reference(values, scales)
    head = Int8RowHead(values, scales, chunk=16)
    hidden = torch.randn(2, 4, 32, requires_grad=True)
    grad_output = torch.randn(2, 4, 96)
    (head(hidden) * grad_output).sum().backward()
    # Эталон: grad_hidden = grad_output @ W (W — деквантизованный вес).
    reference_grad = grad_output @ reference_weight
    assert hidden.grad is not None
    assert torch.allclose(hidden.grad, reference_grad, atol=1e-4)


def test_head_forward_under_no_grad() -> None:
    # Путь генерации (inference_mode/no_grad): Function обходится, графа нет.
    values, scales = quantize_embedding_int8(torch.randn(64, 16))
    head = Int8RowHead(values, scales, chunk=32)
    hidden = torch.randn(1, 1, 16)
    with torch.no_grad():
        logits = head(hidden)
    assert logits.shape == (1, 1, 64)
    assert not logits.requires_grad


def test_apply_replaces_tied_pair_with_shared_storage() -> None:
    torch.manual_seed(23)
    model = _MiniModel(vocab=64, hidden=16)
    stats = apply_int8_embeddings(model)

    embedding = model.model.language_model.embed_tokens
    head = model.lm_head
    assert isinstance(embedding, Int8RowEmbedding)
    assert isinstance(head, Int8RowHead)
    # Одно хранилище на двоих: ссылки совпадают, второй копии веса нет.
    assert embedding.weight is head.weight
    assert embedding.scales is head.scales
    assert embedding.weight.dtype == torch.int8
    # Старые Parameter (tied bf16-вес) больше не в дереве модели.
    assert list(model.parameters()) == []
    assert stats["vocab_size"] == 64
    assert stats["hidden_size"] == 16

    ids = torch.tensor([[5, 7, 9]])
    logits = head(embedding(ids))
    assert logits.shape == (1, 3, 64)
    reference_weight = _dequantized_reference(embedding.weight, embedding.scales)
    reference = torch.nn.functional.linear(embedding(ids).detach(), reference_weight)
    assert torch.allclose(logits, reference, atol=1e-5)


def test_apply_stats_report_saved_bytes() -> None:
    torch.manual_seed(29)
    model = _MiniModel(vocab=4096, hidden=512)
    stats = apply_int8_embeddings(model)
    # fp32-вес 4096×512 = 8 МиБ → int8+scales ≈ 2 МиБ: экономия должна быть видна.
    assert stats["saved_gib"] > 0.0


def test_apply_rejects_untied_head() -> None:
    model = _MiniModel(vocab=32, hidden=8)
    model.lm_head = torch.nn.Linear(8, 32, bias=False)  # новый вес: tie разорван
    with pytest.raises(ValueError):
        apply_int8_embeddings(model)


def test_apply_rejects_missing_embedding() -> None:
    broken: Any = torch.nn.Module()
    broken.model = torch.nn.Module()
    broken.model.language_model = torch.nn.Module()  # без embed_tokens
    broken.lm_head = torch.nn.Linear(8, 8)
    with pytest.raises(AttributeError):
        apply_int8_embeddings(broken)


def test_settings_int8_embeddings_default_and_yaml(tmp_path: Path) -> None:
    import yaml

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"training": {"max_steps": 2}}), encoding="utf-8")
    assert load_persona_settings(config).int8_embeddings is False

    config.write_text(
        yaml.safe_dump({"training": {"max_steps": 2, "int8_embeddings": True}}),
        encoding="utf-8",
    )
    assert load_persona_settings(config).int8_embeddings is True
