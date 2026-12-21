"""QLoRA-обучение persona-студента: голос и характер поверх HF-базы.

Дисциплина обучения повторяет embodiment-трек (companion/embodiment/training.py):
dry-run по умолчанию, явный --execute, атомарные checkpoint'ы, resume с проверкой
состояния, prune. Хелперы намеренно продублированы, а не импортированы из
embodiment-трека: треки развиваются и архивируются независимо.

Отличия от embodiment-трейнера:
- база — готовая HF-модель (Qwen3.5-4B-antislop), загруженная в 4-bit (NF4);
- обучаются только LoRA-адаптеры, веса базы заморожены;
- loss считается только по target-реплике (в корпусе context_loss_masked).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .corpus import DATASET_SCHEMA, SPLITS

IGNORE_INDEX = -100

# LoRA вешается только на языковую часть модели. Зрение (model.visual) имеет
# одноимённые модули (q_proj/k_proj/v_proj), и их захват нарушил бы принцип
# «зрение — оригинальное» (рецепт antislop тоже трогал только language-часть).
LORA_TARGET_PATTERN = (
    r".*language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)

# Допустимые dtype для 4-bit compute и весов модели. bfloat16 — локальные карты
# Ampere+ (RTX 4060); float16 — Colab T4 (Turing не поддерживает bf16).
COMPUTE_DTYPES = ("bfloat16", "float16")


def resolve_compute_dtype(name: str) -> Any:
    """Строка из конфига → torch.dtype для bnb 4-bit compute и весов модели.

    QLoRA-NF4 численно устойчива и в fp16, но узкое место — моменты AdamW и
    градиенты в fp16 могут уходить в underflow. Поэтому в цикле обучения и в
    probe стоит проверка конечности loss (см. PersonaTrainer.train): при fp16
    модель падает громко, а не тихо пишет мусор.
    """
    import torch

    if name not in COMPUTE_DTYPES:
        raise ValueError(
            f"compute_dtype должен быть одним из {COMPUTE_DTYPES}, получен {name!r}"
        )
    return torch.bfloat16 if name == "bfloat16" else torch.float16


def enable_efficient_gqa_fallback() -> None:
    """Обходит баг сборки torch на Windows: GQA@head_dim=256 не поддерживает ни один backend.

    Диагностика 20.12.2026 (RTX 4060, torch 2.11.0+cu128 Windows): flash-ядро
    в этой сборке не скомпилировано; EFFICIENT (cutlass) и CUDNN отказывают на
    enable_gqa=True при head_dim=256 (а он у Qwen3.5 именно такой), и SDPA
    падает в math-fallback с полной 12k×12k матрицей (~8 GiB на слой).
    use_gqa_in_sdpa у transformers эвристична («hd<=256 — значит ядро есть»)
    и включает enable_gqa. Отключаем её:
    transformers повторит KV-головы явно (repeat_kv), и EFFICIENT-бэкенд
    отработает head_dim=256 за O(n) памяти. Математика та же, что у GQA.
    """
    from transformers.integrations import sdpa_attention

    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key, value: False


def free_vision_tower(model: Any) -> bool:
    """Убирает зрение из модели (.visual → None) и освобождает VRAM.

    Для text-only persona-обучения/оценки: адаптер зрение не трогает
    (LORA_TARGET_PATTERN), в датасете нет изображений, а стоил башня ~0.6 ГБ —
    на общей карте это ровно тот запас, которого не хватает на activations.
    Text-only forward-путь self.visual не обращается.
    """
    import torch

    parent: Any = None
    attr: str | None = None
    for name, _ in model.named_modules():
        if name.endswith(".visual"):
            parent = model
            for part in name.split(".")[:-1]:
                parent = getattr(parent, part)
            attr = name.rsplit(".", 1)[-1]
            break
    if parent is None or attr is None:
        return False
    setattr(parent, attr, None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


class PersonaTrainingGateError(RuntimeError):
    """Persona-датасет не одобрен для обучения."""


@dataclass(frozen=True)
class PersonaTrainSettings:
    seed: int = 1702
    max_length: int = 3072
    # batch_size=1 — жёсткое ограничение: коллатор не паддит, эффективный
    # батч набирается gradient_accumulation (как в embodiment-треке).
    batch_size: int = 1
    gradient_accumulation: int = 8
    max_steps: int = 144
    learning_rate: float = 0.0001
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    save_every_steps: int = 24
    # Адаптеры маленькие, но на Colab диск делят с базой; лишние удаляются
    # сразу после успешной записи нового. 0 — хранить все.
    keep_last_checkpoints: int = 2
    eval_every_steps: int = 24
    eval_batches: int = 8
    gradient_checkpointing: bool = True
    # Входы checkpoint-сегментов (32 слоя × ~60 МБ на 12k токенах) уезжают
    # в pinned CPU RAM: на 8-гиговой карте это ~1.9 ГиБ VRAM. Цена — копии
    # через PCIe на forward/backward (~0.4 с на микрошаг).
    gradient_checkpointing_offload: bool = True
    # Text-only persona-обучение: зрительная башня (~0.6 ГБ bf16) не нужна —
    # LoRA её не трогает (LORA_TARGET_PATTERN), в корпусе нет изображений.
    # На общей 8-гигов карте эти 0.6 ГБ = activations для 12k-секвенции.
    free_vision: bool = True
    # Жёсткий лимит доли VRAM, доступной процессу обучения: GPU общий,
    # запас остаётся другим приложениям. Лимит выставляется ДО загрузки модели.
    gpu_memory_fraction: float = 0.85
    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    min_free_vram_gib: float = 5.0
    min_free_disk_gib: float = 5.0
    # Precision 4-bit compute и весов модели: bfloat16 (локальная RTX, Ampere+)
    # или float16 (Colab T4 — Turing не поддерживает bf16).
    compute_dtype: str = "bfloat16"
    # int8-квантование эмбеддингов (companion/persona/int8_embeddings.py): tied
    # nn.Embedding не покрывается bnb 4-bit и живёт в bf16 (~1.18 ГиБ для Qwen3.5).
    # Пер-рядочный int8 экономит ~0.59 ГиБ; эмбеддинги заморожены — ошибка ниже
    # шума 4-bit NF4. Локальная RTX 4060 (8 ГиБ): true; Colab T4 (16 ГиБ) не нужно.
    int8_embeddings: bool = False
    # AMP (torch.autocast bf16) на forward/backward. peft держит LoRA-адаптеры
    # в fp32 и кастует входы matmul'ов в fp32 (_cast_input_dtype): при backward
    # (пересчёт слоёв с checkpointing) live-сет вырастает на ~3 ГиБ сверх модели
    # и не влезает в 8 ГиБ. autocast переводит вычисления дельты LoRA в bf16-
    # ядра; fp32 master-веса и состояния AdamW сохраняются, а дельта всё равно
    # округляется до bf16 при сложении с выходом базы. Требует compute_dtype
    # bfloat16 (fp16-автоказ без GradScaler — риск underflow). Локальная RTX
    # 4060: true; Colab T4 (16 ГиБ) не нужно.
    amp: bool = False
    # 8-bit AdamW (bitsandbytes PagedAdamW8bit): состояния AdamW 340 -> ~85 МиБ,
    # а при OOM страницы состояний уходят в системную RAM вместо падения
    # процесса. На 8 ГиБ это единственный рычаг, переживающий фрагментацию
    # аллокатора (stale-блоки не освобождаются ни garbage_collection_threshold,
    # ни empty_cache). Нумерика: int8-моменты — стандарт QLoRA-экосистемы.
    # Локальная RTX 4060: true; Colab T4 (16 ГиБ): false (обычный AdamW).
    optimizer_8bit: bool = False


def load_persona_settings(path: Path) -> PersonaTrainSettings:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    values = {
        **raw.get("training", {}),
        **{f"lora_{key}": value for key, value in raw.get("lora", {}).items()},
        **raw.get("resource", {}),
    }
    known = set(PersonaTrainSettings.__dataclass_fields__)
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"неизвестные training settings: {sorted(unknown)}")
    settings = PersonaTrainSettings(**values)
    if settings.batch_size != 1:
        raise ValueError(
            "persona-коллатор поддерживает только batch_size=1; "
            "эффективный батч — через gradient_accumulation"
        )
    if (
        settings.max_steps < 1
        or settings.gradient_accumulation < 1
        or settings.max_length < 16
        or settings.eval_batches < 0
    ):
        raise ValueError("некорректные основные training settings")
    if settings.keep_last_checkpoints < 0:
        raise ValueError("keep_last_checkpoints не может быть отрицательным")
    if not 0.0 < settings.gpu_memory_fraction <= 1.0:
        raise ValueError("gpu_memory_fraction должен быть в диапазоне (0, 1]")
    if settings.lora_r < 1 or settings.lora_alpha < 1:
        raise ValueError("lora_r и lora_alpha должны быть положительными")
    if not 0.0 <= settings.lora_dropout < 0.5:
        raise ValueError("lora_dropout должен быть в диапазоне [0, 0.5)")
    if settings.compute_dtype not in COMPUTE_DTYPES:
        raise ValueError(
            f"compute_dtype должен быть одним из {COMPUTE_DTYPES}: "
            f"{settings.compute_dtype!r}"
        )
    if settings.amp and settings.compute_dtype != "bfloat16":
        raise ValueError(
            "amp требует compute_dtype: bfloat16 — fp16-автоказ без GradScaler "
            "рискует underflow градиентов"
        )
    return settings


def _build_optimizer(
    parameters: Any,
    lr: float,
    weight_decay: float,
    optimizer_8bit: bool,
) -> Any:
    """AdamW или PagedAdamW8bit по флагу optimizer_8bit.

    PagedAdamW8bit (bitsandbytes) держит состояния в int8 (~85 МиБ на 42.5M
    параметров против ~340 МиБ у fp32 AdamW) и при OOM страницует их в системную
    RAM вместо падения обучения. На 8 ГиБ это переживает фрагментацию аллокатора:
    stale-блоки не освобождаются ни garbage_collection_threshold, ни empty_cache,
    и paged-оптимизатор не требует от аллокатора непрерывных блоков.
    """
    import torch

    if not optimizer_8bit:
        return torch.optim.AdamW(
            parameters, lr=lr, weight_decay=weight_decay
        )
    from bitsandbytes.optim import PagedAdamW8bit

    return PagedAdamW8bit(parameters, lr=lr, weight_decay=weight_decay)


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def prune_checkpoints(
    output_dir: Path, keep: int, *, protected: Path | None = None
) -> list[Path]:
    """Удаляет старые checkpoint-* каталоги, оставляя keep самых новых.

    Защищённый каталог (только что записанный checkpoint) не удаляется
    никогда: обрыв посреди удаления не должен оставить run без живой точки.
    """
    if keep <= 0:
        return []
    found: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        if not path.is_dir() or not path.name.startswith("checkpoint-"):
            continue
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            found.append((int(suffix), path))
    found.sort()
    removed: list[Path] = []
    for _, path in found[: max(0, len(found) - keep)]:
        if protected is not None and path == protected:
            continue
        shutil.rmtree(path)
        removed.append(path)
    return removed


def validate_persona_example(item: dict[str, Any]) -> None:
    """Жёсткая проверка примера: обучение не должно молча учиться на мусоре."""
    example_id = item.get("example_id", "<no id>")
    if item.get("schema") != DATASET_SCHEMA:
        raise PersonaTrainingGateError(f"{example_id}: неизвестная schema")
    if item.get("loss") != "target_only":
        raise PersonaTrainingGateError(f"{example_id}: loss должен быть target_only")
    verification = item.get("verification") or {}
    for flag in ("teacher_ok", "non_empty", "within_length", "role_clean"):
        if verification.get(flag) is not True:
            raise PersonaTrainingGateError(
                f"{example_id}: verification.{flag} не подтверждён"
            )
    messages = item.get("messages")
    if not isinstance(messages, list) or not messages:
        raise PersonaTrainingGateError(f"{example_id}: messages должен быть списком")
    for message in messages:
        if not isinstance(message, dict):
            raise PersonaTrainingGateError(f"{example_id}: сообщение не object")
        if message.get("role") not in ("system", "user"):
            raise PersonaTrainingGateError(
                f"{example_id}: в контексте допускаются только system/user"
            )
        if not isinstance(message.get("content"), str):
            raise PersonaTrainingGateError(f"{example_id}: content не строка")
    if not isinstance(item.get("target"), str) or not item["target"].strip():
        raise PersonaTrainingGateError(f"{example_id}: пустой target")


def load_persona_examples(
    dataset_dir: Path, split: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Читает split persona-датасета и проверяет гейты одобрения.

    training_start_allowed=true ставится только после стратифицированного
    аудита и явного approve_persona_corpus.py --confirm. Манифест корпуса не
    изменяется: гейт persona_training_gate считается пройденным run-манифестом
    самого обучения, история аудита остаётся нетронутой.
    """
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PersonaTrainingGateError("manifest.json не найден")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("training_start_allowed") is not True:
        raise PersonaTrainingGateError(
            "датасет не одобрен для обучения (training_start_allowed=false); "
            "нужны аудит и явное подтверждение --confirm"
        )
    if split not in SPLITS:
        raise ValueError(f"неизвестный split: {split}")
    dialogues_path = dataset_dir / "dialogues.jsonl"
    if not dialogues_path.is_file():
        raise PersonaTrainingGateError("dialogues.jsonl не найден")
    examples: list[dict[str, Any]] = []
    for line in dialogues_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item.get("split") != split:
            continue
        validate_persona_example(item)
        examples.append(item)
    if not examples:
        raise PersonaTrainingGateError(f"split {split} пуст")
    return examples, manifest


def persona_base_sha256(base_dir: Path) -> str:
    """SHA-256 safetensors-файлов базы с кешем рядом с весами.

    Хеш 9 ГБ считается десятки секунд и нужен при каждом запуске (сверка для
    resume); кеш действителен, пока имена и размеры файлов совпадают.
    """
    base_dir = Path(base_dir)
    files = sorted(base_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"в {base_dir} нет ни одного *.safetensors")
    current = {path.name: path.stat().st_size for path in files}
    cache_path = base_dir / "weights_sha256.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_files = cached.get("files", {})
        if all(
            entry.get("size") == current.get(name)
            for name, entry in cached_files.items()
        ) and len(cached_files) == len(current):
            return str(cached["combined"])
    per_file: dict[str, dict[str, Any]] = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        per_file[path.name] = {
            "size": current[path.name],
            "sha256": digest.hexdigest(),
        }
    combined = hashlib.sha256(
        json.dumps(per_file, sort_keys=True).encode("utf-8")
    ).hexdigest()
    _write_json(cache_path, {"files": per_file, "combined": combined})
    return combined


def prepare_persona_batch(
    tokenizer: Any, example: dict[str, Any], max_length: int
) -> dict[str, Any]:
    """Токенизирует пример в input_ids/labels с loss только по target.

    Промпт — chat-шаблон (system+user, thinking выключен: модель так обучали
    и так оценивали). Target-реплика дописывается с EOS: модель должна выучить
    не только ответ, но и когда заканчивать.

    Loss-маскинг и logits_to_keep считаются вместе: модель срезает hidden
    states до последних N позиций, но labels НЕ режет, поэтому передаются
    заранее срезанные labels длиной ровно N. N = len(target)+2: позиция
    последнего промпт-токена предсказывает первый target-токен, а лишняя
    позиция EOS держит выравнивание (её logits отбрасываются shift'ом).
    Проверка на P=3, T=2: kept-позиции 2..5, пары (logits@2→t0, @3→t1,
    @4→eos) — все supervised-метки покрыты, первая target-метка не потеряна.
    """
    messages = example["messages"]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        # База без переключателя thinking получает обычный шаблон.
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    target_ids = list(tokenizer(example["target"], add_special_tokens=False)["input_ids"])
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("у tokenizer нет eos_token_id")
    budget = max_length - len(prompt_ids) - 1
    if budget < 1:
        raise ValueError(
            f"prompt ({len(prompt_ids)} токенов) не помещается в max_length="
            f"{max_length} ({example.get('example_id', '?')})"
        )
    truncated = len(target_ids) > budget
    target_ids = target_ids[:budget]
    target_part = target_ids + [eos_id]
    input_ids = prompt_ids + target_part
    labels = [IGNORE_INDEX] + target_part
    return {
        "input_ids": input_ids,
        "labels": labels,
        "logits_to_keep": len(labels),
        "truncated": truncated,
    }


def persona_prep_stats(
    tokenizer: Any, examples: list[dict[str, Any]], max_length: int
) -> dict[str, Any]:
    """Распределение длин и число обрезаний — фиксируются в run-манифесте."""
    lengths: list[int] = []
    truncated = 0
    for example in examples:
        prepared = prepare_persona_batch(tokenizer, example, max_length)
        lengths.append(len(prepared["input_ids"]))
        truncated += int(prepared["truncated"])
    lengths.sort()

    def percentile(fraction: float) -> int:
        return lengths[min(len(lengths) - 1, int(len(lengths) * fraction))]

    return {
        "examples": len(lengths),
        "min": lengths[0],
        "p50": percentile(0.5),
        "p95": percentile(0.95),
        "max": lengths[-1],
        "truncated": truncated,
    }


@dataclass
class TrainerState:
    step: int = 0
    micro_global: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class PersonaTrainer:
    """Возобновляемый QLoRA-трейнер с той же дисциплиной checkpoint'ов."""

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        train_examples: list[dict[str, Any]],
        validation_examples: list[dict[str, Any]],
        settings: PersonaTrainSettings,
        output_dir: Path,
        dataset_sha256: str,
        base_sha256: str,
    ) -> None:
        import torch
        from transformers import get_cosine_schedule_with_warmup

        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_sha256 = dataset_sha256
        self.base_sha256 = base_sha256
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state = TrainerState()
        self._train_batches = [
            prepare_persona_batch(tokenizer, example, settings.max_length)
            for example in train_examples
        ]
        self._validation_batches = [
            prepare_persona_batch(tokenizer, example, settings.max_length)
            for example in validation_examples
        ]
        if self.device.type == "cuda" and settings.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                offload=settings.gradient_checkpointing_offload
            )
            self.model.enable_input_require_grads()
        self.model.config.use_cache = False
        self.optimizer = _build_optimizer(
            (
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
            optimizer_8bit=settings.optimizer_8bit,
        )
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, settings.warmup_steps, settings.max_steps
        )

    def _batch_tensors(self, prepared: dict[str, Any]) -> dict[str, Any]:
        import torch

        input_ids = torch.tensor(
            [prepared["input_ids"]], dtype=torch.long, device=self.device
        )
        labels = torch.tensor(
            [prepared["labels"]], dtype=torch.long, device=self.device
        )
        # attention_mask НЕ передаётся: batch_size=1, паддинга нет, а плотная
        # маска выключает flash-ядро SDPA (оно требует is_causal=True и пустую
        # маску) и роняет память в math-fallback с полной 12k×12k матрицей.
        return {"input_ids": input_ids, "labels": labels}

    def _loss(self, prepared: dict[str, Any]) -> Any:
        import torch

        tensors = self._batch_tensors(prepared)
        # logits_to_keep: lm_head считается только для последних N позиций
        # (иначе 12k × 248k словаря = ~6 ГБ на forward); labels уже срезаны
        # под N в prepare_persona_batch.
        tensors["logits_to_keep"] = prepared["logits_to_keep"]
        if self.settings.amp and self.device.type == "cuda":
            # AMP: bf16-ядра для вычислений дельты LoRA (см. PersonaTrainSettings.amp).
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(**tensors).loss
        return self.model(**tensors).loss

    def _loader(self, epoch: int) -> Iterator[dict[str, Any]]:
        rng = random.Random(self.settings.seed + epoch)
        order = list(range(len(self._train_batches)))
        rng.shuffle(order)
        for index in order:
            yield self._train_batches[index]

    def evaluate(self) -> dict[str, float]:
        import torch

        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for prepared in itertools.islice(
                self._validation_batches, self.settings.eval_batches
            ):
                losses.append(float(self._loss(prepared).detach().cpu()))
        if was_training:
            self.model.train()
        return {
            "validation_loss": sum(losses) / len(losses) if losses else math.nan,
            "validation_batches": len(losses),
        }

    def _rng_state(self) -> dict[str, Any]:
        import numpy as np
        import torch

        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def _restore_rng(self, state: dict[str, Any]) -> None:
        import numpy as np
        import torch

        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if torch.cuda.is_available() and state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])

    def save_checkpoint(self) -> Path:
        import torch

        final = self.output_dir / f"checkpoint-{self.state.step}"
        expected = {
            **asdict(self.state),
            "dataset_sha256": self.dataset_sha256,
            "base_sha256": self.base_sha256,
            "settings": asdict(self.settings),
        }
        if final.exists():
            existing = json.loads(
                (final / "trainer_state.json").read_text(encoding="utf-8")
            )
            if any(existing.get(key) != value for key, value in expected.items()):
                raise ValueError("существующий checkpoint не совпадает с состоянием")
        else:
            temporary = self.output_dir / f"checkpoint-{self.state.step}.tmp"
            temporary.mkdir()
            # PeftModel.save_pretrained пишет только адаптер
            # (adapter_config.json + adapter_model.safetensors): база на диск
            # не дублируется, checkpoint весит десятки мегабайт.
            self.model.save_pretrained(temporary, safe_serialization=True)
            torch.save(
                {
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "rng": self._rng_state(),
                },
                temporary / "training_state.pt",
            )
            _write_json(
                temporary / "trainer_state.json",
                {
                    **expected,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            temporary.replace(final)
        _write_json(
            self.output_dir / "last_checkpoint.json",
            {"path": final.name, "step": self.state.step},
        )
        # Чистим только после фиксации last_checkpoint.json, чтобы обрыв
        # посреди удаления не оставил run без ссылки на живую точку.
        prune_checkpoints(
            self.output_dir,
            self.settings.keep_last_checkpoints,
            protected=final,
        )
        return final

    def load_checkpoint(self, checkpoint: Path) -> None:
        import torch

        checkpoint = Path(checkpoint)
        metadata = json.loads(
            (checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
        if metadata["dataset_sha256"] != self.dataset_sha256:
            raise ValueError("checkpoint принадлежит другому dataset")
        if metadata["base_sha256"] != self.base_sha256:
            raise ValueError("checkpoint принадлежит другой базе")
        if metadata["settings"] != asdict(self.settings):
            raise ValueError("training settings изменились между resume")
        saved = torch.load(
            checkpoint / "training_state.pt", map_location="cpu", weights_only=False
        )
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self._restore_rng(saved["rng"])
        self.state = TrainerState(
            step=int(metadata["step"]),
            micro_global=int(metadata["micro_global"]),
            history=list(metadata["history"]),
        )
        if self.state.micro_global % self.settings.gradient_accumulation:
            raise ValueError("checkpoint находится в середине gradient accumulation")

    def _record_step(self, loss_value: float) -> None:
        # Прогресс в stdout по шагам: execute длится часы, лог должен быть
        # мониторим (flush — буферизация при перенаправлении в файл).
        print(
            json.dumps(
                {
                    "step": self.state.step,
                    "loss": round(loss_value, 4),
                    "micro_global": self.state.micro_global,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        self.state.history.append(
            {
                "kind": "train",
                "step": self.state.step,
                "micro_global": self.state.micro_global,
                "loss": loss_value,
                "learning_rate": self.scheduler.get_last_lr()[0],
            }
        )
        if (
            self.settings.eval_every_steps > 0
            and self.state.step % self.settings.eval_every_steps == 0
        ):
            self.state.history.append(
                {"kind": "validation", "step": self.state.step, **self.evaluate()}
            )
        if (
            self.settings.save_every_steps > 0
            and self.state.step % self.settings.save_every_steps == 0
        ):
            self.save_checkpoint()

    def train(self) -> list[dict[str, Any]]:
        import torch

        self.model.train()
        batches_per_epoch = math.ceil(
            len(self._train_batches) / self.settings.batch_size
        )
        epoch, skip = divmod(self.state.micro_global, batches_per_epoch)
        while self.state.step < self.settings.max_steps:
            for prepared in itertools.islice(self._loader(epoch), skip, None):
                skip = 0
                loss = self._loss(prepared) / self.settings.gradient_accumulation
                # Safety-net для fp16 (Colab T4): при underflow/overflow loss
                # становится NaN/Inf — падаем громко, а не сохраняем мусор.
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(
                        f"loss не конечен на шаге {self.state.step} "
                        f"(compute_dtype={self.settings.compute_dtype}): "
                        "возможен fp16 underflow/overflow"
                    )
                # Страховка от фрагментации — см. persona_memory_probe: без
                # empty_cache пиковый запрос backward не находит непрерывный
                # блок внутри фрагментированных cached-сегментов.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                loss.backward()
                self.state.micro_global += 1
                if self.state.micro_global % self.settings.gradient_accumulation:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    (
                        parameter
                        for parameter in self.model.parameters()
                        if parameter.requires_grad
                    ),
                    self.settings.max_grad_norm,
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.state.step += 1
                self._record_step(
                    float(loss.detach().cpu()) * self.settings.gradient_accumulation
                )
                if self.state.step >= self.settings.max_steps:
                    break
            epoch += 1
        final = self.save_checkpoint()
        _write_json(final / "training_history.json", self.state.history)
        return self.state.history


def persona_memory_probe(
    *,
    model: Any,
    tensors: dict[str, Any],
    include_optimizer: bool = False,
    learning_rate: float = 0.0001,
    max_grad_norm: float = 1.0,
    amp: bool = False,
    optimizer_8bit: bool = False,
) -> dict[str, Any]:
    """forward+backward с замером пика памяти; с include_optimizer — шаг AdamW.

    Шаг проверяется по изменению весов адаптеров и полностью откатывается по
    CPU-бэкапу: probe не должен оставлять модель в изменённом состоянии
    (принцип embodiment-трека). amp повторяет режим обучения (autocast bf16),
    чтобы пик памяти соответствовал training, а не fp32-пути peft.
    """
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    model.train()
    use_amp = amp and torch.cuda.is_available()
    if use_amp:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**tensors)
            loss = outputs.loss
    else:
        outputs = model(**tensors)
        loss = outputs.loss
    loss_finite = bool(torch.isfinite(loss))
    # Страховка от фрагментации: forward оставляет сотни МиБ неиспользованных
    # cached-блоков; пиковый запрос backward (~414 МиБ fp32-активаций) может не
    # найти непрерывный блок внутри фрагментированного reserved. empty_cache
    # освобождает их — на нумерику обучения не влияет.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    loss.backward()
    result: dict[str, Any] = {
        "ok": loss_finite,
        "loss": float(loss.detach().cpu()),
        "loss_finite": loss_finite,
        "device": str(tensors["input_ids"].device),
        "amp": use_amp,
        "optimizer_8bit": optimizer_8bit,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "weights_changed": False,
        "weights_restored": None,
        "optimizer_step": include_optimizer,
    }
    if include_optimizer:
        trainable = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        before = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.named_parameters()
            if tensor.requires_grad
        }
        torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer = _build_optimizer(
            trainable,
            lr=learning_rate,
            weight_decay=0.0,
            optimizer_8bit=optimizer_8bit,
        )
        optimizer.step()
        # Устойчивое состояние: все микрошаги обучения после первого живут с
        # уже выделенными состояниями оптимизатора (AdamW fp32 ~340 МиБ или
        # PagedAdamW8bit ~85 МиБ на 42.5M параметров). Одноцикловый probe в
        # чистом процессе этот пик недосчитывает — execute 21.12.2026 упал при
        # reserved 6.69/6.80 + запрос 208 МиБ, хотя probe показал 6.06. Второй
        # forward+backward с живыми состояниями измеряет настоящий пик training.
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs_steady = model(**tensors)
                loss_steady = outputs_steady.loss
        else:
            outputs_steady = model(**tensors)
            loss_steady = outputs_steady.loss
        loss_steady_finite = bool(torch.isfinite(loss_steady))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        loss_steady.backward()
        optimizer.zero_grad(set_to_none=True)
        named = dict(model.named_parameters())
        changed = any(
            not torch.equal(named[name].detach().cpu(), saved)
            for name, saved in before.items()
        )
        with torch.no_grad():
            for name, tensor in model.named_parameters():
                if tensor.requires_grad:
                    tensor.copy_(before[name].to(tensor.device))
        restored = all(
            torch.equal(tensor.detach().cpu(), before[name])
            for name, tensor in model.named_parameters()
            if tensor.requires_grad
        )
        result["weights_changed"] = changed
        result["weights_restored"] = restored
        result["steady_state_loss"] = float(loss_steady.detach().cpu())
        result["steady_state_loss_finite"] = loss_steady_finite
        result["ok"] = (
            loss_finite and loss_steady_finite and changed and restored
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        result["peak_allocated_gib"] = round(
            torch.cuda.max_memory_allocated() / 1024**3, 4
        )
        result["peak_reserved_gib"] = round(
            torch.cuda.max_memory_reserved() / 1024**3, 4
        )
    return result


__all__ = [
    "IGNORE_INDEX",
    "LORA_TARGET_PATTERN",
    "PersonaTrainSettings",
    "PersonaTrainingGateError",
    "PersonaTrainer",
    "TrainerState",
    "enable_efficient_gqa_fallback",
    "load_persona_examples",
    "load_persona_settings",
    "persona_base_sha256",
    "persona_memory_probe",
    "persona_prep_stats",
    "prepare_persona_batch",
    "prune_checkpoints",
    "validate_persona_example",
]