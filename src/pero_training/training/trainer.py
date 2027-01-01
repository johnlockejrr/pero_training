"""The training loop: Lightning Fabric for devices, DDP, precision and backward; everything else explicit.

A run directory contains ``config.yaml`` (the resolved config), ``run.json`` (environment, data and
tokenizer fingerprints, one entry per session), ``log.jsonl``, ``checkpoints/latest.pt`` and
``checkpoints/best.pt`` and ``validation/step_XXXXXXXX/`` (evaluation results). See docs/training.md.

* **Steps** are optimizer steps; each consumes ``training.accumulate`` batches on every rank. A step
  without an update (no feasible line, non-finite gradient; see :mod:`pero_training.training.step`) is
  counted as skipped and repeated with new data; it does not advance the step or the learning rate.
* **Resume** (``resume=True``) restores the model, the optimizer, the step counters and the data
  position from ``checkpoints/latest.pt``: the batch stream continues where it stopped and random
  augmentation, dropout and sampling are reproduced (dropout is reseeded every step from the seed, the
  rank and the step number). Resuming with another world size continues training but not the same stream.
* **Warm start** (``init``) takes only the weights, tokenizer, model, preprocessing and text settings of a
  checkpoint; optimizer, schedule and data start fresh.
* **Encoder initialization** (``init_encoder``) builds a new encoder–decoder and copies the backbone and
  encoder of a trained CTC checkpoint into it (:func:`~pero_training.models.initialize_encoder`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pero_training.augment import PixelAugmenter, model_input
from pero_training.config import Config, _leaves, dump_config
from pero_training.data.windows import WindowCollator
from pero_training.evaluation import EvaluationSettings, evaluate_recognizer, gather, summarize
from pero_training.evaluation.windows import (
    draw_windows,
    evaluate_windows,
    gather_windows,
    summarize_windows,
    window_record,
)
from pero_training.models import (
    build_model,
    build_recognizer,
    initialize_encoder,
    load_checkpoint,
    save_checkpoint,
)
from pero_training.models.finetune import (
    _matches,
    check_prefixes,
    extend_vocabulary,
    extended_symbols,
    freeze,
    parameter_groups,
    train_mode,
    trainable_counts,
)
from pero_training.models.lora import (
    apply_lora,
    load_lora_state,
    lora_state,
    merged_state_dict,
    state_fingerprint,
)
from pero_training.text.normalization import NormalizationPolicy
from pero_training.text.tokenizer import CharTokenizer
from pero_training.training.data import (
    LINE_SEPARATOR,
    RunData,
    check_window_tokenizer,
    load_vocabulary,
    new_tokenizer,
    open_mixture,
    select_run_data,
    training_loader,
    validation_limits,
    validation_windows,
    windows_per_batch,
)
from pero_training.training.report import ClearMLReporter, LocalReporter, NullReporter, Reporters
from pero_training.training.step import build_objective, learning_rate, optimizer_step


class TrainingError(RuntimeError):
    pass


@dataclass
class TrainingState:
    step: int = 0  # optimizer updates
    attempts: int = 0  # attempted steps
    batches: int = 0  # batches consumed per rank (the data position)
    skipped: int = 0
    consecutive_skipped: int = 0
    best_cer: float | None = None
    best_step: int | None = None
    world_size: int = 1


#: Settings a resumed run may change (dotted prefixes): the step budget, reporting and checkpoint
#: intervals, loading workers, devices (with a warning: the stream does not continue exactly), reporting
#: services and dataset locations (their contents are verified by fingerprint). Everything else defines
#: the data stream, the objective, the optimizer or the validation and must stay as stored.
RESUMABLE = (
    "run.name",
    "run.output_dir",
    "training.steps",
    "training.log_every",
    "training.eval_every",
    "training.checkpoint_every",
    "training.max_skipped_steps",
    "training.devices",
    "training.num_nodes",
    "training.tf32",
    "training.host_threads",
    "training.clearml",
    "training.vocabulary",
    "data.workers",
    "evaluation.examples",
    "data.datasets.*.path",
    "data.datasets.*.alignments",  # moved with its dataset; its content is in the data fingerprint
)


def _flatten(config: Config) -> dict[str, Any]:
    data = config.model_dump(mode="json")
    datasets = data["data"].pop("datasets")
    flat = _leaves(data)
    flat["data.datasets"] = [d["name"] for d in datasets]  # names and order
    for entry in datasets:
        for key, value in entry.items():
            paths = ("path", "alignments")
            flat[f"data.datasets.*.{key}" if key in paths else f"data.datasets.{entry['name']}.{key}"] = value
    return flat


def resume_changes(stored: Config, new: Config) -> list[str]:
    """Dotted keys whose values differ between the stored config of a run and the config it is resumed
    with, except :data:`RESUMABLE` ones."""
    old, current = _flatten(stored), _flatten(new)
    changed = sorted(k for k in old.keys() | current.keys() if old.get(k) != current.get(k))
    return [k for k in changed if not any(k == p or k.startswith(p + ".") for p in RESUMABLE)]


def finish_distributed() -> None:
    """End a distributed run: wait for all ranks, then destroy the process group, so no communication
    thread is alive when a rank's process exits (Lightning Fabric leaves the group open)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def make_fabric(config: Config) -> Any:
    """A Fabric for ``config.training`` (not launched)."""
    from lightning_fabric import Fabric

    training = config.training
    precision = training.precision
    cuda = training.accelerator == "cuda" or (training.accelerator == "auto" and torch.cuda.is_available())
    if precision == "auto":
        precision = "bf16-mixed" if cuda and torch.cuda.is_bf16_supported() else "32-true"
    distributed = training.devices * training.num_nodes > 1
    return Fabric(
        accelerator="cuda" if cuda else "cpu",
        devices=training.devices,
        num_nodes=training.num_nodes,
        strategy="ddp" if distributed else "auto",
        precision=precision,
    )


def tokenizer_fingerprint(tokenizer: CharTokenizer) -> str:
    return hashlib.sha256(json.dumps(tokenizer.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def environment(fabric: Any) -> dict[str, Any]:
    from importlib.metadata import version

    import pero_training

    device = fabric.device
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "lightning_fabric": version("lightning-fabric"),
        "pero_training": pero_training.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "world_size": fabric.world_size,
        "precision": str(fabric.strategy.precision.precision),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }


def adapt_optimizer_state(optimizer: torch.optim.Optimizer, fused: bool) -> None:
    """Fit a loaded AdamW state to this run. ``load_state_dict`` keeps the stored ``fused`` flag and the
    moments' memory layout, which may come from another device: a checkpoint of a CUDA run has channels-last
    moments of the backbone's convolutions, and a fused kernel walks the raw memory without comparing strides,
    so mismatched layouts would silently update the wrong weights. Set ``fused`` for this device, give every
    moment its parameter's layout and put ``step`` where the chosen kernel expects it."""
    inner = getattr(optimizer, "optimizer", optimizer)  # unwrap Fabric's optimizer
    for group in inner.param_groups:
        group["fused"] = fused
        if fused:
            group["foreach"] = None  # fused and foreach exclude each other
        for parameter in group["params"]:
            state = inner.state.get(parameter, {})
            for key, value in list(state.items()):
                if not isinstance(value, torch.Tensor):
                    continue
                if key == "step":
                    state[key] = value.to(parameter.device if fused else "cpu", torch.float32)
                elif value.shape == parameter.shape:
                    state[key] = torch.empty_like(parameter, dtype=value.dtype).copy_(value)


class Trainer:
    """Train a model with ``config`` into ``output`` (see the module docs). ``fabric`` must be
    launched; every rank constructs a Trainer and calls :meth:`fit`."""

    def __init__(
        self,
        config: Config,
        output: str | Path,
        fabric: Any,
        init: str | Path | None = None,
        resume: bool = False,
        init_encoder: str | Path | None = None,
    ) -> None:
        self.fabric = fabric
        self.output = Path(output)
        self.rank, self.world_size = fabric.global_rank, fabric.world_size
        self.device = fabric.device
        latest = self.output / "checkpoints" / "latest.pt"
        if resume and not latest.exists():
            raise TrainingError(f"cannot resume: {latest} does not exist")
        if not resume and latest.exists():
            raise TrainingError(f"{self.output} already contains a run (use --resume to continue it)")
        if resume and init is not None:
            raise TrainingError("--resume and --init are exclusive")
        if init_encoder is not None and (resume or init is not None):
            raise TrainingError("--init-encoder starts a new model: it excludes --resume and --init")
        if config.training.finetune.lora is not None and not resume and init is None:
            raise TrainingError(
                "training.finetune.lora adapts a trained model: give it with --init (with --init-encoder or "
                "without a checkpoint, the adapters would sit on randomly initialized layers)"
            )
        if config.training.finetune.extend_vocabulary and not resume and init is None:
            raise TrainingError(
                "training.finetune.extend_vocabulary extends the vocabulary of an --init checkpoint; "
                "a new model gets its vocabulary from training.vocabulary"
            )

        self.state = TrainingState(world_size=self.world_size)
        self.extension: dict[str, Any] = {}
        stored = None
        if resume or init is not None:
            stored = load_checkpoint(latest if resume else Path(init), "cpu")  # type: ignore[arg-type]
            if init is not None:  # the checkpoint determines what the weights mean
                fixed = ("model", "text", "preprocessing")
                config = config.model_copy(update={k: getattr(stored.config, k) for k in fixed})
            else:
                changed = resume_changes(stored.config, config)
                if changed:
                    raise TrainingError(
                        f"cannot resume with changed settings {changed}; a resumed run continues the same "
                        f"data stream, objective and optimizer (allowed changes: {', '.join(RESUMABLE)})"
                    )
            tokenizer = stored.tokenizer
            model = stored.model
            if init is not None and config.training.finetune.extend_vocabulary:
                model, tokenizer = self._extend_vocabulary(config, model, tokenizer)
        else:
            tokenizer = new_tokenizer(config)
            torch.manual_seed(config.run.seed)
            model = build_model(config.model, tokenizer)
            if init_encoder is not None:
                copied = initialize_encoder(model, tokenizer, config, load_checkpoint(init_encoder, "cpu"))
                fabric.print(f"initialized {', '.join(copied)} from {init_encoder}")
        check_window_tokenizer(config, tokenizer)
        self.frozen = freeze(model, config.training.finetune.freeze)
        self._check_new_rows_train(model)
        self.lora: dict[str, Any] | None = None
        if config.training.finetune.lora is not None:
            saved_lora = stored.training.get("lora") if resume and stored and stored.training else None
            self.lora = self._apply_lora(config, model, saved_lora)
        self.config, self.tokenizer, self.model = config, tokenizer, model
        training = config.training
        if self.device.type == "cuda" and training.host_threads is not None:
            torch.set_num_threads(training.host_threads)  # the host only launches kernels and collates
        if self.device.type == "cuda" and training.tf32:
            torch.set_float32_matmul_precision("high")  # TF32 matmuls; cuDNN convolutions use TF32 by default
        backbone = getattr(model, "backbone", None)
        if self.device.type == "cuda" and isinstance(backbone, torch.nn.Module):
            # cuDNN's fast convolutions work in NHWC; with NCHW tensors every convolution converts its input
            # and output (about a fifth of the GPU time of a training step). The values do not change.
            backbone.to(memory_format=torch.channels_last)

        self.data: RunData = select_run_data(config, open_mixture(config))
        self.validation_windows = validation_windows(config, self.data)
        optimizer = torch.optim.AdamW(
            parameter_groups(model, training.optimizer.weight_decay, training.finetune.lr_scale),
            lr=training.optimizer.lr,
            betas=training.optimizer.betas,
            eps=training.optimizer.eps,
            fused=self.device.type == "cuda",  # one kernel per step instead of a few per parameter group
        )
        if resume:
            assert stored is not None and stored.training is not None
            saved = stored.training
            self.state = TrainingState(**saved["state"])
            if saved["data_fingerprint"] != self.data.mixture.fingerprint():
                raise TrainingError(
                    "cannot resume: the training data changed (dataset or alignment fingerprints differ)"
                )
            if self.state.world_size != self.world_size:
                fabric.print(
                    f"warning: resuming with world size {self.world_size} (was {self.state.world_size}); "
                    "the data stream does not continue exactly"
                )
                self.state.world_size = self.world_size
        self.train_model, self.optimizer = fabric.setup(model, optimizer)
        if resume:  # after setup: the state is moved to the device of the (now placed) parameters
            self.optimizer.load_state_dict(saved["optimizer"])
            adapt_optimizer_state(self.optimizer, fused=self.device.type == "cuda")
        self.objective = build_objective(config.model, tokenizer)
        pixel = config.augmentation.pixel
        device_ops = [
            n for n in type(pixel).model_fields if n != "jpeg" and getattr(pixel, n).probability > 0
        ]
        self.pixel_augmenter = PixelAugmenter(pixel) if device_ops else None
        variants = ("diplomatic", "relaxed") if config.evaluation.relaxed else ("diplomatic",)
        self.settings = EvaluationSettings(NormalizationPolicy(config.text.normalization), variants)
        self.reporter: Any = NullReporter()
        if fabric.is_global_zero:
            self._write_run_info(init, resume, init_encoder)
            reporters: list[Any] = [LocalReporter(self.output)]
            if training.clearml.enabled:
                name = training.clearml.task or config.run.name or self.output.resolve().name
                reporters.append(ClearMLReporter(training.clearml, name, config.model_dump(mode="json")))
            self.reporter = Reporters(reporters)

    def _extend_vocabulary(
        self, config: Config, model: Any, tokenizer: CharTokenizer
    ) -> tuple[Any, CharTokenizer]:
        """``training.finetune.extend_vocabulary``: append the symbols of ``training.vocabulary`` and the
        line separator of windows that the checkpoint lacks (`pero_training.models.finetune`)."""
        wanted = list(load_vocabulary(config.training.vocabulary)) if config.training.vocabulary else []
        if config.data.uses_windows:
            wanted.append(LINE_SEPARATOR)
        if not wanted:
            raise TrainingError(
                "training.finetune.extend_vocabulary has nothing to add: set training.vocabulary (or train "
                "with windows, which add the line separator)"
            )
        added = extended_symbols(tokenizer, wanted)
        if not added:
            self.fabric.print("extend_vocabulary: the checkpoint already has every symbol")
            self.extension = {"added_symbols": []}
            return model, tokenizer
        extended = CharTokenizer.from_dict(
            {**tokenizer.to_dict(), "vocabulary": [*tokenizer.vocabulary.symbols, *added]}
        )
        torch.manual_seed(config.run.seed)  # the rows of the new symbols: reproducible
        model, resized = extend_vocabulary(model, config.model, tokenizer, extended)
        self.extension = {"added_symbols": added, "resized_parameters": resized}
        self.fabric.print(
            f"extended the vocabulary by {len(added)} symbols {added!r}; resized {', '.join(resized)}"
        )
        return model, extended

    def _apply_lora(self, config: Config, model: Any, saved: dict[str, Any] | None) -> dict[str, Any]:
        """Freeze the original parameters (except ``lora.trainable``) and add the adapters. A resumed run
        restores the adapters and the original weights of the adapted layers (its checkpoint's model has
        the merged weights)."""
        lora = config.training.finetune.lora
        assert lora is not None
        check_prefixes(model, lora.trainable, "training.finetune.lora.trainable")
        base = saved["base_fingerprint"] if saved is not None else state_fingerprint(model.state_dict())
        # The rows of symbols added by extend_vocabulary must train (stored for --resume).
        resized = (
            list(saved.get("resized_parameters", []))
            if saved is not None
            else list(self.extension.get("resized_parameters", []))
        )
        others = [
            name
            for name, _ in model.named_parameters()
            if name not in resized and not any(_matches(name, p) for p in lora.trainable)
        ]
        freeze(model, others)
        torch.manual_seed(config.run.seed)  # adapter initialization: reproducible
        adapted = apply_lora(model, lora.targets, lora.rank, lora.alpha, lora.dropout)
        overlap = [n for n in adapted if any(_matches(n, p) for p in config.training.finetune.freeze)]
        if overlap:
            raise TrainingError(
                f"training.finetune.freeze covers layers that lora.targets adapt ({', '.join(overlap[:3])}"
                f"{', ...' if len(overlap) > 3 else ''}); narrow the targets or the frozen prefixes"
            )
        if saved is not None:
            load_lora_state(model, saved["state"])
        trains_others = any(
            p.requires_grad
            for n, p in model.named_parameters()
            if not n.rsplit(".", 1)[-1].startswith("lora_")
        )
        self.fabric.print(f"LoRA rank {lora.rank} on {len(adapted)} linear layers")
        return {
            "base_fingerprint": base,
            "adapted": adapted,
            "resized_parameters": resized,
            "adapter_only": not trains_others,
        }

    def _check_new_rows_train(self, model: Any) -> None:
        """The parameters resized by ``extend_vocabulary`` hold the rows of the new symbols: they must
        train, or the new symbols keep their random initialization."""
        parameters = dict(model.named_parameters())
        frozen = [
            n
            for n in self.extension.get("resized_parameters", [])
            if n in parameters and not parameters[n].requires_grad
        ]
        if frozen:
            raise TrainingError(
                f"training.finetune.freeze covers {', '.join(frozen)}, which hold the rows of the added "
                f"symbols {self.extension['added_symbols']!r}; they would keep their random initialization"
            )

    def _train_mode(self) -> None:
        """Training mode, except BatchNorm layers of frozen parameters (their statistics are kept)."""
        self.train_model.train()
        train_mode(self.model)

    # Run information and checkpoints -----------------------------------------------------------------

    def _write_run_info(
        self, init: str | Path | None, resume: bool, init_encoder: str | Path | None = None
    ) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "config.yaml").write_text(dump_config(self.config), encoding="utf-8")
        path = self.output / "run.json"
        info = json.loads(path.read_text(encoding="utf-8")) if resume and path.exists() else {"sessions": []}
        info["sessions"].append(
            {
                "environment": environment(self.fabric),
                "seed": self.config.run.seed,
                "start_step": self.state.step,
                "resumed": resume,
                "init": str(Path(init).resolve()) if init is not None else None,
                "init_encoder": str(Path(init_encoder).resolve()) if init_encoder is not None else None,
                "data": self.data.describe(),
                "tokenizer": {
                    "fingerprint": tokenizer_fingerprint(self.tokenizer),
                    "size": self.tokenizer.layout.size,
                },
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "finetune": {
                    **trainable_counts(self.model),
                    **self.extension,
                    **({"lora": {k: v for k, v in self.lora.items()}} if self.lora else {}),
                },
            }
        )
        temporary = path.with_name("run.json.tmp")
        temporary.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    def save(self, name: str) -> Path:
        """Write ``checkpoints/<name>`` on the global-zero rank (atomically); all ranks wait for it."""
        path = self.output / "checkpoints" / name
        if self.fabric.is_global_zero:
            save_checkpoint(
                path,
                self.config,
                self.tokenizer,
                self.model,
                training={
                    "state": dataclasses.asdict(self.state),
                    "optimizer": self.optimizer.state_dict(),
                    "data_fingerprint": self.data.mixture.fingerprint(),
                    "tokenizer_fingerprint": tokenizer_fingerprint(self.tokenizer),
                    **({"lora": {**self.lora, "state": lora_state(self.model)}} if self.lora else {}),
                },
                state_dict=merged_state_dict(self.model) if self.lora else None,
            )
            self.reporter.text(f"[checkpoint] step {self.state.step} {path}")
        self.fabric.barrier()
        return path

    # Validation ---------------------------------------------------------------------------------------

    def validate(self) -> dict[str, Any] | None:
        """Evaluate the model on the validation lines (disjoint parts per rank, gathered without
        duplicates) with the shared evaluator. Runs the underlying model, not the DDP wrapper, so ranks
        with different numbers of batches (or none) need no collectives in the forward pass."""
        if len(self.data.validation) == 0:
            return None
        self.synchronize_buffers()
        bf16 = "bf16" in str(self.fabric.strategy.precision.precision)
        recognizer = build_recognizer(self.model, self.tokenizer, torch.bfloat16 if bf16 else None)
        try:
            evaluation = evaluate_recognizer(
                self.data.mixture,
                recognizer,
                self.data.validation,
                validation_limits(self.config),
                self.device,
                self.config.preprocessing.channel_order,
                self.settings,
                workers=self.config.data.workers,
                rank=self.rank,
                world_size=self.world_size,
            )
            windows = self._validate_windows(recognizer)  # also in eval mode (no dropout)
        finally:
            self._train_mode()
        evaluation = gather(evaluation)
        if not evaluation.lines:
            raise TrainingError(
                f"validation evaluated no line: all {len(self.data.validation)} lines exceed the batch "
                "limits (raise data.validation_max_pixels)"
            )
        summary = summarize(evaluation, self.settings)
        if windows is not None:
            summary["windows"] = summarize_windows(windows)
        if self.fabric.is_global_zero:
            self._write_validation(summary, evaluation, windows)
        return summary

    def _validate_windows(self, recognizer: Any) -> list[Any] | None:
        """Scored validation windows of all ranks (each rank recognizes its part), or None."""
        if self.validation_windows is None:
            return None
        count = self.config.data.windows.validation_windows
        windows = draw_windows(self.validation_windows, count, self.rank, self.world_size)
        collator = WindowCollator(self.validation_windows.settings, self.config.preprocessing.channel_order)
        results, _ = evaluate_windows(
            recognizer, windows, collator, windows_per_batch(self.config), self.device, self.settings.policy
        )
        return gather_windows(results)

    def synchronize_buffers(self) -> None:
        """Copy the buffers (BatchNorm running statistics) of rank 0 to all ranks. DDP broadcasts them at
        the start of each training forward, so after the last one they differ between ranks; validation
        and the saved checkpoint must use the same model on every rank (collective)."""
        if self.world_size > 1 and torch.distributed.is_initialized():
            for buffer in self.model.buffers():
                torch.distributed.broadcast(buffer.data, src=0)

    def _write_validation(
        self, summary: dict[str, Any], evaluation: Any, windows: list[Any] | None = None
    ) -> None:
        import cv2

        from pero_training.evaluation.report import render_examples, worst_lines, write_results

        directory = self.output / "validation" / f"step_{self.state.step:08d}"
        write_results(directory, summary, evaluation, self.settings)
        if windows is not None:
            with (directory / "windows.jsonl").open("w", encoding="utf-8") as file:
                for result in windows:
                    file.write(json.dumps(window_record(result), ensure_ascii=False) + "\n")
            window_metrics = summary["windows"]
            self.reporter.scalars(
                self.state.step,
                "validation_windows",
                {
                    k: window_metrics[k]
                    for k in ("cer", "cer_without_breaks", "line_count_accuracy", "line_cer")
                    if window_metrics[k] is not None
                },
            )
        overall = summary["metrics"]["diplomatic"]["overall"]
        values = {k: overall[k] for k in ("cer", "wer", "line_accuracy")}
        values.update(evaluated=summary["evaluated"], too_large=summary["excluded"].get("too_large", 0))
        self.reporter.scalars(self.state.step, "validation", values)
        if self.config.evaluation.examples:
            lines = worst_lines(evaluation, self.config.evaluation.examples)
            if lines:
                collage = render_examples(
                    self.data.mixture, lines, self.settings, self.config.preprocessing.line_height
                )
                cv2.imwrite(str(directory / "examples.png"), collage)
                self.reporter.image(self.state.step, "validation/examples", directory / "examples.png")

    # Training -----------------------------------------------------------------------------------------

    def _seed_step(self) -> None:
        """Reseed dropout (the global torch generators) from the seed, the rank and the attempt number."""
        entropy = [self.config.run.seed, 5, self.rank, self.state.attempts]
        torch.manual_seed(
            int(np.random.SeedSequence(entropy).generate_state(1, np.uint64)[0] >> np.uint64(1))
        )

    def fit(self, until: int | None = None) -> dict[str, Any]:
        """Train until ``training.steps`` (or stop after step ``until``, writing ``latest.pt``, e.g. for
        time-limited jobs; resume continues the same run); returns the final state and the last
        validation metrics."""
        config, training, fabric = self.config, self.config.training, self.fabric
        accumulate = training.accumulate
        cuda = self.device.type == "cuda"
        loader = training_loader(
            config, self.data, self.rank, self.world_size, self.state.batches, pin_memory=cuda
        )
        batches = iter(loader)
        self._train_mode()
        self.reporter.text(
            f"training {sum(p.numel() for p in self.model.parameters()):,} parameters on {self.world_size} "
            f"process(es), {fabric.strategy.precision.precision}; {len(self.data.train):,} training lines "
            f"({self.data.too_large} too large, skipped), {len(self.data.validation):,} validation lines; "
            f"from step {self.state.step} of {training.steps}"
        )
        interval = _Interval(self.device)
        last_summary: dict[str, Any] | None = None
        last_validated = last_saved = -1
        end = training.steps if until is None else min(until, training.steps)
        while self.state.step < end:
            self._seed_step()
            microbatches = []
            for _ in range(accumulate):
                waited = time.perf_counter()
                batch = next(batches)
                interval.data_wait += time.perf_counter() - waited
                interval.count(batch)
                microbatches.append(batch)
            lr = learning_rate(
                self.state.step,
                training.steps,
                training.optimizer.lr,
                training.schedule.type,
                training.schedule.warmup_steps,
                training.schedule.min_lr_ratio,
            )
            result = optimizer_step(
                fabric,
                self.train_model,
                self.optimizer,
                self.objective,
                microbatches,
                lr,
                training.clip_norm,
                prepare=lambda batch: model_input(batch, self.device, self.pixel_augmenter),
            )
            self.state.attempts += 1
            self.state.batches += accumulate
            interval.add(result, lr)
            if not result.updated:
                self.state.skipped += 1
                self.state.consecutive_skipped += 1
                if self.state.consecutive_skipped >= training.max_skipped_steps:
                    self.save("latest.pt")
                    raise TrainingError(
                        f"{self.state.consecutive_skipped} consecutive steps without an update "
                        f"(last reason: {result.skipped}); stopped at step {self.state.step}"
                    )
                continue
            self.state.consecutive_skipped = 0
            self.state.step += 1
            step, final = self.state.step, self.state.step == training.steps
            if step % training.log_every == 0 or final:
                self.reporter.scalars(step, "train", interval.report(fabric))
                interval = _Interval(self.device)
            if step % training.eval_every == 0 or final:
                summary = self.validate()
                last_validated = step
                if summary is not None:
                    last_summary = summary
                    cer = summary["metrics"]["diplomatic"]["overall"]["cer"]
                    if self.state.best_cer is None or cer < self.state.best_cer:
                        self.state.best_cer, self.state.best_step = cer, step
                        self.save("best.pt")
            if step % training.checkpoint_every == 0 or final:
                self.save("latest.pt")
                last_saved = step
        if last_saved != self.state.step:  # stopped early, or resumed at the end
            self.save("latest.pt")
        finished = self.state.step >= training.steps
        if finished and last_validated != self.state.step:
            last_summary = self.validate()
        result_summary = {
            "finished": finished,
            "state": dataclasses.asdict(self.state),
            "output": str(self.output),
            "validation": None
            if last_summary is None
            else {
                k: last_summary["metrics"]["diplomatic"]["overall"][k]
                for k in ("cer", "wer", "line_accuracy")
            },
        }
        self.reporter.close()
        return result_summary


class _Interval:
    """Throughput, loss and memory statistics between two log lines."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.start = time.perf_counter()
        self.data_wait = 0.0
        self.lines = self.pixels = 0
        self.steps = self.updates = self.feasible = self.excluded = self.tokens = 0
        self.loss_sum = self.grad_norm_sum = self.lr = 0.0
        self.loss_lines = 0
        self.extra: dict[str, float] = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def count(self, batch: Any) -> None:
        self.lines += batch.batch_size
        self.pixels += int(batch.images.shape[2]) * sum(p.context_width for p in batch.placements)

    def add(self, result: Any, lr: float) -> None:
        self.steps += 1
        self.feasible += result.feasible
        self.excluded += result.excluded
        self.tokens += result.tokens
        if result.updated:
            self.updates += 1
            self.loss_sum += result.loss * result.feasible
            self.loss_lines += result.feasible
            for name, value in result.extra.items():
                self.extra[name] = self.extra.get(name, 0.0) + value
            self.grad_norm_sum += result.grad_norm
            self.lr = lr

    def report(self, fabric: Any) -> dict[str, float]:
        """All-reduced values (a collective: every rank must call it at the same step)."""
        elapsed = time.perf_counter() - self.start
        cuda = self.device.type == "cuda"
        allocated = torch.cuda.max_memory_allocated(self.device) / 2**30 if cuda else 0.0
        reserved = torch.cuda.max_memory_reserved(self.device) / 2**30 if cuda else 0.0
        sums = fabric.all_reduce(
            torch.tensor([self.lines, self.pixels], dtype=torch.float64, device=fabric.device),
            reduce_op="sum",
        ).tolist()
        maxima = fabric.all_reduce(
            torch.tensor(
                [self.data_wait / elapsed, allocated, reserved], dtype=torch.float64, device=fabric.device
            ),
            reduce_op="max",
        ).tolist()
        loss = self.loss_sum / self.loss_lines if self.loss_lines else math.nan
        values: dict[str, float] = {
            "loss": loss,
            "lr": self.lr,
            "grad_norm": self.grad_norm_sum / self.updates if self.updates else math.nan,
            "feasible": self.feasible,
            "excluded": self.excluded,
            "skipped": self.steps - self.updates,
            "lines_per_s": round(sums[0] / elapsed, 1),
            "pixels_per_s": round(sums[1] / elapsed),
            "tokens_per_s": round(self.tokens / elapsed, 1),
            "seconds_per_step": round(elapsed / self.steps, 4),
            "data_wait": round(maxima[0], 4),
        }
        for name, value in self.extra.items():  # the parts of the loss are means per line, as the loss
            values[name] = value / max(self.loss_lines, 1) if name.startswith("loss_") else value
        if cuda:
            values["peak_allocated_gb"] = round(maxima[1], 2)
            values["peak_reserved_gb"] = round(maxima[2], 2)
        return values
