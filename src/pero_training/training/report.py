"""Reporting of training progress: terminal lines and ``log.jsonl`` always, ClearML optionally.

Only the global-zero rank reports; other ranks get a :class:`NullReporter`. Values are grouped into
series such as ``train/loss`` or ``validation/cer``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Protocol, TextIO

from pero_training.config import ClearMLConfig


class Reporter(Protocol):
    def scalars(self, step: int, group: str, values: dict[str, float]) -> None: ...
    def image(self, step: int, title: str, path: Path) -> None: ...
    def text(self, message: str) -> None: ...
    def close(self) -> None: ...


class NullReporter:
    def scalars(self, step: int, group: str, values: dict[str, float]) -> None:
        pass

    def image(self, step: int, title: str, path: Path) -> None:
        pass

    def text(self, message: str) -> None:
        pass

    def close(self) -> None:
        pass


def _format(value: float) -> str:
    if isinstance(value, int) or (math.isfinite(value) and value == int(value) and abs(value) >= 1):
        return str(int(value))
    return f"{value:.4g}"


#: Values shown in terminal lines (the full set goes to log.jsonl and ClearML).
_TERMINAL = {
    "train": (
        "loss",
        "lr",
        "grad_norm",
        "excluded",
        "skipped",
        "lines_per_s",
        "data_wait",
        "peak_reserved_gb",
    ),
    "validation": ("cer", "wer", "line_accuracy", "evaluated", "too_large"),
}


class LocalReporter:
    """One line per report on ``stream`` and one JSON object per report in ``log.jsonl``."""

    def __init__(self, directory: Path, stream: TextIO | None = None) -> None:
        self.stream = stream or sys.stdout
        directory.mkdir(parents=True, exist_ok=True)
        self.log = (directory / "log.jsonl").open("a", encoding="utf-8")

    def scalars(self, step: int, group: str, values: dict[str, float]) -> None:
        self.log.write(json.dumps({"step": step, "group": group, **values}) + "\n")
        self.log.flush()
        shown = [k for k in _TERMINAL.get(group, tuple(values)) if k in values]
        fields = " ".join(f"{k} {_format(values[k])}" for k in shown)
        self.stream.write(f"[{group}] step {step} {fields}\n")
        self.stream.flush()

    def image(self, step: int, title: str, path: Path) -> None:
        pass  # the file is already in the run directory

    def text(self, message: str) -> None:
        self.stream.write(message + "\n")
        self.stream.flush()

    def close(self) -> None:
        self.log.close()


class ClearMLReporter:
    """Reports scalars, images and messages to a ClearML task; with ``offline`` no server is contacted."""

    def __init__(self, config: ClearMLConfig, task_name: str, configuration: dict[str, Any]) -> None:
        try:
            from clearml import Task
        except ImportError:
            raise RuntimeError(
                "training.clearml.enabled needs the clearml package (pip install 'pero-training[clearml]')"
            ) from None
        if config.offline:
            Task.set_offline(offline_mode=True)
        self.task = Task.init(
            project_name=config.project,
            task_name=task_name,
            reuse_last_task_id=False,
            auto_connect_frameworks=False,
            auto_connect_arg_parser=False,
        )
        self.task.connect_configuration(configuration, name="config")
        self.logger = self.task.get_logger()

    def scalars(self, step: int, group: str, values: dict[str, float]) -> None:
        for name, value in values.items():
            if isinstance(value, int | float) and math.isfinite(value):
                self.logger.report_scalar(title=f"{group}/{name}", series=name, value=value, iteration=step)

    def image(self, step: int, title: str, path: Path) -> None:
        self.logger.report_image(title=title, series=title, iteration=step, local_path=str(path))

    def text(self, message: str) -> None:
        pass  # ClearML captures the console output, where LocalReporter writes messages

    def close(self) -> None:
        self.task.close()


class Reporters:
    """Fans every report out to several reporters."""

    def __init__(self, reporters: list[Any]) -> None:
        self.reporters = reporters

    def scalars(self, step: int, group: str, values: dict[str, float]) -> None:
        for reporter in self.reporters:
            reporter.scalars(step, group, values)

    def image(self, step: int, title: str, path: Path) -> None:
        for reporter in self.reporters:
            reporter.image(step, title, path)

    def text(self, message: str) -> None:
        for reporter in self.reporters:
            reporter.text(message)

    def close(self) -> None:
        for reporter in self.reporters:
            reporter.close()
