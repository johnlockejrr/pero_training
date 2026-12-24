import subprocess
import sys
from pathlib import Path

import pytest

from pero_training.cli import main


def test_help_runs_as_module() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pero_training.cli", "--help"], capture_output=True, text=True, check=True
    )
    assert "config" in result.stdout


def test_config_check_prints_resolved(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "check", "-o", "run.seed=3"]) == 0
    assert "seed: 3" in capsys.readouterr().out


def test_config_check_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("runn: {}\n", encoding="utf-8")
    assert main(["config", "check", str(path)]) == 2
    assert "runn: unknown key" in capsys.readouterr().err


def test_config_check_reports_malformed_override(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "check", "-o", "run.seed=["]) == 2
    assert "not valid YAML" in capsys.readouterr().err
