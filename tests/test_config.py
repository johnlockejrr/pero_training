from pathlib import Path

import pytest

from pero_training.config import Config, ConfigError, dump_config, load_config


def test_defaults() -> None:
    config = load_config()
    assert config == Config()
    assert config.preprocessing.line_height == 48


def test_roundtrip(tmp_path: Path) -> None:
    config = load_config(overrides=["run.seed=7", "preprocessing.channel_order=rgb"])
    path = tmp_path / "resolved.yaml"
    path.write_text(dump_config(config), encoding="utf-8")
    assert load_config(path) == config


def test_unknown_key_is_actionable(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("preprocessing:\n  line_hieght: 40\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"preprocessing\.line_hieght: unknown key"):
        load_config(path)


def test_invalid_value(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("preprocessing:\n  line_height: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"preprocessing\.line_height"):
        load_config(path)


def test_wrong_format_version(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("format_version: 99\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="format_version"):
        load_config(path)


@pytest.mark.parametrize("content", ["- a\n- b\n", "a: [\n"])
def test_bad_yaml(tmp_path: Path, content: str) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")


def test_bad_override() -> None:
    with pytest.raises(ConfigError, match="form"):
        load_config(overrides=["seed"])


@pytest.mark.parametrize("override", ["run.seed=[", "run.name={a: b", "run.name='x"])
def test_override_with_malformed_yaml(override: str) -> None:
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(overrides=[override])


def test_example_configs_are_valid() -> None:
    examples = sorted((Path(__file__).parents[1] / "configs").glob("**/*.yaml"))
    assert examples
    for example in examples:
        load_config(example)


def test_host_threads() -> None:
    assert Config().training.host_threads == 1
    assert load_config(None, ["training.host_threads=null"]).training.host_threads is None
    with pytest.raises(ConfigError):
        load_config(None, ["training.host_threads=0"])
