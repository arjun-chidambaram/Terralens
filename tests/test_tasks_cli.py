"""Tests for the cross-platform TerraLens task runner (scripts/tasks.py)."""

from __future__ import annotations

import pytest

from scripts import tasks


def test_task_parser_supports_all_commands() -> None:
    assert tasks.parse_cli_args(["setup"]).command == "setup"
    assert tasks.parse_cli_args(["build-ui"]).command == "build-ui"
    assert tasks.parse_cli_args(["eval"]).command == "eval"

    run_args = tasks.parse_cli_args(["run", "--host", "0.0.0.0", "--port", "9000", "--skip-build"])
    assert run_args.command == "run"
    assert run_args.host == "0.0.0.0"
    assert run_args.port == 9000
    assert run_args.skip_build is True

    test_args = tasks.parse_cli_args(["test", "-k", "sqlite"])
    assert test_args.command == "test"
    assert test_args.pytest_args == ["-k", "sqlite"]

    with pytest.raises(SystemExit):
        tasks.parse_cli_args(["setup", "--bogus-flag"])


def test_get_venv_python_points_inside_venv() -> None:
    venv_py = tasks.get_venv_python()
    assert ".venv" in venv_py.parts
    assert venv_py.name.startswith("python")
