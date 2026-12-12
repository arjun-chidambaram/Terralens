"""Cross-platform task runner for TerraLens (replaces GNU make on Windows).

Usage:
    python scripts/tasks.py setup
    python scripts/tasks.py build-ui
    python scripts/tasks.py run [--host 127.0.0.1] [--port 8000] [--skip-build]
    python scripts/tasks.py test [pytest args...]
    python scripts/tasks.py eval
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
VENV_DIR = ROOT_DIR / ".venv"


def get_venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def get_npm_executable() -> str:
    if platform.system() == "Windows":
        return shutil.which("npm.cmd") or "npm.cmd"
    return shutil.which("npm") or "npm"


def run_cmd(cmd: list[str], *, cwd: Path = ROOT_DIR) -> int:
    print(f"> {' '.join(cmd)} (cwd={cwd})")
    completed = subprocess.run(cmd, cwd=str(cwd), check=False)
    return completed.returncode


def ensure_venv() -> Path:
    venv_python = get_venv_python()
    if not venv_python.exists():
        rc = run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)])
        if rc != 0:
            raise SystemExit(rc)
    return venv_python


def cmd_setup(_args: argparse.Namespace) -> int:
    venv_python = ensure_venv()
    rc = run_cmd(
        [str(venv_python), "-m", "pip", "install", "-r", "requirements.txt"]
    )
    if rc != 0:
        return rc
    npm = get_npm_executable()
    return run_cmd([npm, "install"], cwd=FRONTEND_DIR)


def cmd_build_ui(_args: argparse.Namespace) -> int:
    npm = get_npm_executable()
    return run_cmd([npm, "run", "build"], cwd=FRONTEND_DIR)


def cmd_build_preview(_args: argparse.Namespace) -> int:
    npm = get_npm_executable()
    return run_cmd([npm, "run", "build:preview"], cwd=FRONTEND_DIR)


def cmd_run(args: argparse.Namespace) -> int:
    if not args.skip_build:
        rc = cmd_build_ui(args)
        if rc != 0:
            return rc
    venv_python = ensure_venv()
    cmd = [
        str(venv_python),
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.reload:
        cmd.append("--reload")
    return run_cmd(cmd)


def cmd_test(args: argparse.Namespace) -> int:
    venv_python = ensure_venv()
    extra = [arg for arg in args.pytest_args if arg != "--"]
    return run_cmd([str(venv_python), "-m", "pytest", "-v", *extra])


def cmd_eval(_args: argparse.Namespace) -> int:
    venv_python = ensure_venv()
    return run_cmd([str(venv_python), "scripts/evaluate.py"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tasks.py",
        description="Cross-platform task runner for TerraLens (Python 3.12+).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Create .venv and install Python + frontend deps")
    p_setup.set_defaults(func=cmd_setup)

    p_build = sub.add_parser("build-ui", help="Build frontend into frontend/dist")
    p_build.set_defaults(func=cmd_build_ui)

    p_preview = sub.add_parser("build-preview", help="Build static snapshot preview into frontend/dist-preview")
    p_preview.set_defaults(func=cmd_build_preview)

    p_run = sub.add_parser("run", help="Build UI (unless --skip-build) and start FastAPI")
    p_run.add_argument("--host", default=os.environ.get("TERRALENS_HOST", "127.0.0.1"))
    p_run.add_argument("--port", type=int, default=int(os.environ.get("TERRALENS_PORT", "8000")))
    p_run.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    p_run.add_argument("--skip-build", action="store_true", help="Skip frontend build step")
    p_run.set_defaults(func=cmd_run)

    p_test = sub.add_parser("test", help="Run pytest suite (extra flags forwarded to pytest)")
    p_test.set_defaults(func=cmd_test)

    p_eval = sub.add_parser("eval", help="Run evaluation script")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if args.command == "test":
        args.pytest_args = unknown
        return args
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_cli_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
