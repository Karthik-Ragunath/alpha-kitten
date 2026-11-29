"""Logging utilities for training: TensorBoard + optional Weights & Biases.

Every scalar logged through TrainingLogger goes to TensorBoard (as before)
and, when a wandb project is configured, is mirrored to wandb so training
and eval curves are viewable online. The WANDB_API_KEY is read from the
repository .env file (never logged or printed). If wandb is unavailable,
unauthenticated, or offline, logging silently degrades to TensorBoard-only.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_wandb_api_key() -> bool:
    """Load WANDB_API_KEY from the repo .env into the environment.

    Returns True if a key is available (from .env or already set).
    The key value is never printed.
    """
    if os.environ.get("WANDB_API_KEY"):
        return True
    env_path = _REPO_ROOT / ".env"
    if env_path.exists():
        try:
            from dotenv import dotenv_values
            values = dotenv_values(env_path)
        except ImportError:
            values = {}
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    values[k.strip()] = v.strip().strip("'\"")
        for key_name in ("WANDB_API_KEY", "WANDB_KEY", "WANDB_TOKEN"):
            if values.get(key_name):
                os.environ["WANDB_API_KEY"] = values[key_name]
                return True
    return False


class TrainingLogger:
    """TensorBoard + console + optional Weights & Biases logger."""

    def __init__(
        self,
        log_dir: str = "runs/",
        experiment_name: str = "default",
        wandb_project: str | None = None,
        wandb_run_name: str | None = None,
        wandb_dir: str | None = None,
        wandb_config: dict[str, Any] | None = None,
        wandb_tags: list[str] | None = None,
    ):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(str(self.log_dir)) if HAS_TB else None
        self._step = 0
        self._wandb = None

        if wandb_project:
            self._init_wandb(
                project=wandb_project,
                run_name=wandb_run_name or experiment_name,
                wandb_dir=wandb_dir,
                config=wandb_config,
                tags=wandb_tags,
            )

    def _init_wandb(
        self,
        project: str,
        run_name: str,
        wandb_dir: str | None,
        config: dict[str, Any] | None,
        tags: list[str] | None,
    ) -> None:
        try:
            import wandb
        except ImportError:
            print("[logger] wandb not installed; TensorBoard-only logging")
            return
        if not _load_wandb_api_key():
            print("[logger] no WANDB_API_KEY found (.env); TensorBoard-only logging")
            return
        try:
            if wandb_dir:
                Path(wandb_dir).mkdir(parents=True, exist_ok=True)
            self._wandb = wandb.init(
                project=project,
                name=run_name,
                dir=wandb_dir or str(self.log_dir),
                config=config or {},
                tags=tags or [],
                reinit="create_new",
            )
            print(f"[logger] wandb run '{run_name}' -> project '{project}'")
        except Exception as exc:  # noqa: BLE001 - degrade, never crash training
            print(f"[logger] wandb init failed ({type(exc).__name__}); TensorBoard-only")
            self._wandb = None

    def log_scalar(self, tag: str, value: float, step: int | None = None) -> None:
        s = step if step is not None else self._step
        if self._writer:
            self._writer.add_scalar(tag, value, s)
        if self._wandb is not None:
            try:
                self._wandb.log({tag: value}, step=s)
            except Exception:  # noqa: BLE001
                pass

    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        s = step if step is not None else self._step
        if self._writer:
            for tag, value in metrics.items():
                self._writer.add_scalar(tag, value, s)
        if self._wandb is not None:
            try:
                self._wandb.log(dict(metrics), step=s)
            except Exception:  # noqa: BLE001
                pass

    def log_text(self, tag: str, text: str, step: int | None = None) -> None:
        s = step if step is not None else self._step
        if self._writer:
            self._writer.add_text(tag, text, s)

    def set_step(self, step: int) -> None:
        self._step = step

    def close(self) -> None:
        if self._writer:
            self._writer.close()
        if self._wandb is not None:
            try:
                self._wandb.finish()
            except Exception:  # noqa: BLE001
                pass
