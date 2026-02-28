# utils/utils_logger.py
from __future__ import annotations
from typing import Optional, Dict, Any
import os, datetime, pathlib, uuid

from .utils_logger_backend import BaseLogger, CSVLogger, WandBLogger, MultiLogger

def get_run_name(env_id: str, phase: str, actor_mode: str, seed: int) -> str:
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{ts}-{env_id}-{phase}-{actor_mode}-seed{seed}"

def get_dir_name(env_id: str, phase: str, actor_mode: str, seed: int) -> str:
    ts = datetime.datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    return f"{ts}-{env_id}-{phase}-{actor_mode}-seed{seed}"

def build_logger(
    cfg: Dict[str, Any],
    phase: str,                       # "teacher" | "distill" | "finetune"
    enable_wandb: bool = True,
    project: str = "mosaic_rl",
    run_name : Optional[str] = None,
    group: Optional[str] = None,
    job_type: Optional[str] = None,
    entity: Optional[str] = None,
    mode: Optional[str] = None,       # "online" | "offline" | "disabled"
    tags: Optional[list[str]] = None,
) -> BaseLogger:
    # CSV path
    dir_logs = cfg.get("dir_logs", "logs")
    if run_name is None: 
        run_name = get_run_name(cfg["env_id"], phase, cfg.get("student_type", "mlp"), cfg.get("seed", 0))
    dir_name = get_dir_name(cfg["env_id"], phase, cfg.get("student_type", "mlp"), cfg.get("seed", 0))
    csv_dir = os.path.join(dir_logs, dir_name)
    pathlib.Path(csv_dir).mkdir(parents=True, exist_ok=True)
    csv_file = os.path.join(csv_dir, f"{phase}.csv")
    csv_logger = CSVLogger(csv_file, dir_path=csv_dir)

    loggers = [csv_logger]

    if enable_wandb:
        wb = WandBLogger(
            project=project,
            name=run_name,
            group=group or f'{phase}-{cfg["env_id"]}',
            job_type=job_type or phase,
            entity=entity,
            tags=tags or [cfg["env_id"], phase, cfg.get("student_type","mlp")],
            config=cfg,
            mode=mode or os.environ.get("WANDB_MODE"),  # allow WANDB_MODE=offline
            resume="allow",
            run_id=None,  # you can set a fixed UUID to resume exact runs
        )
        loggers.append(wb)

    # return MultiLogger(loggers) if len(loggers) > 1 else [csv_logger]
    return MultiLogger(loggers)

# utils/utils_logger.py
import math

def prune_invalid(data: dict) -> dict:
    """Remove keys whose values are None or non-finite (NaN/Inf)."""
    clean = {}
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            continue
        clean[k] = v
    return clean
