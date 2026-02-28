# utils/utils_logger_backends.py
from __future__ import annotations
from dataclasses import asdict
from typing import Dict, Any, Optional, Iterable
import os
import time

class BaseLogger:
    def log_scalar(self, data: Dict[str, Any], step: Optional[int] = None): ...
    def log_config(self, config: Dict[str, Any]): ...
    def log_text(self, key: str, text: str, step: Optional[int] = None): ...
    def log_artifact(self, path: str, name: Optional[str] = None, type: str = "artifact"): ...
    def watch(self, model): ...
    def finish(self): ...

class CSVLogger(BaseLogger):
    def __init__(self, file_path: str, dir_path : str, headers: Optional[Iterable[str]] = None):
        import csv, pathlib
        self._csv = csv
        self.file_path = file_path
        self.dir_path = dir_path
        pathlib.Path(os.path.dirname(file_path)).mkdir(parents=True, exist_ok=True)
        self._file = open(file_path, "a", newline="")
        self._writer = self._csv.writer(self._file)
        self._wrote_header = os.path.getsize(file_path) > 0
        self._headers = list(headers) if headers else None

    def log_scalar(self, data: Dict[str, Any], step: Optional[int] = None):
        if self._headers is None:
            self._headers = ["step"] + sorted(list(data.keys())) # do I want 'step'?
        if not self._wrote_header:
            self._writer.writerow(self._headers)
            self._wrote_header = True
        row = {k: data.get(k, "") for k in self._headers if k != "step"}
        self._writer.writerow([step if step is not None else ""] + [row[k] for k in sorted(row.keys())])
        self._file.flush()

    def log_config(self, config: Dict[str, Any]):
        # no-op for CSV; you could dump a JSON file next to it
        import json
        with open(self.file_path.replace(".csv", "_config.json"), "w") as f:
            json.dump(config, f, indent=2)

    def log_text(self, key: str, text: str, step: Optional[int] = None): pass

    def log_artifact(self, path: str, name: Optional[str] = None, type: str = "artifact"): pass

    def watch(self, model): pass

    def log_monitors(self, data):
        self.file_log_student_monitor = os.path.join(self.dir_path, 'monitors.pkl')
        import pickle
        with open(self.file_log_student_monitor, 'wb') as f:
            pickle.dump(data, f)

    def finish(self): self._file.close()


class WandBLogger(BaseLogger):
    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        group: Optional[str] = None,
        job_type: Optional[str] = None,
        entity: Optional[str] = None,
        tags: Optional[list[str]] = None,
        config: Optional[Dict[str, Any]] = None,
        mode: Optional[str] = None,    # "online" | "offline" | "disabled"
        resume: str = "allow",         # "never" | "allow" | "must"
        run_id: Optional[str] = None,
    ):
        import wandb
        os.environ.setdefault("WANDB_SILENT", "true")
        kwargs = dict(project=project, name=name, group=group, job_type=job_type,
                      entity=entity, tags=tags, config=config, resume=resume)
        if mode: kwargs["mode"] = mode
        if run_id: kwargs["id"] = run_id
        self.wandb = wandb
        self.run = wandb.init(**kwargs)

    def log_scalar(self, data: Dict[str, Any], step: Optional[int] = None):
        # SB3 style keys ok; wandb handles nested dicts too
        self.wandb.log(data, step=step, commit=True)

    def log_config(self, config: Dict[str, Any]):
        # can be called multiple times; wandb merges
        self.run.config.update(config, allow_val_change=True)

    def log_text(self, key: str, text: str, step: Optional[int] = None):
        self.wandb.log({key: self.wandb.Html(f"<pre>{text}</pre>")}, step=step)

    def log_artifact(self, path: str, name: Optional[str] = None, type: str = "artifact"):
        art = self.wandb.Artifact(name or os.path.basename(path), type=type)
        art.add_file(path)
        self.run.log_artifact(art)

    def log_monitors( self, data ): pass

    def watch(self, model):
        # Log grads/params sparsely (use log="all" only for debugging)
        self.wandb.watch(model, log="gradients", log_freq=1000, log_graph=False)

    def finish(self):
        if self.run is not None:
            self.run.finish()


class MultiLogger(BaseLogger):
    def __init__(self, backends: list[BaseLogger]):
        self.backends = backends

    def log_scalar(self, data: Dict[str, Any], step: Optional[int] = None):
        for b in self.backends: b.log_scalar(data, step)

    def log_config(self, config: Dict[str, Any]):
        for b in self.backends: b.log_config(config)

    def log_text(self, key: str, text: str, step: Optional[int] = None):
        for b in self.backends: b.log_text(key, text, step)

    def log_artifact(self, path: str, name: Optional[str] = None, type: str = "artifact"):
        for b in self.backends: b.log_artifact(path, name, type)

    def watch(self, model):
        for b in self.backends: b.watch(model)

    def log_monitors(self, data):
        for b in self.backends: b.log_monitors(data)

    def finish(self):
        for b in self.backends: b.finish()

    @property
    def csv_dir_path(self):
        for b in self.backends:
            if isinstance(b, CSVLogger):
                return b.dir_path
        return None

