#!/usr/bin/env python3
"""
sweep.py

Run a set of experiments by overriding a base config with values read from a YAML
sweep file at: configs/sweeps/{env_id}_{sweep_name}.yaml

YAML formats supported:

1) Grid (Cartesian product):
   ---
   grid:
     student.lr: [0.001, 0.0005]
     finetuning.learning_rate: [0.0003, 0.0001]
   seeds: [0, 1, 2]
   tags:  ["halfcheetah", "sac", "distill"]

2) Explicit runs (list):
   ---
   runs:
     - { student.lr: 0.001, finetuning.learning_rate: 0.0003 }
     - { student.lr: 0.0005, finetuning.learning_rate: 0.0001, logger.enable_wandb: true }
   seeds: [0]

Notes
-----
- Base config is loaded exactly as in main.py: load_global_config(args), then merge CLI args.
- Overrides use dotted keys to set nested fields (e.g., "student.network_params.policy_kwargs.hidden_dims").
- Each run gets:
    logger.group    = "sweep_<env_id>_<sweep_name>"
    logger.run_name = "<env>-<sweep>-idx<k>-seed<seed>"
    logger.enable_wandb = True  (you can disable per-run via overrides)
"""

import os
import sys
import copy
import yaml
import argparse
import itertools
from typing import Any, Dict, List, Tuple

# Project imports (same entrypoint as main.py)
from utils.utils import merge_dicts, load_global_config, set_seed, select_device
from main import NeuroRL


# ---------------------------------------------------------------------
# Small, focused helpers
# ---------------------------------------------------------------------

def read_yaml(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Sweep YAML not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Sweep YAML must parse to a dict, got: {type(data)}")
    return data


def set_by_dotted_key(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    """Set nested config entries using dotted paths, creating dicts as needed."""
    cur = cfg
    parts = dotted.split(".")
    for k in parts[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[parts[-1]] = value


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return a new config with dotted-key overrides applied."""
    out = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        set_by_dotted_key(out, k, v)
    return out


def expand_grid(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Turn a dict of lists into a list of override dicts via Cartesian product."""
    if not grid:
        return []
    # keys = list(grid.keys())
    # Be robust to accidental spaces around dotted keys (YAML like "key : [...]")
    keys = [k.strip() for k in grid.keys()]
    lists = []
    for k in keys:
        v = grid[k] if k in grid else grid.get(next(_k for _k in grid.keys() if _k.strip() == k))
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"grid['{k}'] must be a list/tuple, got {type(v)}")
        lists.append(list(v))
    runs = []
    for combo in itertools.product(*lists):
        runs.append({k: combo[i] for i, k in enumerate(keys)})
    return runs


def expand_sweep_yaml(sweep_cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[int], List[str]]:
    """
    Parse the YAML sweep config into:
      - overrides_list: List[Dict]  (each dict uses dotted keys)
      - seeds: List[int]            (default to [0] if not provided)
      - tags: Optional[List[str]]   (default empty)
    """
    # Explicit list of runs
    if "runs" in sweep_cfg:
        runs = sweep_cfg["runs"] or []
        if not isinstance(runs, list):
            raise ValueError("'runs' must be a list of override dicts")
        overrides_list = []
        for i, item in enumerate(runs):
            if not isinstance(item, dict):
                raise ValueError(f"runs[{i}] is not a dict")
            overrides_list.append(item)
    # Grid
    elif "grid" in sweep_cfg:
        grid = sweep_cfg["grid"] or {}
        if not isinstance(grid, dict):
            raise ValueError("'grid' must be a dict of dotted_key -> list_of_values")
        overrides_list = expand_grid(grid)
    else:
        raise ValueError("Sweep YAML must define either 'runs' or 'grid'.")

    seeds = sweep_cfg.get("seeds", [0])
    if isinstance(seeds, int):
        seeds = [seeds]
    if not isinstance(seeds, list) or not all(isinstance(s, int) for s in seeds):
        raise ValueError("'seeds' must be an int or a list of ints")

    tags = sweep_cfg.get("tags", [])
    if tags is None:
        tags = []
    if not isinstance(tags, list):
        raise ValueError("'tags' must be a list of strings")

    # optional global overrides applied to every run
    global_overrides = sweep_cfg.get("overrides", {}) or {}
    if not isinstance(global_overrides, dict):
        raise ValueError("'overrides' must be a dict of dotted keys or nested structures")
    return overrides_list, seeds, tags, global_overrides


def build_base_cfg(args: Dict) -> Dict[str, Any]:
    """Mirror main.py: load global config, then merge CLI args into it."""
    base = load_global_config(args)
    # base = merge_dicts(base, vars(args))
    return base


def build_run_cfg(over: Dict, glob: Dict, seed: int = None) -> Dict[str, Any]:
    """
    Build the run config from the default config, applying:
      1) global overrides via deep merge (nested dicts as-is),
      2) per-run overrides via dotted-key application.
    """
    # allow seed coming from the sweep driver
    if seed is not None and isinstance(seed, int):
        glob = copy.deepcopy(glob)
        glob["seed"] = seed

    # start from base, then merge nested globals
    starting = merge_dicts(glob, over)
    run_cfg = load_global_config(starting) #load_global_config(glob)
    run_cfg = merge_dicts(run_cfg, glob)

    # apply per-run overrides that may use dotted keys
    # also strip accidental spaces in dotted keys
    cleaned_over = { (k.strip() if isinstance(k, str) else k): v for k, v in (over or {}).items() }
    run_cfg = apply_overrides(run_cfg, cleaned_over)
    return run_cfg


def attach_logging_metadata(cfg: Dict[str, Any],
                            env_id: str,
                            sweep_name: str,
                            run_idx: int,
                            seed: int,
                            tags: List[str]) -> Dict[str, Any]:
    """
    Ensure W&B-related fields are set so runs are grouped and named consistently.
    """
    out = copy.deepcopy(cfg)
    out.setdefault("logger", {})
    log = out["logger"]

    # Always group sweep-runs together
    log.setdefault("group", f"sweep_{env_id}_{sweep_name}")
    # Helpful unique run name
    suffix = f"{env_id}-{sweep_name}-idx{run_idx}-seed{seed}"
    log["run_name"] = (log.get("run_name") + "-" + suffix) if log.get("run_name") else suffix
    # Make sure W&B is on unless explicitly disabled in overrides
    log.setdefault("enable_wandb", True)
    # Optional tags from YAML
    if tags:
        existing = log.get("tags", [])
        if not isinstance(existing, list):
            existing = [str(existing)]
        log["tags"] = list(dict.fromkeys([*existing, *tags]))  # keep order, no dups
    return out


def run_one(cfg: Dict[str, Any], verbose: bool = True) -> None:
    """Instantiate NeuroRL and execute the curriculum."""
    if verbose:
        ident = {
            "env_id": cfg.get("env_id"),
            "seed": cfg.get("seed"),
            "logger.group": cfg.get("logger", {}).get("group"),
            "logger.run_name": cfg.get("logger", {}).get("run_name"),
        }
        print("\n=== Running configuration ===")
        print(ident)

    set_seed(cfg["seed"])
    _ = select_device(None, cfg)  # NeuroRL selects again internally as needed

    nrl = NeuroRL(config=cfg, verbose=verbose)
    nrl.learn()
    nrl.logger.finish()


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main() -> None:
    parser_gpu = argparse.ArgumentParser(add_help=False)  # A parser for the GPU selection
    parser_gpu.add_argument("--gpu_id", type=int)
    args_gpu, _ = parser_gpu.parse_known_args()
    args_gpu = {k: v for k, v in args_gpu.__dict__.items() if v is not None} # remove unset args

    parser = argparse.ArgumentParser(description="Mosaic-RL YAML sweep runner")
    parser.add_argument("--sweep_name", type=str, required=True,
                        help="Sweep yaml file name: configs/sweeps/{env_id}_{sweep_name}.yaml")
    parser.add_argument("--gpu_id", type=int)
    parser.add_argument("--seed", type=int, default=0, help="Default seed (used if YAML has no seeds)")
    parser.add_argument("--max_runs", type=int, default=None, help="Cap total number of runs (after seeds expansion)")
    parser.add_argument("--start_idx", type=int, default=0, help="Start index in expanded runs")
    parser.add_argument("--dry_run", action="store_true", help="Only print expanded runs and exit")
    parser.add_argument("--verbose", action="store_true", help="Verbose prints")
    # Any extra args expected by load_global_config can be added here if needed
    args = parser.parse_args()

    # # 1) Base config like main.py
    # default_cfg = build_base_cfg(args_gpu)

    # 2) Load YAML sweep spec
    yaml_path = os.path.join("configs", "sweeps", f"{args.sweep_name}.yaml")
    sweep_cfg = read_yaml(yaml_path)
    # overrides_list, yaml_seeds, yaml_tags = expand_sweep_yaml(sweep_cfg)
    overrides_list, yaml_seeds, yaml_tags, global_overrides = expand_sweep_yaml(sweep_cfg)
    # build the base config by applying the global overrides
    global_overrides = merge_dicts(global_overrides, args_gpu)

    # 3) Choose seeds (YAML seeds win if present, else CLI --seed)
    seeds = yaml_seeds or [args.seed]

    # 4) Expand into (run_idx, overrides, seed)
    expanded: List[Tuple[int, Dict[str, Any], int]] = []
    idx = 0
    for seed in seeds:
        for ov in overrides_list:
            expanded.append((idx, ov, seed))
            idx += 1

    # 5) Apply slicing
    if args.start_idx > 0:
        expanded = expanded[args.start_idx:]
    if args.max_runs is not None:
        expanded = expanded[:args.max_runs]

    # 6) Preview
    if args.dry_run:
        print(f"Would run {len(expanded)} configurations from '{yaml_path}':")
        for i, ov, sd in expanded:
            print(f"[{i:03d}] seed={sd} overrides={ov}, global_overrides:{global_overrides}")
            run_cfg = build_run_cfg( over=ov, glob=global_overrides, seed=sd )
            print('\n')
            # print(run_cfg['student'])
            # print(run_cfg['student']['network_params']['policy'])
            # print(run_cfg['student']['network_params']['policy_kwargs']['student_type'])
            # print(run_cfg['student']['network_params']['policy_kwargs']['mask_input_type'])
            # print('\n')
        return

    # 7) Execute
    for i, overrides, seed in expanded:
        print("\n" + "=" * 80)
        print(f"[Run {i}] seed={seed}  overrides={overrides}, global_overrides:{global_overrides}")
        print("=" * 80)

        # Prepare run config
        run_cfg = build_run_cfg( over=overrides, glob=global_overrides, seed=seed )
        # run_cfg = attach_logging_metadata(run_cfg, run_cfg['env_id'], args.sweep_name, i, seed, yaml_tags)

        try:
            run_one(run_cfg, verbose=args.verbose)
        except Exception as e:
            print(f"[Run {i}] ERROR: {e}", file=sys.stderr)
            # continue to next run


if __name__ == "__main__":
    main()


# python main_sweep.py --env_id HalfCheetah-v5 --sweep_name mygrid --dry_run
