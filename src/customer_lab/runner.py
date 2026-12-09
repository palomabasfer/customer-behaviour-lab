"""Run the experiments and write results/*.json. Resumable: finished experiments whose settings
have not changed are skipped."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import Config
from .data import Transactions
from .features import build_features
from .studies import run_clv, run_cohorts, run_segmentation

log = logging.getLogger(__name__)
EXPERIMENTS = ("segmentation", "clv", "cohorts")


def path_of(config: Config, name: str) -> Path:
    return Path(config.results_dir) / f"{name}.json"


def load(config: Config, name: str) -> dict | None:
    path = path_of(config, name)
    return json.loads(path.read_text()) if path.exists() else None


def is_done(config: Config, name: str) -> bool:
    saved = load(config, name)
    return bool(saved) and saved.get("fingerprint") == config.fingerprint()


def save(config: Config, name: str, payload: dict) -> None:
    path = path_of(config, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fingerprint": config.fingerprint(), **payload}))


def run_all(
    config: Config,
    tx: Transactions,
    only: str | None = None,
    force: bool = False,
    small: bool = False,
) -> None:
    features = None
    for name in EXPERIMENTS:
        if only and only != name:
            continue
        if is_done(config, name) and not force:
            log.info("%s: up to date, skipping (use --force to rerun)", name)
            continue
        log.info("=== %s ===", name)
        if name == "cohorts":
            payload = run_cohorts(config, tx, small)
        else:
            features = (
                features
                if features is not None
                else build_features(tx, config.cutoff, config.holdout_days)
            )
            payload = (run_segmentation if name == "segmentation" else run_clv)(
                config, features, small
            )
            payload["data"] = tx.issues
        save(config, name, payload)
