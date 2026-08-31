#!/usr/bin/env python3
"""
GRACE Toolkit - main entry point.

Usage:
    python main.py --config configs/gravity_map.toml
    python main.py --config configs/ewh.toml
    python main.py --config configs/my_run.toml --dry-run
"""

import argparse
import logging
import sys
import tomllib
from pathlib import Path

# Make src/ importable regardless of OS or current working directory,
# so no PYTHONPATH setup is needed (PowerShell doesn't support the
# `VAR=value command` syntax that bash/zsh do, so this keeps things
# working the same way everywhere).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from grace_toolkit.registry import get_procedure


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a GRACE data-analysis procedure defined by a TOML config."
    )
    parser.add_argument(
        "--config", "-c", type=Path, required=True,
        help="Path to a .toml config file specifying which procedure to run."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate the config and print what would run, without executing."
    )
    args = parser.parse_args()

    config = load_config(args.config)

    run_cfg = config.get("run", {})
    setup_logging(run_cfg.get("log_level", "INFO"))
    logger = logging.getLogger("main")

    procedure_name = config.get("procedure", {}).get("name")
    if not procedure_name:
        logger.error("Config must define [procedure] with a 'name' key.")
        return 1

    try:
        procedure_cls = get_procedure(procedure_name)
    except KeyError as e:
        logger.error(str(e))
        return 1

    logger.info("Loaded config: %s", args.config)
    logger.info("Procedure: %s", procedure_name)

    procedure = procedure_cls(config)
    procedure.validate()

    if args.dry_run:
        logger.info("Dry run only — config validated, nothing executed.")
        return 0

    procedure.run()        # Since validate() Is Called Before run() In main.py, All Data Is Already Loaded
    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
