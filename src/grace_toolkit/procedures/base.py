"""Base class for all GRACE procedures."""

from abc import ABC, abstractmethod
from pathlib import Path


class Procedure(ABC):
    """
    Every procedure receives the *entire* parsed TOML config dict and is
    responsible for pulling out what it needs. Keeping the full config
    (rather than pre-parsing it in main.py) means each procedure owns its
    own schema and main.py stays completely generic.
    """

    def __init__(self, config: dict):
        self.config = config
        self.io_cfg = config.get("io", {})
        self.params = config.get("params", {})

    def validate(self) -> None:
        """
        Cheap sanity checks that should fail fast, before any heavy
        computation or I/O. Override and extend in subclasses; call
        super().validate() first to keep the input-file check.
        """
        input_path = self.io_cfg.get("input_dir")
        if input_path and not Path(input_path).exists():
            raise FileNotFoundError(f"input_dir does not exist: {input_path}")

        output_path = self.io_cfg.get("output_dir")
        if output_path:
            Path(output_path).mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def run(self) -> None:
        """Execute the procedure. Implemented by each subclass."""
        raise NotImplementedError
