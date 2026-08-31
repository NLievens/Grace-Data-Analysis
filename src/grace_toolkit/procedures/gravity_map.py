"""Procedure: generate a gravity anomaly / geoid map from GRACE Stokes coefficients."""

# External Imports
import logging
from dataclasses import dataclass, field
from pathlib import Path

# Internal Imports
from grace_toolkit.config_utils import from_dict
from grace_toolkit.procedures.base import Procedure
from grace_toolkit.registry import register

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Define Default Parameters
# -----------------------------------------------------

@dataclass
class GridParams:
    resolution_deg: float = 1.0
    lat_range: list = field(default_factory=lambda: [-90.0, 90.0])
    lon_range: list = field(default_factory=lambda: [0.0, 360.0])


@dataclass
class CorrectionParams:
    apply_gia: bool = False
    gia_model: str | None = None
    replace_c20: bool = False
    replace_degree1: bool = False


# -----------------------------------------------------
# Define Gravity Map Procedure
# -----------------------------------------------------

@register("gravity_map")
class GravityMapProcedure(Procedure):

    def validate(self) -> None:
        super().validate()

        required_top = ["max_degree", "quantity", "reference_frame"]
        missing = [k for k in required_top if k not in self.params]
        if missing:
            raise ValueError(f"[params] missing required keys: {missing}")

        # Parse each category, defaulting to an empty table if the user
        # omitted it entirely (all-defaults dataclass).
        self.grid = from_dict(GridParams, self.params.get("grid", {}), section="params.grid")
        self.corrections = from_dict(
            CorrectionParams, self.params.get("corrections", {}), section="params.corrections"
        )

        if self.corrections.apply_gia and not self.corrections.gia_model:
            raise ValueError("params.corrections.apply_gia=true requires gia_model to be set")

    def run(self) -> None:
        max_degree = self.params["max_degree"]
        quantity = self.params["quantity"]
        ref_frame = self.params["reference_frame"]

        input_dir = Path(self.io_cfg["input_dir"])
        output_dir = Path(self.io_cfg["output_dir"])

        logger.info(
            "Computing %s up to degree %d on a %.2f deg grid (frame=%s)",
            quantity, max_degree, self.grid.resolution_deg, ref_frame,
        )

        # --- 1. Load Stokes coefficients (Clm, Slm) --------------------
        # coeffs = load_sh_coefficients(input_dir, max_degree=max_degree)

        # --- 2. Apply corrections, using self.corrections -----------------
        # if self.corrections.apply_gia:
        #     coeffs = apply_gia_correction(coeffs, model=self.corrections.gia_model)
        # if self.corrections.replace_c20:
        #     coeffs = replace_c20(coeffs)
        # if self.corrections.replace_degree1:
        #     coeffs = replace_degree1(coeffs)

        # --- 3. Synthesize onto a lat/lon grid, using self.grid -----------
        # grid = synthesize_grid(
        #     coeffs, quantity=quantity,
        #     resolution_deg=self.grid.resolution_deg,
        #     lat_range=self.grid.lat_range, lon_range=self.grid.lon_range,
        # )

        # --- 4. Write output ---------------------------------------------
        out_path = output_dir / f"gravity_map_{quantity}.nc"
        logger.info("Writing result to %s (placeholder — implement I/O)", out_path)
        # grid.to_netcdf(out_path)
