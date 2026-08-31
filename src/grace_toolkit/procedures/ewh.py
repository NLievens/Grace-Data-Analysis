"""Procedure: compute equivalent water height (EWH) time series / grids from GRACE."""

import logging
from dataclasses import dataclass
from pathlib import Path

from grace_toolkit.config_utils import from_dict
from grace_toolkit.procedures.base import Procedure
from grace_toolkit.registry import register

logger = logging.getLogger(__name__)


# --- Parameter categories --------------------------------------------------

@dataclass
class FilterParams:
    type: str = "gaussian"        # "gaussian" | "fan" | "destripe" | "none"
    radius_km: float = 300.0        # define default, hence making input in toml optional


@dataclass
class PeriodParams:
    start_month: str = "2002-04"
    end_month: str = "2017-06"


@register("ewh")
class EWHProcedure(Procedure):

    def validate(self) -> None:
        super().validate()

        required_top = ["max_degree", "love_numbers"]
        missing = [k for k in required_top if k not in self.params]
        if missing:
            raise ValueError(f"[params] missing required keys: {missing}")

        self.filter = from_dict(FilterParams, self.params.get("filter", {}), section="params.filter")
        self.period = from_dict(PeriodParams, self.params.get("period", {}), section="params.period")

    def run(self) -> None:
        max_degree = self.params["max_degree"]
        love_numbers = self.params["love_numbers"]

        input_dir = Path(self.io_cfg["input_dir"])
        output_dir = Path(self.io_cfg["output_dir"])

        logger.info(
            "Computing EWH (degree %d, filter=%s/%.0fkm, love=%s) for %s - %s",
            max_degree, self.filter.type, self.filter.radius_km, love_numbers,
            self.period.start_month, self.period.end_month,
        )

        # --- 1. Load monthly Stokes coefficient sets --------------------
        # monthly_coeffs = load_monthly_sh_series(
        #     input_dir, self.period.start_month, self.period.end_month
        # )

        # --- 2. Subtract mean field / remove background ------------------
        # anomalies = subtract_mean_field(monthly_coeffs)

        # --- 3. Apply de-striping + smoothing filter, using self.filter ---
        # filtered = apply_filter(anomalies, kind=self.filter.type, radius_km=self.filter.radius_km)

        # --- 4. Convert to EWH using Love numbers (Wahr et al. 1998) -----
        # ewh_series = coeffs_to_ewh(filtered, love_numbers=love_numbers)

        # --- 5. Write output -----------------------------------------------
        out_path = output_dir / "ewh_timeseries.nc"
        logger.info("Writing result to %s (placeholder — implement I/O)", out_path)
        # ewh_series.to_netcdf(out_path)
