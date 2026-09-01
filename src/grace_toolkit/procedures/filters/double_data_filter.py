# External Imports
import os
import tqdm
import logging
import openpyxl
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from scipy.special import lpmv, factorial

# Internal Imports
from grace_toolkit.config_utils import from_dict
from grace_toolkit.procedures.base import Procedure
from grace_toolkit.procedures.data_reader import stokes_coefficients
from grace_toolkit.procedures.render import render_single_equal_earth
from grace_toolkit.registry import register
from grace_toolkit.procedures.filters.filters import gaussian_filter, correlated_error_filter


# -----------------------------------------------------
# Create Logger For Module For Terminal Outputs
# -----------------------------------------------------

logger = logging.getLogger(__name__)


# -----------------------------------------------------
# Define Default Parameters
# -----------------------------------------------------

@dataclass
class TimeParams:
    data_file_1: str = "01092005_01102005"
    data_file_2: str = "01102005_01112005"

@dataclass
class GridParams:
    lat_precis: int = 30
    lon_precis: int = 60
    lat_range: list = field(default_factory=lambda: [-90.0, 90.0])
    lon_range: list = field(default_factory=lambda: [-180.0, 180.0])

@dataclass
class GaussianfilterParams:
    state: bool = True
    smoothing_radius: float = 300

@dataclass
class DestripingfilterParams:
    state: bool = True
    window_width: int = 10
    min_order: int = 8

@dataclass
class CoefficientParams:
    include_c20: bool = False

@dataclass
class ExportParams:
    save_xlsx: bool = False





