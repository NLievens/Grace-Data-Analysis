# External Imports
import hashlib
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


# -----------------------------------------------------
# Create Logger For Module For Terminal Outputs
# -----------------------------------------------------

logger = logging.getLogger(__name__)


# -----------------------------------------------------
# Define Default Parameters
# -----------------------------------------------------

@dataclass
class TimeParams:
    data_file: str = "01092005_01102005"

@dataclass
class GridParams:
    lat_precis: int = 30
    lon_precis: int = 60
    lat_range: list = field(default_factory=lambda: [-90.0, 90.0])
    lon_range: list = field(default_factory=lambda: [-180.0, 180.0])

@dataclass
class CoefficientParams:
    include_c20: bool = False

@dataclass
class ExportParams:
    save_xlsx: bool = False


# -----------------------------------------------------
# Define Single Data File Gravity Map Procedure
# -----------------------------------------------------

@register("single_data_file_gravity_map")
class SingleDataFileGravityMapProcedure(Procedure):
    # Inherits from the base Procedure class (base.py):
    # __init__ (sets self.config, self.io_cfg, self.params)
    # validate() (checks input_dir exists / creates output_dir)

    def validate(self) -> None:
        # Run Validate Checks From Parent Class (Procedure)
        super().validate()

        # Parse Each Category, Using Default Values Defined Above If User Omitted It Entirely
        self.time = from_dict(TimeParams, self.params.get("time", {}), section="params.time")
        self.grid = from_dict(GridParams, self.params.get("grid", {}), section="params.grid")
        self.coefficients = from_dict(CoefficientParams, self.params.get("coefficients", {}), section="params.coefficients")
        self.export = from_dict(ExportParams, self.params.get("export", {}), section="params.export")

    def run(self) -> None:

        # -----------------------------------------------------
        # 1. Initialize / Load Parameters From Config
        # -----------------------------------------------------

        # Define Constants
        mu = 3.9860044150e+5
        Re = 6378.13630000
        r = Re

        # Define File Paths
        input_dir = Path(self.io_cfg["input_dir"])
        output_dir = Path(self.io_cfg["output_dir"])

        data_file = self.time.data_file

        # Retrieve Parameters From Dictionary
        lat_precis = self.grid.lat_precis
        lon_precis = self.grid.lon_precis

        lat_min, lat_max = self.grid.lat_range
        lon_min, lon_max = self.grid.lon_range

        include_c20 = self.coefficients.include_c20
        save_xlsx = self.export.save_xlsx

        # Output Logging: Display Parameters Being Used
        print("")
        logger.info("Chosen Data File: %s", data_file)
        print("")
        logger.info("Generating Gravity Map. Parameters:")
        logger.info("  Latitude Precision  ➜  %d Points", lat_precis)
        logger.info("  Longitude Precision ➜  %d Points", lon_precis)
        logger.info("  Latitude Range      ➜  %.2f° to %.2f°", lat_min, lat_max)
        logger.info("  Longitude Range     ➜  %.2f° to %.2f°", lon_min, lon_max)
        logger.info("  C20 Coefficient     ➜  %s", "Included" if include_c20 else "Excluded")
        logger.info("  Excel Output        ➜  %s", "Baseline Gravity Field.xlsx" if save_xlsx else "None")
        print("")

        
        # -----------------------------------------------------
        # 2. Load Stokes Coefficients (Clm, Slm)
        # -----------------------------------------------------

        # Read GRACE(-FO) Data
        data_year_arr, date_year_arr, data_lib, sorted_date_lst = stokes_coefficients(input_dir)

        # Recover Data Selected By User From Config (Year & Date)
        try:
            date_to_location = {
                date: (year_idx, month_idx)
                for year_idx, year_row in enumerate(date_year_arr)
                for month_idx, date in enumerate(year_row)
                if date != "empty"
            }

            # Extract Data Array
            data_array = data_year_arr[date_to_location[data_file]]

            # Extract Stokes Coefficients
            trimmed_data = data_array[2:, :, :-2]
            C, S = trimmed_data[:, :, 0], trimmed_data[:, :, 1]

        except (ValueError, IndexError):
            print("❌ Invalid year or date selection.")
            exit()

        
        # -----------------------------------------------------
        # 3. Define Coordinate Grid
        # -----------------------------------------------------

        # Define Colatitude (0 At North Pole, pi At South Pole)
        colat_range = ((np.pi / 2) - np.radians(lat_max), (np.pi / 2) - np.radians(lat_min))
        colat_array = np.linspace(colat_range[0], colat_range[1], lat_precis)

        # Define Longitude (0 To 2pi, Starting At Greenwich Meridian)
        colon_range = (np.radians(lon_min) + np.pi, np.radians(lon_max) + np.pi)
        colon_array = np.linspace(colon_range[0], colon_range[1], lon_precis)


        # -----------------------------------------------------
        # 4. Define Normalised Legendre Polynomials
        # -----------------------------------------------------

        # Degrees n (2 to 96) And Orders m (0 to 96)
        n_vals = np.arange(2, 97)[:, np.newaxis]    # (95, 1)
        m_vals = np.arange(0, 97)[np.newaxis, :]    # (1, 97)
            
        # Broadcast To (95, 97) Shape Automatically
        n = np.broadcast_to(n_vals, (95, 97))
        m = np.broadcast_to(m_vals, (95, 97))
            
        # Define Legendre Polynomials And Normalize
        valid_mask = m <= n
        delta_0_m = (m == 0).astype(np.float64)
        numer = (2 - delta_0_m) * ((2 * n) + 1) * factorial(n - m)
        denom = factorial(n + m)
        norm = np.zeros_like(n, dtype=np.float64)
        norm[valid_mask] = np.sqrt(numer[valid_mask] / denom[valid_mask])
        
        if not include_c20:
            norm[0, 0] = 0.0    # Remove J2/C20 if not wanted

        # Pre-compute Legendre Matrix: Shape (lat_precis, 95, 97) And Apply Normalization
        weighted_lpmv = np.zeros((lat_precis, 95, 97))
        for j, colat in enumerate(tqdm.tqdm(colat_array, desc="Pre-Computing Normalized Legendre Polynomials", leave=False)):
            l_vals = lpmv(m, n, np.cos(colat))
            weighted_lpmv[j] = np.nan_to_num(l_vals, nan=0.0) * norm

        # Output Progress Update
        logger.info("Normalized Legendre Polynomials -- Computed")

        # Pre-Compute Trigonometric Relations (Shape = (lon_precis, 97))
        m_range = np.arange(97)
        cos_m_phi = np.cos(m_range[np.newaxis, :] * colon_array[:, np.newaxis])
        sin_m_phi = np.sin(m_range[np.newaxis, :] * colon_array[:, np.newaxis])


        # -----------------------------------------------------
        # 5. Perform Calculations
        # -----------------------------------------------------
        
        # Initialise Data Lists
        earth_grid_pot = np.zeros((lat_precis, lon_precis))
        earth_grid_acc = np.zeros((lat_precis, lon_precis))
        
        # Pre-Run Sum To Save Memory
        n_plus_1 = n + 1

        # Run Over All Coordinates
        for j in tqdm.tqdm(range(lat_precis), desc="Processing Coordinates", leave=False):
            L_j = weighted_lpmv[j]
                
            # Weighted coefficients summed over degree n
            C_sum = np.sum(C * L_j, axis=0)      # Vector length 97
            S_sum = np.sum(S * L_j, axis=0)      # Vector length 97
            C_sum_a = np.sum(C * L_j * n_plus_1, axis=0)
            S_sum_a = np.sum(S * L_j * n_plus_1, axis=0)
        
            # Dot product for all longitudes at once
            pot_row = (cos_m_phi @ C_sum) + (sin_m_phi @ S_sum)
            acc_row = (cos_m_phi @ C_sum_a) + (sin_m_phi @ S_sum_a)
        
            earth_grid_pot[j, :] += (mu / Re) * pot_row + (mu / r)
            earth_grid_acc[j, :] += (mu / (Re * r)) * acc_row + (mu / (r**2))
            
        # Convert Acceleration Data From km/s2 To m/s2
        earth_grid_acc *= 1e3

        # Output Progress Update
        logger.info("Analysis Dates -- Processed")

        
        # -----------------------------------------------------
        # 6. Create Excel Output (If Required)
        # -----------------------------------------------------

        if save_xlsx:
            # Output Progress Update
            logger.info("Creating & Exporting Excel File...")

            # Formatting for Excel
            lat_array_deg = np.linspace(lat_max, lat_min, lat_precis).reshape(-1, 1)
            lon_array_deg = np.degrees(colon_array)
            
            def format_grid(data, unit):
                first_col = np.vstack([[unit], lat_array_deg.astype(str)])
                grid_body = np.vstack((lon_array_deg, data))
                return pd.DataFrame(np.hstack((first_col, grid_body)))
            
            df_pot = format_grid(earth_grid_pot, "km\u00B2/s\u00B2")
            df_acc = format_grid(earth_grid_acc, "m/s\u00B2")
            
            file_name = "Single Data File Gravity Field.xlsx"
            file_path = os.path.join(output_dir, file_name)
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                df_pot.to_excel(writer, sheet_name='Potential', index=False, header=False)
                df_acc.to_excel(writer, sheet_name='Acceleration', index=False, header=False)
            
            # Style formatting (OpenPyXL)
            wb = openpyxl.load_workbook(file_path)
            for name in ["Potential", "Acceleration"]:
                ws = wb[name]
                for cell in ws[1]: cell.font = openpyxl.styles.Font(bold=True)
                for row in ws.iter_rows(min_row=2, min_col=1, max_col=1):
                    for cell in row: cell.font = openpyxl.styles.Font(bold=True)
            wb.save(file_path)

            # Output Progress Update
            logger.info(f"Results Saved To Excel -- {file_name}")

        
        # -----------------------------------------------------
        # 7. Render & Export Equal Earth Gravity Map
        # -----------------------------------------------------

        # TODO Update date rendering
        
        # Output Progress Update
        logger.info("Rendering & Exporting Gravity Map...")

        # Define Gravity Map Title
        plot_title = "Single Data File Gravity -- " + data_file[0:2] + "/" + data_file[2:4] + "/" + data_file[4:8] + " to " + data_file[9:11] + "/" + data_file[11:13] + "/" + data_file[13:17]
        file_name = "Gravity Plot " + data_file + ".png"

        # Render & Export Equal Earth Gravity Map
        render_single_equal_earth(output_dir, file_name, plot_title, earth_grid_acc, lat_range=self.grid.lat_range, lon_range=self.grid.lon_range, lat_precis=lat_precis, lon_precis=lon_precis)

        # Output Progress Update
        logger.info(f"Gravity Map Saved -- {plot_title}")

