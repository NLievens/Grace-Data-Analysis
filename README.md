# grace-analysis

GRACE/GRACE-FO gravity data analysis toolkit. Each analysis procedure
(gravity map, equivalent water height, ...) is driven by a `.toml` config
file and run through a single entry point.

> **Note:** This repository is an independent rework of a data-processing pipeline
> originally developed with a 10-member team for a TU Delft research project on
> ice mass change assessment in Greenland. This version has been individually
> refactored and extended after the original project concluded.

## Overview

The toolkit reads raw/parsed GRACE and GRACE-FO Level 2 spherical harmonic
coefficient data (2002 – Aug 2025) and drives it through pluggable
procedures, including:

- **gravity_map** — converts spherical harmonic coefficients into gravity
  values and renders single-date, double-date (comparative), and baseline
  heatmaps of Earth's gravity field.
- **ewh** — applies signal filtering and weighted least-squares regression
  to estimate equivalent water height (EWH) / mass change over
  user-defined regions and time ranges.

## Example Output

**Baseline gravity field:**
![Baseline gravity field heatmap](assets/Gravity Plot Baseline.png)

**Equivalent water height / mass change (Greenland):**
![EWH mass change plot](assets/ewh_greenland.png)

## Quickstart

```bash
git clone https://github.com/NLievens/Grace-Data-Analysis.git
cd Grace-Data-Analysis
pip install -r requirements.txt
```

### Get the data

Raw and parsed GRACE/GRACE-FO datasets are not tracked in this repository (too large for git).
Download them from the **[Releases page](https://github.com/NLievens/Grace-Data-Analysis/releases)**
<!-- TODO: create the release, upload zipped data/ subfolders as release assets,
     and update this link to point at the specific release tag if desired. -->
and extract into the `data/` folder.

### Usage

```bash
python main.py --config configs/gravity_maps/baseline.toml
```

## Layout

```
grace-analysis/
├── main.py                        # single CLI entry point, never edited to add a procedure
├── configs/                       # one .toml per run/procedure
│   ├── gravity_maps
│   │   ├── baseline.toml
│   │   ├── single_date.toml
│   │   └── double_date.toml
│   └── ewh
│       ├── TO BE IMPLEMENTED
│       └── TO BE IMPLEMENTED
├── src/grace_toolkit/
│   ├── config_utils.py            # TOML processing functions
│   ├── registry.py                # name -> Procedure class lookup
│   └── procedures/
│       ├── base.py                # abstract Procedure class
│       ├── data_reader.py         # functions to read GRACE(-FO), geocentric, SLR, and GIA data
│       ├── render.py              # rendering functions for plots
│       ├── gravity_maps
│       │   ├── baseline.py
│       │   ├── single_date.py
│       │   └── double_date.py
│       └── ewh.py
│           ├── TO BE IMPLEMENTED
│           └── TO BE IMPLEMENTED
├── data/                          # input data (gitignored)
└── output/                        # generated results (gitignored)
```

## Config format

Every config has two required sections plus a free-form `[params]` block
owned by the procedure itself:

```toml
[procedure]
name = "baseline_gravity_map"              # selects which procedure class runs

[run]
log_level = "INFO"

[io]
input_dir = "data/..."
output_dir = "output/..."

# -----------------------------------------------------
# Define Parameters
# -----------------------------------------------------

[params.some_category]
# grouped settings — parsed into a dataclass, see below
```

### Categorized params

Within `[params]`, related settings are grouped into nested tables —
`[params.grid]`, `[params.coefficients]`, `[params.export]`, etc. Each
category maps to a small `@dataclass` in the procedure's module, built via
`grace_toolkit.config_utils.from_dict()`. This means:

- unknown keys (typos) raise a clear error at `validate()` time instead of
  being silently ignored,
- required vs. optional fields are explicit (fields without a default are
  required),
- procedure code gets typed attributes (`self.grid.resolution_deg`) instead
  of `self.params["grid"]["resolution_deg"]`.

Example from `baseline.py`:

```python
@dataclass
class GridParams:
    lat_precis: int = 30
    lon_precis: int = 60
    lat_range: list = field(default_factory=lambda: [-90.0, 90.0])
    lon_range: list = field(default_factory=lambda: [-180.0, 180.0])

# in validate():
self.grid = from_dict(GridParams, self.params.get("grid", {}), section="params.grid")
```

## Adding a new procedure

1. Create `src/grace_toolkit/procedures/my_procedure.py`:

   ```python
   from grace_toolkit.procedures.base import Procedure
   from grace_toolkit.registry import register

   @register("my_procedure")
   class MyProcedure(Procedure):
       def validate(self):
           super().validate()
           # check self.params has what you need

       def run(self):
           # do the work, using self.io_cfg and self.params
   ```

2. Import it in `registry.py` (one line, alongside the others).
3. Add `configs/my_procedure.toml` with `[procedure] name = "my_procedure"`.

`main.py` requires no changes.

## Requirements

- Python >= 3.11 (for `tomllib`)
- numpy, scipy, pandas, cartopy, openpyxl, geopandas, matplotlib

Install via:
```bash
pip install -r requirements.txt
```

## Acknowledgments

Original project team: TU Delft research project, "Ice Mass Change Assessment
in Greenland from NASA GRACE(-FO) Observations" (2025), 10-member team.
This repository reflects an individually reworked version of the codebase.

## License

MIT — see [LICENSE](LICENSE).
