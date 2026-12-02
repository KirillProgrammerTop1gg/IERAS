# Independent Exoplanet Research and Analysis System (IERAS)

## Overview

**IERAS** is a research project for finding and studying exoplanets using open astronomical observations. Its goal is to combine reproducible data processing, astrophysical methods, and machine learning: from collecting observations to identifying candidates, estimating physical properties, and analyzing atmospheres when suitable spectra exist.

The project is developed in stages. This repository implements data collection, cataloging, and preliminary transit detection. Physical characterization and atmospheric models are planned.

## Goals

- Collect and cross-match objects and observations from multiple archives while recording data provenance.
- Search for transit signals and vet candidates for false positives.
- Estimate radii, masses, orbital parameters, and their uncertainties when the required measurements are available.
- Analyze atmospheric spectra and combine evidence from different observation types.

## Data and sources

The current stage handles star and planet catalogs, observation metadata, and Kepler and TESS FITS light curves. It integrates the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), [MAST](https://archive.stsci.edu/), [Gaia Archive](https://gea.esac.esa.int/archive/), [ESO Science Archive](https://archive.eso.org/), and [SIMBAD](https://simbad.cds.unistra.fr/). Archive availability is checked separately.

Future stages may use radial velocities, transmission spectra, thermal phase curves, and imaging. The available observations depend on the target and instrument.

## Current architecture

At this stage, `src/data_collection/` retrieves data and runs the pipeline, `src/utils/` checks FITS files, units, and paths, and `src/database/` uses SQLAlchemy ORM models and sessions to store metadata and provenance in SQLite. MAST observations are coordinate-verified before storage or product selection, and FITS mission IDs are checked before file registration. Raw files are saved under `data/raw/` with SHA-256 checksums; rejected files are kept under `data/raw/_rejected/`. Tests live in `tests/`, and archive settings are in `configs/archives.toml`.

```text
Open archives → collection and matching → FITS validation → SQLite + files + manifest
                                                        ↓
                       BLS transit search → preliminary candidates in SQLite
```

The current stack includes Python 3.11+, Astropy, Astroquery, Lightkurve, NumPy, SciPy, pandas, SQLAlchemy with SQLite, and pytest. PyTorch is installed separately for future models. Dependencies for the first stage are listed in `requirements.txt`.

The iterative BLS search lives in `src/transit_search/`. The standalone `ieras_transit_search.py` entry point also supports the original cache workflow and synthetic runs.

## Quick start

For a new checkout, create a Python 3.13 environment with `uv`, install dependencies from `requirements.txt`, and copy `.env.example` to `.env` if local settings are needed. This project's `pyproject.toml` configures tools but does not list runtime dependencies, so `uv sync` alone does not install the scientific stack.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./.venv/bin/python -m src.database.maintenance init
./.venv/bin/python -m pytest
./.venv/bin/python -m src.data_collection.access_check
./.venv/bin/python -m src.data_collection.pipeline --host TOI-700 --mission TESS
```

The last two commands contact external archives. The [stage 1 data foundation report](reports/stage-1-data-foundation.md) covers Windows setup, the database, and current limitations. Run live archive tests separately with `python -m pytest -m network`.

## Transit search

Search for transit candidates around a host star using Kepler or TESS light curves.
Use `--ingest` to collect and register FITS through the archive pipeline, or omit it to
use registered files offline. For Kepler, ingestion selects long-cadence products
and defaults to a limit of 18 files. Offline searches use registered long-cadence
products when available. The search logs the baseline and period range. By
default the upper period bound is the baseline divided by the minimum number of
observed transits (three). The coarse BLS scan spaces frequencies according to the
transit timing drift across the baseline. Promising peaks are refined with a
denser grid on the original cadences before candidate vetting. The CLI defaults
to up to four workers. Use `--jobs 1` for a serial run.

```bash
python -m src.transit_search --host Kepler-69 --mission Kepler --ingest
python -m src.transit_search --host Kepler-69 --mission Kepler
```

From Python:

```python
from src.transit_search.service import search_transits

result = search_transits("Kepler-69", mission="Kepler")
for candidate in result.accepted:
    print(candidate.candidate_id, candidate.fitted_period_days or candidate.period_days)
```

The search verifies input hashes, uses PDCSAP flux by default, keeps cadences with
zero quality flags, and reads the BJD TDB time reference from FITS. Use
`--flux-column SAP_FLUX` to choose SAP photometry. Each successful invocation
records a separate run in `transit_search_runs`, including file IDs, paths, SHA-256
hashes, and search settings. The `transit_candidates` table stores vetted peaks,
their preliminary statuses and metrics, and joint-fit values when available.
Periods and durations are in days, epochs in BJD TDB, and depths in ppm.
Accepted signals require independent vetting before they can be considered confirmed
planets.

## Notebook workflow

Install a Jupyter kernel into the project environment and launch Jupyter from the repository root:

```bash
./.venv/bin/python -m ipykernel install --prefix .venv --name ieras --display-name IERAS
./.venv/bin/python -m jupyter lab
```

Select the **IERAS** kernel and check `sys.executable` in the first cell; it should point to this project's `.venv/bin/python`. Start with [FITS, units, and time](notebooks/01_fits_units_time.ipynb) or [database exploration](notebooks/02_database_exploration.ipynb). The latter uses `src.database.db.connect` and SQLAlchemy models to read the SQLite catalog. Keep reusable processing in `src/` and tests in `tests/`; use notebooks for exploration and plots. The database holds metadata and paths, while downloaded FITS files stay in `data/raw/`.

## Roadmap

1. **Data foundation:** collect, validate, and catalog observations; expand reproducible datasets.
2. **Candidate detection:** search for transits, classify signals, and evaluate results on independent star systems.
3. **Physical characterization:** add radial velocities and estimate parameters and uncertainties.
4. **Atmospheres and multimodal analysis:** process suitable spectra and jointly interpret available observations.
5. **Scientific validation:** test on independent data, compare with published results, and release a reproducible catalog.

**Status:** research and development. The ingestion pipeline and preliminary transit search support Kepler and TESS light curves.

## Language and contributions

Contributors may discuss the project in Ukrainian, Russian, or English. Repository content—including documentation, code comments, user-facing messages, tests, notebooks, issues, and pull requests—should be written in English. See [AGENTS.md](AGENTS.md) for contributor guidelines.
