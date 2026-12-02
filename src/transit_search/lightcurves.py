"""Read registered Kepler and TESS light curves for BLS."""

from pathlib import Path

import numpy as np
from astropy import units
from astropy.io import fits

from src.utils.fits_utils import find_lightcurve_hdu, read_time_reference

TIME_ORIGIN_JD = 2450000.0


def load_segment(path: Path, file_id: int, flux_column: str) -> dict:
    """Read a sorted segment with time in days relative to a common BJD TDB origin."""
    with fits.open(path, memmap=False) as hdus:
        index = find_lightcurve_hdu(hdus)
        if index is None:
            raise ValueError(f"{path.name}: no FITS light-curve table.")
        hdu = hdus[index]
        header = hdus[0].header.copy()
        header.update(hdu.header)
        reference = read_time_reference(header)
        epoch = reference.reference_jd
        if (
            epoch is None
            or not np.isfinite(epoch)
            or (reference.timesys or "").upper() != "TDB"
            or (reference.timeref or "").upper() in {"LOCAL", "GEOCENTRIC", "TOPOCENTRIC"}
            or reference.bjdrefi is None
        ):
            raise ValueError(f"{path.name}: a BJD reference epoch and TIMESYS=TDB are required.")
        day_factor = units.Unit(reference.timeunit or "d").to(units.day)
        columns = {name.upper(): name for name in hdu.columns.names}
        flux_name = flux_column.upper()
        error_name = f"{flux_name}_ERR"
        required = {"TIME", flux_name, error_name}
        if missing := required - columns.keys():
            raise ValueError(f"{path.name}: missing FITS columns {', '.join(sorted(missing))}.")
        time = np.asarray(hdu.data[columns["TIME"]], dtype=float)
        time = (epoch - TIME_ORIGIN_JD) + (time + (reference.timezero or 0.0)) * day_factor
        flux = np.asarray(hdu.data[columns[flux_name]], dtype=float)
        error = np.asarray(hdu.data[columns[error_name]], dtype=float)
        keep = np.isfinite(time) & np.isfinite(flux)
        quality_column = columns.get("SAP_QUALITY") or columns.get("QUALITY")
        if quality_column:
            keep &= hdu.data[quality_column] == 0

    time, unique = np.unique(time[keep], return_index=True)
    flux, error = flux[keep][unique], error[keep][unique]
    median = np.median(flux) if len(flux) else np.nan
    if len(time) < 2 or not np.isfinite(median) or median <= 0:
        raise ValueError(f"{path.name}: insufficient usable photometry.")
    return {"time": time, "flux": flux / median, "err": error / median, "id": file_id}
