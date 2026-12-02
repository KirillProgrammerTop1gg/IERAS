"""Standalone BLS prototype CLI retained for synthetic and legacy cache workflows."""

import argparse
import logging
import os

import numpy as np
import pandas as pd

from src.transit_search import bls
from src.transit_search.bls import Config, log, make_synthetic, run_search


def __getattr__(name):
    return getattr(bls, name)


def load_segments(cfg):
    """List quarter/sector segments with time, flux, and errors."""
    import lightkurve as lk

    cache = os.path.join(cfg.out_dir, f"{cfg.target.replace(' ', '_')}_raw.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        segs = [
            dict(time=z[f"t{i}"], flux=z[f"f{i}"], err=z[f"e{i}"], id=i) for i in range(int(z["n"]))
        ]
        log.info("Loaded cached data from %s (%d segments)", cache, len(segs))
        return segs

    kw = dict(mission=cfg.mission, author=cfg.author)
    if cfg.cadence:
        kw["cadence"] = cfg.cadence
    sr = lk.search_lightcurve(cfg.target, **kw)
    if len(sr) == 0:
        raise RuntimeError(f"No data found for {cfg.target}")
    log.info("\n%s", sr)

    try:
        coll = sr.download_all(flux_column=cfg.flux_column, quality_bitmask="default")
    except Exception as ex:  # the column may have a different name
        log.warning("flux_column=%s unavailable (%s); using the default", cfg.flux_column, ex)
        coll = sr.download_all(quality_bitmask="default")
    if coll is None or len(coll) == 0:
        raise RuntimeError("Could not download data")

    segs = []
    for i, lc in enumerate(coll):
        try:
            t = np.asarray(lc.time.value, float)
            f = np.asarray(lc.flux.value, float)
            e = np.asarray(lc.flux_err.value, float)
            ok = np.isfinite(t) & np.isfinite(f)
            t, f, e = t[ok], f[ok], e[ok]
            med = np.median(f)
            if len(t) < 100 or not np.isfinite(med) or med <= 0:
                log.warning("Skipped segment %d (insufficient data)", i)
                continue
            segs.append(dict(time=t, flux=f / med, err=e / med, id=i))
        except Exception as ex:
            log.warning("Skipped segment %d: %s", i, ex)
    if not segs:
        raise RuntimeError("No usable segments")

    os.makedirs(cfg.out_dir, exist_ok=True)
    arrs = {"n": len(segs)}
    for i, s in enumerate(segs):
        arrs.update({f"t{i}": s["time"], f"f{i}": s["flux"], f"e{i}": s["err"]})
    np.savez_compressed(cache, **arrs)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=Config.target)
    ap.add_argument("--mission", default=Config.mission)
    ap.add_argument("--author", default=Config.author)
    ap.add_argument("--cadence", default=Config.cadence)
    ap.add_argument("--jobs", type=int, default=Config().n_jobs)
    ap.add_argument("--out", default=Config.out_dir)
    ap.add_argument(
        "--calibrate", type=int, default=0, help="number of block permutations for thresholds"
    )
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = Config(
        target=a.target,
        mission=a.mission,
        author=a.author,
        cadence=a.cadence or None,
        n_jobs=a.jobs,
        out_dir=a.out,
        calibrate_n=a.calibrate,
        plots=not a.no_plots,
    )

    if a.selftest:
        segs, truth = make_synthetic()
        log.info("True periods: %s", [p[0] for p in truth])
    else:
        segs = load_segments(cfg)

    planets, table, status, (t, f, dy) = run_search(segs, cfg)

    log.info("\n" + "=" * 60 + "\nRESULT: %s\n" + "=" * 60, status)
    if len(table):
        table.to_csv(os.path.join(cfg.out_dir, "all_candidates.csv"), index=False)
        pd.set_option("display.width", 200)
        log.info("\n%s", table.drop(columns=["warnings"]).to_string(index=False))
    if planets:
        pd.DataFrame(planets).to_csv(os.path.join(cfg.out_dir, "planets.csv"), index=False)
    log.info(
        "Accepted planets: %d. Residual noise %.0f ppm (expected white ~%.0f ppm)",
        len(planets),
        np.std(f) * 1e6,
        np.median(dy) * 1e6,
    )


if __name__ == "__main__":
    main()
