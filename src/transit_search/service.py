"""Run transit detection against the local observation catalog."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from sqlalchemy import func, select

from src.data_collection.pipeline import run_stage1
from src.database.db import connect, init_db, utc_now
from src.database.schema import FileRecord, Observation, Star, TransitCandidate, TransitSearchRun
from src.transit_search.bls import Config, run_search
from src.transit_search.lightcurves import TIME_ORIGIN_JD, load_segment
from src.utils.config import Settings, load_settings
from src.utils.hashing import sha256_file


@dataclass(frozen=True)
class TransitSearchResult:
    run_id: int
    star_id: int
    mission: str
    outcome: str
    candidates: tuple[TransitCandidate, ...]

    @property
    def accepted(self) -> tuple[TransitCandidate, ...]:
        return tuple(candidate for candidate in self.candidates if candidate.status == "accepted")


def search_transits(
    host: str,
    *,
    mission: str | None = None,
    ingest: bool = False,
    max_products: int | None = None,
    config: Config | None = None,
    settings: Settings | None = None,
) -> TransitSearchResult:
    """Search registered light curves, optionally collecting the inputs through stage 1."""
    settings = settings or load_settings()
    mission = mission or settings.default_mission
    cfg = replace(config or Config(plots=False), target=host, mission=mission)
    if cfg.n_jobs < 1 or cfg.max_planets < 1:
        raise ValueError("Search jobs and maximum candidates must both be positive.")
    if (
        not cfg.durations
        or not all(np.isfinite(d) and 0 < d < cfg.min_period for d in cfg.durations)
        or not np.isfinite(cfg.min_period)
        or (
            cfg.max_period is not None
            and (not np.isfinite(cfg.max_period) or cfg.max_period <= cfg.min_period)
        )
    ):
        raise ValueError("Search bounds must satisfy 0 < durations < min period < max period.")
    if max_products is not None and (not ingest or max_products < 1):
        raise ValueError("A positive max_products requires ingest=True.")

    started_at = utc_now()
    db_path = settings.paths.db_path
    collected = None
    if ingest:
        ingest_settings = settings
        if mission.casefold() == "kepler":
            ingest_settings = replace(settings, lightcurve_subgroups=("LLC",))
            if max_products is None:
                max_products = max(settings.max_products_per_target, 18)
        collected = run_stage1(
            host, mission=mission, max_products=max_products, settings=ingest_settings
        )
        if not collected.ok:
            details = ", ".join(collected.errors) or "no validated FITS files were registered"
            raise ValueError(f"Ingestion failed for {host}: {details}")
    if not db_path.is_file():
        raise ValueError("No local observation database. Run ingestion or enable ingest.")
    init_db(db_path)

    with connect(db_path) as session:
        if collected is None:
            stars = session.scalars(select(Star.star_id).where(Star.name == host)).all()
            if len(stars) != 1:
                reason = "not found" if not stars else "ambiguous"
                raise ValueError(f"Host {host!r} is {reason} in the local catalog.")
            star_id = stars[0]
        else:
            star_id = collected.star_id

        query = (
            select(FileRecord)
            .join(Observation)
            .where(
                Observation.star_id == star_id,
                func.lower(Observation.mission) == mission.lower(),
                FileRecord.file_format == "fits",
                FileRecord.validation_status.in_(("ok", "warning")),
            )
            .order_by(FileRecord.file_id)
        )
        if collected is not None:
            query = query.where(
                FileRecord.file_path.in_([file["file_path"] for file in collected.files])
            )
        files = session.scalars(query).all()

    if not files:
        raise ValueError(f"No validated {mission} FITS light curves are registered for {host}.")

    if mission.casefold() == "kepler":
        long_cadence = [file for file in files if (file.product_subgroup or "").upper() == "LLC"]
        if long_cadence:
            files = long_cadence

    segments = []
    inputs = []
    seen_times = np.empty(0)
    for file in files:
        path = settings.paths.absolute(file.file_path)
        if not path.is_file() or sha256_file(path) != file.sha256:
            raise ValueError(f"Registered FITS is missing or has changed: {file.file_path}")
        segment = load_segment(path, file.file_id, cfg.flux_column)
        keep = ~np.isin(segment["time"], seen_times, assume_unique=True)
        if keep.sum() < 2:
            continue
        for column in ("time", "flux", "err"):
            segment[column] = segment[column][keep]
        seen_times = np.union1d(seen_times, segment["time"])
        segments.append(segment)
        inputs.append({"file_id": file.file_id, "path": file.file_path, "sha256": file.sha256})

    fitted, vetted, outcome, _ = run_search(segments, cfg)
    accepted = iter(fitted)
    with connect(db_path) as session:
        run = TransitSearchRun(
            star_id=star_id,
            mission=mission,
            started_at=started_at,
            completed_at=utc_now(),
            algorithm="iterative-bls-v3",
            config=asdict(cfg),
            input_files=inputs,
            outcome=outcome,
        )
        session.add(run)
        session.flush()
        candidates = []
        for row in vetted.itertuples(index=False):
            fit = next(accepted) if row.status == "accepted" else {}
            candidate = TransitCandidate(
                run_id=run.run_id,
                iteration=row.iteration,
                status=row.status,
                period_days=row.period,
                epoch_bjd_tdb=row.t0 + TIME_ORIGIN_JD,
                duration_days=row.duration,
                depth_ppm=row.depth_ppm,
                snr=row.snr,
                corrected_snr=row.snr_corr if np.isfinite(row.snr_corr) else None,
                sde=row.sde,
                transit_count=row.n_transits,
                reasons=row.reasons,
                warnings=row.warnings,
            )
            if "period_fit" in fit:
                candidate.fitted_period_days = fit["period_fit"]
                candidate.fitted_epoch_bjd_tdb = fit["t0_fit"] + TIME_ORIGIN_JD
                candidate.fitted_duration_days = fit["duration_fit"]
                candidate.fitted_depth_ppm = fit["depth_fit"] * 1e6
            candidates.append(candidate)
        session.add_all(candidates)
        session.flush()
        return TransitSearchResult(run.run_id, star_id, mission, outcome, tuple(candidates))
