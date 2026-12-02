"""Command-line entry point for catalog-backed transit detection."""

import argparse
import logging

from src.data_collection.pipeline import PipelineError
from src.database.repository import IdentityConflictError, RawFileChangedError
from src.transit_search.bls import Config
from src.transit_search.service import search_transits
from src.utils.config import load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search registered FITS light curves for transits."
    )
    parser.add_argument("--host", required=True, help="host star name in the catalog")
    parser.add_argument("--mission", help="mission (defaults to project settings)")
    parser.add_argument("--ingest", action="store_true", help="collect FITS through the pipeline")
    parser.add_argument("--max-products", type=int, help="file limit for ingestion")
    parser.add_argument("--min-period", type=float, default=Config.min_period, help="days")
    parser.add_argument("--max-period", type=float, help="days")
    parser.add_argument("--max-candidates", type=int, default=Config.max_planets)
    parser.add_argument("--jobs", type=int, default=Config.n_jobs)
    parser.add_argument("--flux-column", default=Config.flux_column)
    parser.add_argument("--root", help="project root (defaults to repository directory)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = search_transits(
            args.host,
            mission=args.mission,
            ingest=args.ingest,
            max_products=args.max_products,
            config=Config(
                min_period=args.min_period,
                max_period=args.max_period,
                max_planets=args.max_candidates,
                n_jobs=args.jobs,
                flux_column=args.flux_column,
                plots=False,
            ),
            settings=load_settings(root=args.root),
        )
    except (OSError, ValueError, PipelineError, IdentityConflictError, RawFileChangedError) as exc:
        logging.error("Transit search stopped: %s", exc)
        return 1

    print(f"Search run {result.run_id} for {args.host}: {result.outcome}")
    print(f"Saved {len(result.candidates)} vetted signals, {len(result.accepted)} accepted.")
    for candidate in result.accepted:
        period = candidate.fitted_period_days or candidate.period_days
        print(f"  Candidate {candidate.candidate_id}: period {period:.6f} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
