"""Database maintenance commands.

python -m src.database.maintenance init      # create the database and tables
python -m src.database.maintenance manifest  # write data/metadata/manifest_files.csv
python -m src.database.maintenance verify    # recompute SHA-256 and compare with the database
python -m src.database.maintenance revalidate # inspect registered FITS files again
python -m src.database.maintenance counts    # count rows in each table
python -m src.database.maintenance repair-mast --host TOI-700 --mission TESS
"""

from __future__ import annotations

import argparse
import json
import sys

from sqlalchemy import select

from src.database.db import connect, init_db
from src.database.manifest import export_manifest, verify_files
from src.database.repository import table_counts
from src.database.schema import FileRecord, Observation
from src.utils.config import load_settings
from src.utils.fits_utils import inspect_lightcurve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IERAS metadata database maintenance")
    parser.add_argument(
        "command", choices=["init", "manifest", "verify", "revalidate", "counts", "repair-mast"]
    )
    parser.add_argument(
        "--root", default=None, help="project root (defaults to the repository directory)"
    )
    parser.add_argument("--host", help="catalog hostname for MAST link repair")
    parser.add_argument("--mission", help="mission for MAST link repair")
    args = parser.parse_args(argv)

    settings = load_settings(root=args.root)
    paths = settings.paths
    paths.ensure_dirs()

    if args.command == "init":
        init_db(paths.db_path)
        print(f"Database ready: {paths.db_path}")
        return 0

    if args.command == "counts":
        init_db(paths.db_path)
        with connect(paths.db_path) as session:
            for table, count in table_counts(session).items():
                print(f"{table:24s} {count}")
        return 0

    if args.command == "manifest":
        init_db(paths.db_path)
        with connect(paths.db_path) as session:
            n = export_manifest(session, paths.manifest_path)
        print(f"Manifest: {paths.manifest_path} ({n} files)")
        return 0

    if args.command == "verify":
        init_db(paths.db_path)
        with connect(paths.db_path) as session:
            checks = verify_files(session, paths)
        bad = [c for c in checks if c.status != "ok"]
        for c in checks:
            print(f"{c.status:9s} {c.file_path}")
        print(f"Checked: {len(checks)}, with issues: {len(bad)}")
        return 1 if bad else 0

    if args.command == "revalidate":
        from src.data_collection.pipeline import MISSION_ID_CATALOG, _mission_number

        init_db(paths.db_path)
        issues = 0
        with connect(paths.db_path) as session:
            checks = {check.file_path: check for check in verify_files(session, paths)}
            rows = session.execute(
                select(FileRecord, Observation).join(
                    Observation, Observation.observation_id == FileRecord.observation_id
                )
            ).all()
            for record, observation in rows:
                file_check = checks[record.file_path]
                if file_check.status != "ok":
                    print(f"{file_check.status:9s} {record.file_path}: checksum check failed")
                    issues += 1
                    continue
                if record.file_format and record.file_format.lower() != "fits":
                    continue
                path = paths.absolute(record.file_path)
                try:
                    result = inspect_lightcurve(path)
                except (OSError, ValueError) as exc:
                    print(f"error     {record.file_path}: {exc}")
                    issues += 1
                    continue
                catalog = MISSION_ID_CATALOG.get(observation.mission.upper())
                expected = _mission_number(observation.target_name, catalog)
                actual = _mission_number(result.target_id, catalog)
                if catalog is None or expected is None or actual != expected:
                    print(f"error     {record.file_path}: FITS ID does not match observation")
                    issues += 1
                    continue
                record.validation_status = result.status
                notes = [*result.errors, *result.warnings]
                record.validation_notes = "; ".join(notes) if notes else None
                report = paths.fits_reports / f"{path.stem}.json"
                report.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
                print(f"{result.status:9s} {record.file_path}")
            export_manifest(session, paths.manifest_path)
        print(f"Checked: {len(rows)}, with issues: {issues}")
        return 1 if issues else 0

    if args.command == "repair-mast":
        if not args.host:
            parser.error("--host is required for repair-mast")
        from src.data_collection.pipeline import repair_stored_mast_links

        repair = repair_stored_mast_links(
            paths, args.host, args.mission or settings.default_mission
        )
        print(
            f"Verified {repair.mission} ID {repair.verified_id}; removed "
            f"{repair.removed_observations} observations and {repair.removed_files} file links."
        )
        for path in repair.quarantined_files:
            print(f"Quarantined: {path}")
        print(f"Manifest rows: {repair.manifest_rows}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
