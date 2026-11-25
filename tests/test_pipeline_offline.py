"""Stage 1 end-to-end pipeline tests using fake archive clients.

NASA, MAST, SIMBAD, and ESO are replaced with local data from tests/fakes.py.
Live archive checks are in tests/network/ (run: pytest -m network).
"""

import os
import stat

import pytest
from astropy.table import Table, vstack
from sqlalchemy import select

from src.data_collection import pipeline as pl
from src.database import repository as repo
from src.database.db import connect
from src.database.maintenance import main as maintenance_main
from src.database.manifest import verify_files
from src.database.schema import ExternalId, FileRecord, Observation, ParameterMeasurement, Planet
from src.utils.hashing import sha256_file
from tests.fakes import LC_NAME, TIC_ID, make_clients, make_tess_like_lc


def _run(settings, clients, **kwargs):
    return pl.run_stage1(
        "TOI-700",
        settings=settings,
        clients=clients,
        planet_limit=20,
        max_products=1,
        **kwargs,
    )


def _counts(settings):
    with connect(settings.paths.db_path) as session:
        return repo.table_counts(session)


def test_full_run_satisfies_acceptance_criteria(settings, lc_fixture):
    result = _run(settings, make_clients(lc_fixture), with_simbad=True, with_eso=True)

    # The NASA star is found and MAST observations are stored.
    assert result.star_id is not None
    assert result.n_planets == 1
    assert len(result.observation_ids) == 2

    # The FITS product is downloaded to the target directory.
    assert len(result.files) == 1
    file_info = result.files[0]
    assert file_info["status"] == "downloaded"
    assert file_info["product_filename"] == LC_NAME

    # HDUs, time, flux, errors, and quality flags are validated.
    assert file_info["validation"] == "ok"
    assert file_info["n_cadences"] == 2000
    assert file_info["time_start_jd"] > 2456000

    # The recorded SHA-256 matches the file.
    raw = settings.paths.absolute(file_info["file_path"])
    assert file_info["sha256"] == sha256_file(raw)
    assert file_info["file_path"] == f"data/raw/TESS/TOI-700/{LC_NAME}"

    # Metadata is stored in SQLite.
    counts = _counts(settings)
    assert counts["stars"] >= 2  # TOI-700 and HD 209458 from the sample
    assert counts["planets"] == 2
    assert counts["observations"] == 4  # 2 MAST + 2 ESO
    assert counts["files"] == 1
    assert result.ok, result.errors


def test_identifiers_linked_with_method_and_confidence(settings, lc_fixture):
    _run(settings, make_clients(lc_fixture), with_simbad=True)
    with connect(settings.paths.db_path) as session:
        rows = session.scalars(
            select(ExternalId)
            .where(ExternalId.catalog_name.in_(["TIC", "Gaia DR3", "HD"]))
            .order_by(ExternalId.catalog_name)
        ).all()
    methods = {(r.catalog_name, r.match_method, r.match_confidence) for r in rows}
    assert ("TIC", "mast_target", "high") in methods
    assert ("Gaia DR3", "simbad", "high") in methods
    assert ("HD", "simbad", "high") in methods


def test_planet_measurements_keep_provenance_and_positive_errors(settings, lc_fixture):
    _run(settings, make_clients(lc_fixture))
    with connect(settings.paths.db_path) as session:
        row = session.scalar(
            select(ParameterMeasurement)
            .join(
                Planet,
                (ParameterMeasurement.entity_type == "planet")
                & (ParameterMeasurement.entity_id == Planet.planet_id),
            )
            .where(
                Planet.planet_name == "TOI-700 d", ParameterMeasurement.parameter_name == "pl_rade"
            )
        )
        period = session.scalar(
            select(ParameterMeasurement).where(
                ParameterMeasurement.entity_type == "planet",
                ParameterMeasurement.entity_id == row.entity_id,
                ParameterMeasurement.parameter_name == "pl_orbper",
            )
        )
        star_id = session.get(Planet, row.entity_id).star_id
        temperature = session.scalar(
            select(ParameterMeasurement).where(
                ParameterMeasurement.entity_type == "star",
                ParameterMeasurement.entity_id == star_id,
                ParameterMeasurement.parameter_name == "st_teff",
            )
        )
    assert row.value == pytest.approx(1.19)
    assert row.unit == "R_earth"
    assert row.error_plus == pytest.approx(0.1)
    assert row.error_minus == pytest.approx(
        0.09
    )  # archive value -0.09 is stored as an absolute magnitude
    assert row.source_archive == "NASA Exoplanet Archive"
    assert row.source_table == "pscomppars"
    assert row.reference == "Gilbert et al. 2020"
    assert period.reference == "Orbital period source"
    assert temperature.reference == "Stellar temperature source"


def test_planet_status_is_recorded_not_assumed_for_candidates(settings, lc_fixture):
    _run(settings, make_clients(lc_fixture))
    with connect(settings.paths.db_path) as session:
        row = session.scalar(select(Planet))
    assert row.status == "CONFIRMED"
    assert "pscomppars" in row.status_source


def test_rerun_creates_no_duplicates_and_keeps_raw_file(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    first = _run(settings, clients, with_simbad=True, with_eso=True)
    counts_1 = _counts(settings)
    raw = settings.paths.absolute(first.files[0]["file_path"])
    sha_1 = sha256_file(raw)

    second = _run(settings, clients, with_simbad=True, with_eso=True)
    counts_2 = _counts(settings)

    assert counts_1 == counts_2, "a repeated run must not add rows"
    assert second.files[0]["status"] == "reused"  # file was not downloaded again
    assert sha256_file(raw) == sha_1
    assert second.ok


def test_rerun_writes_new_snapshot_without_overwriting_old(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    _run(settings, clients)
    _run(settings, clients)
    snapshots = sorted(settings.paths.snapshots.glob("pscomppars_*.csv"))
    assert len(snapshots) == 2
    assert snapshots[0] != snapshots[1]


def test_raw_file_is_read_only_after_download(settings, lc_fixture):
    result = _run(settings, make_clients(lc_fixture))
    raw = settings.paths.absolute(result.files[0]["file_path"])
    mode = stat.S_IMODE(os.stat(raw).st_mode)
    assert mode & stat.S_IWUSR == 0, "raw files must be read-only"


def test_changed_raw_file_stops_the_run(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    first = _run(settings, clients)
    raw = settings.paths.absolute(first.files[0]["file_path"])

    # Simulate corruption by changing a file on disk.
    os.chmod(raw, 0o644)
    make_tess_like_lc(raw, seed=7, n=1500)

    with pytest.raises(repo.RawFileChangedError):
        _run(settings, clients)


def test_deleted_raw_file_is_redownloaded(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    first = _run(settings, clients)
    raw = settings.paths.absolute(first.files[0]["file_path"])
    os.chmod(raw, 0o644)
    raw.unlink()

    second = _run(settings, clients)
    assert second.files[0]["status"] == "downloaded"
    assert second.files[0]["sha256"] == first.files[0]["sha256"]
    assert _counts(settings)["files"] == 1


def test_unknown_host_stops_with_clear_message(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    with pytest.raises(pl.NoDataError, match="hostname"):
        pl.run_stage1(
            "NO SUCH STAR", settings=settings, clients=clients, planet_limit=5, max_products=1
        )


def test_download_failure_is_reported_not_registered(settings, lc_fixture):
    clients = make_clients(lc_fixture, download_status="ERROR")
    result = _run(settings, clients)
    assert not result.ok
    assert any("failed" in e for e in result.errors)
    assert _counts(settings)["files"] == 0


def test_mismatched_coordinates_stop_before_registration(settings, lc_fixture):
    clients = make_clients(lc_fixture, mast_ra=10.0, mast_dec=10.0)
    with pytest.raises(pl.NoDataError, match="coordinate-verified TIC"):
        _run(settings, clients)
    assert _counts(settings)["observations"] == 0
    assert _counts(settings)["files"] == 0


@pytest.mark.parametrize(
    ("target", "catalog", "expected"),
    [
        ("kplr009002278", "KIC", "9002278"),
        ("KPLR009002278", "KIC", "9002278"),
        ("KIC 009002278", "KIC", "9002278"),
        ("9002278", "KIC", "9002278"),
        ("kplr009002278", "TIC", None),
        ("TIC 9002278", "KIC", None),
        ("Kepler-62", "KIC", None),
    ],
)
def test_mission_number_normalizes_mast_kepler_names(target, catalog, expected):
    assert pl._mission_number(target, catalog) == expected


def test_kepler_prefixed_targets_are_verified_before_registration(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    result = pl.Stage1Result(host="TOI-700", mission="Kepler")
    pl.init_db(settings.paths.db_path)
    pl._step_nasa(clients, settings, "TOI-700", 20, result)
    original_search = clients.search_mast

    def kepler_search(target, mission):
        table = original_search(target, mission)
        table["target_name"] = ["kplr009002278", "kplr009002279"]
        table["s_ra"][1] = 10.0
        return table

    clients.search_mast = kepler_search
    selected = pl._step_mast_observations(clients, settings, "TOI-700", "Kepler", result)
    assert len(selected) == 1
    assert result.verified_mission_id == "9002278"
    assert result.n_skipped_mast == 1
    assert _counts(settings)["observations"] == 1


def test_mast_filters_wrong_tic_before_product_selection(settings, lc_fixture):
    clients = make_clients(lc_fixture)
    original_search = clients.search_mast
    seen_observations = []

    def mixed_search(target, mission):
        valid = original_search(target, mission)
        wrong = valid[:1].copy()
        wrong["obsid"] = [2001]
        wrong["target_name"] = ["150437899"]
        wrong["s_ra"] = [97.5125465]
        wrong["s_dec"] = [-65.5682397]
        return vstack([wrong, wrong, valid])

    def list_products(observations, **kwargs):
        seen_observations.extend(str(value) for value in observations["obsid"])
        return Table(
            {
                "obsID": [observations["obsid"][0]],
                "productFilename": [LC_NAME],
                "productType": ["SCIENCE"],
                "productSubGroupDescription": ["LC"],
                "dataURI": [f"mast:TESS/product/{LC_NAME}"],
            }
        )

    clients.search_mast = mixed_search
    clients.list_products = list_products
    result = _run(settings, clients)

    assert seen_observations == ["1001", "1002"]
    assert result.verified_mission_id == TIC_ID
    assert set(result.observation_ids) == {"1001", "1002"}
    assert _counts(settings)["observations"] == 2
    assert len([w for w in result.skipped_mast if "TIC 150437899" in w]) == 1
    assert "skipped 2 MAST observations" in result.skipped_mast[0]
    assert result.n_skipped_mast == 2
    assert not result.warnings
    assert result.ok


def test_wrong_fits_tic_is_quarantined_before_registration(settings, lc_fixture):
    wrong = make_tess_like_lc(lc_fixture.parent / "wrong_tic.fits", tic=150437899)
    result = _run(settings, make_clients(wrong))

    assert not result.ok
    assert result.files == []
    assert result.manifest_rows == 0
    assert _counts(settings)["files"] == 0
    assert any("FITS TIC ID 150437899" in error for error in result.errors)
    assert not (settings.paths.raw_dir("TESS", "TOI-700") / LC_NAME).exists()
    rejected = settings.paths.raw / "_rejected" / "TESS" / "TOI-700" / LC_NAME
    assert rejected.exists()


def test_repair_removes_old_wrong_mast_link_and_preserves_valid_file(settings, lc_fixture):
    result = _run(settings, make_clients(lc_fixture))
    wrong = settings.paths.raw_dir("TESS", "TOI-700") / "wrong_tic.fits"
    make_tess_like_lc(wrong, tic=150437899)
    with connect(settings.paths.db_path) as session:
        observation_id = repo.upsert_observation(
            session,
            star_id=result.star_id,
            archive="MAST",
            archive_id="bad-obs",
            mission="TESS",
            target_name="150437899",
        )
        repo.upsert_file(
            session,
            observation_id=observation_id,
            file_path=settings.paths.relative(wrong),
            file_format="fits",
            file_size=wrong.stat().st_size,
            sha256=sha256_file(wrong),
            product_filename=wrong.name,
            product_type="SCIENCE",
            product_subgroup="LC",
            source_uri=None,
            downloaded_at=None,
            validation_status="ok",
            validation_notes=None,
        )

    repair = pl.repair_stored_mast_links(settings.paths, "TOI-700", "TESS")
    assert repair.removed_observations == 1
    assert repair.removed_files == 1
    assert repair.manifest_rows == 1
    assert not wrong.exists()
    assert (settings.paths.raw / "_rejected" / "TESS" / "TOI-700" / wrong.name).exists()
    assert _counts(settings)["observations"] == 2
    assert _counts(settings)["files"] == 1
    assert settings.paths.absolute(result.files[0]["file_path"]).exists()
    assert "wrong_tic.fits" not in settings.paths.manifest_path.read_text()
    again = pl.repair_stored_mast_links(settings.paths, "TOI-700", "TESS")
    assert again.removed_observations == 0
    assert again.removed_files == 0


def test_manifest_and_verification_after_run(settings, lc_fixture):
    result = _run(settings, make_clients(lc_fixture))
    assert result.manifest_rows == 1
    assert settings.paths.manifest_path.exists()
    with connect(settings.paths.db_path) as session:
        checks = verify_files(session, settings.paths)
    assert [c.status for c in checks] == ["ok"]


def test_revalidate_refreshes_registered_fits_status(settings, lc_fixture):
    _run(settings, make_clients(lc_fixture))
    with connect(settings.paths.db_path) as session:
        record = session.scalar(select(FileRecord))
        record.validation_status = "warning"
        record.validation_notes = "Old inspection result"

    assert maintenance_main(["revalidate", "--root", str(settings.paths.root)]) == 0
    with connect(settings.paths.db_path) as session:
        record = session.scalar(select(FileRecord))
        assert record.validation_status == "ok"
        assert record.validation_notes is None
    assert ",ok" in settings.paths.manifest_path.read_text(encoding="utf-8")


def test_revalidate_refuses_mismatched_fits_id(settings, lc_fixture):
    _run(settings, make_clients(lc_fixture))
    with connect(settings.paths.db_path) as session:
        record = session.scalar(select(FileRecord))
        observation = session.get(Observation, record.observation_id)
        observation.target_name = "TIC 150437899"
        record.validation_status = "warning"

    assert maintenance_main(["revalidate", "--root", str(settings.paths.root)]) == 1
    with connect(settings.paths.db_path) as session:
        assert session.scalar(select(FileRecord)).validation_status == "warning"


def test_run_report_is_written(settings, lc_fixture):
    _run(settings, make_clients(lc_fixture))
    reports = list(settings.paths.reports.glob("stage1_run_*.json"))
    assert len(reports) == 1


def test_damaged_fits_is_registered_as_error_and_run_fails(settings, lc_fixture):
    # A file without TIME must be registered with error status.
    broken = lc_fixture.parent / "broken.fits"
    make_tess_like_lc(broken, include_time=False)
    clients = make_clients(broken)
    result = _run(settings, clients)
    assert not result.ok
    assert result.files[0]["validation"] == "error"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("150428135", "150428135"),
        ("TIC 150428135", "150428135"),
        ("tic150428135", "150428135"),
        ("TOI-700", None),
        ("", None),
        (None, None),
    ],
)
def test_mission_number_extraction(raw, expected):
    assert pl._mission_number(raw) == expected


def test_optional_simbad_failure_does_not_stop_run(settings, lc_fixture):
    clients = make_clients(lc_fixture)

    def boom(name):
        raise LookupError("SIMBAD has no object named 'TOI-700'")

    clients.resolve_simbad = boom
    result = _run(settings, clients, with_simbad=True)
    assert result.ok, result.errors
    assert any("SIMBAD skipped" in w for w in result.warnings)


def test_optional_eso_failure_does_not_stop_run(settings, lc_fixture):
    clients = make_clients(lc_fixture)

    def boom(*args, **kwargs):
        raise OSError("ESO unavailable")

    clients.search_eso = boom
    result = _run(settings, clients, with_eso=True)
    assert result.ok, result.errors
    assert any("ESO skipped" in w for w in result.warnings)
