"""Offline transit search from ingestion through SQLite persistence."""

from functools import partial

import numpy as np
import pytest
from astropy.io import fits
from sqlalchemy import func, select

from src.data_collection.pipeline import run_stage1
from src.database.db import connect
from src.database.schema import FileRecord, Planet, TransitCandidate, TransitSearchRun
from src.transit_search import service
from src.transit_search.__main__ import main
from src.transit_search.bls import Config
from tests.fakes import make_clients


def test_ingest_and_detect_injected_transits(settings, lc_fixture, monkeypatch, capsys):
    period = 3.1
    with fits.open(lc_fixture, mode="update") as hdus:
        data = hdus["LIGHTCURVE"].data
        phase = (data["TIME"] - 1326 + period / 2) % period - period / 2
        data["PDCSAP_FLUX"][np.abs(phase) < 0.10] -= 0.015

    monkeypatch.setattr(
        service, "run_stage1", partial(run_stage1, clients=make_clients(lc_fixture))
    )
    result = service.search_transits(
        "TOI-700",
        mission="TESS",
        ingest=True,
        max_products=1,
        settings=settings,
        config=Config(max_planets=1, min_period=2, max_period=4, plots=False, n_jobs=1),
    )

    assert len(result.accepted) == 1
    candidate = result.accepted[0]
    assert candidate.period_days == pytest.approx(period, abs=0.01)
    assert candidate.fitted_period_days == pytest.approx(period, abs=0.01)
    assert 2458325 < candidate.epoch_bjd_tdb < 2458352
    assert candidate.depth_ppm > 10_000

    with connect(settings.paths.db_path) as session:
        run = session.get(TransitSearchRun, result.run_id)
        source = session.get(FileRecord, run.input_files[0]["file_id"])
        assert run.star_id == result.star_id
        assert run.input_files == [
            {"file_id": source.file_id, "path": source.file_path, "sha256": source.sha256}
        ]
        assert session.get(TransitCandidate, candidate.candidate_id).status == "accepted"
        assert session.scalar(select(func.count()).select_from(Planet)) == 2

    assert (
        main(
            [
                "--host",
                "TOI-700",
                "--mission",
                "TESS",
                "--root",
                str(settings.paths.root),
                "--min-period",
                "2",
                "--max-period",
                "4",
                "--max-candidates",
                "1",
            ]
        )
        == 0
    )
    assert "1 accepted" in capsys.readouterr().out
    with connect(settings.paths.db_path) as session:
        assert session.scalar(select(func.count()).select_from(TransitSearchRun)) == 2


def test_kepler_ingestion_requests_long_cadence_with_full_mission_limit(settings, monkeypatch):
    from src.data_collection.pipeline import Stage1Result

    def collect(host, *, mission, max_products, settings):
        assert (host, mission) == ("Kepler-69", "Kepler")
        assert settings.lightcurve_subgroups == ("LLC",)
        assert max_products == 18
        return Stage1Result(host=host, mission=mission)

    monkeypatch.setattr(service, "run_stage1", collect)
    with pytest.raises(ValueError, match="no validated FITS files"):
        service.search_transits("Kepler-69", mission="Kepler", ingest=True, settings=settings)
