import pytest
from app import analysis, parser
from app.pipeline import process
from tests.test_pipeline import build_file, TILT_DEG


def test_analysis_matches_construction(tmp_path):
    """Synthetic prongs run from 1.0 mm below to 2.6 mm above the girdle, flat-cut, on a tilted stone."""
    src = str(tmp_path / "in.3dm")
    build_file(src, TILT_DEG)
    _, parts, _ = parser.load(src)
    a = analysis.analyze(parts)
    assert a["prongs_matched"] == 4 and a["gems"] == 1          # the far-away orphan is not matched
    assert a["girdle"]["max"] == pytest.approx(2.6, abs=0.05)     # measured along the stone's own tilted axis
    assert a["table"]["max"] == pytest.approx(2.6 - 1.2, abs=0.1)
    assert a["avg_roundness"] is not None and a["avg_roundness"] < 0.2    # flat cut
    assert a["rec_height"] in (0.3, 0.35, 0.4) and "mm" in a["message"]


def test_trimmed_result_reads_as_rounded(tmp_path):
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src, TILT_DEG)
    process(src, dst, 0.35, tip_roundness=0.7)
    _, parts, _ = parser.load(dst)
    a = analysis.analyze(parts)
    assert a["girdle"]["max"] == pytest.approx(0.35, abs=0.05)
    assert a["avg_roundness"] > 0.5                                # the polish is visible to the analysis
