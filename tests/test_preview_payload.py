from app import parser, preview
from app.pipeline import process
from tests.test_pipeline import build_file


def test_result_payload_only_has_changed_prongs(tmp_path):
    """The page keeps the original geometry and swaps in only the trimmed prongs, matched by object index."""
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    report, parts, repl = process(src, dst, 0.35, with_parts=True)
    full = preview.from_parts(parts)
    delta = preview.from_parts(parts, repl, only_changed=True)
    assert len(full["objects"]) == len(parts)                    # upload preview carries everything, each with its index
    assert {o["i"] for o in full["objects"]} == {p.index for p in parts}
    assert {o["i"] for o in delta["objects"]} == set(repl)       # result carries only what changed
    assert len(delta["objects"]) == report["trimmed"] == 4
    assert all(o["kind"] == "PRONG" for o in delta["objects"])
