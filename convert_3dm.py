"""Save a .3dm in an older Rhino file version (5, 6 or 7), then read it back to check nothing was lost.

    python convert_3dm.py output/model.3dm --rhino 5 6          # writes model_rhino5.3dm and model_rhino6.3dm
    python convert_3dm.py a.3dm b.3dm --rhino 6 --out-dir old   # several files, another folder

Files are never overwritten in place: the result is <name>_rhino<N>.3dm next to the source (or in --out-dir).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import rhino3dm

from app.rhino_version import SUPPORTED, resave


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--rhino", nargs="+", type=int, choices=SUPPORTED, default=[5, 6], help="target Rhino version(s), default 5 6")
    ap.add_argument("--out-dir", type=Path, help="folder for the results (default: next to each source file)")
    a = ap.parse_args(argv)
    failed = False
    for src in a.files:
        src_ver = rhino3dm.File3dm.Read(str(src)).ArchiveVersion // 10
        for v in a.rhino:
            out_dir = a.out_dir or src.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / f"{src.stem}_rhino{v}.3dm"
            problems = resave(str(src), v, str(dst))
            print(f"{src.name} (Rhino {src_ver}) -> {dst}  [{dst.stat().st_size / 1e6:.1f} MB]  " + ("OK" if not problems else "CHECK: " + "; ".join(problems)))
            failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
