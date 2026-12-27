"""Save a .3dm as an older Rhino file version, and check by reading it back that nothing was lost."""
from __future__ import annotations
import collections
import os

import rhino3dm

SUPPORTED = (5, 6, 7, 8)         # the versions rhino3dm can write; newer Rhino opens all older ones


def _summary(model: rhino3dm.File3dm) -> dict:
    kinds = collections.Counter(type(ob.Geometry).__name__ for ob in model.Objects)
    bad = sum(1 for ob in model.Objects
              if isinstance(ob.Geometry, rhino3dm.Brep) and not ob.Attributes.IsInstanceDefinitionObject
              and not (ob.Geometry.IsValid and ob.Geometry.IsSolid))
    return {"objects": len(model.Objects), "kinds": dict(kinds),
            "layers": [model.Layers[i].Name for i in range(len(model.Layers))],
            "idefs": len(model.InstanceDefinitions), "units": str(model.Settings.ModelUnitSystem), "bad_breps": bad}


def resave(src: str, version: int, dst: str | None = None) -> list[str]:
    """Write `src` as Rhino <version> (5, 6, 7 or 8) to `dst`, or over `src` itself when dst is None.
    Returns what differs when the new file is read back (empty list: nothing lost). Raises if it cannot be written,
    in which case the destination is left as it was."""
    if version not in SUPPORTED:
        raise ValueError(f"Rhino version must be one of {SUPPORTED}")
    model = rhino3dm.File3dm.Read(src)
    if model is None:
        raise IOError(f"could not read {src}")
    before = _summary(model)
    dst = dst or src
    tmp = dst + ".part"
    try:
        if not model.Write(tmp, version):
            raise IOError(f"could not write a Rhino {version} file")
        back = rhino3dm.File3dm.Read(tmp)
        if back is None:
            raise IOError("the Rhino %d file cannot be read back" % version)
        problems = []
        if back.ArchiveVersion != version * 10:
            problems.append(f"file version is {back.ArchiveVersion // 10}, wanted {version}")
        after = _summary(back)
        problems += [f"{k}: {before[k]} -> {after[k]}" for k in before if before[k] != after[k]]
        os.replace(tmp, dst)
        return problems
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
