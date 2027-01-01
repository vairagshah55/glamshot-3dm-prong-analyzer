"""Write processed prongs back into the original .3dm; everything else is left byte-for-byte as loaded."""
from __future__ import annotations
import os
import numpy as np
import rhino3dm
import trimesh

from . import shading


def to_rhino_mesh(mesh: trimesh.Trimesh, scale_mm_per_unit: float) -> rhino3dm.Mesh:
    rm = rhino3dm.Mesh()
    for x, y, z in mesh.vertices / scale_mm_per_unit:
        rm.Vertices.Add(float(x), float(y), float(z))
    for a, b, c in mesh.faces:
        rm.Faces.AddFace(int(a), int(b), int(c))
    n = shading.of(mesh)
    if n is not None and n.ndim == 2:                       # the true directions of the smooth surface: no facets when shaded
        for x, y, z in (n / shading.STEP).tolist():
            rm.Normals.Add(x, y, z)
    else:
        rm.Normals.ComputeNormals()
    rm.Compact()
    return rm


def _rh_xform(matrix, scale: float) -> rhino3dm.Transform:
    M = np.array(matrix, float)
    M[:3, 3] /= scale                                       # mm -> model units
    t = rhino3dm.Transform(1.0)
    for r in range(4):
        for c in range(4):
            setattr(t, f"M{r}{c}", float(M[r, c]))
    return t


def export(model: rhino3dm.File3dm, replacements: dict, scale: float, out_path: str,
           joined=None, xform=None, drop_curves: bool = False, remove=(), gem_xforms=None) -> int:
    """replacements: {object index in model.Objects -> processed trimesh (mm)}.
    joined: (mesh, [object indices it replaces], index of the object whose layer/attributes it takes).
    xform: 4x4 matrix (mm) applied to everything. drop_curves: leave curve objects out. Returns curves removed."""
    # Delete() takes the object's GUID (an int index is silently ignored). Capture everything first.
    for idx, T in (gem_xforms or {}).items():              # resized stones (4x4 in mm), applied to the object itself
        if not model.Objects[idx].Geometry.Transform(_rh_xform(T, scale)):
            raise IOError("could not resize a stone")
    new_objs = []
    ids = [model.Objects[i].Attributes.Id for i in remove]     # objects left out of the output altogether
    if joined is not None:
        mesh, members, keep = joined
        attrs = model.Objects[keep].Attributes
        attrs.Name = "Joined metal"
        new_objs.append((to_rhino_mesh(mesh, scale), attrs))
        ids += [model.Objects[i].Attributes.Id for i in members]
        replacements = {k: v for k, v in replacements.items() if k not in set(members)}
    for idx in replacements:
        ob = model.Objects[idx]
        new_objs.append((to_rhino_mesh(replacements[idx], scale), ob.Attributes))
        ids.append(ob.Attributes.Id)
    curves = 0
    if drop_curves:
        for i in range(len(model.Objects)):
            ob = model.Objects[i]
            if isinstance(ob.Geometry, rhino3dm.Curve) and not ob.Attributes.IsInstanceDefinitionObject:
                ids.append(ob.Attributes.Id)
                curves += 1
    n_before = len(model.Objects)
    for i in ids:
        model.Objects.Delete(i)
    if len(model.Objects) != n_before - len(ids):
        raise IOError("could not remove original objects")
    for geom, attrs in new_objs:
        model.Objects.AddMesh(geom, attrs)
    if xform is not None:
        t = _rh_xform(xform, scale)
        for i in range(len(model.Objects)):
            ob = model.Objects[i]
            if ob.Attributes.IsInstanceDefinitionObject:    # block contents move with their instances
                continue
            if not ob.Geometry.Transform(t):
                raise IOError("could not turn the model")
    tmp_path = out_path + ".part"
    try:
        if not model.Write(tmp_path, 7):
            raise IOError("failed to write .3dm")
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return curves
