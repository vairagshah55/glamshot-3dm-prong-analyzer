"""The true surface direction at the points of a mesh.

A mesh only approximates a smooth surface, and shading guessed from its triangles looks like cloth stretched over a frame
even where the surface itself is perfect. Where the real surface is known, its direction is kept with the mesh, for the
viewer and for the exported file. Kept as 16-bit steps (0.002 deg): one direction per point (V, 3), or one per corner of
every triangle (F, 3, 3) where surfaces meet at an edge.
"""
from __future__ import annotations
import numpy as np
import trimesh

KEY = "shade"
STEP = 32767.0


def pack(n) -> np.ndarray:
    n = np.nan_to_num(np.asarray(n, float))
    return np.round(n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12) * STEP).astype(np.int16)


def corners(V, F, n) -> np.ndarray:
    """(F, 3, 3) directions at the triangle corners of ONE surface, from those at its points, turned to the triangles' side.
    A corner where the surface has no clear direction (a pole, a fold) takes that of its triangle."""
    tn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    c = np.nan_to_num(n[F])
    dot = np.einsum("fkd,fd->fk", c, tn)
    if dot.sum() < 0:
        c, dot = -c, -dot
    return np.where((dot > 0.2 * np.linalg.norm(tn, axis=1)[:, None])[..., None], c, tn[:, None])


def attach(mesh: trimesh.Trimesh, normals) -> trimesh.Trimesh:
    mesh.metadata[KEY] = pack(normals)
    return mesh


def of(mesh: trimesh.Trimesh):
    """The directions kept with the mesh, or None when there are none or they no longer belong to its triangles."""
    s = mesh.metadata.get(KEY) if mesh is not None else None
    if s is None or not len(mesh.faces) or s.shape not in ((len(mesh.vertices), 3), (len(mesh.faces), 3, 3)):
        return None
    c = s[mesh.faces] if s.ndim == 2 else s
    big = mesh.area_faces > 0
    with np.errstate(invalid="ignore"):
        dot = np.einsum("fkd,fd->fk", c[big] / STEP, np.asarray(mesh.face_normals)[big])
    if not len(dot) or np.percentile(dot, 5) < 0.7:                 # the mesh was changed after they were taken
        return None
    return s


def moved(mesh: trimesh.Trimesh, T) -> trimesh.Trimesh:
    """A copy of the mesh with a 4x4 matrix applied, its directions turned along."""
    m = mesh.copy()
    s = m.metadata.get(KEY)
    m.apply_transform(T)
    if s is not None:
        L = np.asarray(T, float)[:3, :3]
        m.metadata[KEY] = pack(s @ np.linalg.inv(L))
    return m


def per_point(mesh: trimesh.Trimesh):
    """(points, directions, triangles) for drawing: a point on an edge appears once per direction. None without directions."""
    s = of(mesh)
    if s is None:
        return None
    if s.ndim == 2:
        return np.asarray(mesh.vertices), s, np.asarray(mesh.faces)
    ids, n = np.asarray(mesh.faces).ravel(), s.reshape(-1, 3)
    # corners of one point whose directions agree within half a degree are drawn as one
    key = np.column_stack([ids, np.round(n / (STEP * 0.008)).astype(np.int64)])
    key = ((key[:, 0] << 27) + ((key[:, 1] + 256) << 18) + ((key[:, 2] + 256) << 9) + key[:, 3] + 256)
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return np.asarray(mesh.vertices)[ids[first]], n[first], inv.reshape(-1, 3)
