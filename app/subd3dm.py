"""Write a closed quad mesh as a Rhino SubD (one object, no surface seams; needs Rhino 7 or newer to open).

rhino3dm can store a SubD but cannot build one, so the object is encoded in openNURBS' own archive layout
(ON_SubD::Write in opennurbs_subd_archive.cpp, MIT licensed) and decoded by rhino3dm, as brep3dm.py does for Breps.
The control points are the ones fitted by mesh_to_nurbs: the SubD's Catmull-Clark limit surface IS the fitted surface.
"""
from __future__ import annotations

import base64
import struct
import uuid

import numpy as np
import rhino3dm

from .brep3dm import _ENVELOPE, _TC_ANON, _TC_CLASS, _TC_DATA, _TC_END, _TC_UUID, _chunk, _crc
from .quad_layout import QuadMesh, _turn

_UUID_SUBD = uuid.UUID("F09BA4D9-455B-42C3-BA3B-E6CCACEF853B").bytes_le
_SMOOTH = 1
_REF = [("id", "<u4"), ("flag", "u1")]
_BASE = [("archive_id", "<u4"), ("id", "<u4"), ("level", "<u2"), ("no_point", "u1"), ("unused", "u1")]


def _records(first_id: int, n: int, fields: list) -> np.ndarray:
    rec = np.zeros(n, np.dtype(_BASE + fields))          # packed (no padding), little endian
    rec["archive_id"] = np.arange(first_id, first_id + n)
    rec["id"] = np.arange(1, n + 1)
    return rec


def quads_to_subd(V: np.ndarray, qf: np.ndarray) -> rhino3dm.SubD:
    """Smooth closed SubD with control points `V` and quad faces `qf` (counter-clockwise seen from outside)."""
    q = QuadMesh(len(V), qf)
    used = np.where(q.val > 0)[0]
    order = used[np.argsort(q.val[used], kind="stable")]           # equal valences together = equal record sizes
    vid = np.zeros(q.nv, np.int64)
    vid[order] = np.arange(1, len(order) + 1)
    first = np.where(q.edge == np.arange(len(q.a)))[0]             # each edge runs the way of its first half-edge
    eid = np.zeros(len(q.a), np.int64)
    eid[first] = np.arange(1, len(first) + 1)
    eid = eid[q.edge]
    back = (q.edge != np.arange(len(q.a))).astype(np.uint8)        # 1 where a half-edge runs against its edge
    nv, ne, nf = len(order), len(first), len(q.F)
    e0, f0 = 1 + nv, 1 + nv + ne

    start = np.zeros(q.nv, np.int64)
    start[q.a[::-1]] = np.arange(len(q.a))[::-1]
    parts = []
    for n in np.unique(q.val[order]):
        n = int(n)
        vs = order[q.val[order] == n]
        rec = _records(int(vid[vs[0]]), len(vs), [
            ("tag", "u1"), ("P", "<f8", 3), ("ne", "<u2"), ("nf", "<u2"), ("no_limit", "u1"),
            ("ne2", "<u2"), ("e", _REF, n), ("nf2", "<u2"), ("f", _REF, n), ("end", "u1")])
        rec["id"] = vid[vs]
        rec["tag"], rec["P"] = _SMOOTH, V[vs]
        rec["ne"] = rec["nf"] = rec["ne2"] = rec["nf2"] = n
        h = start[vs]
        for j in range(n):                                          # counter-clockwise round the vertex
            rec["e"]["id"][:, j], rec["e"]["flag"][:, j] = e0 - 1 + eid[h], back[h]
            rec["f"]["id"][:, j] = f0 + h // 4
            h = q.twin[_turn(h, 3)]
        parts.append(rec.tobytes())

    e = _records(e0, ne, [("tag", "u1"), ("nf", "<u2"), ("sector", "<f8", 2), ("sharp", "<f8"),
                          ("nv", "<u2"), ("v", _REF, 2), ("nf2", "<u2"), ("f", _REF, 2), ("end", "u1")])
    e["tag"], e["nf"], e["nv"], e["nf2"] = _SMOOTH, 2, 2, 2
    e["v"]["id"] = np.stack([vid[q.a[first]], vid[q.b[first]]], 1)
    e["f"]["id"] = f0 + np.stack([first, q.twin[first]], 1) // 4
    e["f"]["flag"][:, 1] = 1

    f = _records(f0, nf, [("zero_id", "<u4"), ("parent", "<u4"), ("ne", "<u2"), ("ne2", "<u2"), ("e", _REF, 4), ("end", "u1")])
    f["ne"] = f["ne2"] = 4
    f["e"]["id"] = e0 - 1 + eid.reshape(-1, 4)
    f["e"]["flag"] = back.reshape(-1, 4)

    box = struct.pack("<6d", *V[used].min(0), *V[used].max(0))
    level = (struct.pack("<2i", 1, 1) + struct.pack("<H3B", 0, 4, 4, 4) + box
             + struct.pack("<4I", 1, e0, f0, f0 + nf) + b"".join(parts) + e.tobytes() + f.tobytes() + b"\x00")
    dimple = struct.pack("<2i", 1, 0) + struct.pack("<4I", 1, nv, ne, nf) + struct.pack("<6d", 1, 0, 0, -1, 0, 0)
    direct = b"\x01"
    body = direct + _chunk(_TC_ANON, dimple + _chunk(_TC_ANON, level), dimple)
    data = struct.pack("<Iq", _TC_DATA, len(body) + 4) + body + _crc(direct)
    inner = _chunk(_TC_UUID, _UUID_SUBD) + data + struct.pack("<Iq", _TC_END, 0)
    blob = struct.pack("<Iq", _TC_CLASS, len(inner)) + inner
    subd = rhino3dm.CommonObject.Decode({**_ENVELOPE, "data": base64.b64encode(blob).decode("ascii")})
    if not isinstance(subd, rhino3dm.SubD):
        raise RuntimeError("openNURBS rejected the SubD")
    return subd
