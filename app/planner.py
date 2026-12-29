"""Optional AI helper for the multi-solid plan (Google Gemini).

It only ever answers questions of meaning: which part is a prong, a tag, a rail; what should stay crisp; what a wish in
plain words ("prongs a bit lower, keep the inside of the band sharp") changes in the plan. It never supplies geometry:
its answer goes through multisolid.clean_plan(), which accepts known roles and numbers inside safe limits only, so the
worst it can do is suggest a wrong role, which the person sees in the table before anything is computed.

Sent to Google: the pictures the page took of the ring with part numbers on it, a table of part measurements, and the
wish. No file name, no file, no layer or object names. Nothing is sent unless the user presses the button.
Needs GEMINI_API_KEY in the environment (or a key typed into the page, which is used once and not stored)."""
from __future__ import annotations
import json
import os

from .logging_setup import get_logger

log = get_logger()

BASE = "https://generativelanguage.googleapis.com/v1beta"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
MAX_PICTURES, MAX_PICTURE_BYTES = 6, 4_000_000

_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "edge_mm": {"type": "NUMBER", "nullable": True},
        "stones": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "group": {"type": "INTEGER"}, "height_mm": {"type": "NUMBER"}}, "required": ["group", "height_mm"]}},
        "parts": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "i": {"type": "INTEGER"},
            "role": {"type": "STRING", "enum": ["prong", "holder", "row", "band", "strut", "keep"]},
            "edge_mm": {"type": "NUMBER", "nullable": True},
            "height_mm": {"type": "NUMBER", "nullable": True},
            "why": {"type": "STRING"}}, "required": ["i", "role", "why"]}}},
    "required": ["summary", "parts"]}

_TASK = """You help a jewellery CAD designer finish a ring model before casting. The model is made of separate solids.
A program has measured every metal part and suggested a role for each. Look at the pictures (each part has its number
written on it) and the table, and correct ONLY what is wrong or what the designer's wish asks for.

Roles:
- prong: a post that holds a stone. It gets shortened to a set height above the stone's widest line and a round tip.
- holder: the ring-shaped cup under one stone. Its rims are rounded.
- row: a bar that holds several small stones with little prongs cut from the bar itself. The little prongs are rounded.
- band: rails, shank, liners, bridges. Only its sharp edges that show are rounded.
- strut: a small connector between other parts.
- keep: left exactly as it is. For size tags, lettering, hallmarks, logos, and anything meant to stay crisp.

edge_mm is the radius of the softened edges (0 = keep this part's edges sharp, normal 0.12, at most 0.4).
height_mm is how far a prong stands above the widest line of its stone.
Return only the parts you change, each with a short reason in plain words. An empty list is a good answer.
In "summary" say in one or two plain sentences what you changed and what the designer should look at."""


class PlannerError(Exception):
    pass


def available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _table(plan: dict, facts: dict) -> tuple[str, list]:
    groups = list(plan["stones"])
    rows = [f"stone group {k}: {plan['stones'][g]['count']} stones, {plan['stones'][g]['diameter']} mm wide, prong height {plan['stones'][g]['height']} mm"
            for k, g in enumerate(groups)]
    rows.append("part | suggested role | size in mm (long x mid x short) | volume mm3 | faces | stones it touches | reason")
    for p in plan["parts"]:
        f = facts.get(p["i"], {})
        rows.append(f"{p['i']} | {p['role']} | {f.get('size', '?')} | {f.get('volume', '?')} | {f.get('faces', '?')} | {len(p['stones'])} | {p['why']}")
    return "\n".join(rows), groups


def _body(plan: dict, facts: dict, wish: str, pictures: list) -> tuple[dict, list]:
    table, groups = _table(plan, facts)
    parts = [{"text": _TASK}, {"text": "Measured parts:\n" + table},
             {"text": "The designer's wish: " + (wish.strip()[:1500] or "none, just check the roles")}]
    for p in pictures[:MAX_PICTURES]:
        parts.append({"inlineData": {"mimeType": p["type"], "data": p["data"]}})
    return {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json", "responseSchema": _SCHEMA}}, groups


def _pictures(raw: list) -> list:
    """Data URLs from the page -> [{type, data}]; anything that is not a small PNG / JPEG is refused."""
    import base64
    out = []
    for u in raw[:MAX_PICTURES]:
        head, _, data = str(u).partition(",")
        kind = head[5:].split(";")[0] if head.startswith("data:") else ""
        if kind not in ("image/png", "image/jpeg") or not head.endswith(";base64"):
            raise PlannerError("the pictures must be PNG or JPEG")
        try:
            n = len(base64.b64decode(data, validate=True))
        except Exception:
            raise PlannerError("a picture could not be read")
        if n > MAX_PICTURE_BYTES:
            raise PlannerError("a picture is too large")
        out.append({"type": kind, "data": data})
    return out


def _send(client, url: str, key: str, body: dict | None = None):
    """The key travels in a header, never in the address, so that it cannot end up in a log."""
    import httpx
    try:
        h = {"x-goog-api-key": key}
        r = client.post(url, json=body, headers=h) if body is not None else client.get(url, headers=h)
    except httpx.HTTPError as e:
        raise PlannerError(f"Gemini could not be reached ({type(e).__name__})")
    return r


def _newest_flash(client, key: str) -> str | None:
    """The model in the settings no longer exists: take the newest plain 'flash' model this key can use."""
    import re
    r = _send(client, f"{BASE}/models?pageSize=200", key)
    if r.status_code != 200:
        return None
    best = None
    for m in r.json().get("models", []):
        q = re.fullmatch(r"models/gemini-(\d+(?:\.\d+)?)-flash", m.get("name", ""))
        if q and "generateContent" in m.get("supportedGenerationMethods", []):
            best = max(best or (0, ""), (float(q.group(1)), m["name"].split("/")[1]))
    return best[1] if best else None


def ask(plan: dict, facts: dict, wish: str = "", pictures: list | None = None, key: str | None = None, client=None) -> dict:
    """{"changes": a plan for multisolid.clean_plan(), "summary", "model"}. Raises PlannerError with a plain message."""
    import httpx
    key = (key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise PlannerError("No Gemini API key is set. Put it in the GEMINI_API_KEY environment variable and restart the server.")
    body, groups = _body(plan, facts, wish, _pictures(pictures or []))
    own = client is None
    client = client or httpx.Client(timeout=90.0)
    try:
        model = MODEL
        r = _send(client, f"{BASE}/models/{model}:generateContent", key, body)
        if r.status_code == 404:
            model = _newest_flash(client, key)
            if not model:
                raise PlannerError("The Gemini model in the settings does not exist any more (GEMINI_MODEL).")
            r = _send(client, f"{BASE}/models/{model}:generateContent", key, body)
        if r.status_code != 200:
            why = {400: "the request or the key was not accepted", 401: "the key was not accepted", 403: "the key was not accepted",
                   429: "the limit of this key is used up for now"}.get(r.status_code, f"error {r.status_code}")
            log.warning("[planner] Gemini answered %s", r.status_code)
            raise PlannerError(f"Gemini did not answer: {why}.")
        try:
            text = "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"] if not p.get("thought"))
            ans = json.loads(text)
        except Exception:
            raise PlannerError("Gemini's answer could not be read. Please try again.")
    finally:
        if own:
            client.close()
    return {"changes": _changes(ans, groups), "summary": str(ans.get("summary", ""))[:600] if isinstance(ans, dict) else "", "model": model}


def _changes(ans, groups: list) -> dict:
    """Gemini's answer in the shape of a plan; clean_plan() checks the values."""
    if not isinstance(ans, dict):
        return {}
    out = {"parts": [], "stones": {}}
    if isinstance(ans.get("edge_mm"), (int, float)):
        out["edge_mm"] = ans["edge_mm"]
    for s in ans.get("stones") or []:
        if isinstance(s, dict) and isinstance(s.get("group"), int) and 0 <= s["group"] < len(groups):
            out["stones"][groups[s["group"]]] = {"height": s.get("height_mm")}
    for p in ans.get("parts") or []:
        if isinstance(p, dict) and isinstance(p.get("i"), int):
            q = {k: p[k] for k in ("i", "role", "edge_mm", "height_mm") if p.get(k) is not None}
            q["why"] = "AI helper: " + str(p.get("why", ""))[:160]
            out["parts"].append(q)
    return out
