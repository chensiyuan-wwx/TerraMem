"""GeoMem: place-anchored structured memory for remote-sensing dialogue histories.

Write: one structured visual record per history image (scene / 3x3 layout / objects /
fine details), optionally enriched by quarter-crop descriptions. Index: records and
text-only discussion turns are grouped by the stable place name mentioned in the
dialogue. Read: the question is split into its labelled parts, each part is routed to
the records of the place (and sensor look) it names, and a chronological discussion
log marks the latest review state.

Fairness: only the backbone's own outputs and the dialogue text are used. Dataset
captions (turn.raw["image_caption"]), question tags and clue ids are never read, and
round identifiers are removed from the question before routing.
"""
from __future__ import annotations

import collections
import hashlib
from http.client import IncompleteRead
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import SimpleBM25, TextEncoder, normalize_scores, select_indices, turn_text

PROMPT_VERSION = "geomem_v1"

REGIONS = ("upper-left", "upper-middle", "upper-right", "middle-left", "center",
           "middle-right", "lower-left", "lower-middle", "lower-right")

RECORD_PROMPT = (
    "You are archiving a remote-sensing image for later recall. You have no question to answer. "
    "Return one JSON object with these keys:\n"
    '"look": "radar" for grayscale speckle typical of SAR, "optical" for a natural or false-color photo, otherwise "unknown";\n'
    '"scene": one sentence on the dominant surfaces, overall tone and texture;\n'
    '"layout": an object whose keys are region names and whose values are short descriptions; '
    "use only these region names: " + ", ".join(f'"{r}"' for r in REGIONS) + ";\n"
    '"objects": a list of up to 6 conspicuous targets, each {"desc": ..., "where": ..., "size": ..., '
    '"shape": ..., "tone_vs_surround": ...}; "where" uses a region name or a frame edge '
    "(left edge, right edge, upper edge, lower edge);\n"
    '"details": a list of up to 4 short notes on boundary form, orientation and contacts between targets.\n'
    "Describe only what is visible. Use relative tone words (brighter, darker, similar). "
    "Do not guess dates, place names, causes or land-cover labels you cannot see. Return JSON only."
)
FREE_PROMPT = (
    "Describe the visible content of this remote-sensing image for later recall: layout, "
    "boundaries, texture, tone and relative positions. Describe only what is visible."
)
TILE_PROMPT = (
    "This crop is the {quarter} quarter of a larger remote-sensing image. In one or two sentences, "
    "describe the visible targets, their tone relative to each other, their shape and where they "
    "sit inside this crop. Describe only what is visible."
)
QUARTERS = (("upper-left", (0.0, 0.0, 0.5, 0.5)), ("upper-right", (0.5, 0.0, 1.0, 0.5)),
            ("lower-left", (0.0, 0.5, 0.5, 1.0)), ("lower-right", (0.5, 0.5, 1.0, 1.0)))

_ID = r"[A-Z][A-Z0-9_]*_S\d+(?::R\d+)?|[A-Z][A-Z0-9_]*:R\d+"
_ROUND_ID = re.compile(rf"\s*\(\s*(?:{_ID})(?:\s*[,;/]\s*(?:{_ID}))*\s*\)|\b(?:{_ID})\b")
_NAME = re.compile(r"(?=\b([A-Z][a-z]+ [A-Z][a-z]+)\b)")
_ALIAS = re.compile(r"\bFor ([A-Z][a-z]+),")
_TURN_REF = re.compile(r"\b[A-Z][A-Z0-9_]*:R\d+\b")
_SLOT = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
_LEAD = {
    "The", "At", "For", "In", "On", "My", "This", "That", "These", "Those", "Is", "Are", "Should",
    "Keep", "After", "Before", "Review", "Both", "Its", "Our", "From", "With", "Compare", "Record",
    "Note", "Yes", "No", "Right", "Exactly", "Does", "Do", "Can", "Could", "Would", "When", "Where",
    "Which", "What", "How", "Why", "Today", "Here", "There", "Earlier", "Later", "Last", "First",
    "Second", "Then", "Now", "So", "And", "But", "Or", "If", "Use", "Treat", "File", "Leave", "Mark",
    "Good", "Okay", "Sure", "Agreed", "Fine", "Please", "Let", "We", "I", "It", "They", "As", "Also",
}
_STATE = re.compile(
    r"\b(draft\w*|provisional\w*|revis\w*|accept\w*|supersed\w*|withdr\w*|retir\w*|clear\w*|final\w*|"
    r"current\w*|replac\w*|retain\w*|reject\w*|confirm\w*|updat\w*|correct\w*|signed|sign-off|reopen\w*|"
    r"approv\w*|pending|on hold)\b", re.I)
_TEMPORAL_Q = re.compile(
    r"\b(after|current\w*|revised|updated|latest|now|final|status|superseded|draft|review\w*|state|"
    r"earlier|before|original\w*|correction|replaced|withdrawn|accepted|retired|cleared)\b", re.I)
_VISUAL_Q = re.compile(
    r"\b(bright\w*|dark\w*|tone|intensity|backscatter|colou?r\w*|extent|area|cover\w*|proportion|"
    r"fraction|size|larger|smaller|wider|narrower)\b", re.I)
# Question (not option) wording that asks for a fine tone / shape / edge detail, which a coarse
# automatic record can get wrong. Options are not used: they name tones and shapes for every kind of question.
_DETAIL_Q = re.compile(
    r"\b(detail\w*|local feature|local geometry|fine|contour\w*|outline|tip|neck|core|slit|rim|edge\w*|boundar\w*|"
    r"texture\w*|tonal|tone|contrast\w*|darker|lighter|brighter|direction|orientation|bend\w*|curv\w*|taper\w*)\b", re.I)
CAUTION = ("Note on image records: they were written automatically from the images and can be wrong about "
           "fine tone, edges and shapes. For such details rely on the dialogue text and any attached original "
           "image; where a record disagrees with them, ignore the record.")
_RADAR = re.compile(r"\b(radar|sar|vv|vh|backscatter|speckle\w*)\b", re.I)
_OPTICAL = re.compile(r"\b(optical|rgb|colou?r|true-color|false-color)\b", re.I)
_LOOK_WORD = re.compile(r"\b(radar|sar|vv|vh|backscatter|speckle\w*|optical|rgb|colou?r|true-color|false-color)\b", re.I)
_DOC = re.compile(r"\b([A-Z][a-z]+) ((?:[a-z]+ ){0,2}(?:sheet|card|record|locator|sketch))\b")
_DOC_AFTER = re.compile(r"\b([a-z]+) card ([A-Z][a-z]+)\b")
def _card_title(place: str) -> re.Pattern:
    """A place name used as the title of a card ('the Cedar View comparison card', 'card titled Cedar View')."""
    p = re.escape(place)
    return re.compile(rf"\b{p} (?:comparison |review |reference )?card\b|\bcard (?:titled |named )?{p}\b")
_PARTS = re.compile(r"Give your answer as \d+ parts?, each beginning with its label:\s*((?:\"[^\"]+\"[,\s]*)+)")
_LABEL = re.compile(r"(?:^|(?<=[.;])\s+)([A-Z][A-Za-z0-9 /'\-]{1,38}?):\s")


def strip_round_ids(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _ROUND_ID.sub("", text or "")).strip()


def candidate_places(text: str, documents: bool = False) -> list[str]:
    """Two-word Title-case names (overlapping, so 'For Harbor Hollow' yields 'Harbor Hollow') and archive slot codes.

    documents=True also takes one-word names of archive documents ('the Mira overview sheet', 'the Rowan
    comparison card'); the second word of a two-word place ('Birch Plateau review card') is not taken.
    """
    text = text or ""
    out = []
    for m in _NAME.finditer(text):
        first, second = m.group(1).split()
        if first not in _LEAD and second not in _LEAD:
            out.append(m.group(1))
    out += [s for s in _SLOT.findall(text) if not _ROUND_ID.fullmatch(s)]
    if documents:
        out += [key for _, key in document_names(text)]
    return out


def document_names(text: str) -> list[tuple[int, str]]:
    """(position, key) of one-word archive documents. 'Rowan overview sheet' and 'Rowan layout sheet' differ, so the
    key is the name plus the next word; 'reference card Slate' is keyed like 'Slate reference card'."""
    out = [(m.start(), f"{m.group(1)} {m.group(2).split()[0]}") for m in _DOC.finditer(text or "")
           if m.group(1) not in _LEAD and not re.search(r"[A-Z][a-z]+ $", text[:m.start()])]
    out += [(m.start(), f"{m.group(2)} {m.group(1)}") for m in _DOC_AFTER.finditer(text or "")
            if m.group(2) not in _LEAD and not re.match(r" [A-Z][a-z]+", text[m.end():])]
    return out


def wanted_look(text: str) -> str:
    radar, optical = bool(_RADAR.search(text or "")), bool(_OPTICAL.search(text or ""))
    return "radar" if radar and not optical else ("optical" if optical and not radar else "")


def looks_in_order(text: str) -> list[str]:
    """Sensor looks in the order the question names them ('first place's SAR view and second place's optical view')."""
    seq = ["radar" if _RADAR.fullmatch(m.group(0)) else "optical" for m in _LOOK_WORD.finditer(text or "")]
    return [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]


def _repair_json(text: str) -> dict[str, Any] | None:
    """Recover a JSON object cut off by the generation limit: drop the unfinished tail, close brackets."""
    start = (text or "").find("{")
    if start < 0:
        return None
    s = text[start:]
    stack: list[str] = []
    cuts: list[tuple[int, tuple[str, ...]]] = []
    in_str = esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                cuts.append((i + 1, ()))
                break
            cuts.append((i + 1, tuple(stack)))
        elif ch == ",":
            cuts.append((i, tuple(stack)))
    for end, still_open in reversed(cuts):
        try:
            obj = json.loads(s[:end] + "".join(reversed(still_open)))
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass
    return _repair_json(text)


_PREAMBLE = re.compile(r"^\s*(?:okay|sure|certainly)?[,.!\s]*(?:here'?s|here is)[^:\n]{0,80}:\s*", re.I)


def _clean(text: Any) -> str:
    return _PREAMBLE.sub("", _s(text))


def _s(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(_s(v) for v in value if _s(v))
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_s(v)}" for k, v in value.items() if _s(v))
    return " ".join(str(value).split())


def look_of(record: dict[str, Any]) -> str:
    look = _s(record.get("look")).lower()
    return look if look in ("radar", "optical") else "unknown"


def pixel_look(path: str, threshold: float = 0.5) -> str:
    """SAR renderings in this archive are grey; optical ones are colour. Decide from pixels, not from the model."""
    from PIL import Image
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
    spread = (np.abs(arr[..., 0] - arr[..., 1]) + np.abs(arr[..., 1] - arr[..., 2])).mean() / 2
    return "radar" if spread < threshold else "optical"


def _first_sentence(text: str, limit: int) -> str:
    s = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + "..."


def render_record(record: dict[str, Any], header: str, quarters_on: bool = True, quarter_chars: int = 0,
                  fine: bool = True) -> str:
    """fine=False keeps scene, layout and object positions but drops the record's fine tone/shape claims."""
    lines = [header]
    if record.get("free_text"):
        lines.append("Description: " + _s(record["free_text"]))
    if _s(record.get("scene")):
        lines.append("Scene: " + _s(record["scene"]))
    layout = record.get("layout")
    if isinstance(layout, dict) and layout:
        lines.append("Layout: " + "; ".join(f"{k}: {_s(v)}" for k, v in layout.items() if _s(v)))
    objects = record.get("objects")
    if isinstance(objects, list) and objects:
        items = []
        for o in objects:
            if isinstance(o, dict):
                extra = ", ".join(_s(o.get(k)) for k in ("size", "shape", "tone_vs_surround") if fine and _s(o.get(k)))
                items.append(f"{_s(o.get('desc'))} @ {_s(o.get('where')) or 'unspecified'}" + (f" ({extra})" if extra else ""))
            elif _s(o):
                items.append(_s(o))
        lines.append("Objects: " + "; ".join(items))
    details = record.get("details")
    if fine and details and _s(details):
        lines.append("Details: " + (_s(details) if not isinstance(details, list) else "; ".join(_s(d) for d in details)))
    quarters = record.get("quarters")
    if fine and quarters_on and isinstance(quarters, dict) and quarters:
        views = {k: _clean(v) for k, v in quarters.items() if _clean(v)}
        if quarter_chars:
            views = {k: _first_sentence(v, quarter_chars) for k, v in views.items()}
        lines.append("Quarter views: " + "; ".join(f"{k}: {v}" for k, v in views.items()))
    return "\n".join(lines)


class GeoMemMethod:
    name = "geomem"

    def __init__(self, config: dict[str, Any] | None = None):
        c = self.config = config or {}
        self.name = str(c.get("name", "geomem"))
        self.structured = bool(c.get("structured_records", True))
        self.tiles = bool(c.get("tile_images", True))
        self.place_index = bool(c.get("place_index", True))
        self.state_log = bool(c.get("state_timeline", True))
        self.decompose = bool(c.get("decompose", True))
        self.verify = bool(c.get("verify_images", True))
        self.strip_ids = bool(c.get("strip_round_ids", True))
        self.per_part = max(1, int(c.get("max_records_per_part", 3)))
        self.fallback_k = max(1, int(c.get("fallback_top_k", 4)))
        self.max_linked = max(1, int(c.get("max_linked_records", 6)))
        self.max_log = max(0, int(c.get("max_log_entries_per_place", 8)))
        self.max_verify = max(0, int(c.get("max_verify_images", 2)))
        self.alpha_dense = float(c.get("alpha_dense", 0.6))
        self.record_tokens = int(c.get("record_max_new_tokens", 320))
        self.tile_tokens = int(c.get("tile_max_new_tokens", 96))
        self.cache_dir = Path(str(c.get("cache_dir", "cache/geomem_v1")))
        # v2 switches; defaults reproduce v1 exactly.
        self.look_source = str(c.get("look_source", "model"))
        self.compact = bool(c.get("compact_context", False))
        self.quarter_chars = int(c.get("compact_quarter_chars", 120)) if self.compact else 0
        if self.compact:
            self.per_part = min(self.per_part, int(c.get("compact_records_per_part", 2)))
        # v3 switches; defaults reproduce v1 exactly.
        self.detail_guard = bool(c.get("detail_guard", False))
        self.record_caution = bool(c.get("record_caution", False))
        # v4 switches (dual-modality routing); defaults reproduce v1 exactly.
        self.document_names = bool(c.get("document_names", False))
        self.part_looks = bool(c.get("part_looks", False))
        self.expand_documents = bool(c.get("expand_documents", False))
        self.max_sources = max(1, int(c.get("max_sources_per_document", 6)))
        self._reset()

    def _reset(self) -> None:
        self.history = []
        self.records: list[dict[str, Any]] = []
        self.turn_places: list[list[str]] = []
        self.places: dict[str, dict[str, list[int]]] = {}
        self.encoder = None
        self.turn_emb = self.record_emb = None
        self.bm25 = None

    # ---------- write ----------
    def _cache_key(self, path: str, router) -> str:
        provenance = json.dumps([PROMPT_VERSION, self.structured, self.tiles, RECORD_PROMPT, FREE_PROMPT,
                                 TILE_PROMPT, self.record_tokens, self.tile_tokens,
                                 getattr(router, "config", {})], sort_keys=True, default=str)
        return hashlib.sha256(provenance.encode() + Path(path).read_bytes()).hexdigest()

    def _quarter_paths(self, path: str, key: str) -> list[tuple[str, str]]:
        from PIL import Image
        root = self.cache_dir / "tiles"
        root.mkdir(parents=True, exist_ok=True)
        out = []
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            for name, (x0, y0, x1, y1) in QUARTERS:
                target = root / f"{key[:24]}_{name}.png"
                if not target.exists():
                    tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp.png")
                    img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))).save(tmp)
                    tmp.replace(target)
                out.append((name, str(target)))
        return out

    def _describe(self, path: str, router) -> dict[str, Any]:
        key = self._cache_key(path, router)
        target = self.cache_dir / "records" / f"{key}.json"
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            if self.structured and "free_text" in record:
                # Older cache entries kept raw text when the JSON was truncated; recover it in place.
                parsed = _parse_json(record["free_text"])
                if parsed is not None:
                    record = {**parsed, **({"quarters": record["quarters"]} if "quarters" in record else {})}
            return record
        from router.codex_api import APIError
        failed = 'Completion is incomplete or empty (finish_reason=failed); usage saved, prediction not scored'
        for record_attempt in range(3):
            try:
                if self.structured:
                    raw = router.generate_auxiliary(text=RECORD_PROMPT, image_paths=[path], max_new_tokens=self.record_tokens)
                    record = _parse_json(raw)
                    if record is None:
                        raw = router.generate_auxiliary(text=RECORD_PROMPT + "\nYour previous reply was not valid JSON.",
                                                        image_paths=[path], max_new_tokens=self.record_tokens)
                        record = _parse_json(raw) or {"free_text": raw}
                else:
                    record = {"free_text": router.generate_auxiliary(text=FREE_PROMPT, image_paths=[path],
                                                                     max_new_tokens=self.record_tokens)}
                break
            except (APIError, IncompleteRead) as exc:
                if not isinstance(exc, IncompleteRead) and str(exc) != failed:
                    raise
                reason = 'incomplete_stream' if isinstance(exc, IncompleteRead) else 'completion_failed'
                if record_attempt < 2:
                    print(f'GEOMEM_RECORD_RETRY: image={path}; {reason}; retry {record_attempt + 1}/2', flush=True)
                    time.sleep(5 * (record_attempt + 1))
                    continue
                record = {"_skipped_record": {
                    "reason": reason,
                    "policy": "user_authorized_record_omission_20261111",
                    "record_attempts": record_attempt + 1,
                    "call_number": getattr(router, "calls", None),
                    "request_sha256": next((e.get("request_sha256")
                        for e in reversed(getattr(router, "events", []))
                        if e.get("event") in ("completion_status", "attempt")
                        and e.get("call_number") == getattr(router, "calls", None)), None),
                }}
                print(f'GEOMEM_RECORD_SKIPPED: image={path}; {reason}; original image retained; continuing to quarters', flush=True)
                break
        if self.tiles:
            record["quarters"] = {}
            for name, tile in self._quarter_paths(path, key):
                from router.codex_api import APIError
                failed = 'Completion is incomplete or empty (finish_reason=failed); usage saved, prediction not scored'
                missing = f"Returned model None differs from requested {getattr(router, 'model', None)!r}; no prediction accepted"
                for tile_attempt in range(3):
                    try:
                        record["quarters"][name] = router.generate_auxiliary(
                            text=TILE_PROMPT.format(quarter=name), image_paths=[tile],
                            max_new_tokens=self.tile_tokens)
                        break
                    except (APIError, IncompleteRead) as exc:
                        stream_broken = isinstance(exc, IncompleteRead)
                        if not stream_broken and str(exc) not in (failed, missing):
                            raise
                        reason = 'incomplete_stream' if stream_broken else ('completion_failed' if str(exc) == failed else 'missing_model_metadata')
                        if (stream_broken or str(exc) == failed) and tile_attempt < 2:
                            print(f'GEOMEM_TILE_RETRY: image={path}; quarter={name}; {reason}; retry {tile_attempt + 1}/2', flush=True)
                            time.sleep(5 * (tile_attempt + 1))
                            continue
                        skipped = {
                            "quarter": name, "reason": reason,
                            "policy": "user_authorized_tile_omission_20261111_stream",
                            "tile_attempts": tile_attempt + 1,
                            "call_number": getattr(router, "calls", None),
                            "request_sha256": next((e.get("request_sha256")
                                for e in reversed(getattr(router, "events", []))
                                if e.get("event") in ("missing_model_metadata", "completion_status", "attempt")
                                and e.get("call_number") == getattr(router, "calls", None)), None),
                        }
                        record.setdefault("_skipped_quarters", []).append(skipped)
                        print(f'GEOMEM_TILE_SKIPPED: image={path}; quarter={name}; {reason}; whole_image_missing={"_skipped_record" in record}', flush=True)
                        break
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return record

    def prepare(self, history, router=None) -> None:
        self._reset()
        self.history = list(history)
        if any(t.images for t in self.history) and router is None:
            raise RuntimeError("GeoMem requires a VLM router to describe history images")

        found_per_turn = [list(dict.fromkeys(candidate_places(t.user + " " + t.assistant, self.document_names)))
                          for t in self.history]
        freq = collections.Counter(p for found in found_per_turn for p in found)
        session_places: dict[str, list[str]] = {}
        for turn, found in zip(self.history, found_per_turn):
            found = sorted(found, key=lambda p: -freq[p])
            if found:
                session_places[turn.session_id] = found
            self.turn_places.append(found or session_places.get(turn.session_id, []))

        for i, turn in enumerate(self.history):
            for j, path in enumerate(turn.images):
                record = self._describe(path, router)
                place = self.turn_places[i][0] if self.turn_places[i] else ""
                look = pixel_look(path) if self.look_source == "pixels" else look_of(record)
                header = (f"[Image record | place: {place or 'unknown'} | look: {look} | "
                          f"date: {turn.date} | turn: {turn.turn_id} | image {j + 1}]")
                self.records.append({"turn": i, "path": path, "look": look, "record": record, "header": header,
                                     "text": render_record(record, header)})

        for i, places in enumerate(self.turn_places):
            for p in places:
                self.places.setdefault(p, {"records": [], "turns": []})["turns"].append(i)
        for r, rec in enumerate(self.records):
            for p in self.turn_places[rec["turn"]]:
                self.places[p]["records"].append(r)
        for i, t in enumerate(self.history):
            for alias in _ALIAS.findall(t.user + " " + t.assistant):
                if alias not in _LEAD:
                    turns = self.places.setdefault(alias, {"records": [], "turns": []})["turns"]
                    if i not in turns:
                        turns.append(i)
        self._link_imageless_entities()

        record_by_turn: dict[int, list[str]] = {}
        for rec in self.records:
            record_by_turn.setdefault(rec["turn"], []).append(rec["text"])
        turn_docs = [turn_text(t) + ("\n" + "\n".join(record_by_turn[i]) if i in record_by_turn else "")
                     for i, t in enumerate(self.history)]
        self.bm25 = SimpleBM25(turn_docs)
        if self.history:
            self.encoder = TextEncoder(str(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2")),
                                       device=self.config.get("embedding_device", "cpu"))
            self.turn_emb = self.encoder.encode(turn_docs)
            self.record_emb = self.encoder.encode([r["text"] for r in self.records]) if self.records else None

    def _link_imageless_entities(self) -> None:
        """Notes, cards and slots own no image; link them through the dialogue's own cross-references."""
        index = {t.turn_id: i for i, t in enumerate(self.history)}
        own = {p: list(e["records"]) for p, e in self.places.items()}
        for p, entry in self.places.items():
            if own[p]:
                continue
            linked: set[int] = set()
            for i in entry["turns"]:
                t = self.history[i]
                linked.update(index[x] for x in _TURN_REF.findall(t.user + " " + t.assistant) if x in index)
                for q in self.turn_places[i]:
                    if q != p and own.get(q):
                        linked.update(self.records[r]["turn"] for r in own[q])
            entry["records"] = [r for r, rec in enumerate(self.records) if rec["turn"] in linked]
            entry["linked"] = True

    # ---------- read ----------
    def _parts(self, question: str, options) -> list[str]:
        if not self.decompose:
            return [""]
        m = _PARTS.search(question)
        if m:
            labels = [x.strip().rstrip(":").strip() for x in re.findall(r"\"([^\"]+)\"", m.group(1))]
            if len(labels) > 1:
                return labels
        if isinstance(options, dict) and options:
            seqs = [tuple(x.strip() for x in _LABEL.findall(str(v))) for v in options.values()]
            if seqs and seqs[0] and len(seqs[0]) > 1 and all(s == seqs[0] for s in seqs):
                return list(seqs[0])
        return [""]

    def _places_in(self, text: str) -> list[str]:
        hits = []
        for p in self.places:
            m = re.search(rf"(?<![\w-]){re.escape(p)}(?![\w-])", text)
            if m:
                hits.append((m.start(), p))
        if self.document_names:
            hits += [(pos, key) for pos, key in document_names(text) if key in self.places and key not in {p for _, p in hits}]
        names = list(dict.fromkeys(p for _, p in sorted(hits)))
        # Drop a one-word alias that is only part of a longer matched name ("Aster" in "Aster Terrace").
        return [p for p in names if not any(p != q and p in q.split() for q in names)]

    def _hybrid(self, query: str, docs_emb, candidates: list[int], bm25_scores=None) -> list[int]:
        if not candidates:
            return []
        dense = docs_emb[candidates] @ self.encoder.encode(query)
        score = normalize_scores(dense)
        if bm25_scores is not None:
            score = self.alpha_dense * score + (1 - self.alpha_dense) * normalize_scores(bm25_scores[candidates])
        return [candidates[i] for i in np.argsort(-score)]

    def _sources(self, place: str, as_card: bool = False) -> list[str]:
        """Places with their own images that a named card/sheet/locator ('Rowan overview') names in its turns.

        as_card: the question uses a place name as a card title ('the Cedar View comparison card'); then only
        the turns that talk about a card or sheet count, since the place's own image turns are not card entries.
        """
        entry = self.places[place]
        if as_card:
            title = _card_title(place)
            turns = [i for i in entry["turns"] if title.search(self.history[i].user + " " + self.history[i].assistant)]
        elif entry.get("linked") and place.split()[-1].islower():
            turns = entry["turns"]
        else:
            return []
        out = []
        for i in turns:
            for q in self.turn_places[i]:
                if q != place and q not in out and not self.places[q].get("linked") and self.places[q]["records"]:
                    out.append(q)
        return out[: self.max_sources]

    def _log(self, place: str) -> list[int]:
        turns = [i for i in self.places[place]["turns"] if not self.history[i].images]
        return turns[-self.max_log:] if self.max_log else []

    def build_context(self, history, qa, router=None):
        from ..methods import MemoryContext
        question = strip_round_ids(qa.question) if self.strip_ids else qa.question
        options = qa.options
        option_text = " ".join(str(v) for v in options.values()) if isinstance(options, dict) else ""
        parts = self._parts(question, options)
        places = self._places_in(question) if self.place_index else []
        blocks: list[dict[str, Any]] = []
        used_turns: list[int] = []
        used_records: list[int] = []

        fine = not (self.detail_guard and _DETAIL_Q.search(question))

        def show(rec):
            if not self.compact and fine:
                return rec["text"]
            return render_record(rec["record"], rec["header"], quarter_chars=self.quarter_chars, fine=fine)

        order = looks_in_order(question) if self.part_looks else []
        sources: dict[str, list[str]] = {}
        if self.expand_documents:
            for p in places:
                sources[p] = self._sources(p, as_card=bool(_card_title(p).search(question)))
        if places:
            for k, label in enumerate(parts):
                part_places = [places[k]] if len(places) == len(parts) > 1 else places
                hint = label + " " + question
                want = wanted_look(label) or (wanted_look(question) if len(parts) == 1 else "")
                if not want and len(parts) > 1 and len(order) == len(parts):
                    want = order[k]
                picked = []
                for p in part_places:
                    cands = self.places[p]["records"]
                    if sources.get(p) and self.record_emb is not None:
                        # A card or sheet points at source places: take each source's best records for this part.
                        for q in sources[p]:
                            ranked = self._hybrid(hint, self.record_emb, self.places[q]["records"])
                            ranked.sort(key=lambda r: bool(want) and self.records[r]["look"] not in (want, "unknown"))
                            # All of a source's records in the wanted look (it may have been re-filed), else its best one.
                            match = [r for r in ranked if want and self.records[r]["look"] == want][: self.per_part]
                            picked += match or ranked[:1]
                        if self.places[p].get("linked"):
                            continue
                    if cands and self.record_emb is not None:
                        ranked = self._hybrid(hint, self.record_emb, cands)
                        # Sensor look only reorders: a mislabelled look must not hide the record.
                        ranked.sort(key=lambda r: bool(want) and self.records[r]["look"] not in (want, "unknown"))
                        if self.places[p].get("linked"):
                            # A note's linked records are its whole evidence: keep them all, in time order.
                            picked += sorted(ranked[: self.max_linked])
                        else:
                            picked += ranked[: self.per_part]
                if label and len(parts) > 1:
                    blocks.append({"type": "text", "text": f"=== Evidence for part \"{label}\" ==="})
                for r in picked:
                    if r in used_records:
                        continue
                    used_records.append(r)
                    t = self.records[r]["turn"]
                    blocks.append({"type": "text", "text": show(self.records[r])})
                    if t not in used_turns:
                        used_turns.append(t)
                        blocks.append({"type": "text", "text": "Dialogue:\n" + turn_text(self.history[t])})
            if self.state_log:
                log_places = list(places)
                log_places += [q for p in places for q in sources.get(p, []) if q not in log_places]
                for p in dict.fromkeys(log_places):
                    log = self._log(p)
                    if not log:
                        continue
                    latest = max((i for i in log if _STATE.search(self.history[i].assistant + " " + self.history[i].user)), default=None)
                    lines = [f"=== Discussion log for {p} (oldest to newest) ==="]
                    for i in log:
                        t = self.history[i]
                        tag = " [LATEST STATE]" if i == latest else ""
                        lines.append(f"- {t.date} {t.turn_id}{tag}: User: {t.user} Assistant: {t.assistant}")
                        if i not in used_turns:
                            used_turns.append(i)
                    blocks.append({"type": "text", "text": "\n".join(lines)})
        else:
            sparse = self.bm25.score(question + " " + option_text) if self.bm25 else None
            ranked = self._hybrid(question + " " + option_text, self.turn_emb, list(range(len(self.history))), sparse) if self.history else []
            for t in sorted(ranked[: self.fallback_k]):
                used_turns.append(t)
                blocks.append({"type": "text", "text": turn_text(self.history[t])})
                for r, rec in enumerate(self.records):
                    if rec["turn"] == t:
                        used_records.append(r)
                        blocks.append({"type": "text", "text": show(rec)})

        images: list[str] = []
        if self.verify and _VISUAL_Q.search(question + " " + option_text):
            for r in used_records[: self.max_verify]:
                images.append(self.records[r]["path"])
                blocks.append({"type": "text", "text": f"Original image for record of turn {self.history[self.records[r]['turn']].turn_id}:"})
                blocks.append({"type": "image", "path": self.records[r]["path"]})

        if self.record_caution and not fine and used_records:
            blocks.insert(0, {"type": "text", "text": CAUTION})
        text = "\n\n".join(b["text"] for b in blocks if b["type"] == "text")
        missing_quarters = [
            {"image_path": r["path"], **event}
            for r in self.records for event in r["record"].get("_skipped_quarters", [])
        ]
        # All-history coverage is explicit: a crop omission can affect retrieval,
        # even when that image was not ultimately selected.
        unique_missing = list({(x["image_path"], x["quarter"]): x for x in missing_quarters}.values())
        missing_records = list({r["path"]: {"image_path": r["path"], **r["record"]["_skipped_record"]}
            for r in self.records if "_skipped_record" in r["record"]}.values())
        return MemoryContext(blocks=blocks, text=text, images=images, metadata={
            "geomem_memory_incomplete": bool(unique_missing or missing_records),
            "geomem_skipped_records": missing_records,
            "geomem_skipped_records_scope": "active_history",
            "geomem_record_omission_policy": "user_authorized_record_omission_20261111",
            "geomem_skipped_quarters": unique_missing,
            "geomem_skipped_quarters_scope": "active_history",
            "geomem_tile_omission_policy": "user_authorized_tile_omission_20261111_stream",
            "implementation": PROMPT_VERSION + ("+guard" if self.detail_guard or self.record_caution else ""),
            "detail_guarded": not fine,
            "routing": "place_index" if places else "hybrid_fallback",
            "matched_places": places, "parts": parts,
            "retrieved_turn_ids": [self.history[t].turn_id for t in used_turns],
            "retrieval_eval_eligible": True,
            "history_turns_used": len(used_turns), "images_used": len(images),
        })

    def close(self) -> None:
        self._reset()
