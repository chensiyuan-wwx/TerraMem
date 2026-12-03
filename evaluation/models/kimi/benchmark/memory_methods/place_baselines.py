"""Three simple place- and state-aware memory baselines (2026-11-16).

Each one targets the two problems that general-purpose memories handle poorly in remote-sensing dialogue --
look-alike places being confused with the asked place, and a place's reading being revised over time -- with a
standard design from the agent-memory literature:

  place_profile    one rolling text profile per place, rewritten by the backbone after every session that
                   discusses the place, recording revisions (entity-profile memory, MemoryBank style)
  temporal_graph   (entity, attribute, value, date) facts extracted by the backbone per session; a newer value of
                   the same entity attribute invalidates the older one (temporal knowledge graph, Zep style)
  retrieve_verify  dense retrieval of candidate turns, then a backbone check that keeps only passages about the
                   asked place and flags readings revised later (retrieve-then-verify, Self-RAG / CRAG style)

Shared fairness rules (same as GeoMem): place names are recognised with GeoMem's surface rule; round and session
identifiers are removed from the question before matching; only the backbone's own outputs and the dialogue text
are used (no dataset captions, tags or clue ids). Backbone outputs are cached by prompt, inputs and router config.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from .common import TextEncoder, turn_text
from .geomem import _parse_json, candidate_places, strip_round_ids


# ---------------------------------------------------------------- shared helpers
def assign_places(history) -> list[list[str]]:
    """Places each turn talks about; a turn naming none inherits the session's most recent named places."""
    found = [list(dict.fromkeys(candidate_places(t.user + " " + t.assistant))) for t in history]
    freq = collections.Counter(p for f in found for p in f)
    session_places: dict[str, list[str]] = {}
    out = []
    for t, f in zip(history, found):
        f = sorted(f, key=lambda p: -freq[p])
        if f:
            session_places[t.session_id] = f
        out.append(f or session_places.get(t.session_id, []))
    return out


def places_in(text: str, known) -> list[str]:
    hits = []
    for p in known:
        m = re.search(rf"(?<![\w-]){re.escape(p)}(?![\w-])", text or "", flags=re.I)
        if m:
            hits.append((m.start(), p))
    names = list(dict.fromkeys(p for _, p in sorted(hits)))
    return [p for p in names if not any(p != q and p.lower() in q.lower().split() for q in names)]


def sessions_in_order(history) -> list[tuple[str, str, list[int]]]:
    """(session_id, date, turn indices) in order of first appearance."""
    order: dict[str, list[int]] = {}
    for i, t in enumerate(history):
        order.setdefault(t.session_id, []).append(i)
    return [(sid, history[idx[0]].date, idx) for sid, idx in order.items()]


def dialogue_line(t, limit: int = 0) -> str:
    s = f"User: {t.user}\nAssistant: {t.assistant}"
    return s if not limit or len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " ..."


class _Cache:
    def __init__(self, root: str, router):
        self.root = Path(root)
        self.router_key = json.dumps(getattr(router, "config", {}), sort_keys=True, default=str)

    def get(self, prompt: str, images: list[str], tokens: int, fn):
        h = hashlib.sha256()
        h.update(json.dumps([prompt, tokens, self.router_key]).encode())
        for p in images:
            h.update(Path(p).read_bytes())
        target = self.root / f"{h.hexdigest()}.json"
        if target.exists():
            return json.loads(target.read_text(encoding="utf-8"))["out"]
        out = fn()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"out": out}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return out


def _encoder(config):
    return TextEncoder(str(config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2")),
                       device=config.get("embedding_device", "cpu"))


def _dense_top(encoder, emb, query: str, k: int) -> list[int]:
    if emb is None or len(emb) == 0:
        return []
    q = encoder.encode(query)
    score = (emb * q[None, :]).sum(1)          # element-wise: avoids a BLAS mat-vec crash seen on some hosts
    return [int(i) for i in np.argsort(-score)[:k]]


def _context(blocks, meta):
    from ..methods import MemoryContext
    text = "\n\n".join(b["text"] for b in blocks if b["type"] == "text")
    images = [b["path"] for b in blocks if b["type"] == "image"]
    meta = {**meta, "images_used": len(images)}
    return MemoryContext(blocks=blocks, text=text, images=images, metadata=meta)


# ---------------------------------------------------------------- 1) place profile
PROFILE_PROMPT = """You keep a short profile of one remote-sensing site in an analyst's archive.
Site: {place}

Current profile (empty if new):
{profile}

New session on {date} about {place}:
{turns}

Rewrite the profile of {place} in at most {words} words. Keep what is still true and add the new observations \
(scene, layout, objects, tone, boundaries, sensor). If this session revises an earlier reading, give the current \
reading and note the change as "(revised {date}; earlier: ...)". Write only the profile text."""


class PlaceProfileMethod:
    name = "place_profile"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.name = str(self.config.get("name", "place_profile"))
        self.words = int(self.config.get("profile_words", 150))
        self.tokens = int(self.config.get("profile_max_new_tokens", 256))
        self.max_images = int(self.config.get("images_per_update", 2))
        self.turn_chars = int(self.config.get("turn_chars", 1200))
        self.fallback_k = int(self.config.get("fallback_top_k", 2))
        self.max_places = int(self.config.get("max_places", 6))
        self.cache_dir = str(self.config.get("cache_dir", "cache/place_profile_v1"))
        self.profiles: dict[str, dict[str, str]] = {}

    def prepare(self, history, router=None) -> None:
        self.history = list(history)
        self.profiles = {}
        if router is None:
            raise RuntimeError("place_profile writes profiles with the backbone; a router is required")
        cache = _Cache(self.cache_dir, router)
        tp = assign_places(self.history)
        self.updates = 0
        for _sid, date, idx in sessions_in_order(self.history):
            places = list(dict.fromkeys(p for i in idx for p in tp[i]))
            for place in places:
                turns = [i for i in idx if place in tp[i]]
                images = [p for i in turns for p in self.history[i].images][: self.max_images]
                prompt = PROFILE_PROMPT.format(
                    place=place, profile=self.profiles.get(place, {}).get("text", "") or "(empty)", date=date,
                    words=self.words, turns="\n".join(dialogue_line(self.history[i], self.turn_chars) for i in turns))
                text = cache.get(prompt, images, self.tokens, lambda: router.generate_auxiliary(
                    text=prompt, image_paths=images, max_new_tokens=self.tokens))
                self.profiles[place] = {"text": str(text).strip(), "updated": date}
                self.updates += 1
        self.names = list(self.profiles)
        self.encoder = _encoder(self.config) if self.names else None
        self.emb = self.encoder.encode([f"{p}: {self.profiles[p]['text']}" for p in self.names]) if self.names else None

    def build_context(self, history, qa, router=None):
        q = strip_round_ids(qa.question)
        names = places_in(q, self.names)[: self.max_places]
        routed = bool(names)
        if not names:
            names = [self.names[i] for i in _dense_top(self.encoder, self.emb, q, self.fallback_k)]
        blocks = [{"type": "text", "text": f"Site profile: {p} (last updated {self.profiles[p]['updated']})\n"
                                           f"{self.profiles[p]['text']}"} for p in names]
        return _context(blocks, {"implementation": "place_profile_v1", "retrieved_memory_ids": names,
                                 "place_routed": routed, "retrieval_eval_eligible": False,
                                 "history_turns_used": 0})

    def close(self) -> None:
        self.profiles, self.history = {}, []


# ---------------------------------------------------------------- 2) temporal graph
ATTRIBUTES = ["scene type", "layout", "land cover", "water", "vegetation", "built structures", "objects",
              "tone or texture", "boundary or extent", "condition or state", "sensor", "other"]

FACT_PROMPT = """Extract facts about named remote-sensing sites from one archive session dated {date}.
Site names in this session: {names}

Session:
{turns}

Return JSON {{"facts": [{{"entity": "<site name>", "attribute": "<one of: {attrs}>", "value": "<short statement>"}}]}} \
with at most {k} facts. Use the site names exactly as written. Return only the JSON."""


class TemporalGraphMethod:
    name = "temporal_graph"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.name = str(self.config.get("name", "temporal_graph"))
        self.tokens = int(self.config.get("fact_max_new_tokens", 384))
        self.k = int(self.config.get("facts_per_session", 8))
        self.turn_chars = int(self.config.get("turn_chars", 1200))
        self.max_facts = int(self.config.get("max_facts", 40))
        self.fallback_k = int(self.config.get("fallback_top_k", 15))
        self.cache_dir = str(self.config.get("cache_dir", "cache/temporal_graph_v1"))
        self.facts: list[dict[str, Any]] = []

    def prepare(self, history, router=None) -> None:
        self.history = list(history)
        self.facts = []
        if router is None:
            raise RuntimeError("temporal_graph extracts facts with the backbone; a router is required")
        cache = _Cache(self.cache_dir, router)
        tp = assign_places(self.history)
        current: dict[tuple[str, str], int] = {}
        self.parse_failures = 0
        for _sid, date, idx in sessions_in_order(self.history):
            names = list(dict.fromkeys(p for i in idx for p in tp[i]))
            prompt = FACT_PROMPT.format(date=date, names=", ".join(names) or "(none named; use the names as written)",
                                        turns="\n".join(dialogue_line(self.history[i], self.turn_chars) for i in idx),
                                        attrs=", ".join(ATTRIBUTES), k=self.k)
            raw = cache.get(prompt, [], self.tokens, lambda: router.generate_auxiliary(
                text=prompt, image_paths=[], max_new_tokens=self.tokens))
            parsed = _parse_json(str(raw)) or {}
            items = parsed.get("facts") if isinstance(parsed, dict) else None
            if not isinstance(items, list):
                self.parse_failures += 1
                continue
            for it in items[: self.k]:
                if not isinstance(it, dict) or not str(it.get("value", "")).strip():
                    continue
                ent = str(it.get("entity", "")).strip()
                ent = next((n for n in names if n.lower() == ent.lower()), ent or (names[0] if names else "unknown"))
                attr = str(it.get("attribute", "other")).strip().lower()
                attr = attr if attr in ATTRIBUTES else "other"
                fact = {"entity": ent, "attribute": attr, "value": str(it["value"]).strip(), "valid_from": date,
                        "invalid_at": None}
                key = (ent.lower(), attr)
                if attr != "other" and key in current:
                    self.facts[current[key]]["invalid_at"] = date
                if attr != "other":
                    current[key] = len(self.facts)
                self.facts.append(fact)
        self.entities = list(dict.fromkeys(f["entity"] for f in self.facts))
        self.encoder = _encoder(self.config) if self.facts else None
        self.emb = self.encoder.encode([self._line(f) for f in self.facts]) if self.facts else None

    @staticmethod
    def _line(f) -> str:
        status = f"superseded {f['invalid_at']}" if f["invalid_at"] else "current"
        return f"- [{f['entity']} | {f['attribute']} | valid from {f['valid_from']} | {status}] {f['value']}"

    def build_context(self, history, qa, router=None):
        q = strip_round_ids(qa.question)
        names = places_in(q, self.entities)
        routed = bool(names)
        if names:
            wanted = {n.lower() for n in names}
            chosen = [i for i, f in enumerate(self.facts) if f["entity"].lower() in wanted][-self.max_facts:]
        else:
            chosen = sorted(_dense_top(self.encoder, self.emb, q, self.fallback_k))
        text = "Archive facts (chronological):\n" + "\n".join(self._line(self.facts[i]) for i in chosen)
        return _context([{"type": "text", "text": text}] if chosen else [],
                        {"implementation": "temporal_graph_v1", "retrieved_memory_ids": [str(i) for i in chosen],
                         "place_routed": routed, "retrieval_eval_eligible": False, "history_turns_used": 0})

    def close(self) -> None:
        self.facts, self.history = [], []


# ---------------------------------------------------------------- 3) retrieve then verify
VERIFY_PROMPT = """Question about an archive of remote-sensing sessions:
{q}

Retrieved passages:
{passages}

Which passages are about the same site (place) the question asks about? Among those, which readings were revised by \
a later passage about the same site? Return JSON {{"relevant": [passage numbers], "revised": [passage numbers]}}. \
Return only the JSON."""


class RetrieveVerifyMethod:
    name = "retrieve_verify"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.name = str(self.config.get("name", "retrieve_verify"))
        self.candidates = int(self.config.get("candidates", 12))
        self.keep = int(self.config.get("keep", 6))
        self.fallback_k = int(self.config.get("fallback_top_k", 4))
        self.max_images = int(self.config.get("max_images", 4))
        self.passage_chars = int(self.config.get("passage_chars", 400))
        self.tokens = int(self.config.get("verify_max_new_tokens", 96))
        self.cache_dir = str(self.config.get("cache_dir", "cache/retrieve_verify_v1"))

    def prepare(self, history, router=None) -> None:
        self.history = list(history)
        self.encoder = _encoder(self.config) if self.history else None
        self.emb = self.encoder.encode([turn_text(t) for t in self.history]) if self.history else None
        self.cache = _Cache(self.cache_dir, router)

    def build_context(self, history, qa, router=None):
        q = strip_round_ids(qa.question)
        cand = _dense_top(self.encoder, self.emb, q, self.candidates)
        passages = "\n".join(f"[{n}] ({self.history[i].date}) {dialogue_line(self.history[i], self.passage_chars)}"
                             for n, i in enumerate(cand, 1))
        prompt = VERIFY_PROMPT.format(q=q, passages=passages)
        try:
            raw = self.cache.get(prompt, [], self.tokens, lambda: router.generate_auxiliary(
                text=prompt, image_paths=[], max_new_tokens=self.tokens))
        except Exception:
            raw = "{}"  # verification call failed (e.g. runaway generation); treat as unverified, keep going
        parsed = _parse_json(str(raw)) or {}

        def nums(key):
            v = parsed.get(key) if isinstance(parsed, dict) else None
            out = []
            for x in v if isinstance(v, list) else []:
                try:
                    n = int(x)
                except (TypeError, ValueError):
                    continue
                if 1 <= n <= len(cand) and cand[n - 1] not in out:
                    out.append(cand[n - 1])
            return out

        kept, revised = nums("relevant")[: self.keep], set(nums("revised"))
        verified = bool(kept)
        if not kept:
            kept = cand[: self.fallback_k]
        blocks, n_img = [], 0
        for i in sorted(kept):
            t = self.history[i]
            tag = "[Reading revised later] " if i in revised else ""
            blocks.append({"type": "text", "text": tag + turn_text(t)})
            for p in t.images:
                if n_img < self.max_images:
                    blocks.append({"type": "image", "path": p})
                    n_img += 1
        return _context(blocks, {"implementation": "retrieve_verify_v1",
                                 "retrieved_turn_ids": [self.history[i].turn_id for i in kept],
                                 "candidate_turn_ids": [self.history[i].turn_id for i in cand],
                                 "revised_turn_ids": [self.history[i].turn_id for i in kept if i in revised],
                                 "verified": verified, "retrieval_eval_eligible": True,
                                 "history_turns_used": len(kept)})

    def close(self) -> None:
        self.history, self.emb = [], None
