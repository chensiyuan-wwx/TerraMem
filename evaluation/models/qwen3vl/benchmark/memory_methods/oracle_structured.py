"""Oracle evidence rendered the way GeoMem renders it (analysis only, not a memory method).

Same evidence as oracle_clues -- exactly the question's gold clue turns -- but each turn is presented as GeoMem
presents a retrieved turn: its structured image record first, then the dialogue text, with original images attached
under GeoMem's own verify rule. Pairing it with oracle_clues isolates the effect of GeoMem's *presentation* while
the evidence set is held fixed; pairing it with GeoMem itself isolates the effect of GeoMem's *retrieval*
(which adds turns beyond the gold clues).

Image records are read from the GeoMem cache and never generated, so this needs no extra model calls for records
and no text encoder. Reads qa.clue_ids by design; never report it as a competing method.
"""
from __future__ import annotations

from typing import Any

from . import geomem as g
from .common import turn_text


class OracleStructuredMethod(g.GeoMemMethod):
    name = "oracle_structured"

    def prepare(self, history, router=None) -> None:
        self._reset()
        self.history = list(history)
        if any(t.images for t in self.history) and router is None:
            raise RuntimeError("Reading GeoMem image records needs the router's config for the cache key")
        self._router = router

    def build_context(self, history, qa, router=None):
        from ..methods import MemoryContext
        router = router or getattr(self, "_router", None)
        question = g.strip_round_ids(qa.question) if self.strip_ids else qa.question
        options = qa.options
        option_text = " ".join(str(v) for v in options.values()) if isinstance(options, dict) else ""

        clues = set(qa.clue_ids or [])
        selected = [t for t in self.history if t.turn_id in clues]
        blocks: list[dict[str, Any]] = []
        paths: list[str] = []
        for turn in selected:
            for j, path in enumerate(turn.images):
                record = self._describe(path, router)          # cache read only
                look = g.pixel_look(path) if self.look_source == "pixels" else g.look_of(record)
                header = (f"[Image record | place: unknown | look: {look} | "
                          f"date: {turn.date} | turn: {turn.turn_id} | image {j + 1}]")
                blocks.append({"type": "text", "text": g.render_record(record, header)})
                paths.append(path)
            blocks.append({"type": "text", "text": "Dialogue:\n" + turn_text(turn)})

        images: list[str] = []
        if self.verify and g._VISUAL_Q.search(question + " " + option_text):
            for path in paths[: self.max_verify]:
                images.append(path)
                blocks.append({"type": "text", "text": f"Original image for record of turn "
                                                       f"{next(t.turn_id for t in selected if path in t.images)}:"})
                blocks.append({"type": "image", "path": path})

        text = "\n\n".join(b["text"] for b in blocks if b["type"] == "text")
        return MemoryContext(blocks=blocks, text=text, images=images, metadata={
            "implementation": "oracle_structured_v1",
            "retrieved_turn_ids": [t.turn_id for t in selected],
            "clues_found": len(selected), "clues_expected": len(clues),
            "retrieval_eval_eligible": False,
            "history_turns_used": len(selected), "images_used": len(images)})
