"""GeoMem v4 with image records written by ANOTHER backbone (analysis only).

Identical to GeoMem (same retrieval, routing, logs and answer prompt); the only change is where the structured
image records come from: they are read, never generated, from a record cache built by another backbone
(e.g. Qwen3-VL-8B records used by Gemma3-4B). Separates "the backbone wrote poor records" from "the backbone
cannot use good evidence".

Config: foreign_records_dir (that backbone's cache/geomem_v1 directory) and foreign_router_config (that
backbone's model config dict exactly as recorded in its GeoMem run config.json), plus the usual GeoMem keys.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import geomem as g


class GeoMemForeignRecordsMethod(g.GeoMemMethod):
    name = "geomem_foreign_records"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.foreign_dir = Path(str(self.config["foreign_records_dir"]))
        self.foreign_router_config = dict(self.config["foreign_router_config"])

    def _describe(self, path: str, router) -> dict[str, Any]:
        provenance = json.dumps([g.PROMPT_VERSION, self.structured, self.tiles, g.RECORD_PROMPT, g.FREE_PROMPT,
                                 g.TILE_PROMPT, self.record_tokens, self.tile_tokens, self.foreign_router_config],
                                sort_keys=True, default=str)
        key = hashlib.sha256(provenance.encode() + Path(path).read_bytes()).hexdigest()
        target = self.foreign_dir / "records" / f"{key}.json"
        if not target.is_file():
            raise FileNotFoundError(f"No foreign record for {path} ({target}); foreign records are never generated here")
        record = json.loads(target.read_text(encoding="utf-8"))
        if self.structured and "free_text" in record:
            parsed = g._parse_json(record["free_text"])
            if parsed is not None:
                record = {**parsed, **({"quarters": record["quarters"]} if "quarters" in record else {})}
        return record
