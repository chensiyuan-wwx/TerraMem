from __future__ import annotations

from typing import Any

from .minicpm_local import MiniCPMV46LocalRouter
from .qwen3vl_local import Qwen3VLLocalRouter


def build_router(config: dict[str, Any]):
    router_type = str(config.get('router') or config.get('type') or '').strip()
    if router_type == 'minicpm_v_4_6_local':
        return MiniCPMV46LocalRouter(config)
    if router_type == 'qwen3_vl_local':
        return Qwen3VLLocalRouter(config)
    raise KeyError(f'Unknown router: {router_type}')
