"""Explicit answer-side windowing, independent of gold answers and clues."""
from dataclasses import replace
import hashlib
import json

POLICY = 'keep_suffix_complete_memory_units_v1_20261023'


def _ownership(blocks, history):
    # Exact matching avoids treating a quoted 'Turn:' in content as a boundary.
    from benchmark.memory_methods.common import turn_text
    by_text = {turn_text(t): str(t.turn_id) for t in history}
    present = {by_text[b['text']] for b in blocks
               if b.get('type') == 'text' and b.get('text') in by_text}
    image_owners = {}
    for t in history:
        if str(t.turn_id) in present:
            for path in t.images:
                image_owners.setdefault(str(path), set()).add('turn:' + str(t.turn_id))
    owners, order, turn_ids = [], [], {}
    current = None
    for i, block in enumerate(blocks):
        if block.get('type') == 'text' and block.get('text') in by_text:
            turn_id = by_text[block['text']]
            current = 'turn:' + turn_id
            own = {current}
            turn_ids[current] = turn_id
        elif block.get('type') == 'text' and block.get('text', '').startswith('Visual caption: ') and current:
            own = {current}
        elif block.get('type') == 'image' and str(block.get('path')) in image_owners:
            candidates = image_owners[str(block['path'])]
            own = {current} if current in candidates else candidates
        else:
            own = {'block:' + str(i)}
            current = None
        owners.append(own)
        # Register turn units when their text appears, not at moved image blocks.
        for unit in sorted(own):
            if unit not in order:
                order.append(unit)
    return owners, order, turn_ids


def fit_context(router, ctx, qa, history, limit):
    budget = int(router.max_new_tokens)
    def measure(blocks, original=False):
        # Empty replacement must NOT fall back to the original unbounded text.
        prompt, paths = router._build_prompt(
            qa.question, ctx.text if original else '',
            ctx.images if original else [], qa.options, blocks)
        tokens, _ = router._tokens(prompt, paths)
        return int(tokens.input_ids.shape[1]), prompt, paths

    before, _, original_paths = measure(ctx.blocks, original=True)
    blocks = ctx.blocks or ([{'type': 'image', 'path': p} for p in ctx.images]
                            + ([{'type': 'text', 'text': ctx.text}] if ctx.text else []))
    owners, order, turn_ids = _ownership(blocks, history)
    dropped = []
    kept_blocks = blocks
    after = before
    final_paths = original_paths
    if before + budget > limit:
        empty_n, _, _ = measure([])
        if empty_n + budget > limit:
            raise ValueError(f'Question/options alone exceed context window: {empty_n}+{budget}>{limit}')
        for unit in order:
            dropped.append(unit)
            remaining = set(order) - set(dropped)
            kept_blocks = [b for b, own in zip(blocks, owners) if own & remaining]
            after, _, final_paths = measure(kept_blocks)
            if after + budget <= limit:
                break
        if after + budget > limit:
            raise ValueError('Could not fit memory under the explicit context-window policy')
        print(f'Context window: {before}->{after} input tokens; removed {len(dropped)}/{len(order)} complete memory units', flush=True)
    remaining = [u for u in order if u not in dropped]
    retained_ids = [turn_ids[u] for u in remaining if u in turn_ids]
    removed_ids = [turn_ids[u] for u in dropped if u in turn_ids]
    window = dict(policy=POLICY, context_limit=limit, output_token_budget=budget,
                  truncated=bool(dropped), original_input_tokens=before, input_tokens=after,
                  original_memory_units=len(order), kept_memory_units=len(remaining),
                  dropped_memory_units=len(dropped), kept_turn_ids=retained_ids,
                  dropped_turn_ids=removed_ids, dropped_unit_keys=dropped,
                  all_memory_dropped=bool(order) and not remaining,
                  original_images=len(original_paths), presented_images=len(final_paths),
                  actual_blocks_sha256=hashlib.sha256(json.dumps(kept_blocks, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    meta = {**ctx.metadata, 'context_window': window,
            'presented_turn_ids': retained_ids,
            'presented_turn_ids_complete': len(turn_ids) == len(order)}
    if not dropped:
        return replace(ctx, metadata=meta)
    # Retrieval metadata remains the pre-window result; presented_turn_ids is distinct.
    if len(turn_ids) == len(order):
        meta['history_turns_before_window'] = meta.get('history_turns_used')
        meta['history_turns_used'] = len(retained_ids)
    meta['images_used'] = len(final_paths)
    return replace(ctx, blocks=kept_blocks,
                   text='\n'.join(b.get('text', '') for b in kept_blocks if b.get('type') == 'text'),
                   images=final_paths, metadata=meta)
