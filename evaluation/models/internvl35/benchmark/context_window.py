"""Native-window FC: keep a recent suffix of complete history turns."""
import importlib
from .memory_methods.common import build_blocks
from .methods import MemoryContext

POLICY = 'recent_complete_turns_v1'


def fit_fc_context(ctx, history, qa, router, method):
    policy = method.config.get('context_window_policy')
    if policy is None:
        return ctx
    if policy != POLICY or method.name not in {'full_context_text', 'full_context_multimodal'}:
        raise ValueError('Unsupported context window policy or method')
    if method.config.get('max_turns', 0) or method.config.get('max_images', 0):
        raise ValueError('Window policy requires unrestricted source history')
    router._ensure_loaded()
    model = router._model
    module = importlib.import_module(type(model).__module__)
    limit = min(int(router.config.get('max_context_tokens', 40960)),
                int(model.config.llm_config.max_position_embeddings))
    budget = limit - router.max_new_tokens

    def count(context):
        prompt, paths = router._build_prompt(qa.question, context.text, context.images, qa.options, context.blocks)
        template = module.get_conv_template(model.template)
        template.system_message = model.system_message
        template.append_message(template.roles[0], prompt)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        for _ in paths:
            query = query.replace('<image>', '<img>' + '<IMG_CONTEXT>' * model.num_image_token + '</img>', 1)
        return len(router._tokenizer(query, truncation=False, verbose=False).input_ids)

    n = len(history)
    before = count(ctx)
    start = 0
    after = before
    if before > budget:
        captions = getattr(method, 'captions', {})
        visual = method.name == 'full_context_multimodal'

        def suffix(index):
            blocks, text, images = build_blocks(history[index:], captions, include_images=visual)
            # An empty list triggers _build_prompt's text-only fallback.
            return MemoryContext(blocks=blocks, text=text, images=images, metadata=dict(ctx.metadata))

        empty = suffix(n)
        if count(empty) > budget:
            raise ValueError('Question/options alone exceed the native context budget; no question truncation allowed')
        low, high = 1, n
        while low < high:
            mid = (low + high) // 2
            if count(suffix(mid)) <= budget:
                high = mid
            else:
                low = mid + 1
        start = low
        ctx = suffix(start)
        after = count(ctx)
        if after > budget:
            raise AssertionError('Window fitting failed')
    ctx.metadata = dict(ctx.metadata)
    ctx.metadata.update(history_turns_used=n-start, images_used=len(ctx.images),
        context_window_policy=POLICY, context_limit_tokens=limit,
        reserved_output_tokens=router.max_new_tokens,
        input_tokens_before_window=before, input_tokens_after_window=after,
        history_turns_before_window=n, dropped_history_turns=start,
        dropped_turn_ids=[t.turn_id for t in history[:start]],
        context_truncated=bool(start))
    return ctx
