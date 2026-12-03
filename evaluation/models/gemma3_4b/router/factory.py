from .native_hf import NativeHFRouter


def build_router(config):
    if config.get('router') not in {'idefics3_local','gemma3_local'}:
        raise ValueError('Expected the Idefics3 or Gemma3 local router')
    return NativeHFRouter(config)
