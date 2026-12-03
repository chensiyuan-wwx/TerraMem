from .llava_onevision_local import LlavaOnevisionRouter
def build_router(config):
    if config.get('router') != 'llava_onevision_local':
        raise ValueError('This isolated project only runs LLaVA-OneVision')
    return LlavaOnevisionRouter(config)
