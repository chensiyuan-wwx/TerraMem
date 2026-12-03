from .kimi_api import KimiAPIRouter


def build_router(config):
    if config.get('router') != 'kimi_api':
        raise ValueError('This package accepts only router=kimi_api')
    return KimiAPIRouter(config)
