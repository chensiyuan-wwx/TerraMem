from .minimax_api import MiniMaxAPIRouter


def build_router(config):
    if config.get('router') != 'minimax_api':
        raise ValueError('This package accepts only router=minimax_api')
    return MiniMaxAPIRouter(config)
