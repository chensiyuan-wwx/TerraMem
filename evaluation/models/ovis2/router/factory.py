from .ovis2_local import Ovis2Router
def build_router(config):
    if config.get('router') != 'ovis2_local':
        raise ValueError('This isolated project only runs Ovis2-8B')
    return Ovis2Router(config)
