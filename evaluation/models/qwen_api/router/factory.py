from .qwen_api import QwenAPIRouter


def build_router(config):
    if config.get('router') != 'qwen_api':
        raise ValueError('This package accepts only router=qwen_api')
    return QwenAPIRouter(config)
