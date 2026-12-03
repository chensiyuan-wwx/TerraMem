from .internvl35_local import InternVL35LocalRouter

def build_router(config):
    if config.get("router") != "internvl35_local":
        raise ValueError("This project only runs InternVL3.5")
    return InternVL35LocalRouter(config)
