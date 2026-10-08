import importlib

NAMES = ("medagent",)
_MODS = {}


def is_pilot(name):
    return name in NAMES


def mod(name):
    if name not in _MODS:
        _MODS[name] = importlib.import_module(f"itr.benchmarks.{name}")
    return _MODS[name]


def owner(env_mode):
    for n in NAMES:
        if env_mode == n:
            return n
        try:
            m = mod(n)
        except ImportError:
            continue
        if env_mode in getattr(m, "ENV_MODES", {}):
            return n
    return None


def make_env(env_mode):
    return mod(owner(env_mode)).make_env(env_mode)
