"""Type checks shared by the experiment and evaluation config readers.

Each error names the setting path, e.g. "adaround.steps must be an integer >= 1".
"""

import math


def check_mapping(value, path, *, allowed=None, required=()):
    """Return ``value`` when it is a mapping with the required keys and no others."""
    if not isinstance(value, dict):
        raise ValueError(path + " must be a mapping")
    missing = set(required) - value.keys()
    unknown = value.keys() - allowed if allowed is not None else set()
    if missing or unknown:
        kind, keys = ("Missing", missing) if missing else ("Unknown", unknown)
        raise ValueError(
            kind
            + " setting(s): "
            + ", ".join(f"{path}.{k}" for k in sorted(keys, key=str))
        )
    return value


def check_device(value, path, *, allow_run=False):
    if not isinstance(value, str) or not (
        value == "cpu"
        or allow_run
        and value == "run"
        or value.startswith("cuda:")
        and value[5:].isdigit()
    ):
        choices = "run, cpu or cuda:N" if allow_run else "cpu or cuda:N"
        raise ValueError(f"{path} must be {choices}")


def check_integer(value, path, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path} must be an integer >= {minimum}")


def check_boolean(value, path):
    if type(value) is not bool:
        raise ValueError(f"{path} must be boolean (true or false)")


def check_number(value, path):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{path} must be a finite number")
