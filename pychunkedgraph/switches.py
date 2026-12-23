"""How an on-or-off setting of the environment reads, the same for every setting."""

import os
import warnings

# The spellings of a setting, each read as on or off; unset or empty is on.
_SPELLINGS = {
    "": True,
    **dict.fromkeys(("1", "true", "yes", "on"), True),
    **dict.fromkeys(("0", "false", "no", "off"), False),
}


def on(name: str) -> bool:
    """Whether the setting `name` is on, case and spaces ignored. An unknown value warns
    and reads as on, so a typo never turns anything off unseen.
    """
    value = os.environ.get(name, "")
    known = _SPELLINGS.get(value.strip().lower())
    if known is None:
        warnings.warn(f"{name}={value!r} is unknown; it stays on")
        return True
    return known
