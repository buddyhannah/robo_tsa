"""Unit conversion for ASP values.

One table per canonical unit. Units are short strings the schema uses in
`attributes.<name>.unit`; the LLM picks one from that list, step1 converts it
to the canonical unit, and step2 encodes the result as a scaled int.
"""
# canonical unit -> {unit: factor to the canonical unit}
CONVERT = {
    "ml": {
        "ml": 1, "cl": 10, "dl": 100, "l": 1000,
        "oz": 100 / 3.4, "tsp": 4.92892, "tbsp": 14.7868,
        "cup": 236.588, "pt": 473.176, "qt": 946.353, "gal": 3785.41,
    },
    "kg": {
        "kg": 1, "mg": 1e-6, "g": 0.001, "t": 1000,
        "lb": 0.45359237, "oz": 0.028349523125,
    },
    "in": {
        "in": 1, "mm": 1 / 25.4, "cm": 1 / 2.54, "ft": 12, "yd": 36, "m": 39.3701,
    },
    "%":   {"%": 1, "proof": 0.5},
    "count": {"count": 1, "pair": 2, "dozen": 12},
    "wh":  {"wh": 1, "kwh": 1000, "mwh": 0.001},
    "v":   {"v": 1, "kv": 1000, "mv": 0.001},
}


def factor(unit: str, canon: str) -> float:
    """Multiplier that converts `unit` to `canon`. Raises on unknown units."""
    table = CONVERT.get(canon)
    if table is None:
        raise ValueError(f"unknown canonical unit {canon!r}")
    try:
        return table[unit]
    except KeyError:
        raise ValueError(f"unit {unit!r} cannot be converted to {canon!r}; "
                         f"known: {', '.join(table)}") from None