"""Helpers for filtering/featurizing sequence-like columns."""

import pandas as pd


def count_xy_pairs(value):
    """
    Count how many (x, y) pairs are contained in a semicolon-separated sequence.

    Example:
    "1;2;3;4" -> 2 pairs
    """

    if pd.isna(value):
        return 0

    value = str(value).strip()

    if value == "":
        return 0

    parts = [part.strip() for part in value.split(";") if part.strip() != ""]

    numeric_parts = []

    for part in parts:
        try:
            numeric_parts.append(float(part))
        except ValueError:
            continue

    return len(numeric_parts) // 2