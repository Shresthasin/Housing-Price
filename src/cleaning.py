import re
import numpy as np
import pandas as pd

# Conversion factors to square feet
SQFT = {
    "ropani": 5476.0,
    "aana": 342.25,     # 1 ropani = 16 aana
    "paisa": 85.5625,   # 1 aana = 4 paisa
    "daam": 21.390625,  # 1 paisa = 4 daam
    "dhur": 182.25,
    "kattha": 3645.0,
    "bigha": 72900.0,
}
ROPANI_FIRST = [SQFT["ropani"], SQFT["aana"], SQFT["paisa"], SQFT["daam"]]
AANA_FIRST = [SQFT["aana"], SQFT["paisa"], SQFT["daam"]]


def area_to_sqft(text):
    """Convert area text like '0-2-2-2 Aana', '3-1-1 Aana' or '10 Aana' to
    square feet. Returns NaN if the text is missing or can't be read safely."""
    if pd.isna(text):
        return np.nan
    t = str(text).strip().lower()
    m = re.match(r"^([\d.\-]+)\s*(.*)$", t)
    if not m:
        return np.nan
    nums, unit = m.groups()
    if not re.match(r"^[a-z]", unit):          # malformed, e.g. '0-2 -0-2 Aana'
        return np.nan
    if nums.count(".") >= 2:                   # dots typed as separators: '4.9.0.0'
        nums = nums.replace(".", "-")
    try:                                       # empty parts ('0-17-0-') count as 0
        parts = [float(x) if x != "" else 0.0 for x in nums.split("-")]
    except ValueError:
        return np.nan
    if len(parts) > 1:
        # 4 parts: ropani-aana-paisa-daam, whatever the label says.
        # 2-3 parts labelled Aana: aana-paisa-daam (checked against price per aana).
        # 2-3 parts labelled Ropani: ropani-aana-paisa.
        if len(parts) <= 3 and "aana" in unit:
            factors = AANA_FIRST
        else:
            factors = ROPANI_FIRST
        if len(parts) > len(factors):
            return np.nan
        return sum(p * f for p, f in zip(parts, factors))
    if "sq" in unit and "feet" in unit:
        return parts[0]
    if "meter" in unit:
        return parts[0] * 10.7639
    for key in SQFT:
        if key in unit:
            return parts[0] * SQFT[key]
    return np.nan                              # e.g. 'Haat' is ambiguous
