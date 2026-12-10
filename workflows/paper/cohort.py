"""Read diagnostic source provenance without assigning SAbDab2 membership."""

import pandas as pd


COHORT = "source_cohort"
ORIGINAL = "original"
ADDITIONAL = "additional"

# These markers occur in the original input files and matrix filenames.
_SOURCE_ALIASES = {"train": ORIGINAL, "val83": ADDITIONAL}


def source_cohort(value):
    value = _SOURCE_ALIASES.get(value, value)
    if value not in (ORIGINAL, ADDITIONAL):
        raise ValueError(f"Unknown diagnostic source cohort {value!r}")
    return value


def read_paper_table(path, *, usecols=None, **kwargs):
    if usecols is None:
        table = pd.read_csv(path, **kwargs)
    else:
        columns = set(usecols)
        if COHORT in columns:
            columns.add("split")
        table = pd.read_csv(path, usecols=columns.__contains__, **kwargs)
    table = table.rename(columns={"split": COHORT})
    if COHORT in table:
        table[COHORT] = table[COHORT].map(source_cohort)
    if "agreement_source" in table:
        table["agreement_source"] = table["agreement_source"].replace(
            {"retained_validation": "retained_additional"})
    return table if usecols is None else table.loc[:, usecols]
