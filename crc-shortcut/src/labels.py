from __future__ import annotations

# The shared 7-class space used for every experiment in this project.
SHARED_CLASSES = ["ADI", "BACK", "DEB", "LYM", "NORM", "STR", "TUM"]
CLASS_TO_IDX = {c: i for i, c in enumerate(SHARED_CLASSES)}

SHARED_CLASS_LONG = {
    "ADI": "adipose tissue",
    "BACK": "background / empty",
    "DEB": "debris",
    "LYM": "lymphocytes",
    "NORM": "normal colon mucosa",
    "STR": "cancer-associated stroma",
    "TUM": "adenocarcinoma epithelium",
}

# --- Dataset A: NCT-CRC-HE folder name -> shared class -------------------
# MUC (mucus) and MUS (smooth muscle) have no counterpart in CRC-5000.
NCT_TO_SHARED = {
    "ADI": "ADI",
    "BACK": "BACK",
    "DEB": "DEB",
    "LYM": "LYM",
    "MUC": None,
    "MUS": None,
    "NORM": "NORM",
    "STR": "STR",
    "TUM": "TUM",
}

# --- Dataset B: CRC-5000 folder name -> shared class ---------------------
# Folders ship as "01_TUMOR", "02_STROMA", ... ; we match on the suffix.
# COMPLEX is a heterogeneous stroma/tumour mixture with no clean NCT analogue.
CRC5000_TO_SHARED = {
    "TUMOR": "TUM",
    "STROMA": "STR",
    "COMPLEX": None,
    "LYMPHO": "LYM",
    "DEBRIS": "DEB",
    "MUCOSA": "NORM",
    "ADIPOSE": "ADI",
    "EMPTY": "BACK",
}


def normalise_folder(name: str) -> str:
    """Strip the numeric prefix CRC-5000 uses ('01_TUMOR' -> 'TUMOR')."""
    stem = name.strip()
    if "_" in stem and stem.split("_", 1)[0].isdigit():
        stem = stem.split("_", 1)[1]
    return stem.upper()


def folder_to_shared(name: str, dataset: str) -> str | None:
    """Map a raw class-folder name to a shared class, or None to drop it."""
    key = normalise_folder(name)
    table = NCT_TO_SHARED if dataset == "nct" else CRC5000_TO_SHARED
    return table.get(key)
