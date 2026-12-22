"""Name normalisation recovered from the archived corpus preparation.

Species/family/genus assignments are read from the frozen GBIF name cache;
this release never silently refreshes taxonomy over the network.
"""


def _clean_name(raw: str) -> str:
    """Normalise whitespace and remove the listed infraspecific markers."""
    if not isinstance(raw, str):
        return ""
    s = " ".join(raw.split())
    for marker in (" var. ", " subsp. ", " ssp. ", " f. ", " ×"):
        if marker in s:
            s = s.split(marker)[0]
    return s.strip()
