"""Conservative classification of football competition labels.

Provider age/gender metadata can appear on either the league or season object.
Keep this module pure so classification rules can be regression-tested without
making network calls to Sportmonks.
"""
import re


def _normalise(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def excluded(*labels):
    """Reject U18/U19 labels wherever they occur in competition metadata."""
    combined = " ".join(_normalise(label) for label in labels)
    return bool(re.search(r"\\b(?:u\\s*18|under\\s*18|u\\s*19|under\\s*19)\\b", combined))


def competition_type(*labels):
    """Classify from explicit league/season labels; default legacy senior men."""
    combined = " ".join(_normalise(label) for label in labels)
    if any(token in combined for token in (
        "women", "woman", "feminine", "femenina", "femenino",
        "femminile", "femmes", "frauen", "ladies", "kvinder",
        "kvinnor", "vrouw", "dames", "donne",
    )):
        return "women"
    if re.search(r"\\b(?:u\\s*21|under\\s*21)\\b", combined):
        return "u21"
    if any(token in combined for token in (
        "amateur", "regional", "county", "district", "non league",
    )):
        return "amateur"
    return "men"
