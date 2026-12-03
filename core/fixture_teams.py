"""Shared normalization for fixture team names."""


def fixture_team_names(values):
    """Strip surrounding whitespace while preserving missing values."""
    return values.astype("string").str.strip()
