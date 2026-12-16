#!/usr/bin/env python3
"""Walk-forward historical evaluation for VBI's experimental probability engine.

Each historical fixture is predicted using only earlier results. This report is
diagnostic: it never switches MODEL_VALIDATED on or approves betting selections.
"""
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from .probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from .market_activation import MODEL_VERSION
except ImportError:
    from probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from market_activation import MODEL_VERSION

MARKET_NAMES = (
    "over_1_5", "over_2_5", "under_2_5", "under_3_5",
    "either_team_to_score", "home_team_to_score", "away_team_to_score",
    "team_to_score", "btts", "straight_win",
)
MIN_OBSERVATIONS_FOR_REVIEW = 100
BACKTEST_LOOKBACK_DAYS = 365
# Fine-grained low-strength candidates help diagnose markets where full Platt
# adjustment is too aggressive. These remain diagnostic and never change live probabilities.
CALIBRATION_CHALLENGER_STRENGTHS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00)


def parse_date(match):
    value = match.get("date")
    if not value:
        return None
