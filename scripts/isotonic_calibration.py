"""Chronological, shrinkage-regularised isotonic calibration challenger.

This is diagnostic-only. The mapping is fitted on earlier observations and is
never allowed to modify production probabilities or activate a market.
"""
import math
from datetime import date, datetime


def _valid(rows):
    """Validate arbitrary row input without allowing malformed shapes to crash."""
    if not isinstance(rows, (list, tuple)):
        return False
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return False
        p, y = row
        if (not isinstance(p, (int, float)) or isinstance(p, bool)
                or not math.isfinite(p) or not 0 <= p <= 1
                or not isinstance(y, int) or isinstance(y, bool) or y not in (0, 1)):
            return False
    return True


def _fit_bins(rows, minimum_bin=30):
    if len(rows) < minimum_bin * 3 or not _valid(rows):
        return None
    ordered = sorted(rows, key=lambda row: row[0])
    # Equal-frequency initial bins; merge a short tail into the previous bin.
    count = max(3, min(12, len(ordered) // minimum_bin))
    bins = []
    for i in range(count):
        part = ordered[i * len(ordered) // count:(i + 1) * len(ordered) // count]
        if not part:
            continue
        bins.append([sum(p for p, _ in part) / len(part),
                     sum(y for _, y in part) / len(part), len(part)])
    if len(bins) < 3 or any(b[2] < minimum_bin for b in bins):
        return None
    # Pool-adjacent-violators: enforce a monotone probability mapping.
    pooled = []
    for mean_p, rate, n in bins:
        pooled.append([mean_p, rate, n])
        while len(pooled) > 1 and pooled[-2][1] > pooled[-1][1]:
            right = pooled.pop()
            left = pooled.pop()
            total = left[2] + right[2]
            pooled.append([(left[0]*left[2] + right[0]*right[2])/total,
                           (left[1]*left[2] + right[1]*right[2])/total, total])
    if len(pooled) < 2:
        return None
    return [(p, rate) for p, rate, _ in pooled]


def _apply(rows, mapping, shrinkage):
    result = []
    for p, y in rows:
        nearest = min(mapping, key=lambda item: abs(item[0] - p))
        calibrated = (1.0 - shrinkage) * p + shrinkage * nearest[1]
        result.append((max(1e-6, min(1-1e-6, calibrated)), y))
    return result


def _metrics(rows, reference_rate=None):
    """Return a stable metric schema; empty or degenerate samples fail closed."""
    if not rows:
        return {"observations": 0, "brierScore": None, "logLoss": None,
                "equalFrequencyExpectedCalibrationError": None,
                "equalFrequencyMaximumCalibrationGap": None,
                "brierSkillVsTrainingBaseRate": None}
    if not _valid(rows):
        return {"observations": len(rows), "brierScore": None, "logLoss": None,
                "equalFrequencyExpectedCalibrationError": None,
                "equalFrequencyMaximumCalibrationGap": None,
                "brierSkillVsTrainingBaseRate": None}
    n = len(rows)
    brier = sum((p-y)**2 for p,y in rows)/n
    loss = -sum(y*math.log(max(1e-12,p))+(1-y)*math.log(max(1e-12,1-p)) for p,y in rows)/n
    ordered = sorted(rows)
    bins = [ordered[i*n//10:(i+1)*n//10] for i in range(10)]
    bins = [b for b in bins if b]
    gaps = [abs(sum(p for p,_ in b)/len(b)-sum(y for _,y in b)/len(b)) for b in bins]
    baseline_brier = (
        sum((reference_rate - y) ** 2 for _, y in rows) / n
        if isinstance(reference_rate, (int, float)) and not isinstance(reference_rate, bool)
        and math.isfinite(reference_rate) and 0 <= reference_rate <= 1 else None
    )
    brier_skill = (
        round(1 - brier / baseline_brier, 6)
        if baseline_brier is not None and baseline_brier > 0 else None
    )
    return {"observations": n, "brierScore": round(brier,6), "logLoss": round(loss,6),
            "equalFrequencyExpectedCalibrationError": round(sum(g*len(b) for g,b in zip(gaps,bins))/n,6),
            "equalFrequencyMaximumCalibrationGap": round(max(gaps),6),
            "brierSkillVsTrainingBaseRate": brier_skill}


def compare_isotonic_calibration(dated_rows, threshold=0.70, outer_holdout_rows=None,
                                 minimum_training=120, minimum_validation=60,
                                 minimum_threshold=30):
    if (not isinstance(threshold, (int, float)) or isinstance(threshold, bool)
            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be a finite probability in [0, 1].")
    if not isinstance(dated_rows, (list, tuple)):
        return {"model": "shrinkage_monotone_isotonic_v1",
                "status": "INVALID_TRAINING_DATA", "threshold": threshold,
                "foldCount": 0, "passingThresholdFolds": 0, "folds": [],
                "outerHoldout": {"status": "NOT_EVALUATED_INVALID_TRAINING_DATA"},
                "outerHoldoutUsedForSelection": False,
                "diagnosticOnly": True, "activationAllowed": False}
    if any(not isinstance(row, (list, tuple)) or len(row) != 3
           or not isinstance(row[0], (date, datetime))
           or not isinstance(row[1], (int, float)) or isinstance(row[1], bool)
           or not math.isfinite(row[1]) or not 0 <= row[1] <= 1
           or not isinstance(row[2], int) or isinstance(row[2], bool) or row[2] not in (0, 1)
           for row in dated_rows):
        return {"model": "shrinkage_monotone_isotonic_v1",
                "status": "INVALID_TRAINING_DATA", "threshold": threshold,
                "foldCount": 0, "passingThresholdFolds": 0, "folds": [],
                "outerHoldout": {"status": "NOT_EVALUATED_INVALID_TRAINING_DATA"},
                "outerHoldoutUsedForSelection": False,
                "diagnosticOnly": True, "activationAllowed": False}
    ordered = sorted(dated_rows, key=lambda r: r[0])
    dates = sorted({r[0] for r in ordered})
    folds = []
    if len(dates) >= 8:
        for fit_fraction, end_fraction in ((.50,.70),(.70,.85),(.85,1.0)):
            start = max(1, min(len(dates)-1, int(len(dates)*fit_fraction)))
            end = min(len(dates), max(start+1, int(len(dates)*end_fraction)))
            train = [(p,y) for day,p,y in ordered if day < dates[start]]
            valid = [(p,y) for day,p,y in ordered
                     if dates[start] <= day < (dates[end] if end < len(dates) else dates[-1] + __import__('datetime').timedelta(days=1))]
            if len(train) < minimum_training or len(valid) < minimum_validation:
                continue
            mapping = _fit_bins(train)
            if mapping is None:
                continue
            rate = sum(y for _,y in train)/len(train)
            strengths = []
            for shrinkage in (.25,.50,.75,1.0):
                candidate = _apply(valid,mapping,shrinkage)
                picks = [r for r in candidate if r[0] >= threshold]
                cm = _metrics(picks,rate)
                paired = [(candidate[i],valid[i]) for i in range(len(valid))
                          if candidate[i][0] >= threshold or valid[i][0] >= threshold]
                pmc = _metrics([a for a,_ in paired],rate)
                pmb = _metrics([b for _,b in paired],rate)
                paired_brier = (
                    round(pmb["brierScore"] - pmc["brierScore"], 6)
                    if pmb["brierScore"] is not None and pmc["brierScore"] is not None else None
                )
                paired_log_loss = (
                    round(pmb["logLoss"] - pmc["logLoss"], 6)
                    if pmb["logLoss"] is not None and pmc["logLoss"] is not None else None
                )
                strengths.append({"shrinkage":shrinkage,"threshold":cm,
                    "pairedBrierImprovement":paired_brier,
                    "pairedLogLossImprovement":paired_log_loss,
                    "pairedObservations":len(paired)})
            eligible = [s for s in strengths
                        if s["threshold"]["observations"] >= minimum_threshold
                        and s["threshold"]["equalFrequencyExpectedCalibrationError"] is not None
                        and s["threshold"]["equalFrequencyExpectedCalibrationError"] <= .05
                        and s["threshold"]["equalFrequencyMaximumCalibrationGap"] is not None
                        and s["threshold"]["equalFrequencyMaximumCalibrationGap"] <= .10
                        and s["threshold"]["brierSkillVsTrainingBaseRate"] is not None
                        and s["threshold"]["brierSkillVsTrainingBaseRate"] > 0
                        and s["pairedObservations"] >= minimum_threshold
                        and s["pairedBrierImprovement"] is not None
                        and s["pairedBrierImprovement"] > 0
                        and s["pairedLogLossImprovement"] is not None
                        and s["pairedLogLossImprovement"] > 0]
            selected = max(eligible,key=lambda s:(s["pairedBrierImprovement"],s["pairedLogLossImprovement"])) if eligible else None
            folds.append({"trainingObservations":len(train),"validationObservations":len(valid),
                          "strengths":strengths,"selected":selected})
    selected_folds = [f["selected"] for f in folds if f["selected"]]
    robust = (len(folds)>=2 and len(selected_folds)>=2
              and all(s["pairedBrierImprovement"] is not None
                      and s["pairedLogLossImprovement"] is not None
                      and s["threshold"]["brierSkillVsTrainingBaseRate"] is not None
                      and s["threshold"]["brierSkillVsTrainingBaseRate"] > 0
                      for s in selected_folds)
              and sum(s["pairedBrierImprovement"] > 0 for s in selected_folds) >= 2
              and sum(s["pairedLogLossImprovement"] > 0 for s in selected_folds) >= 2)
    outer = {"status":"NOT_EVALUATED_INNER_GATES_FAILED"}
    if robust and isinstance(outer_holdout_rows, list) and _valid(outer_holdout_rows):
        train=[(p,y) for _,p,y in ordered]
        mapping=_fit_bins(train)
        if mapping:
            rates=[s["shrinkage"] for s in selected_folds]
            shrinkage=sorted(rates)[len(rates)//2]
            rate=sum(y for _,y in train)/len(train)
            raw=list(outer_holdout_rows); candidate=_apply(raw,mapping,shrinkage)
            raw_band=[r for r in raw if r[0]>=threshold]
            candidate_band=[r for r in candidate if r[0]>=threshold]
            paired=[(candidate[i],raw[i]) for i in range(len(raw))
                    if candidate[i][0]>=threshold or raw[i][0]>=threshold]
            outer={"status":"OUTER_HOLDOUT_EVALUATED","shrinkage":shrinkage,
                   "baselineThreshold":_metrics(raw_band,rate),
                   "candidateThreshold":_metrics(candidate_band,rate),
                   "pairedBaseline":_metrics([b for _,b in paired],rate),
                   "pairedCandidate":_metrics([a for a,_ in paired],rate),
                   "candidateSelections":len(candidate_band),"baselineSelections":len(raw_band),
                   "observations":len(raw)}
    return {"model":"shrinkage_monotone_isotonic_v1",
            "status":"CANDIDATE_SELECTED_INNER_FOLDS" if robust else "NO_ROBUST_ISOTONIC_CANDIDATE",
            "threshold":threshold,"foldCount":len(folds),
            "passingThresholdFolds":len(selected_folds),"folds":folds,
            "outerHoldout":outer,"outerHoldoutUsedForSelection":False,
            "diagnosticOnly":True,"activationAllowed":False}
