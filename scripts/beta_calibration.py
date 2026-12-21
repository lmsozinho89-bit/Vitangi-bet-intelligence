"""Beta calibration challenger for binary probability forecasts.

This is a diagnostic-only calibration family, distinct from Platt scaling.
It must be fitted on training predictions only; callers are responsible for
chronological validation and must never fit it on an outer holdout.
"""
import math

EPSILON = 1e-8


def _features(probability):
    if (not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0):
        raise ValueError("Probability must be finite and in [0, 1].")
    p = min(1.0 - EPSILON, max(EPSILON, float(probability)))
    return [1.0, math.log(p), -math.log1p(-p)]


def _solve(matrix, vector):
    """Solve a small dense system with pivoting; return None if singular."""
    augmented = [list(row) + [vector[i]] for i, row in enumerate(matrix)]
    size = len(vector)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    result = [augmented[i][-1] for i in range(size)]
    return result if all(math.isfinite(value) for value in result) else None


def _sigmoid(value):
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


def fit_beta_calibrator(rows, ridge=0.01, minimum_observations=100,
                        iterations=100, tolerance=1e-8):
    """Fit monotone beta calibration using only supplied training rows."""
    if (not isinstance(minimum_observations, int)
            or isinstance(minimum_observations, bool) or minimum_observations < 2):
        return None
    if not isinstance(rows, (list, tuple)) or len(rows) < minimum_observations:
        return None
    if (not isinstance(ridge, (int, float)) or isinstance(ridge, bool)
            or not math.isfinite(ridge) or ridge < 0):
        return None
    features, labels = [], []
    for probability, outcome in rows:
        if outcome not in (0, 1) or isinstance(outcome, bool):
            return None
        try:
            features.append(_features(probability))
        except (TypeError, ValueError):
            return None
        labels.append(int(outcome))
    if len(set(labels)) != 2:
        return None

    weights = [0.0, 1.0, 1.0]
    for _ in range(iterations):
        gradient = [0.0, 0.0, 0.0]
        hessian = [[0.0] * 3 for _ in range(3)]
        for vector, label in zip(features, labels):
            probability = _sigmoid(sum(a * b for a, b in zip(weights, vector)))
            residual = probability - label
            variance = max(1e-8, probability * (1.0 - probability))
            for i in range(3):
                gradient[i] += residual * vector[i]
                for j in range(3):
                    hessian[i][j] += variance * vector[i] * vector[j]
        for i in (1, 2):
            gradient[i] += ridge * weights[i]
            hessian[i][i] += ridge
        step = _solve(hessian, gradient)
        if step is None:
            return None
        updated = [weights[i] - step[i] for i in range(3)]
        # Positive shape coefficients preserve monotonicity in the input p.
        updated[1] = max(1e-6, updated[1])
        updated[2] = max(1e-6, updated[2])
        if not all(math.isfinite(value) for value in updated):
            return None
        if max(abs(updated[i] - weights[i]) for i in range(3)) < tolerance:
            weights = updated
            break
        weights = updated
    return {
        "intercept": weights[0],
        "lower_shape": weights[1],
        "upper_shape": weights[2],
        "method": "monotone_beta_calibration",
        "training_observations": len(rows),
    }


def apply_beta_calibrator(probabilities, calibrator):
    """Apply a fitted beta calibrator; reject malformed model state."""
    if not isinstance(calibrator, dict):
        raise ValueError("A fitted beta calibrator is required.")
    weights = [calibrator.get("intercept"), calibrator.get("lower_shape"),
               calibrator.get("upper_shape")]
    if (any(not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) for value in weights)
            or weights[1] <= 0 or weights[2] <= 0):
        raise ValueError("Invalid beta calibrator parameters.")
    output = []
    for probability in probabilities:
        vector = _features(probability)
        output.append(_sigmoid(sum(a * b for a, b in zip(weights, vector))))
    return output
