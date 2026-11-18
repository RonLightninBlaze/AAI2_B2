"""Step 2: exact logit semantics, numerical stability, and derived scores."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.probabilities import softmax_two_logits, with_probabilities
from evaluation.schema import read_and_validate_predictions

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_predictions_v1.csv"


def minimal_prediction(logit_td, logit_asd, y_true):
    return pd.DataFrame({
        "subject_id": ["T001"],
        "split": ["id_test"],
        "y_true": [y_true],
        "logit_td": [logit_td],
        "logit_asd": [logit_asd],
        "seed": [3],
        "checkpoint_id": ["model3"],
    })


def test_known_hand_calculated_softmax():
    x = np.array([[0.0, 0.0], [0.0, np.log(3.0)], [2.0, 0.0]])
    p = softmax_two_logits(x)
    assert np.allclose(p[0], [0.5, 0.5])
    assert np.allclose(p[1], [0.25, 0.75])
    assert np.allclose(p[2], [0.8807970779778824, 0.11920292202211755])


def test_extreme_finite_logits_are_stable():
    x = np.array([[1000, 1001], [-1000, -1001], [1e300, 1e300 - 1e295]])
    p = softmax_two_logits(x)
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all((p >= 0) & (p <= 1))
    assert np.allclose(p[0], [0.2689414213699951, 0.7310585786300049])


def test_probability_bounds_and_fixture_integrity():
    raw = read_and_validate_predictions(FIXTURE)
    derived = with_probabilities(raw)
    assert len(raw) == len(derived)
    assert np.allclose(derived.p_td + derived.p_asd, 1.0)
    assert derived.msp.between(0.5, 1.0).all()
    assert derived.error_score.between(0, 0.5).all()
    assert np.allclose(derived.error_score, derived.shift_score)
    assert np.allclose(derived.error_score + derived.msp, 1.0)
    assert np.array_equal(derived.y_pred.to_numpy(), np.argmax(raw[["logit_td", "logit_asd"]].to_numpy(), axis=1))
    assert np.array_equal(derived.correct.to_numpy(), (derived.y_pred == derived.y_true).astype(int).to_numpy())
    assert np.array_equal(derived.subject_id.to_numpy(), raw.subject_id.to_numpy())
    assert np.array_equal(derived.seed.to_numpy(), raw.seed.to_numpy())


def test_argmax_tie_breaks_to_td():
    row = with_probabilities(minimal_prediction(4.0, 4.0, 1)).iloc[0]
    assert row.y_pred == 0
    assert row.correct == 0
    assert row.msp == pytest.approx(0.5)
    assert row.error_score == pytest.approx(0.5)


def test_correctness_is_not_the_same_as_confidence():
    correct = with_probabilities(minimal_prediction(0.0, 4.0, 1)).iloc[0]
    incorrect = with_probabilities(minimal_prediction(0.0, 4.0, 0)).iloc[0]
    assert correct.msp == pytest.approx(incorrect.msp)
    assert correct.correct == 1
    assert incorrect.correct == 0


def test_probabilities_recomputed_from_raw_logits_not_stale_columns():
    df = minimal_prediction(0.0, 3.0, 1)
    df["p_asd"] = 0.001
    df["msp"] = 0.001
    df["correct"] = 0
    out = with_probabilities(df)
    assert out.p_asd.iloc[0] == pytest.approx(1 / (1 + np.exp(-3)))
    assert out.msp.iloc[0] == pytest.approx(out.p_asd.iloc[0])
    assert out.correct.iloc[0] == 1
    assert df.p_asd.iloc[0] == 0.001  # original input unchanged


def test_temperature_changes_confidence_but_not_argmax():
    z = np.array([[0.0, -3.2], [1.1, -0.1], [-1.0, 0.0]])
    cold = softmax_two_logits(z, temperature=0.5)
    standard = softmax_two_logits(z, temperature=1.0)
    warm = softmax_two_logits(z, temperature=2.0)
    assert np.array_equal(np.argmax(cold, axis=1), np.argmax(warm, axis=1))
    assert np.all(np.max(cold, axis=1) > np.max(standard, axis=1))
    assert np.all(np.max(warm, axis=1) < np.max(standard, axis=1))


@pytest.mark.parametrize("shape", [(2,), (2, 1), (2, 3), (0, 2)])
def test_invalid_shapes_fail(shape):
    with pytest.raises(ValueError, match="shape"):
        softmax_two_logits(np.zeros(shape))


@pytest.mark.parametrize("temperature", [0, -1, np.nan, np.inf, -np.inf, "invalid"])
def test_invalid_temperatures_fail(temperature):
    with pytest.raises(ValueError, match="Temperature"):
        softmax_two_logits(np.array([[0.0, 1.0]]), temperature=temperature)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_logits_fail(bad):
    with pytest.raises(ValueError, match="finite"):
        softmax_two_logits([[0.0, bad]])
