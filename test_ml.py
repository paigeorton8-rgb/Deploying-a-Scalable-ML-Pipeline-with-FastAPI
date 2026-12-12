import pytest
import numpy as np
import pandas as pd

from ml.data import process_data
from ml.model import inference, load_model, compute_model_metrics


def test_process_data():
    """
    Tests that process_data correctly encodes features and labels.
    """
    data = pd.DataFrame({
        "age": [25, 40, 55],
        "workclass": ["Private", "Federal-gov", "Private"],
        "salary": ["<=50K", ">50K", "<=50K"]
    })

    X, y, encoder, lb = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True
    )

    assert X.shape == (3, 3)
    assert y.shape == (3,)
    assert encoder is not None
    assert lb is not None
    assert np.array_equal(y, [0, 1, 0])


def test_inference():
    """
    Tests that the trained model produces valid binary predictions.
    """
    model = load_model("model/model.pkl")

    X = np.zeros((2, model.n_features_in_))

    preds = inference(model, X)

    assert len(preds) == 2
    assert np.isin(preds, [0, 1]).all()


def test_compute_model_metrics():
    """
    Tests that precision, recall, and F1 are calculated correctly.
    """
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 1, 0])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)
