import numpy as np
import pytest
from experimental_head import ExperimentalHead


def write_head(tmp_path, **override):
    data = dict(
        columns=np.array([0, 2]),
        mean=np.zeros(2),
        scale=np.ones(2),
        coef=np.array([1.0, -1.0]),
        intercept=np.array(0.0),
        threshold=np.array(0.7),
        feature_dim=np.array(3),
    )
    data.update(override)
    path = tmp_path / "head.npz"
    np.savez_compressed(path, **data)
    return path


def test_exported_threshold_controls_decision(tmp_path):
    model = ExperimentalHead(write_head(tmp_path))
    assert model.predict([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]).tolist() == [False, True]


@pytest.mark.parametrize(
    "bad",
    [
        dict(scale=np.array([0.0, 1.0])),
        dict(columns=np.array([0, 0])),
        dict(coef=np.array([np.nan, 1.0])),
        dict(threshold=np.array(2.0)),
        dict(feature_dim=np.array(1)),
    ],
)
def test_invalid_checkpoint_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        ExperimentalHead(write_head(tmp_path, **bad))


@pytest.mark.parametrize("bad", [[[1.0, 2.0]], [[np.nan, 0.0, 0.0]], [1.0, 2.0, 3.0]])
def test_incompatible_encoder_output_rejected(tmp_path, bad):
    model = ExperimentalHead(write_head(tmp_path))
    with pytest.raises(ValueError):
        model.scores(bad)
