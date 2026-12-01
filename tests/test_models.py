import json

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from ai_use_detection.models.grad_cam import GradCAM
from ai_use_detection.models.inference import (
    TorchAudioClassifier,
    TorchVideoClassifier,
    checkpoint_metadata,
)
from ai_use_detection.models.networks import AudioNetwork, VideoNetwork
from ai_use_detection.training.engine import FocalLoss, evaluate, train


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_network_backprop_and_gradcam(kind):
    torch.manual_seed(42)
    model = AudioNetwork() if kind == "audio" else VideoNetwork()
    shape = (1, 1, 20, 40) if kind == "audio" else (1, 16, 3, 96, 96)
    values = np.random.default_rng(42).random(shape).astype(np.float32)
    logits = model(torch.from_numpy(values))
    assert logits.shape == (1, 2)
    heatmap = GradCAM(model, model.encoder.features[3]).explain(values, 1)
    assert heatmap.shape[0] == (1 if kind == "audio" else 16)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1.00001
    assert len(model.encoder.features[3]._forward_hooks) == 0


def test_focal_zero_gamma_matches_cross_entropy():
    logits = torch.tensor([[2.0, -1], [1.0, 3]], requires_grad=True)
    targets = torch.tensor([0, 1])
    assert FocalLoss(0)(logits, targets).item() == pytest.approx(
        torch.nn.functional.cross_entropy(logits, targets).item()
    )
    FocalLoss()(logits, targets).backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_checkpoint_requires_training_and_matching_preprocessing(tmp_path, kind):
    path = tmp_path / "model.pt"
    model = AudioNetwork() if kind == "audio" else VideoNetwork()
    classifier = TorchAudioClassifier if kind == "audio" else TorchVideoClassifier
    payload = {"metadata": checkpoint_metadata(kind), "state_dict": model.state_dict()}
    torch.save(payload, path)
    with pytest.raises(ValueError, match="provenance"):
        classifier(path)
    payload["training_samples"] = 1
    payload["metadata"]["face_size"] = 12
    torch.save(payload, path)
    with pytest.raises(ValueError, match="preprocessing"):
        classifier(path)


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_training_evaluation_and_inference_integration(tmp_path, kind):
    rows = []
    rng = np.random.default_rng(42)
    for split in ("train", "validation", "test"):
        for label in (0, 1):
            name = f"{split}-{label}.npz"
            np.savez(
                tmp_path / name,
                audio=rng.normal(0, 0.1, 8000).astype(np.float32),
                sample_rate=np.array(16000),
            )
            if kind == "video":
                np.savez(tmp_path / name, faces=rng.random((16, 96, 96, 3)).astype(np.float32))
            rows.append({"path": name, "label": label, "group": f"{split}-{label}", "split": split})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    checkpoint = tmp_path / "audio.pt"
    result = train(
        manifest,
        kind,
        checkpoint,
        epochs=1,
        loss="focal",
        weighted_sampler=True,
        batch_size=2,
        cache_features=True,
    )
    assert len(result["history"]) == 1
    if kind == "audio":
        classifier = TorchAudioClassifier(checkpoint)
        prediction = classifier.predict(rng.normal(0, 0.1, 16000), 16000)
        assert classifier.predict(np.zeros(32000), 16000).label.value == "UNKNOWN"
    else:
        classifier = TorchVideoClassifier(checkpoint)
        prediction = classifier.predict(list(rng.random((16, 96, 96, 3)).astype(np.float32)))
    assert sum(prediction.probabilities.values()) == pytest.approx(1)
    report = evaluate(manifest, checkpoint, tmp_path / "report.json")
    assert report["metrics"]["samples"] == 2
    assert len(report["test_samples"]) == 2
    assert (tmp_path / "report.json").is_file()
    with pytest.raises(FileExistsError):
        train(manifest, kind, checkpoint, epochs=1)
    # A renamed source identity in test must be rejected against saved training provenance.
    rows[-1]["group"] = rows[0]["group"]
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="leakage"):
        evaluate(manifest, checkpoint, tmp_path / "report2.json")
