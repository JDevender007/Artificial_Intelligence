"""Tests for the vision serving path: bundle loading, image decoding and the HTTP contract."""

from __future__ import annotations

import base64
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from dlfund.api import MAX_BATCH, create_app
from dlfund.data import CLASSES
from dlfund.models import build_model
from dlfund.serving import ArtifactError, ImageClassifier, InputError, decode_image


def png_base64(width: int = 40, height: int = 40, color: tuple[int, int, int] = (120, 30, 200)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> object:
    """A real (random-weight) SmallCNN bundle, saved the way export_model.py saves it."""
    torch.manual_seed(0)
    classes = CLASSES["cifar10"]
    model = build_model("cnn", 3, 32, len(classes), pretrained=False)
    path = tmp_path_factory.mktemp("art") / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"model_name": "cnn", "dataset": "cifar10", "img_size": 32,
                       "in_channels": 3, "classes": classes, "resnet_img_size": 224},
            "metadata": {"git_sha": "abcdef1234", "created_utc": "2026-01-02T03:04:05Z"},
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def classifier(bundle) -> ImageClassifier:
    return ImageClassifier.load(bundle)


def test_load_reports_a_missing_file_helpfully(tmp_path) -> None:
    with pytest.raises(ArtifactError, match="export_model.py"):
        ImageClassifier.load(tmp_path / "nope.pt")


def test_load_rejects_a_bundle_without_config(tmp_path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"state_dict": {}}, path)
    with pytest.raises(ArtifactError, match="not a serving bundle"):
        ImageClassifier.load(path)


def test_load_rejects_weights_that_do_not_match_the_config() -> None:
    """A mnist checkpoint cannot be rebuilt as cifar10: the shapes differ and it must say so."""
    classes = CLASSES["mnist"]
    model = build_model("cnn", 1, 28, len(classes), pretrained=False)
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "m.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"model_name": "cnn", "dataset": "cifar10", "img_size": 32,
                       "in_channels": 3, "classes": CLASSES["cifar10"]},
            "metadata": {},
        },
        path,
    )
    with pytest.raises(ArtifactError, match="do not match"):
        ImageClassifier.load(path)


def test_decode_rejects_garbage_base64() -> None:
    with pytest.raises(InputError, match="base64"):
        decode_image("not base64!!")
    with pytest.raises(InputError, match="empty"):
        decode_image("")


def test_decode_rejects_oversized_payload() -> None:
    payload = base64.b64encode(b"x" * 100).decode()
    with pytest.raises(InputError, match="limit"):
        decode_image(payload, max_bytes=50)


def test_decode_rejects_bytes_that_are_not_an_image() -> None:
    payload = base64.b64encode(b"definitely not a png").decode()
    with pytest.raises(InputError, match="decodable"):
        decode_image(payload)


def test_predictions_are_ranked_probabilities(classifier: ImageClassifier) -> None:
    images = [decode_image(png_base64()), decode_image(png_base64(color=(0, 200, 0)))]
    out = classifier.predict(images, top_k=3)
    assert len(out) == 2
    for row in out:
        assert len(row) == 3
        probs = [c["probability"] for c in row]
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert sum(probs) <= 1.0 + 1e-6
        assert all(c["label"] in CLASSES["cifar10"] for c in row)


def test_top_k_is_clamped_to_the_class_count(classifier: ImageClassifier) -> None:
    row = classifier.predict([decode_image(png_base64())], top_k=10)[0]
    assert len(row) == 10


def test_grayscale_input_is_converted_for_a_rgb_model(classifier: ImageClassifier) -> None:
    buffer = io.BytesIO()
    Image.new("L", (32, 32), 128).save(buffer, format="PNG")
    payload = base64.b64encode(buffer.getvalue()).decode()
    row = classifier.predict([decode_image(payload)])[0]
    assert row


def test_health_is_up_before_the_model_is() -> None:
    with TestClient(create_app(artifact_path="missing.pt")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        response = client.post("/predict", json={"images": [png_base64()]})
        assert response.status_code == 503


def test_predict_contract(classifier: ImageClassifier) -> None:
    with TestClient(create_app(classifier=classifier)) as client:
        response = client.post("/predict", json={"images": [png_base64()], "top_k": 2},
                               headers={"x-request-id": "req-7"})
        assert response.status_code == 200
        body = response.json()
        assert response.headers["x-request-id"] == "req-7"
        assert response.headers["x-model-version"].startswith("abcdef1-")
        assert body["dataset"] == "cifar10"
        assert len(body["predictions"][0]["top"]) == 2


def test_predict_rejects_bad_payloads(classifier: ImageClassifier) -> None:
    with TestClient(create_app(classifier=classifier)) as client:
        assert client.post("/predict", json={"images": []}).status_code == 422
        assert client.post("/predict", json={"images": ["zzz"]}).status_code == 422
        assert client.post("/predict", json={"images": [png_base64()], "top_k": 0}).status_code == 422
        too_many = [png_base64()] * (MAX_BATCH + 1)
        assert client.post("/predict", json={"images": too_many}).status_code == 422


def test_model_endpoint_describes_the_input(classifier: ImageClassifier) -> None:
    with TestClient(create_app(classifier=classifier)) as client:
        body = client.get("/model").json()
        assert body["input"] == {"size": 32, "channels": 3}
        assert body["classes"][0] == "airplane"
