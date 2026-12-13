"""Tests for the PPE serving path: image decoding, the compliance wrapper and the HTTP contract.

The detector is injected, so these tests exercise the real rule-based layer (`ppoedet.compliance`)
without torch or Ultralytics. That is exactly the boundary the service relies on.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ppedet.api import MAX_BATCH, create_app
from ppedet.serving import Detection, InputError, PPEDetector, decode_image

NAMES = {0: "helmet", 1: "gloves", 2: "vest", 3: "boots", 4: "goggles", 5: "Person", 6: "no_helmet",
         7: "no_goggle", 8: "no_gloves", 9: "no_boots", 10: "forklift", 11: "no_vest"}

PERSON = [100.0, 100.0, 200.0, 400.0]


def png_base64(width: int = 640, height: int = 480) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 110, 90)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def fake_detector(boxes, cls, scores=None) -> PPEDetector:
    """A detector returning fixed rows, with the real compliance rule behind it."""

    def predict(_image: np.ndarray, conf: float) -> Detection:
        scores_used = np.full(len(boxes), conf) if scores is None else np.asarray(scores, float)
        return Detection(boxes=np.asarray(boxes, float), cls=np.asarray(cls),
                         scores=scores_used, names=dict(NAMES))

    return PPEDetector(predict_fn=predict, names=dict(NAMES),
                       metadata={"git_sha": "abcdef1234", "created_utc": "2026-01-02T03:04:05Z"})


@pytest.fixture(scope="module")
def detector() -> PPEDetector:
    # One compliant person (helmet + vest) and one with a `no_helmet` box inside them.
    boxes = [PERSON,
             [130, 100, 170, 140],   # helmet, top band
             [110, 170, 190, 300],   # vest, mid band
             [400, 100, 500, 400],   # person 2
             [430, 100, 470, 140],   # no_helmet on person 2
             [410, 170, 490, 300]]   # vest on person 2
    cls = [5, 0, 2, 5, 6, 2]
    return fake_detector(boxes, cls)


def test_decode_rejects_non_base64_and_empty() -> None:
    with pytest.raises(InputError, match="base64"):
        decode_image("not base64!!")
    with pytest.raises(InputError, match="empty"):
        decode_image("")


def test_decode_rejects_oversized_bytes() -> None:
    payload = base64.b64encode(b"x" * 200).decode()
    with pytest.raises(InputError, match="limit"):
        decode_image(payload, max_bytes=50)


def test_decode_rejects_bytes_that_are_not_an_image() -> None:
    payload = base64.b64encode(b"definitely not a jpeg").decode()
    with pytest.raises(InputError, match="decodable"):
        decode_image(payload)


def test_decode_rejects_an_image_whose_side_is_too_large() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (5000, 20), (0, 0, 0)).save(buffer, format="PNG")
    with pytest.raises(InputError, match="longest side"):
        decode_image(base64.b64encode(buffer.getvalue()).decode())


def test_decode_returns_rgb_uint8() -> None:
    image = decode_image(png_base64(30, 20))
    assert image.dtype == np.uint8 and image.shape == (20, 30, 3)


def test_analyse_marks_compliance_per_person(detector: PPEDetector) -> None:
    out = detector.analyse(np.zeros((480, 640, 3), dtype=np.uint8))
    assert [p["overall"] for p in out["people"]] == ["compliant", "non_compliant"]
    assert out["people"][0]["items"] == {"helmet": "ok", "vest": "ok"}
    assert out["people"][1]["items"]["helmet"] == "violation"
    assert out["counts"] == {"Person": 2, "helmet": 1, "vest": 2, "no_helmet": 1}
    assert out["width"] == 640 and out["height"] == 480
    assert "human must review" in out["disclaimer"]


def test_analyse_rejects_a_conf_outside_the_open_unit_interval() -> None:
    det = fake_detector([PERSON], [5])
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(InputError, match="conf"):
            det.analyse(image, conf=bad)


def test_analyse_rejects_mismatched_detector_output() -> None:
    det = fake_detector([[0, 0, 1, 1], [0, 0, 1, 1]], [5])
    with pytest.raises(InputError, match="mismatched"):
        det.analyse(np.zeros((10, 10, 3), dtype=np.uint8))


def test_health_is_up_before_the_weights_are() -> None:
    with TestClient(create_app(weights_path="missing.pt")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={"images": [png_base64()]}).status_code == 503


def test_predict_contract(detector: PPEDetector) -> None:
    with TestClient(create_app(detector=detector)) as client:
        response = client.post("/predict", json={"images": [png_base64()], "conf": 0.4},
                               headers={"x-request-id": "req-9"})
        assert response.status_code == 200
        body = response.json()
        assert response.headers["x-request-id"] == "req-9"
        assert response.headers["x-model-version"].startswith("abcdef1-")
        analysis = body["predictions"][0]
        assert analysis["conf"] == 0.4
        assert len(analysis["people"]) == 2
        assert "disclaimer" in analysis and analysis["disclaimer"]


def test_predict_uses_the_default_conf_when_none_is_sent(detector: PPEDetector) -> None:
    with TestClient(create_app(detector=detector)) as client:
        body = client.post("/predict", json={"images": [png_base64()]}).json()
        assert body["predictions"][0]["conf"] == 0.25


def test_predict_rejects_bad_payloads(detector: PPEDetector) -> None:
    with TestClient(create_app(detector=detector)) as client:
        assert client.post("/predict", json={"images": []}).status_code == 422
        assert client.post("/predict", json={"images": ["zzz"]}).status_code == 422
        assert client.post("/predict", json={"images": [png_base64()], "conf": 1.5}).status_code == 422
        assert client.post("/predict", json={"images": [png_base64()], "extra": 1}).status_code == 422
        too_many = [png_base64()] * (MAX_BATCH + 1)
        assert client.post("/predict", json={"images": too_many}).status_code == 422


def test_model_endpoint_reports_the_class_map_and_disclaimer(detector: PPEDetector) -> None:
    with TestClient(create_app(detector=detector)) as client:
        body = client.get("/model").json()
        assert body["classes"]["5"] == "Person" or body["classes"][5] == "Person"
        assert body["default_conf"] == 0.25
        assert "human must review" in body["disclaimer"]
