import pytest
from fastapi.testclient import TestClient

from urduclf.api import create_app
from urduclf.config import ConfigError, Settings, check_startup_safety, is_loopback
from urduclf.model import ModelConfig, ModelError, train


@pytest.fixture(scope="module")
def model(toy_splits):
    return train(toy_splits["train"], ModelConfig(), {"kind": "toy"})


def client(model, **kw):
    return TestClient(create_app(Settings(_env_file=None, **kw), model))


def test_classify_confident(model):
    r = client(model, abstain_threshold=0.2).post(
        "/classify", json={"text": "اسٹیٹ بینک نے شرح سود میں کمی کا اعلان کر دیا"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "business" and not body["abstained"]
    assert body["detected"]["language"] == "urdu"
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01


def test_abstains_below_threshold(model):
    r = client(model, abstain_threshold=1.0).post("/classify", json={"text": "Senate passes bill"})
    body = r.json()
    assert body["label"] is None and body["abstained"] and body["top_label"]


@pytest.mark.parametrize(
    "payload", [{"text": ""}, {"text": "   "}, {"text": "\u200b\u200c"}, {}, {"text": 5}]
)
def test_bad_input_422(model, payload):
    assert client(model).post("/classify", json=payload).status_code == 422


def test_invalid_json_422(model):
    r = client(model).post(
        "/classify", content=b"{nope", headers={"content-type": "application/json"}
    )
    assert r.status_code == 422


def test_text_limit(model):
    c = client(model, max_text_chars=20)
    assert c.post("/classify", json={"text": "x" * 21}).status_code == 422
    assert c.post("/classify", json={"text": "x" * 20}).status_code == 200


def test_body_limit_declared_and_chunked(model):
    c = client(model, max_body_bytes=100)
    assert c.post("/classify", json={"text": "a" * 500}).status_code == 413

    def gen():
        yield b'{"text": "'
        yield b"a" * 500
        yield b'"}'

    assert (
        c.post("/classify", content=gen(), headers={"content-type": "application/json"}).status_code
        == 413
    )


def test_api_key_enforced(model):
    c = client(model, api_key="k" * 20)
    body = {"text": "Oil prices fall"}
    assert c.post("/classify", json=body).status_code == 401
    assert c.post("/classify", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/classify", json=body, headers={"X-API-Key": "k" * 20}).status_code == 200
    assert c.get("/health").status_code == 200
    # non-ASCII key must not crash the comparison
    assert c.post("/classify", json=body, headers={"X-API-Key": "é".encode()}).status_code == 401


def test_health_is_minimal_and_docs_are_off(model):
    c = client(model)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_missing_model_fails_loudly(tmp_path):
    with pytest.raises(ModelError):
        create_app(Settings(_env_file=None, model_path=tmp_path / "none.joblib"))


def test_startup_safety():
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("example.com")  # noqa: S104
    with pytest.raises(ConfigError):
        check_startup_safety(Settings(_env_file=None, host="0.0.0.0"))  # noqa: S104
    check_startup_safety(Settings(_env_file=None, host="0.0.0.0", api_key="k" * 20))  # noqa: S104
    check_startup_safety(Settings(_env_file=None))
    with pytest.raises(ConfigError, match="16"):
        check_startup_safety(Settings(_env_file=None, api_key="short"))
