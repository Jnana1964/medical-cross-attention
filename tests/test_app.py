"""The web application, driven the way a browser would, with an untrained model."""
import io

import pytest
import torch
from fastapi.testclient import TestClient

from mcat import app as web
from mcat.agents import AnswerModel, Policy, save_setup
from mcat.data import Schema, load_table
from mcat.models import ScreeningNet
from mcat.train import Predictor
from tests.test_agents import FULL, FakeEncoder, photo
from tests.test_core import fake_table


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    fake_table().to_csv(tmp_path / "metadata.csv", index=False)
    df = load_table(tmp_path / "metadata.csv")
    schema = Schema("core").fit(df)
    torch.manual_seed(0)
    predictor = Predictor(ScreeningNet("xattn", schema), FakeEncoder(), 1.0, "cpu")
    x, blank = schema.encode(df)
    answers = AnswerModel.fit(schema, x, blank, df["label"].to_numpy())
    (tmp_path / "model.pt").touch()
    monkeypatch.setattr(web.Predictor, "load", lambda *a, **k: predictor)

    def build(**policy):
        save_setup(tmp_path / "setup.json", Policy(**policy), answers)
        return TestClient(web.create_app(tmp_path, tmp_path / "none"))
    return build


def jpeg():
    buf = io.BytesIO()
    photo().save(buf, "JPEG")
    return {"photo": ("lesion.jpg", buf.getvalue(), "image/jpeg")}


def test_full_visit_with_questions(make_client):
    client = make_client(cancer=1.1, melanoma=1.1, uncertainty=0.0)
    page = client.post("/case", files=jpeg(), data={"age": "61", "itch": "yes"})
    for n in range(1, 4):
        assert f"Question {n} of at most 3" in page.text
        page = client.post(f"{page.url.path}/answer", data={"value": ""})
    assert "Refer to a dermatologist" in page.text and "too uncertain" in page.text
    assert "data:image/jpeg;base64" in page.text


def test_no_trigger_is_never_presented_as_all_clear(make_client):
    client = make_client(cancer=1.1, melanoma=1.1, uncertainty=1.1)
    text = client.post("/case", files=jpeg(), data=FULL).text
    if "No referral rule was triggered" in text:
        assert "not an all-clear" in text
    assert "not for clinical use" in text


@pytest.mark.parametrize("files,data", [
    ({}, {}), ({"photo": ("a.jpg", b"not a photo", "image/jpeg")}, {}),
    (jpeg(), {"age": "abc"}), (jpeg(), {"age": "nan"}), (jpeg(), {"region": "<script>"}),
])
def test_bad_input_gets_a_message_not_a_crash(make_client, files, data):
    r = make_client(cancer=1, melanoma=1, uncertainty=1).post("/case", files=files, data=data)
    assert r.status_code == 422 and 'role="alert"' in r.text and "<script>" not in r.text


def test_unknown_case_is_not_found(make_client):
    assert make_client(cancer=1, melanoma=1, uncertainty=1).get("/case/nope").status_code == 404
