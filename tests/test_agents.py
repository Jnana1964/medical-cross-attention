import json

import numpy as np
import pytest
import torch
from PIL import Image

from mcat import agents
from mcat.agents import AnswerModel, Case, LocalModelPlanner, Orchestrator, Policy, decide_referral, same_facts
from mcat.data import CLASSES, MEL_IDX, Schema, load_table
from mcat.models import ScreeningNet
from mcat.train import Predictor
from tests.test_core import fake_table


class FakeEncoder(torch.nn.Module):
    def forward(self, images):
        torch.manual_seed(1)
        return torch.randn(len(images), 196, 384)


@pytest.fixture
def parts(tmp_path):
    fake_table().to_csv(tmp_path / "metadata.csv", index=False)
    df = load_table(tmp_path / "metadata.csv")
    schema = Schema("core").fit(df)
    torch.manual_seed(0)
    predictor = Predictor(ScreeningNet("xattn", schema), FakeEncoder(), 1.0, "cpu")
    x, blank = schema.encode(df)
    return predictor, AnswerModel.fit(schema, x, blank, df["label"].to_numpy())


def photo(seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(60, 200, (300, 300, 3), np.uint8))


FULL = dict(age=40.0, region="ARM", itch="yes", grew="no", hurt="no", changed="no", bleed="no", elevation="no")


def case(**answers):
    return Case(photo(), answers)


ASK = Policy(cancer=0.99, melanoma=0.99, uncertainty=0.0)      # always uncertain
CALM = Policy(cancer=1.1, melanoma=1.1, uncertainty=1.1)       # nothing fires


def test_uncertain_case_asks_then_refers(parts):
    flow = Orchestrator(parts[0], ASK, parts[1])
    c = flow.run(case())
    asked = 0
    while c.question:
        asked += 1
        q = c.question
        flow.answer(c, 40.0 if q.numeric else q.choices[0])
    assert asked == 3 and len(set(c.asked)) == 3
    assert c.referral["level"] == "refer" and "uncertain" in " ".join(c.referral["reasons"])
    assert c.explanation["heatmap"].shape == (14, 14)


def test_blank_form_is_never_cleared(parts):
    """A confident benign prediction from the photo alone must lead to questions, then to a referral."""
    flow = Orchestrator(parts[0], CALM, parts[1])
    c = flow.run(case())
    while c.question:
        flow.answer(c, None)
    assert len(c.asked) == 3 and c.referral["level"] == "refer"
    assert any("too few clinical answers" in r for r in c.referral["reasons"])


def test_dont_know_is_not_asked_again(parts):
    flow = Orchestrator(parts[0], ASK, parts[1])
    c = flow.run(case())
    first = c.question.name
    flow.answer(c, None)
    assert c.question.name != first


def test_certain_case_is_not_questioned_and_is_repeatable(parts):
    flow = Orchestrator(parts[0], CALM, parts[1])
    a, b = flow.run(case(**FULL)), flow.run(case(**FULL))
    assert not a.asked and a.prediction == b.prediction


def test_best_question_is_the_most_informative(parts):
    """A field whose answer settles the class must win over fields that change nothing."""
    predictor, answers = parts
    real = predictor.predict

    def rigged(tokens, x, blank, mc_passes=0):
        p = np.full((len(x), 6), 1 / 6)
        known = ~blank[:, 6]  # "bleed"
        p[known] = np.eye(6)[np.where(x[known, 6] == 1, 1, 3)]
        return {"probs": p}

    predictor.predict = rigged
    x, blank = predictor.net.schema.encode([{}])
    gains = agents.expected_gain(predictor, answers, None, x, blank)
    predictor.predict = real
    assert max(gains, key=gains.get) == "bleed" and gains["bleed"] == pytest.approx(1)
    assert gains["itch"] == pytest.approx(0)


def test_referral_rules():
    policy = Policy(cancer=0.4, melanoma=0.2, uncertainty=0.5)
    def p(**k):
        v = np.zeros(6)
        for c, a in k.items():
            v[CLASSES.index(c)] = a
        return v
    assert decide_referral(p(MEL=0.25, NEV=0.75), False, False, False, policy)["level"] == "urgent"
    assert decide_referral(p(BCC=0.5, NEV=0.5), False, False, False, policy)["level"] == "refer"
    assert decide_referral(p(NEV=1.0), False, False, False, policy)["level"] == "none"
    for flags in [(True, False, False), (False, True, False), (False, False, True)]:
        assert decide_referral(p(NEV=1.0), *flags, policy)["level"] == "refer"


def test_bad_photo_is_caught(parts):
    dark = Case(Image.new("RGB", (300, 300), (5, 5, 5)), dict(FULL))
    Orchestrator(parts[0], CALM, parts[1]).run(dark)
    assert "dark" in dark.photo_problem and dark.referral["level"] == "refer"
    assert "blurred" in agents.photo_problem(Image.new("RGB", (300, 300), (120, 100, 90)))
    assert agents.photo_problem(photo()) is None


class Scripted(LocalModelPlanner):
    def __init__(self, reply):
        super().__init__()
        self.reply = reply

    def _call(self, prompt):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize("reply", [
    {"action": "diagnose_melanoma", "text": "It is benign."}, {"nonsense": 1}, ConnectionError("down"), [],
])
def test_misbehaving_language_model_changes_nothing(parts, reply):
    plain = Orchestrator(parts[0], CALM, parts[1]).run(case(**FULL))
    wild = Orchestrator(parts[0], CALM, parts[1], Scripted(reply)).run(case(**FULL))
    assert wild.prediction == plain.prediction and wild.referral == plain.referral
    assert wild.explanation["text"] == plain.explanation["text"]


def test_language_model_that_stops_questions_still_refers(parts):
    c = Orchestrator(parts[0], ASK, parts[1], Scripted({"action": "verify", "thought": "enough"})).run(case())
    assert not c.asked and c.referral["level"] == "refer"


def test_language_model_cannot_skip_questions_to_clear_a_case(parts):
    flow = Orchestrator(parts[0], CALM, parts[1], Scripted({"action": "verify", "thought": "enough"}))
    assert flow.run(case()).question is not None


def test_rewording_must_keep_the_facts():
    s = "Most likely class: Melanoma (62%). Refer to a dermatologist urgently because melanoma probability 62% passes its limit of 20%."
    assert same_facts(s, "Melanoma is most likely (62%). Refer urgently to a dermatologist: melanoma probability 62% passes its 20% limit.")
    assert not same_facts(s, s.replace("62%", "61%"))
    assert not same_facts(s, s.replace(" urgently", ""))
    assert not same_facts(s, s + " It is probably benign.")


def test_policy_catches_the_wanted_share_of_cancers():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 600)
    p = rng.dirichlet(np.ones(6), 600)
    policy = Policy.fit(p, agents.metrics.entropy(p), y)
    cancer = np.isin(y, [1, 2, 4])
    assert (p[cancer][:, [1, 2, 4]].sum(1) >= policy.cancer).mean() >= 0.95
    assert (p[:, MEL_IDX] >= policy.melanoma).mean() == pytest.approx(0.05, abs=0.01)


def test_setup_round_trip(tmp_path, parts):
    agents.save_setup(tmp_path / "s.json", CALM, parts[1])
    policy, answers = agents.load_setup(tmp_path / "s.json")
    assert policy == CALM and answers == parts[1]
    json.loads((tmp_path / "s.json").read_text())
