import numpy as np
import pandas as pd
import pytest
import torch

from mcat import metrics
from mcat.data import CLASSES, CORE_FIELDS, FIELD_SETS, Schema, fill_blanks, load_table, make_folds, modality_dropout
from mcat.models import KINDS, ScreeningNet


def fake_table(n=360, seed=0):
    """Random rows in the dataset's own format. Used only by the tests."""
    rng = np.random.default_rng(seed)
    label = np.array(CLASSES)[np.arange(n) % 6]
    rows = {"patient_id": [f"PAT_{i // 2}" for i in range(n)], "lesion_id": [str(i) for i in range(n)],
            "img_id": [f"PAT_{i}.png" for i in range(n)], "diagnostic": rng.permutation(label),
            "biopsed": "True"}
    for f in FIELD_SETS["full"]:
        if f.numeric:
            rows[f.name] = rng.integers(5, 90, n).astype(str)
        elif f.choices == ("no", "yes"):
            rows[f.name] = rng.choice(["True", "False", "UNK"], n, p=[0.45, 0.45, 0.1])
        elif f.name == "fitspatrick":
            rows[f.name] = rng.choice(["1.0", "2.0", "3.0"], n)
        else:
            rows[f.name] = rng.choice(f.choices, n)
    return pd.DataFrame(rows)


@pytest.fixture
def df(tmp_path):
    fake_table().to_csv(tmp_path / "metadata.csv", index=False)
    return load_table(tmp_path / "metadata.csv")


def test_unknown_answers_become_blank(df):
    assert df["itch"].isna().any()
    assert set(df["itch"].dropna()) == {"yes", "no"}


def test_no_patient_is_in_two_splits(df):
    seen = []
    for fold in make_folds(df):
        groups = [set(df["patient_id"].iloc[i]) for i in fold.values()]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        seen.extend(fold["test"])
    assert sorted(seen) == list(range(len(df)))


def test_biopsy_flag_is_never_an_input():
    for fields in FIELD_SETS.values():
        assert not {"biopsed", "diagnostic", "patient_id", "img_id"} & {f.name for f in fields}


def test_scaling_uses_only_the_rows_it_was_fitted_on(df):
    schema = Schema("core").fit(df.iloc[:50])
    assert schema.stats["age"][0] == pytest.approx(df["age"].iloc[:50].mean())


def test_filled_blanks_only_use_known_values(df):
    x, blank = Schema("core").fit(df).encode(df)
    x[blank] = 99
    filled = fill_blanks(x, blank, np.random.default_rng(0))
    assert not (filled == 99).any()
    assert np.array_equal(filled[~blank], x[~blank])


def test_modality_dropout_keeps_real_blanks():
    blank = torch.zeros(4000, 8, dtype=torch.bool)
    blank[:, 0] = True
    hidden = modality_dropout(blank)
    assert hidden[:, 0].all()
    assert 0.28 < hidden[:, 1:].float().mean() < 0.42  # 70% of cases, half their fields on average


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("field_set", ["core", "full"])
def test_every_model_runs_and_learns(kind, field_set, df):
    schema = Schema(field_set).fit(df)
    x, blank = (torch.from_numpy(a[:8]) for a in schema.encode(df))
    net = ScreeningNet(kind, schema)
    out = net(torch.randn(8, 196, 384), x, blank)
    assert out["logits"].shape == (8, 6)
    out["logits"].sum().backward()
    unused = {n for n, p in net.named_parameters() if p.grad is None}
    assert all(n.startswith(("image_head", "clinical_head")) for n in unused)


def test_hidden_answer_cannot_reach_any_model(df):
    """Changing the value under a blank must not change the prediction."""
    schema = Schema("core").fit(df)
    x, blank = (torch.from_numpy(a[:8]) for a in schema.encode(df))
    blank[:, 2] = True
    other = x.clone()
    other[:, 2] = 1 - other[:, 2]
    tokens = torch.randn(8, 196, 384)
    for kind in KINDS:
        net = ScreeningNet(kind, schema).eval()
        assert torch.equal(net(tokens, x, blank)["logits"], net(tokens, other, blank)["logits"])


def test_attention_flows_both_ways(df):
    """Each side must influence the other's tokens after one block."""
    schema = Schema("core").fit(df)
    net = ScreeningNet("xattn", schema).eval()
    img, cli = torch.randn(2, 196, 192), torch.randn(2, 8, 192)
    i1, c1 = net.blocks[0](img, cli)
    i2, _ = net.blocks[0](img, cli + torch.randn_like(cli))
    _, c2 = net.blocks[0](img + torch.randn_like(img), cli)
    assert not torch.allclose(i1, i2) and not torch.allclose(c1, c2)


def test_temperature_recovers_known_overconfidence():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6000, 6))
    p = metrics.softmax(logits)
    y = np.array([rng.choice(6, p=row) for row in p])
    assert metrics.fit_temperature(logits * 3, y) == pytest.approx(3, rel=0.12)


def test_metrics_on_a_perfect_and_a_random_model():
    y = np.arange(600) % 6
    perfect = np.eye(6)[y] * 0.95 + 0.05 / 6
    s = metrics.scores(perfect, y)
    assert s["balanced_accuracy"] == s["auroc"] == s["melanoma_sensitivity"] == 1
    _, risk, area = metrics.risk_coverage(metrics.entropy(perfect), np.zeros(600))
    assert area == 0 and risk[-1] == 0
    diff = metrics.bootstrap_difference(perfect, perfect, y, np.arange(600), n=50)
    assert diff["difference"] == diff["low"] == diff["high"] == 0


def test_all_core_fields_have_a_question():
    assert len(CORE_FIELDS) == 8 and all(f.question.endswith("?") for f in CORE_FIELDS)
