import numpy as np, pandas as pd, pytest, torch
import derm as d


def table(**kw):
    base = {q: ["True", "UNK"] for q in d.QUESTIONS}
    return pd.DataFrame({**base, "region": ["FACE", None], "age": [70, None], **kw})


def test_questionnaire():
    q = d.encode_questionnaire(table())
    assert q.shape == (2, d.QDIM)
    assert q[0, 0] == 1 and q[0, 1] == 0 and q[0, -2] == 1
    assert (q[1] == 0).all()  # aucune réponse = vecteur nul
    assert d.encode_questionnaire(table(itch=[False, True]))[:, :2].tolist() == [[0, 1], [1, 0]]


def test_excluded_questions_say_nothing():
    q = d.encode_questionnaire(table(grew=[True, "UNK"], changed=[False, "UNK"]), exclure=d.A_RISQUE)
    assert (q[:, [2, 3, 6, 7]] == 0).all() and q[0, 0] == 1


def test_no_patient_leak():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"patient": rng.integers(0, 80, 600).astype(str), "y": rng.integers(0, 2, 600)})
    seen = []
    for tr, te in d.split_by_patient(df, 5):
        assert not set(df.patient[tr]) & set(df.patient[te])
        seen += list(te)
    assert sorted(seen) == list(range(600))


def test_metrics():
    y = np.r_[np.zeros(1000), np.ones(100)]
    p = np.r_[np.linspace(0, .9, 1000), np.full(100, .95)]
    t = d.threshold_at_specificity(y, p)
    m = d.metrics(y, p, p > t)
    assert m["AUC"] == 1 and m["sensibilité"] == 1 and m["spécificité"] == pytest.approx(.9, abs=.002)
    assert d.calibration_error(np.array([0, 1]), np.array([0., 1.])) == 0
    lo, hi = d.bootstrap(y, np.arange(1100), lambda i: d.metrics(y[i], p[i], p[i] > t)["spécificité"], 100)
    assert lo < .9 < hi


def test_model_uses_questionnaire_only_when_asked():
    x, q = torch.randn(2, 3, 64, 64), torch.randn(2, d.QDIM)
    for use in (False, True):
        m = d.DermNet("resnet18", False, use).eval()
        assert torch.equal(m(x, q), m(x, q * 0)) != use


def test_unzip_nested_pad(tmp_path):
    import io, zipfile
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("imgs_part_1/PAT_1_1_1.png", b"x")
    (tmp_path / "in").mkdir()
    with zipfile.ZipFile(tmp_path / "in" / "PAD-UFES-20.zip", "w") as z:
        z.writestr("PAD/images/imgs_part_1.zip", inner.getvalue())
        z.writestr("PAD/metadata.csv", "img_id,diagnostic,patient_id\nPAT_1_1_1.png,BCC,PAT_1\n")
    found = d.unzip_pad(tmp_path / "in", tmp_path / "out")
    df = d.load_pad(found)
    assert df.y.tolist() == [1] and df.image[0].endswith("PAT_1_1_1.png")


def test_three_outputs():
    m = d.DermNet("resnet18", False, sorties=3).eval()
    z = m(torch.randn(2, 3, 64, 64), torch.zeros(2, d.QDIM)).detach().double().numpy()
    assert z.shape == (2, 3)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    cancer, mel = d.deux_scores(z)
    assert d.sigmoid(cancer) == pytest.approx(p[:, 1] + p[:, 2]) and d.sigmoid(mel) == pytest.approx(p[:, 2])


def test_classes_isic(tmp_path):
    pd.DataFrame({"isic_id": ["a", "b", "c", "d"], "iddx_full": [
        "Benign", "Malignant::Malignant melanocytic proliferations (Melanoma)::Melanoma in situ",
        "Malignant::Malignant epidermal proliferations::Squamous cell carcinoma in situ", None]}).to_csv(tmp_path / "train-metadata.csv")
    assert d.classes_isic(tmp_path, ["c", "a", "b", "d"]).tolist() == [1, 0, 2, 0]
