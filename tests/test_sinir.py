"""Sinir ağı modelleri (M2, M3, A1, A2) testleri — spec 5.2-5.4."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from research import run_wf                                        # noqa: E402
from research.models import sinir                                  # noqa: E402
from research.walkforward import pencereler, tablo_hazirla         # noqa: E402
from shared.candles import SAAT_MS, utc_ms                         # noqa: E402

KUCUK = {"katman": 1, "gizli": 8, "dropout": 0.1, "lr": 1e-2}


@pytest.mark.parametrize("ad", ["M2", "M3", "A1", "A2"])
def test_model_cikisi_3_sinif(ad):
    _, dikkat = sinir.MODEL_TANIMI[ad]
    for katman in (1, 2):
        m = sinir.model_kur(5, dict(KUCUK, katman=katman), dikkat).eval()
        with torch.no_grad():
            p = torch.softmax(m(torch.randn(4, sinir.SEKANS, 5)), dim=-1)
        assert p.shape == (4, 3) and torch.allclose(p.sum(-1), torch.ones(4))


def test_model_tanimlari_sartnameyle_ayni():
    assert sinir.MODEL_TANIMI == {"M2": (False, False), "M3": (True, True),
                                  "A1": (True, False), "A2": (False, True)}


def test_ayar_araliklari():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = sinir.ayar_ornekle(rng, secimli=True)
        assert a["katman"] in (1, 2) and 32 <= a["gizli"] <= 128
        assert 0.1 <= a["dropout"] <= 0.5 and 1e-4 <= a["lr"] <= 1e-2
        assert a["K"] in (10, 12, 15)
    assert "K" not in sinir.ayar_ornekle(rng, secimli=False)


def test_sekans_yalnizca_gecmisi_gorur():
    Z = np.arange(200 * 3, dtype=float).reshape(200, 3)
    s = sinir.Sekanslar(Z)
    x = s.al([150]).numpy()[0]
    assert x.shape == (60, 3)
    assert np.array_equal(x[-1], Z[150]) and np.array_equal(x[0], Z[91])   # t-59 .. t
    Z2 = Z.copy()
    Z2[151:] = -999                                     # gelecek değişse bile
    assert np.array_equal(sinir.Sekanslar(Z2).al([150]).numpy()[0], x)
    s3 = sinir.Sekanslar(Z, sutunlar=[2, 0])            # gösterge seçimi
    assert np.array_equal(s3.al([150]).numpy()[0][-1], Z[150, [2, 0]])


def _veri(n=900, d=4, tohum=0):
    rng = np.random.default_rng(tohum)
    Z = rng.normal(size=(n, d))
    y = (Z[:, 0] > 0.5).astype(int) * 2 + ((Z[:, 0] > -0.5) & (Z[:, 0] <= 0.5)).astype(int)
    return Z, y


def test_egitim_ogrenir_ve_tekrarlanabilir(monkeypatch):
    monkeypatch.setattr(sinir, "EN_FAZLA_TUR", 15)
    Z, y = _veri()
    s = sinir.Sekanslar(Z)
    fit, dog = np.arange(100, 700), np.arange(700, 900)
    w = np.ones(3)
    ayar = dict(KUCUK, gizli=16)
    m1, bilgi = sinir.egit(s, fit, y[fit], w, dog, y[dog], ayar, dikkat=False)
    m2, _ = sinir.egit(s, fit, y[fit], w, dog, y[dog], ayar, dikkat=False)
    p1, p2 = sinir.olasilik(m1, s, dog), sinir.olasilik(m2, s, dog)
    assert np.allclose(p1, p2, atol=1e-6)                         # aynı tohum -> aynı sonuç
    assert (p1.argmax(1) == y[dog]).mean() > 0.6                  # son saatteki örüntüyü öğrendi
    assert 1 <= bilgi["en_iyi_tur"] <= bilgi["tur"] <= 15


def test_dikkatli_model_onnxe_cevrilir(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    m = sinir.model_kur(5, dict(KUCUK, katman=2), dikkat=True).eval()

    class Olasilik(torch.nn.Module):
        def __init__(self, ic):
            super().__init__()
            self.ic = ic

        def forward(self, x):
            return torch.softmax(self.ic(x), dim=-1)

    sarili = Olasilik(m).eval()
    x = torch.randn(3, sinir.SEKANS, 5)
    yol = tmp_path / "m3.onnx"
    arg = dict(input_names=["girdi"], output_names=["olasilik"],
               dynamic_axes={"girdi": {0: "batch"}, "olasilik": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(sarili, x[:1], str(yol), dynamo=False, **arg)
    except TypeError:
        torch.onnx.export(sarili, x[:1], str(yol), **arg)
    p_onnx = ort.InferenceSession(str(yol)).run(None, {"girdi": x.numpy()})[0]
    with torch.no_grad():
        assert np.max(np.abs(p_onnx - sarili(x).numpy())) < 1e-5


# ---------------------------------------------------------------- çalıştırıcı duman testi
@pytest.fixture(scope="module")
def kucuk_tablo():
    rng = np.random.default_rng(7)
    t = np.arange(utc_ms(2024, 1, 1), utc_ms(2025, 3, 1), SAAT_MS)
    n = len(t)
    c = 40_000 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    return tablo_hazirla(pd.DataFrame({"t": t, "o": o, "h": h, "l": l, "c": c,
                                       "v": rng.lognormal(5, 0.5, n)}))


def test_m3_calisir_gosterge_secer_ve_devam_eder(kucuk_tablo, tmp_path, monkeypatch):
    monkeypatch.setattr(run_wf, "KAYIT_KOKU", tmp_path)
    monkeypatch.setattr(sinir, "EN_FAZLA_TUR", 2)
    monkeypatch.setattr(run_wf.xgb, "ayar_ornekle",
                        lambda rng: {"max_depth": 3, "learning_rate": 0.1,
                                     "n_estimators": 20, "subsample": 0.8})
    monkeypatch.setattr(sinir, "ayar_ornekle",
                        lambda rng, secimli: dict(KUCUK, **({"K": 10} if secimli else {})))
    pens = pencereler()[:2]
    with pytest.raises(RuntimeError):                       # M1 olmadan M3 çalışmaz
        run_wf.calistir("M3", kucuk_tablo, tmp_path / "M3", pens, 2, yaz=lambda s: None)
    run_wf.calistir("M1", kucuk_tablo, tmp_path / "M1", pens, 2, yaz=lambda s: None)
    ozet = run_wf.calistir("M3", kucuk_tablo, tmp_path / "M3", pens, 2, yaz=lambda s: None)
    assert ozet["pencere_sayisi"] == 2

    p1 = run_wf._oku(tmp_path / "M3" / "P01.json")
    assert len(p1["secilen_gostergeler"]) == 10
    assert (tmp_path / "onem" / "P01.json").exists()

    sayac = {"n": 0}
    gercek = sinir.egit
    monkeypatch.setattr(sinir, "egit",
                        lambda *a, **k: (sayac.__setitem__("n", sayac["n"] + 1), gercek(*a, **k))[1])
    run_wf.calistir("M3", kucuk_tablo, tmp_path / "M3", pens, 2, yaz=lambda s: None)
    assert sayac["n"] == 0                                  # her şey diskte -> yeniden eğitim yok


def test_surum_v2_ayarlari_ve_v1_geri_donus():
    from research.models import sinir
    try:
        sinir.surum_ayarla("v2")
        assert sinir.SABIR == 15 and sinir.TOPLULUK == 3 and sinir.LR_DUSURME and sinir.KIRPMA == 1.0
        lr = [sinir.ayar_ornekle(np.random.default_rng(i), False)["lr"] for i in range(200)]
        assert 1e-5 <= min(lr) and max(lr) <= 1e-3
    finally:
        sinir.surum_ayarla("v1")
    assert sinir.SABIR == 5 and sinir.LR_ARALIK == (1e-4, 1e-2)
    assert sinir.TOPLULUK == 1 and not sinir.LR_DUSURME and sinir.KIRPMA is None


def test_v2_egitim_calisir_ve_ogrenir():
    """v2 ayarlarıyla (öğrenme hızı düşürme + kırpma) eğitim hatasız çalışır."""
    from research.models import sinir
    rng = np.random.default_rng(0)
    n, d = 400, 5
    Z = rng.normal(size=(n, d)).astype(np.float32)
    y = (Z[:, 0] > 0).astype(int) + (Z[:, 0] > 1).astype(int)
    seks = sinir.Sekanslar(Z, None)
    idx = np.arange(sinir.SEKANS, n)
    try:
        sinir.surum_ayarla("v2")
        m, bilgi = sinir.egit(seks, idx[:250], y[idx[:250]], np.ones(3), idx[250:], y[idx[250:]],
                              {"katman": 1, "gizli": 8, "dropout": 0.1, "lr": 1e-3}, dikkat=False)
        p = sinir.olasilik(m, seks, idx[250:])
        assert p.shape == (len(idx) - 250, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
        assert bilgi["tur"] >= 1
    finally:
        sinir.surum_ayarla("v1")
