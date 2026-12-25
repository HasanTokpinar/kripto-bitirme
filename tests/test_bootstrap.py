"""research/bootstrap.py testleri (spec 6.3)."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef

from research import bootstrap as B
from research.metrics import azami_dusus, sharpe


def test_hizli_olcutler_sklearn_ile_ayni():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 5000), rng.integers(0, 3, 5000)
    p[:2000] = y[:2000]
    C = B.karisiklik(y, p)
    assert abs(B.macro_f1(C) - f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)) < 1e-12
    assert abs(B.mcc(C) - matthews_corrcoef(y, p)) < 1e-12
    r = rng.normal(0, 0.01, 500)
    assert abs(B.sharpe(np.r_[r, np.nan]) - sharpe(r)) < 1e-12
    assert abs(B.mdd(np.r_[r, np.nan]) - azami_dusus(r)) < 1e-12


def test_bloklar_ardisik_ve_iadeli():
    for idx in B.blok_ornekleri(100, 10, 50, tohum=1):
        bloklar = idx.reshape(-1, 10)
        assert np.all(np.diff(bloklar, axis=1) == 1)                 # her blok ardışık 10 saat
        assert np.all(bloklar[:, 0] % 10 == 0)
    tekrar_var = any(len(set(i[::10])) < 10 for i in B.blok_ornekleri(100, 10, 50, tohum=1))
    assert tekrar_var                                                 # iadeli: aynı blok tekrar gelebilir


def _df(n=3000, tohum=0, iyi_isabet=0.7):
    rng = np.random.default_rng(tohum)
    y = rng.integers(0, 3, n)
    iyi = np.where(rng.random(n) < iyi_isabet, y, rng.integers(0, 3, n))
    kotu = rng.integers(0, 3, n)
    return pd.DataFrame({"etiket": y, "gecerli": True, "p_M3": iyi, "p_X": kotu, "p_Y": iyi,
                         "r_M3": rng.normal(0.001, 0.01, n), "r_X": rng.normal(-0.001, 0.01, n),
                         "r_Y": None})


def test_ayni_model_farki_sifir_ve_anlamsiz():
    df = _df()
    df["r_Y"] = df["r_M3"]
    s = B.bootstrap(df, 50, 200, karsilastirmalar=(("Y", ("mcc", "sharpe")),))
    for satir in s:
        assert satir["fark"] == 0 and satir["ga_alt"] == 0 and satir["ga_ust"] == 0
        assert not satir["anlamli"]


def test_belirgin_ustunluk_anlamli_cikar():
    s = B.bootstrap(_df(), 50, 300, karsilastirmalar=(("X", ("mcc", "macro_f1", "sharpe")),))
    for satir in s:
        assert satir["anlamli"] and satir["ustun"] == "M3" and satir["ga_alt"] > 0


def test_v2_sinir_aglarini_runs_v2den_okur():
    from research import bootstrap as bs
    for m in ("M2", "M3", "A1", "A2"):
        assert bs.model_koku(m, "v2").parent.name == "runs_v2"
        assert bs.model_koku(m, "v1").parent.name == "runs"
    for m in ("B0", "B1", "M1"):                 # v2'de değişmeyen modeller
        assert bs.model_koku(m, "v2").parent.name == "runs"
