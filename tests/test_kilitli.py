"""Kilitli test betiği: pencere tarihleri, veri kesimi, tek sefer kilidi, model kaydı."""
import json

import numpy as np
import pandas as pd
import pytest

from research import kilitli_test as kt
from research.walkforward import BOSLUK_MS, pencereler, tablo_hazirla
from shared.candles import KILITLI_TEST_BASLANGIC_MS, SAAT_MS, utc_ms


def test_kilitli_pencere_tarihleri():
    p = kt.kilitli_pencere()
    assert p.fit_bas == utc_ms(2025, 9, 1)
    assert p.dog_bas == utc_ms(2026, 8, 1) and p.fit_bit == p.dog_bas - BOSLUK_MS
    assert p.test_bas == KILITLI_TEST_BASLANGIC_MS and p.dog_bit == p.test_bas - BOSLUK_MS
    assert p.test_bit == utc_ms(2026, 12, 1)
    assert p.arama_penceresi == 19 and not p.arama_yapilir
    son = pencereler()[-1]                          # P21 = P20'nin bir ay sonrası
    assert son.fit_bas == utc_ms(2025, 8, 1) and son.test_bit == p.test_bas


def test_kilitli_veri_yalnizca_istenirse_tabloya_girer():
    t = np.arange(utc_ms(2026, 8, 1), utc_ms(2026, 9, 3), SAAT_MS)
    df = pd.DataFrame({"t": t, "o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 1.0})
    assert tablo_hazirla(df).t.max() < KILITLI_TEST_BASLANGIC_MS
    tam = tablo_hazirla(df, kilitli_dahil=True)
    assert tam.t.max() == t[-1] and list(tam.index) == list(range(len(t)))


def test_ikinci_kez_calismayi_reddeder(tmp_path, monkeypatch, capsys):
    sonuc = tmp_path / "sonuc.json"
    sonuc.write_text(json.dumps({"sonuclar": {"B0": {"sharpe": 0.1, "mdd": 0.2, "islem": 1,
                                                      "toplam_log_getiri": 0.01}}}), encoding="utf-8")
    monkeypatch.setattr(kt, "SONUC", sonuc)
    monkeypatch.setattr(kt, "donmus_veriyi_yukle",
                        lambda: pytest.fail("veri yüklenmemeliydi"))
    assert kt.main([]) == 1
    assert "DAHA ÖNCE" in capsys.readouterr().out
    assert kt.main(["--goster"]) == 0


def test_model_kaydet_sinir_ve_xgb(tmp_path):
    from research.models import sinir, xgb
    ayar = {"katman": 1, "gizli": 4, "dropout": 0.0, "lr": 1e-3}
    m = sinir.model_kur(5, ayar, True)
    kt.model_kaydet("M3", [m, m], {"ayar": ayar, "sutunlar": list("abcde"), "dikkat": True},
                    kok=tmp_path)
    assert (tmp_path / "M3" / "tohum_42.pt").exists() and (tmp_path / "M3" / "tohum_43.pt").exists()
    bilgi = json.loads((tmp_path / "M3" / "bilgi.json").read_text(encoding="utf-8"))
    assert bilgi["sekans"] == 60 and bilgi["dikkat"] is True and len(bilgi["dosyalar"]) == 2

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 3)), np.arange(60) % 3
    x = xgb.egit(X, y, np.ones(60), {"max_depth": 2, "n_estimators": 3, "learning_rate": 0.3})
    kt.model_kaydet("M1", [x], {"ayar": {}, "sutunlar": ["a", "b", "c"]}, kok=tmp_path)
    assert (tmp_path / "M1" / "M1.json").exists()


def test_ayar_kaynaklari_dogru_surumden():
    assert kt.ayar_kaynagi("M1").parts[-4] == "runs"
    for m in ("M2", "M3", "A1", "A2"):
        assert kt.ayar_kaynagi(m).parts[-4] == "runs_v2"
