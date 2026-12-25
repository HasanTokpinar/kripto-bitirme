"""live/bot/modeller.py: canlı tahmin = araştırma tahmini mi?

Birim testler sahte bir paketle çalışır. Son test GERÇEK paketle (model_package/) ve dondurulmuş
veriyle, kilitli testte kaydedilen tahminleri canlı kod yoluyla yeniden üretir (yoksa atlanır).
"""
import json

import numpy as np
import pandas as pd
import pytest

from live.bot.modeller import Paket, b1_sinifi, on_isle
from research import run_wf
from research.preprocess import OnIsleme
from shared.features import GOSTERGE_ADLARI, ISINMA
from shared.candles import SAAT_MS, utc_ms


def test_on_isle_arastirmayla_ayni():
    rng = np.random.default_rng(1)
    fit, X = rng.normal(size=(500, 4)), rng.normal(size=(50, 4)) * 3
    o = OnIsleme().ogren(fit)
    p = {k: np.asarray(v) for k, v in o.sozluk().items()}
    assert np.allclose(on_isle(X, p), o.uygula(X))


def test_b1_kurali_arastirmayla_ayni():
    d = pd.DataFrame({"ret_4": [0.02, -0.02, 0.001], "theta": [0.01, 0.01, 0.01]})
    beklenen = run_wf.b1_olasilik(d).argmax(1).tolist()
    assert [b1_sinifi(r, th) for r, th in zip(d.ret_4, d.theta)] == beklenen == [2, 0, 1]


class _Oturum:
    def __init__(self):
        self.girdiler = []

    def run(self, adlar, besle):
        x = next(iter(besle.values()))
        self.girdiler.append(x)
        return [np.array([[0.2, 0.3, 0.5]] * len(x), np.float32)]


def _sahte_paket(tmp_path, oturum):
    adlar = list(GOSTERGE_ADLARI)
    (tmp_path / "manifest.json").write_text(json.dumps({"surum": "t", "modeller": {
        "B0": {"tur": "al_tut", "p_star": None},
        "B1": {"tur": "kural", "p_star": 0.5},
        "NN": {"tur": "onnx", "dosya": "nn.onnx", "girdi": "girdi", "cikis": "olasilik",
               "sekans": 60, "sutunlar": adlar[:5], "p_star": 0.45}}}), encoding="utf-8")
    n = len(adlar)
    (tmp_path / "preprocess.json").write_text(json.dumps({"NN": {
        "alt": [-1e9] * n, "ust": [1e9] * n, "ortalama": [0.0] * n, "std": [1.0] * n}}), encoding="utf-8")
    return Paket(tmp_path, oturum_kur=lambda yol: oturum)


def _mumlar(n=700):
    rng = np.random.default_rng(3)
    c = 50_000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.r_[c[0], c[:-1]]
    t0 = utc_ms(2026, 1, 1)
    return [{"t": t0 + i * SAAT_MS, "o": o[i], "h": max(o[i], c[i]) * 1.001,
             "l": min(o[i], c[i]) * 0.999, "c": c[i], "v": 10.0} for i in range(n)]


def test_paket_tum_modelleri_dondurur(tmp_path):
    ot = _Oturum()
    pk = _sahte_paket(tmp_path, ot)
    t = pk.hepsi(_mumlar())
    assert set(t) == {"B0", "B1", "NN"} and pk.al_tut == {"B0"}
    assert t["B0"]["p_yukselis"] == 1.0 and sum(t["B1"][k] for k in ("p_dusus", "p_yatay", "p_yukselis")) == 1.0
    assert t["NN"]["sinif"] == "YUKSELIS" and pk.p_starlar == {"B1": 0.5, "NN": 0.45}
    assert ot.girdiler[0].shape == (1, 60, 5) and ot.girdiler[0].dtype == np.float32
    pk.hepsi(_mumlar())                                  # aynı mum: yeniden hesaplanmaz
    assert len(ot.girdiler) == 1


def test_az_mumla_hata_verir(tmp_path):
    pk = _sahte_paket(tmp_path, _Oturum())
    with pytest.raises(ValueError):
        pk.hepsi(_mumlar(ISINMA + 10))


# ---------------------------------------------------------------- GERÇEK paket = kilitli test tahmini
def test_canli_tahmin_kilitli_testle_ayni():
    from live.bot.modeller import PAKET_KLASORU
    from research.kilitli_test import KILITLI_KOK
    if not (PAKET_KLASORU / "manifest.json").exists() or not (KILITLI_KOK / "M2" / "P21_tahmin.parquet").exists():
        pytest.skip("model paketi veya kilitli test çıktısı yok")
    from research.data.fetch import donmus_veriyi_yukle
    df = donmus_veriyi_yukle()
    mumlar = df[["t", "o", "h", "l", "c", "v"]].to_dict("records")
    sira = {m["t"]: i for i, m in enumerate(mumlar)}
    pk = Paket()
    ref = {m: pd.read_parquet(KILITLI_KOK / m / "P21_tahmin.parquet").set_index("t")
           for m in pk.modeller if pk.tanim[m]["tur"] != "al_tut"}
    saatler = ref["M1"].index[::97][:20]                  # kilitli dönemden 20 saat
    en_buyuk = 0.0
    for t in saatler:
        i = sira[t]
        tah = pk.hepsi(mumlar[i - 999:i + 1])             # canlıdaki gibi: son 1000 mum
        for m, r in ref.items():
            canli = np.array([tah[m]["p_dusus"], tah[m]["p_yatay"], tah[m]["p_yukselis"]])
            beklenen = r.loc[t, ["p_dusus", "p_yatay", "p_yukselis"]].to_numpy(float)
            en_buyuk = max(en_buyuk, float(np.abs(canli - beklenen).max()))
    assert en_buyuk < 1e-4, f"canlı ile araştırma tahmini arasında fark: {en_buyuk}"
