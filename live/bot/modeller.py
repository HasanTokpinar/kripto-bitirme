"""
live/bot/modeller.py — Model paketi: 7 modelin canlı tahmini (yalnızca numpy + onnxruntime)   [spec 7.2, 7.4]
=====================================================================================================

Araştırmayla BİREBİR aynı adımlar (tests/test_modeller.py ve research/paket.py bunu doğrular):
  1) Göstergeler: shared/features.gostergeleri_hesapla (araştırmayla aynı dosya)
  2) Kırpma + ölçekleme: her modelin FIT'ten öğrenilmiş değerleriyle (preprocess.json)
  3) Sinir ağları: seçili sütunların son 60 saati -> ONNX (3 seed ortalaması dosyanın İÇİNDE)
     M1: son saatin 33 göstergesi -> ONNX
  4) B0 (al-tut): olasılık üretmez; bot onu bir kez alıp hiç satmadan tutar.
     B1 (basit kural): ret_4 > θ -> YÜKSELİŞ, < −θ -> DÜŞÜŞ, aksi YATAY (run_wf.b1_olasilik ile aynı).

Paket klasörü: model_package/ (research/paket.py üretir; Lambda zip'inin kökünde durur).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared.features import GOSTERGE_ADLARI, ISINMA, gostergeleri_hesapla
from shared.labels import esik, gecmis_sigma

PAKET_KLASORU = Path(__file__).resolve().parents[2] / "model_package"
SINIFLAR = ["DUSUS", "YATAY", "YUKSELIS"]
AL_TUT = "al_tut"
KURAL = "kural"
ONNX = "onnx"


def on_isle(X: np.ndarray, p: dict) -> np.ndarray:
    """research/preprocess.OnIsleme.uygula ile aynı formül."""
    return (np.clip(np.asarray(X, float), p["alt"], p["ust"]) - p["ortalama"]) / p["std"]


def _sozluk(p3) -> dict:
    p3 = [float(x) for x in p3]
    return {"p_dusus": p3[0], "p_yatay": p3[1], "p_yukselis": p3[2],
            "sinif": SINIFLAR[int(np.argmax(p3))]}


def b1_sinifi(ret_4: float, theta: float) -> int:
    return 2 if ret_4 > theta else (0 if ret_4 < -theta else 1)


class Paket:
    def __init__(self, klasor: Path | str = PAKET_KLASORU, oturum_kur=None):
        self.klasor = Path(klasor)
        self.manifest = json.loads((self.klasor / "manifest.json").read_text(encoding="utf-8"))
        on = json.loads((self.klasor / "preprocess.json").read_text(encoding="utf-8"))
        self.on = {m: {k: np.asarray(v, float) for k, v in d.items()} for m, d in on.items()}
        self.tanim = self.manifest["modeller"]
        self.modeller = list(self.tanim)
        self.surum = self.manifest.get("surum", "?")
        self.p_starlar = {m: b["p_star"] for m, b in self.tanim.items() if b.get("p_star") is not None}
        self.al_tut = {m for m, b in self.tanim.items() if b["tur"] == AL_TUT}
        self._oturum_kur = oturum_kur
        self._oturumlar = {}
        self._onbellek = (None, None)
        self._sutun = {ad: j for j, ad in enumerate(GOSTERGE_ADLARI)}

    def _oturum(self, m: str):
        if m not in self._oturumlar:
            yol = self.klasor / self.tanim[m]["dosya"]
            if self._oturum_kur is not None:
                self._oturumlar[m] = self._oturum_kur(yol)
            else:
                import onnxruntime as ort
                self._oturumlar[m] = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        return self._oturumlar[m]

    def en_az_mum(self) -> int:
        return ISINMA + max([b.get("sekans", 0) for b in self.tanim.values()] + [1])

    def hepsi(self, mumlar: list[dict]) -> dict:
        """Tüm modellerin son mum için tahmini. Aynı mum için tekrar hesaplanmaz."""
        t = mumlar[-1]["t"]
        if self._onbellek[0] == t:
            return self._onbellek[1]
        if len(mumlar) < self.en_az_mum():
            raise ValueError(f"En az {self.en_az_mum()} mum gerekli, {len(mumlar)} geldi")
        o, h, l, c, v = (np.array([m[k] for m in mumlar], float) for k in "ohlcv")
        X = gostergeleri_hesapla(o, h, l, c, v)
        sonuc = {}
        for m, b in self.tanim.items():
            if b["tur"] == AL_TUT:
                p = [0.0, 0.0, 1.0]
            elif b["tur"] == KURAL:
                theta = float(esik(gecmis_sigma(c))[-1])
                p = [0.0, 0.0, 0.0]
                p[b1_sinifi(float(X[-1, self._sutun["ret_4"]]), theta)] = 1.0
            else:
                sutun = [self._sutun[a] for a in b["sutunlar"]]
                Z = on_isle(X, self.on[m])[:, sutun]
                sek = b.get("sekans", 0)
                girdi = Z[-sek:][None, :, :] if sek else Z[-1:]
                if np.isnan(girdi).any():
                    raise ValueError(f"{m}: girdide eksik değer var")
                p = self._oturum(m).run([b["cikis"]], {b["girdi"]: girdi.astype(np.float32)})[0][0]
            sonuc[m] = _sozluk(p)
        self._onbellek = (t, sonuc)
        return sonuc

    def tahmin(self, model: str, mumlar: list[dict]) -> dict:
        return self.hepsi(mumlar)[model]
