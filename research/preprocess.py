"""
research/preprocess.py — Uç değer kırpma + ölçekleme (yalnızca FIT'ten öğrenilir)          [spec 4.3]
=====================================================================================================

  1) Kırpma (winsorizing): her göstergenin %1 ve %99 değerleri FIT diliminden öğrenilir;
     bu sınırların dışındaki değerler sınıra çekilir. (Günlük #6)
  2) Ölçekleme: ortalama 0, std 1. Ortalama/std FIT diliminden (kırpılmış) öğrenilir.
  Doğrulama, test ve canlı veriye AYNI sınırlar ve parametreler uygulanır.
  sozluk() ile model paketine yazılır; canlı bot aynı sayıları kullanır.
"""

from __future__ import annotations

import numpy as np


class OnIsleme:
    def __init__(self, alt_yuzde: float = 1.0, ust_yuzde: float = 99.0):
        self.alt_yuzde, self.ust_yuzde = alt_yuzde, ust_yuzde
        self.alt = self.ust = self.ortalama = self.std = None

    def ogren(self, X_fit: np.ndarray) -> "OnIsleme":
        X_fit = np.asarray(X_fit, float)
        self.alt = np.percentile(X_fit, self.alt_yuzde, axis=0)
        self.ust = np.percentile(X_fit, self.ust_yuzde, axis=0)
        kirpik = np.clip(X_fit, self.alt, self.ust)
        self.ortalama = kirpik.mean(axis=0)
        std = kirpik.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)          # sabit sütun -> bölme hatası olmasın
        return self

    def uygula(self, X: np.ndarray) -> np.ndarray:
        if self.alt is None:
            raise RuntimeError("Önce ogren() çağrılmalı (yalnızca FIT verisiyle).")
        return (np.clip(np.asarray(X, float), self.alt, self.ust) - self.ortalama) / self.std

    def sozluk(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("alt", "ust", "ortalama", "std")}

    @classmethod
    def sozlukten(cls, d: dict) -> "OnIsleme":
        o = cls()
        for k in ("alt", "ust", "ortalama", "std"):
            setattr(o, k, np.asarray(d[k], float))
        return o


def sinif_agirliklari(y: np.ndarray, sinif_sayisi: int = 3) -> np.ndarray:
    """w_c = N / (3 · N_c), FIT dilimindeki sıklığın tersi (spec 5.3, Günlük #10)."""
    y = np.asarray(y)
    sayilar = np.bincount(y, minlength=sinif_sayisi).astype(float)
    sayilar[sayilar == 0] = 1.0
    return len(y) / (sinif_sayisi * sayilar)


def ornek_agirliklari(y: np.ndarray) -> np.ndarray:
    return sinif_agirliklari(y)[np.asarray(y)]
