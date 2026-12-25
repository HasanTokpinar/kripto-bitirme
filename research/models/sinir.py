"""
research/models/sinir.py — Sinir ağı modelleri: M2, M3, A1, A2                       [spec 5.2-5.4]
=====================================================================================================

  M2 : LSTM             girdi 60 saat × 33 gösterge, dikkat YOK
  M3 : Hibrit           girdi 60 saat × K seçilmiş gösterge, dikkat VAR
  A1 : Ara model 1      60 × K seçilmiş, dikkat YOK      (M3 - dikkat  -> dikkatin katkısı)
  A2 : Ara model 2      60 × 33, dikkat VAR              (M3 - seçim   -> seçimin katkısı)

Dikkat katmanı (spec 5.2): LSTM'in 60 saatlik her adımdaki çıktısına puan verilir
  skor = vᵀ·tanh(W·h)  ->  softmax ile ağırlık  ->  ağırlıklı toplam sınıflandırıcıya gider.
Dikkat yoksa son saatin çıktısı kullanılır. Yalnızca standart katmanlar -> ONNX'e çevrilebilir.

Eğitim (spec 5.3-5.4): Adam, batch 256, en fazla 50 tur, doğrulama kaybı 5 tur iyileşmezse
erken durdurma (en iyi turun ağırlıkları geri yüklenir). Kayıp: sınıf ağırlıklı çapraz entropi.
Ayar aralıkları: katman 1-2, gizli birim 32-128, dropout 0,1-0,5, öğrenme hızı 1e-4-1e-2 (log),
M3/A1 için ayrıca K ∈ {10, 12, 15}.
Not: dropout LSTM katmanları arasına (2 katmanda) VE özet vektörüne uygulanır; böylece
tek katmanlı modelde de dropout ayarı etkisiz kalmaz.
"""

from __future__ import annotations

import copy
import os

import numpy as np

TOHUM = 42
SEKANS = 60                 # son 60 saat
BATCH = 256
EN_FAZLA_TUR = 50
SABIR = 5                   # erken durdurma (patience)
LR_ARALIK = (1e-4, 1e-2)    # öğrenme hızı arama aralığı (log-düzgün)
LR_DUSURME = False          # doğrulama iyileşmezse öğrenme hızını yarıya indir (ReduceLROnPlateau)
KIRPMA = None               # gradyan normu üst sınırı (None = kırpma yok)
TOPLULUK = 1                # son model kaç farklı tohumla eğitilip ortalaması alınır

# Eğitim sürümleri (Günlük #27): v1 = ilk eğitim (tekrarlanabilirlik için korunur),
# v2 = danışman önerisiyle yeniden eğitim. v2 ayarları YALNIZCA doğrulama verisinde görülen
# erken durma sorununa göre seçildi (çoğu deneme 1-2. turda zirve yapıp duruyordu).
SURUMLER = {
    "v1": {"sabir": 5, "lr_aralik": (1e-4, 1e-2), "lr_dusurme": False, "kirpma": None,
           "topluluk": 1},
    # v2 eklentileri (literatür, Günlük #27-ek): öğrenme hızını yolda düşürme, gradyan kırpma,
    # 3 tohumlu topluluk (rastgele başlangıç varyansını azaltır).
    "v2": {"sabir": 15, "lr_aralik": (1e-5, 1e-3), "lr_dusurme": True, "kirpma": 1.0,
           "topluluk": 3},
}


def surum_ayarla(ad: str) -> None:
    global SABIR, LR_ARALIK, LR_DUSURME, KIRPMA, TOPLULUK
    s = SURUMLER[ad]
    SABIR, LR_ARALIK = s["sabir"], s["lr_aralik"]
    LR_DUSURME, KIRPMA, TOPLULUK = s["lr_dusurme"], s["kirpma"], s["topluluk"]
K_ADAYLARI = (10, 12, 15)

MODEL_TANIMI = {            # ad: (gösterge seçimi var mı, dikkat var mı)
    "M2": (False, False),
    "M3": (True, True),
    "A1": (True, False),
    "A2": (False, True),
}


def ayar_ornekle(rng: np.random.Generator, secimli: bool) -> dict:
    ayar = {
        "katman": int(rng.integers(1, 3)),
        "gizli": int(rng.integers(32, 129)),
        "dropout": float(rng.uniform(0.1, 0.5)),
        "lr": float(np.exp(rng.uniform(np.log(LR_ARALIK[0]), np.log(LR_ARALIK[1])))),
    }
    if secimli:
        ayar["K"] = int(rng.choice(K_ADAYLARI))
    return ayar


def _torch():
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch


def model_kur(n_girdi: int, ayar: dict, dikkat: bool):
    torch = _torch()
    from torch import nn

    class DikkatliLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.dikkat = dikkat
            self.lstm = nn.LSTM(n_girdi, ayar["gizli"], num_layers=ayar["katman"],
                                batch_first=True,
                                dropout=ayar["dropout"] if ayar["katman"] > 1 else 0.0)
            if dikkat:
                self.W = nn.Linear(ayar["gizli"], ayar["gizli"])
                self.v = nn.Linear(ayar["gizli"], 1, bias=False)
            self.birak = nn.Dropout(ayar["dropout"])
            self.cikis = nn.Linear(ayar["gizli"], 3)

        def forward(self, x):                                  # x: (batch, 60, n_girdi)
            h, _ = self.lstm(x)                                 # (batch, 60, gizli)
            if self.dikkat:
                agirlik = torch.softmax(self.v(torch.tanh(self.W(h))), dim=1)   # (batch,60,1)
                ozet = (agirlik * h).sum(dim=1)
            else:
                ozet = h[:, -1, :]
            return self.cikis(self.birak(ozet))                 # logit (softmax kayıpta)

    return DikkatliLSTM()


class Sekanslar:
    """Ön işlenmiş tüm tablo (Z) üzerinden, istenen satırlar için 60 saatlik pencereleri üretir.
    Pencere t satırında BİTER (t dahil) -> yalnızca geçmiş kullanılır."""

    def __init__(self, Z: np.ndarray, sutunlar=None):
        torch = _torch()
        Z = Z if sutunlar is None else Z[:, sutunlar]
        self.Z = torch.as_tensor(np.ascontiguousarray(Z), dtype=torch.float32)
        self.ofset = torch.arange(-SEKANS + 1, 1)

    def al(self, satirlar):
        torch = _torch()
        satirlar = torch.as_tensor(np.array(satirlar), dtype=torch.long)   # kopya: salt-okunur uyarısı çıkmasın
        return self.Z[satirlar[:, None] + self.ofset]           # (n, 60, d)


def egit(seks: Sekanslar, fit_idx, y_fit, w_sinif, dog_idx, y_dog, ayar: dict, dikkat: bool,
         tohum: int = TOHUM):
    """Erken durdurmalı eğitim. Dönüş: (en iyi model, bilgi sözlüğü)."""
    torch = _torch()
    from torch import nn

    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    model = model_kur(seks.Z.shape[1], ayar, dikkat)
    opt = torch.optim.Adam(model.parameters(), lr=ayar["lr"])
    plato = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
             if LR_DUSURME else None)
    kayip_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(w_sinif, dtype=torch.float32))
    y_fit_t = torch.as_tensor(np.array(y_fit), dtype=torch.long)
    y_dog_t = torch.as_tensor(np.array(y_dog), dtype=torch.long)
    fit_idx, dog_idx = np.asarray(fit_idx), np.asarray(dog_idx)

    en_iyi_kayip, en_iyi_durum, en_iyi_tur, bekleme = np.inf, None, 0, 0
    for tur in range(1, EN_FAZLA_TUR + 1):
        model.train()
        sira = rng.permutation(len(fit_idx))
        for i in range(0, len(sira), BATCH):
            b = sira[i:i + BATCH]
            opt.zero_grad()
            kayip = kayip_fn(model(seks.al(fit_idx[b])), y_fit_t[b])
            kayip.backward()
            if KIRPMA:
                nn.utils.clip_grad_norm_(model.parameters(), KIRPMA)
            opt.step()
        dog_kayip = _kayip(model, seks, dog_idx, y_dog_t, kayip_fn)
        if plato is not None:
            plato.step(dog_kayip)
        if dog_kayip < en_iyi_kayip - 1e-6:
            en_iyi_kayip, en_iyi_tur, bekleme = dog_kayip, tur, 0
            en_iyi_durum = copy.deepcopy(model.state_dict())
        else:
            bekleme += 1
            if bekleme >= SABIR:
                break
    model.load_state_dict(en_iyi_durum)
    model.eval()
    return model, {"tur": tur, "en_iyi_tur": en_iyi_tur, "dog_kayip": float(en_iyi_kayip)}


def _kayip(model, seks, idx, y_t, kayip_fn) -> float:
    torch = _torch()
    model.eval()
    toplam = 0.0
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            toplam += float(kayip_fn(model(seks.al(idx[i:i + 2048])), y_t[i:i + 2048])) \
                * len(idx[i:i + 2048])
    return toplam / max(len(idx), 1)


def olasilik(model, seks: Sekanslar, idx) -> np.ndarray:
    torch = _torch()
    idx = np.asarray(idx)
    parcalar = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            parcalar.append(torch.softmax(model(seks.al(idx[i:i + 2048])), dim=-1).numpy())
    return np.concatenate(parcalar) if parcalar else np.zeros((0, 3))
