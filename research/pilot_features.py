"""
research/pilot_features.py — Gösterge havuzu ön denemesi (pilot)                         [spec 4.4]
=====================================================================================================

Ne yapar?
  Şartnamedeki 35'lik havuzu küçük bir dilimde (Şubat-Kasım 2024; ilk test ayı Ocak 2025'ten ÖNCE,
  yani test verisine dokunmadan) inceler ve raporlar:
    - çok NaN üreten gösterge,
    - sabit kalan gösterge,
    - başka bir göstergeyle neredeyse aynı olan çiftler (|korelasyon| > 0,98).
  Sonuç data/pilot_report.json dosyasına yazılır. Pilot sonuçları bilimsel bulgu DEĞİLDİR.

  Not: willr_14 ve roc_12 bu pilot sonucunda havuzdan çıkarıldı (Günlük #26). Pilotun yeniden
  üretilebilmesi için bu betik ikisini burada yeniden hesaplar.

Çalıştırma:  python -m research.pilot_features
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research.data.fetch import VARSAYILAN_KLASOR, donmus_veriyi_yukle
from shared.candles import utc_ms
from shared.features import GOSTERGE_ADLARI, ISINMA, gostergeleri_hesapla, kayan_max, kayan_min

PILOT_BITIS_MS = utc_ms(2024, 12, 1)       # ilk test penceresinden (Ocak 2025) önce
KORELASYON_ESIGI = 0.98


def havuz_35(df: pd.DataFrame) -> pd.DataFrame:
    """Şartnamedeki orijinal 35'lik havuz (33 + çıkarılan 2)."""
    X = pd.DataFrame(gostergeleri_hesapla(df.o, df.h, df.l, df.c, df.v), columns=GOSTERGE_ADLARI)
    c, h, l = df.c.values, df.h.values, df.l.values
    yuksek, dusuk = kayan_max(h, 14), kayan_min(l, 14)
    X["willr_14"] = -100.0 * (yuksek - c) / (yuksek - dusuk)
    X["roc_12"] = c / np.r_[np.full(12, np.nan), c[:-12]] - 1.0
    return X


def main() -> dict:
    df = donmus_veriyi_yukle()
    X = havuz_35(df)
    dilim = X[(X.index >= ISINMA) & (df.t.values < PILOT_BITIS_MS)]
    korelasyon = dilim.corr().abs()
    adlar = list(dilim.columns)
    ciftler = [{"a": a, "b": b, "korelasyon": round(float(korelasyon.loc[a, b]), 4)}
               for i, a in enumerate(adlar) for b in adlar[i + 1:]
               if korelasyon.loc[a, b] > 0.95]
    rapor = {
        "dilim": f"{len(dilim)} satır, ısınmadan sonra -> 2024-12-01 öncesi",
        "nan_iceren": [a for a in adlar if dilim[a].isna().any()],
        "sabit": [a for a in adlar if dilim[a].std() == 0],
        "esik": KORELASYON_ESIGI,
        "yuksek_korelasyon_095_ustu": sorted(ciftler, key=lambda x: -x["korelasyon"]),
        "esigi_asan": [x for x in ciftler if x["korelasyon"] > KORELASYON_ESIGI],
        "karar": "willr_14 (stoch_k - 100 ile birebir) ve roc_12 (ret_12 ile ~aynı) çıkarıldı; "
                 "35 -> 33 gösterge (Günlük #26).",
    }
    yol = VARSAYILAN_KLASOR / "pilot_report.json"
    yol.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return rapor


if __name__ == "__main__":
    main()
