"""
research/walkforward.py — Walk-forward pencere düzeni ve veri hazırlığı                [spec 5.1, 5.4]
=====================================================================================================

Pencere i (i = 1..20) için test ayı = Ocak 2025 + (i-1) ay (Ocak 2025 ... Ağustos 2026).

    [======== FIT (~11 ay) ========][24s][== DOĞRULAMA (1 ay) ==][24s][== TEST (ay i) ==]

  - FIT + DOĞRULAMA = test ayından önceki 12 ay (KAYAN pencere).
  - DOĞRULAMA = test ayından bir önceki ay; FIT = ondan önceki 11 ay.
  - Her sınırda 24 saat boşluk (purge/embargo): o saatler hiçbir dilime girmez.
  - Ayar araması 1, 4, 7, 10, 13, 16, 19. pencerelerde yapılır; ara pencereler en yakın
    önceki aramanın ayarlarını kullanır (Günlük #19).

Kilitli test (Eylül-Kasım 2026) bu döngüye HİÇ girmez: veri hazırlanırken 01.09.2026 00:00
ve sonrası kesilip atılır (etiketi o tarihe uzanan son satırlar da GEÇERSİZ olur).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from shared.candles import KILITLI_TEST_BASLANGIC_MS, SAAT_MS, ms_metin
from shared.features import GOSTERGE_ADLARI, ISINMA, gostergeleri_hesapla
from shared.labels import GECERSIZ, esik, etiket_uret, gecmis_sigma

PENCERE_SAYISI = 20
BOSLUK_MS = 24 * SAAT_MS
ARAMA_ARALIGI = 3                      # her 3 pencerede bir ayar araması


def _ay_basi(yil: int, ay: int) -> int:
    yil += (ay - 1) // 12
    ay = (ay - 1) % 12 + 1
    return int(datetime(yil, ay, 1, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class Pencere:
    no: int                 # 1..20
    fit_bas: int            # dahil   (ms)
    fit_bit: int            # hariç
    dog_bas: int
    dog_bit: int
    test_bas: int
    test_bit: int
    arama_penceresi: int    # ayarların seçildiği pencere (1, 4, 7, ...)

    @property
    def arama_yapilir(self) -> bool:
        return self.arama_penceresi == self.no

    def ozet(self) -> str:
        return (f"P{self.no:02d}  FIT {ms_metin(self.fit_bas)[:10]}..{ms_metin(self.fit_bit - SAAT_MS)[:10]}"
                f" | DOĞ {ms_metin(self.dog_bas)[:10]}..{ms_metin(self.dog_bit - SAAT_MS)[:10]}"
                f" | TEST {ms_metin(self.test_bas)[:7]}")


def pencereler(sayi: int = PENCERE_SAYISI) -> list[Pencere]:
    liste = []
    for i in range(1, sayi + 1):
        test_bas = _ay_basi(2025, i)                     # i=1 -> Ocak 2025
        test_bit = _ay_basi(2025, i + 1)
        dog_ay_bas = _ay_basi(2025, i - 1)               # test ayından önceki ay
        pencere_bas = _ay_basi(2025, i - 12)             # 12 ay geri
        arama = 1 + ((i - 1) // ARAMA_ARALIGI) * ARAMA_ARALIGI
        liste.append(Pencere(
            no=i,
            fit_bas=pencere_bas, fit_bit=dog_ay_bas - BOSLUK_MS,
            dog_bas=dog_ay_bas, dog_bit=test_bas - BOSLUK_MS,
            test_bas=test_bas, test_bit=test_bit,
            arama_penceresi=arama,
        ))
    return liste


# ---------------------------------------------------------------- veri tablosu
def tablo_hazirla(df: pd.DataFrame, kilitli_dahil: bool = False) -> pd.DataFrame:
    """Dondurulmuş mumlardan araştırma tablosu: mumlar + 33 gösterge + etiket + θ.

    Kilitli test dönemi ÖNCE kesilir, sonra her şey hesaplanır (kilitli veriye hiç bakılmaz).
    kilitli_dahil=True YALNIZCA research/kilitli_test.py içindir (tek seferlik kilitli test).
    Göstergeler yalnızca geçmişe baktığı için kilitli veriyi eklemek önceki satırları değiştirmez.
    Isınma satırları ve etiketi/göstergesi eksik satırlar 'gecerli' = False olarak işaretlenir.
    """
    if not kilitli_dahil:
        df = df[df.t < KILITLI_TEST_BASLANGIC_MS]
    df = df.reset_index(drop=True)
    o, h, l, c, v = (df[k].to_numpy(float) for k in "ohlcv")
    X = gostergeleri_hesapla(o, h, l, c, v)
    tablo = df[["t", "o", "h", "l", "c", "v"]].copy()
    for j, ad in enumerate(GOSTERGE_ADLARI):
        tablo[ad] = X[:, j]
    tablo["etiket"] = etiket_uret(o, c)
    tablo["theta"] = esik(gecmis_sigma(c))
    isinma = np.arange(len(tablo)) < ISINMA
    tablo["ozellik_tam"] = ~np.isnan(X).any(axis=1) & ~isinma
    tablo["gecerli"] = tablo["ozellik_tam"] & (tablo["etiket"] != GECERSIZ)
    return tablo


def dilim(tablo: pd.DataFrame, bas: int, bit: int, yalniz_gecerli: bool = True) -> pd.DataFrame:
    """[bas, bit) aralığındaki satırlar."""
    m = (tablo.t >= bas) & (tablo.t < bit)
    m &= tablo["gecerli"] if yalniz_gecerli else tablo["ozellik_tam"]
    return tablo[m]
