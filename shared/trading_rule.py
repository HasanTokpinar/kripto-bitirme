"""
shared/trading_rule.py — Maliyet modeli ve alım-satım kuralı     [spec Bölüm 3]
==============================================================================

Bu dosya ne yapar?
  Modelin her saat ürettiği 3 olasılığı (düşüş / yatay / yükseliş) bir EYLEME
  çevirir: AL, SAT, TUT ya da BEKLE.

Neden tek dosya?
  "Tek kural, iki yer" ilkesi: backtest, canlı bot ve paneldeki "ya olsaydı"
  hesabı BU dosyayı çağırır. Kural bir yerde değişirse her yerde değişir;
  canlı sonuç ile backtest farklı kurallarla hesaplanmış olamaz.

Kural özeti (spec 3.3, kararlar S1 ve S2):
  * Karar t mumu kapandıktan sonra verilir, emir O(t+1) fiyatından gerçekleşir.
  * NAKİT    : yalnızca YÜKSELİŞ dinlenir. p_yukselis > p*  -> AL
  * POZİSYON : yalnızca DÜŞÜŞ ve sayaç dinlenir.
               p_dusus > p*  ya da  4 saat doldu  -> SAT
  * S1: Pozisyondayken gelen yeni YÜKSELİŞ sayacı SIFIRLAMAZ (en fazla 4 saat).
  * S2: Satış yapılan saatte yeniden alım YOK (her saatte en fazla 1 eylem).
  * Her saat bağımsızdır; sinyaller sonraki saate taşınmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from shared.labels import KAYMA, KOMISYON, UFUK

NAKIT, POZISYON = "NAKIT", "POZISYON"
AL, SAT, TUT, BEKLE = "AL", "SAT", "TUT", "BEKLE"
P_STAR_VARSAYILAN = 0.50


@dataclass(frozen=True)
class Maliyet:
    """Her yönde komisyon + kayma.  Varsayılan: %0,10 + %0,05 = %0,15."""
    komisyon: float = KOMISYON
    kayma: float = KAYMA

    @property
    def alis_carpani(self) -> float:      # etkin alış fiyatı = fiyat × 1,0015
        return 1.0 + self.komisyon + self.kayma

    @property
    def satis_carpani(self) -> float:     # etkin satış fiyatı = fiyat × 0,9985
        return 1.0 - self.komisyon - self.kayma


@dataclass
class Durum:
    """Botun hafızası. Canlıda Firestore'da (bot/status, paper_state) saklanır."""
    konum: str = NAKIT
    sayac: int = 0                 # pozisyon açıldıktan sonra tamamlanan saat sayısı
    giris_fiyati: float | None = None   # maliyet dahil etkin alış fiyatı
    giris_t: int | None = None


def karar(durum: Durum, p_dusus: float, p_yukselis: float,
          p_star: float = P_STAR_VARSAYILAN, ufuk: int = UFUK) -> tuple[str, str]:
    """TEK BİR SAAT için karar verir. Durumu DEĞİŞTİRMEZ, yalnızca söyler.

    Dönüş: (eylem, neden)
      eylem: AL / SAT / TUT / BEKLE
      neden: kısa açıklama (kayıt ve panel için)

    Eşik karşılaştırması KESİN BÜYÜKTÜR (>): p = p* ise işlem yapılmaz.
    """
    if durum.konum == NAKIT:
        if p_yukselis > p_star:
            return AL, "yukselis_sinyali"
        return BEKLE, "sinyal_yok"

    # POZİSYON: bu karar anında bir saat daha tamamlanmış sayılır
    tamamlanan = durum.sayac + 1
    if p_dusus > p_star:
        return SAT, "dusus_sinyali"
    if tamamlanan >= ufuk:
        return SAT, "sure_doldu"
    return TUT, "pozisyon_suruyor"     # yeni YÜKSELİŞ gelse bile sayaç sıfırlanmaz (S1)


def uygula(durum: Durum, eylem: str, dolum_fiyati: float, t: int,
           maliyet: Maliyet = Maliyet()) -> tuple[Durum, dict | None]:
    """Kararı uygular ve YENİ durumu döndürür. Satışta tamamlanan işlemi de döndürür.

    dolum_fiyati: emrin gerçekleştiği ham fiyat (backtest'te O(t+1)).
    """
    if eylem == AL:
        yeni = Durum(POZISYON, 0, dolum_fiyati * maliyet.alis_carpani, t)
        return yeni, None
    if eylem == SAT:
        cikis = dolum_fiyati * maliyet.satis_carpani
        islem = {
            "giris_t": durum.giris_t,
            "cikis_t": t,
            "giris_fiyati": durum.giris_fiyati,
            "cikis_fiyati": cikis,
            "getiri_log": math.log(cikis / durum.giris_fiyati),
            "tutulan_saat": durum.sayac + 1,
        }
        return Durum(), islem
    if eylem == TUT:
        return Durum(POZISYON, durum.sayac + 1, durum.giris_fiyati, durum.giris_t), None
    return durum, None   # BEKLE


@dataclass
class SimulasyonSonucu:
    islemler: list = field(default_factory=list)
    eylemler: list = field(default_factory=list)      # her saat için (t, eylem, neden)
    son_durum: Durum = field(default_factory=Durum)


def simule_et(acilis, p_dusus, p_yukselis, p_star: float = P_STAR_VARSAYILAN,
              maliyet: Maliyet = Maliyet()) -> SimulasyonSonucu:
    """Bir olasılık dizisini baştan sona işletir (backtest ve /whatif bunu kullanır).

    t anındaki karar O(t+1) fiyatından gerçekleşir; son saatin "yarını" yoksa
    o saatte işlem yapılmaz. Dönem sonunda açık kalan pozisyon `son_durum`da kalır.
    """
    sonuc = SimulasyonSonucu()
    durum = Durum()
    n = len(acilis)
    for t in range(n - 1):                         # t+1 olmalı ki dolum fiyatı olsun
        eylem, neden = karar(durum, p_dusus[t], p_yukselis[t], p_star)
        durum, islem = uygula(durum, eylem, acilis[t + 1], t, maliyet)
        sonuc.eylemler.append((t, eylem, neden))
        if islem:
            islem["neden"] = neden
            sonuc.islemler.append(islem)
    sonuc.son_durum = durum
    return sonuc
