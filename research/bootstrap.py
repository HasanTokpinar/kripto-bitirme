"""
research/bootstrap.py — Eşli blok bootstrap: farklar gerçek mi, şans mı?               [spec 6.3, 6.4]
=====================================================================================================

Yöntem (spec 6.3):
  1) 20 test penceresinin saatleri uç uca eklenir (~14.600 saat).
  2) Seri L saatlik ardışık bloklara bölünür (L = 168; duyarlılık için 24 ve 72).
  3) Bloklar İADELİ rastgele seçilip yeni bir seri kurulur. İki modelin AYNI saatleri birlikte
     taşınır (eşli karşılaştırma).
  4) Her yeni seride fark (M3 − diğeri) hesaplanır: ΔMacro-F1, ΔMCC, ΔSharpe, ΔMDD. 2000 tekrar.
  5) Farkın %95 güven aralığı 0'ı içermiyorsa fark ANLAMLIDIR.

Neden blok? Saatler bağımsız değil (örtüşen 4 saatlik etiketler, oynaklık kümelenmesi). Tek tek saat
çekmek bu bağı koparır ve güveni yapay olarak artırır.

Girdi: artifacts/runs/<MODEL>/Pxx_tahmin.parquet ve Pxx_seri.npy (run_wf.py çıktıları).
Çıktı: artifacts/bootstrap/bootstrap_L<L>.json ve ekrana tablo.

Çalıştırma:  python -m research.bootstrap              (v1: her şey artifacts/runs'tan)
             python -m research.bootstrap --surum v2  (sinir ağları M2/M3/A1/A2 artifacts/runs_v2'den,
                                                       B0/B1/M1 artifacts/runs'tan; çıktı artifacts/bootstrap_v2)
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from research.data.fetch import PROJE_KOKU
from research.metrics import YILLIK_SAAT
from research.walkforward import pencereler

KAYIT_KOKU = PROJE_KOKU / "artifacts" / "runs"
CIKTI = PROJE_KOKU / "artifacts" / "bootstrap"
TEKRAR = 2000
TOHUM = 42
L_ANA = 168
L_DUYARLILIK = (24, 72)
MODELLER = ("B0", "B1", "M1", "M2", "M3", "A1", "A2")
SINIR_AGLARI = ("M2", "M3", "A1", "A2")          # v2'de yeniden eğitilenler (karar #27)


def model_koku(m: str, surum: str = "v1"):
    """Modelin kayıt klasörü. v2: sinir ağları runs_v2'den, ağaç/baz modeller (değişmedi) runs'tan."""
    if surum != "v1" and m in SINIR_AGLARI:
        return PROJE_KOKU / "artifacts" / f"runs_{surum}" / m
    return KAYIT_KOKU / m

# spec 6.4: (karşılaştırılan, ölçütler)
KARSILASTIRMALAR = (
    ("M1", ("macro_f1", "mcc", "sharpe")),
    ("M2", ("macro_f1", "mcc", "sharpe")),
    ("B1", ("macro_f1", "mcc", "sharpe")),
    ("B0", ("sharpe", "mdd")),
    ("A1", ("macro_f1", "mcc", "sharpe", "mdd")),
    ("A2", ("macro_f1", "mcc", "sharpe", "mdd")),
)
OLCUT_ADI = {"macro_f1": "Macro-F1", "mcc": "MCC", "sharpe": "Sharpe", "mdd": "En büyük düşüş"}


# ---------------------------------------------------------------- hızlı ölçütler
def karisiklik(y, p) -> np.ndarray:
    return np.bincount(3 * np.asarray(y) + np.asarray(p), minlength=9).reshape(3, 3).astype(float)


def macro_f1(C: np.ndarray) -> float:
    tp = np.diag(C)
    payda = C.sum(1) + C.sum(0)                       # gerçek + tahmin edilen
    f1 = np.divide(2 * tp, payda, out=np.zeros(3), where=payda > 0)
    return float(f1.mean())


def mcc(C: np.ndarray) -> float:
    s, c = C.sum(), np.trace(C)
    t, p = C.sum(1), C.sum(0)
    payda = math.sqrt(max(s * s - (p * p).sum(), 0.0) * max(s * s - (t * t).sum(), 0.0))
    return float((c * s - (p * t).sum()) / payda) if payda > 0 else 0.0


def sharpe(r: np.ndarray) -> float:
    r = r[~np.isnan(r)]
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * math.sqrt(YILLIK_SAAT)) if sd > 0 else 0.0


def mdd(r: np.ndarray) -> float:
    r = r[~np.isnan(r)]
    sermaye = np.exp(np.cumsum(np.r_[0.0, r]))
    return float(np.max(1.0 - sermaye / np.maximum.accumulate(sermaye)))


def olcut(ad, y, tahmin, gecerli, r):
    if ad == "sharpe":
        return sharpe(r)
    if ad == "mdd":
        return mdd(r)
    C = karisiklik(y[gecerli], tahmin[gecerli])
    return macro_f1(C) if ad == "macro_f1" else mcc(C)


# ---------------------------------------------------------------- veri
def zaman_cizelgesi(kok=KAYIT_KOKU, modeller=MODELLER, surum: str = "v1") -> pd.DataFrame:
    """Bütün modelleri tek saatlik zaman çizelgesinde birleştirir (her satır bir test saati).

    r_<M>: o saatten başlayan çubuğun strateji getirisi (her pencerenin son saatinde çubuk yok: NaN,
           Sharpe/MDD hesabında atlanır -> run_wf özetleriyle birebir aynı).
    p_<M>: tahmin edilen sınıf (B0'da yok).
    """
    parcalar = []
    for pen in pencereler():
        ref = pd.read_parquet(kok / "M1" / f"P{pen.no:02d}_tahmin.parquet")
        d = pd.DataFrame({"t": ref.t.to_numpy(), "pencere": pen.no,
                          "etiket": ref.etiket.to_numpy(), "gecerli": ref.gecerli.to_numpy()})
        for m in modeller:
            mk = kok / m if surum == "v1" else model_koku(m, surum)
            seri = np.load(mk / f"P{pen.no:02d}_seri.npy")
            if len(seri) != len(d) - 1:
                raise ValueError(f"{m} P{pen.no:02d}: seri uzunluğu tutmuyor")
            d[f"r_{m}"] = np.r_[seri, np.nan]
            if m != "B0":
                tah = pd.read_parquet(mk / f"P{pen.no:02d}_tahmin.parquet")
                if not np.array_equal(tah.t.to_numpy(), d.t.to_numpy()):
                    raise ValueError(f"{m} P{pen.no:02d}: saatler hizalı değil")
                d[f"p_{m}"] = tah[["p_dusus", "p_yatay", "p_yukselis"]].to_numpy().argmax(1)
        parcalar.append(d)
    return pd.concat(parcalar, ignore_index=True)


def blok_ornekleri(n: int, L: int, tekrar: int, tohum: int = TOHUM):
    """Her tekrar için yeniden örneklenmiş satır indeksleri (ardışık L'lik bloklar, iadeli)."""
    baslar = np.arange(0, n, L)
    rng = np.random.default_rng(tohum)
    for _ in range(tekrar):
        secilen = rng.choice(baslar, size=len(baslar), replace=True)
        yield np.concatenate([np.arange(b, min(b + L, n)) for b in secilen])


# ---------------------------------------------------------------- bootstrap
def bootstrap(df: pd.DataFrame, L: int, tekrar: int = TEKRAR, ana: str = "M3",
              karsilastirmalar=KARSILASTIRMALAR, tohum: int = TOHUM) -> list[dict]:
    y = df.etiket.to_numpy()
    gec = df.gecerli.to_numpy()

    def degerler(idx, model):
        tahmin = df[f"p_{model}"].to_numpy()[idx] if f"p_{model}" in df else None
        r = df[f"r_{model}"].to_numpy()[idx]
        return lambda ad: olcut(ad, y[idx], tahmin, gec[idx], r)

    tum = np.arange(len(df))
    sonuc = []
    farklar = {(m, o): [] for m, olc in karsilastirmalar for o in olc}
    for idx in blok_ornekleri(len(df), L, tekrar, tohum):
        a = degerler(idx, ana)
        for m, olc in karsilastirmalar:
            b = degerler(idx, m)
            for o in olc:
                farklar[(m, o)].append(a(o) - b(o))
    a0 = degerler(tum, ana)
    for m, olc in karsilastirmalar:
        b0 = degerler(tum, m)
        for o in olc:
            f = np.asarray(farklar[(m, o)])
            alt, ust = np.percentile(f, [2.5, 97.5])
            nokta = a0(o) - b0(o)
            anlamli = not (alt <= 0.0 <= ust)
            # MDD'de küçük = iyi; diğerlerinde büyük = iyi
            iyi_olan = None
            if anlamli:
                ana_iyi = (nokta < 0) if o == "mdd" else (nokta > 0)
                iyi_olan = ana if ana_iyi else m
            sonuc.append({"karsilastirma": f"{ana} − {m}", "olcut": o, ana: a0(o), m: b0(o),
                          "fark": nokta, "ga_alt": float(alt), "ga_ust": float(ust),
                          "anlamli": anlamli, "ustun": iyi_olan,
                          "pay_fark_pozitif": float(np.mean(f > 0))})
    return sonuc


def tablo_yaz(sonuc, L):
    print(f"\n=== Eşli blok bootstrap: L = {L} saat, {TEKRAR} tekrar, %95 güven aralığı ===")
    print(f"{'Karşılaştırma':<11}{'Ölçüt':<16}{'Fark':>9}   {'%95 GA':<22}{'Sonuç'}")
    for s in sonuc:
        ga = f"[{s['ga_alt']:+.3f}, {s['ga_ust']:+.3f}]"
        durum = f"ANLAMLI ({s['ustun']} daha iyi)" if s["anlamli"] else "anlamlı değil"
        print(f"{s['karsilastirma']:<11}{OLCUT_ADI[s['olcut']]:<16}{s['fark']:>+9.3f}   {ga:<22}{durum}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Eşli blok bootstrap (spec 6.3)")
    ap.add_argument("--tekrar", type=int, default=TEKRAR)
    ap.add_argument("--surum", default="v1", choices=["v1", "v2"],
                    help="v2: sinir ağları artifacts/runs_v2'den okunur, çıktı artifacts/bootstrap_v2")
    args = ap.parse_args(argv)
    cikti = CIKTI if args.surum == "v1" else PROJE_KOKU / "artifacts" / f"bootstrap_{args.surum}"
    df = zaman_cizelgesi(surum=args.surum)
    print(f"Sürüm {args.surum} | test saatleri: {len(df)} (etiketli: {int(df.gecerli.sum())})")
    cikti.mkdir(parents=True, exist_ok=True)
    for L in (L_ANA,) + L_DUYARLILIK:
        sonuc = bootstrap(df, L, args.tekrar)
        (cikti / f"bootstrap_L{L}.json").write_text(
            json.dumps({"L": L, "tekrar": args.tekrar, "tohum": TOHUM, "surum": args.surum,
                        "sonuc": sonuc},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        tablo_yaz(sonuc, L)
    print(f"\nKaydedildi -> {cikti}")


if __name__ == "__main__":
    main()
