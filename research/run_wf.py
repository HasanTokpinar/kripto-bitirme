"""
research/run_wf.py — Walk-forward çalıştırıcı: B0, B1, M1                           [spec 5, 6.1, 6.2]
=====================================================================================================

Her pencere için:
  1) FIT'ten ön işleme (kırpma + ölçekleme) ve sınıf ağırlıkları öğrenilir.
  2) (M1) Arama penceresiyse 30 rastgele ayar denenir, DOĞRULAMA Macro-F1'i en iyi olan seçilir;
     değilse en yakın önceki arama penceresinin ayarı kullanılır.
  3) Model FIT ile eğitilir; DOĞRULAMA ayında p* seçilir (maliyet sonrası Sharpe, >= 10 işlem).
  4) TEST ayında tahmin + işlem ölçütleri hesaplanır ve diske yazılır.

KALDIĞI YERDEN DEVAM: her deneme ve her pencere bittiği an artifacts/runs/<MODEL>/ altına yazılır.
Betik yeniden çalıştırılınca bitmiş işler atlanır (laptop kapanırsa kayıp yalnızca o anki iş).

Çalıştırma (proje klasöründe, venv açıkken):
    python -m research.run_wf --model B0
    python -m research.run_wf --model B1
    python -m research.run_wf --model M1
    python -m research.run_wf --model M2      (M3, A1, A2 aynı şekilde; M3/A1 için önce M1 bitmeli)

M3/A1 gösterge seçimi: her pencerede FIT verisiyle, o pencerenin M1 ayarlarıyla bir XGBoost eğitilir,
"gain" önem sırasına göre ilk K gösterge alınır (artifacts/runs/onem/Pxx.json, M3 ve A1 ortak).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.fetch import PROJE_KOKU, donmus_veriyi_yukle
from research.metrics import (al_ve_tut_serisi, islem_olcutleri, p_star_sec, strateji_serisi,
                              tahmin_olcutleri)
from research.models import sinir, xgb
from research.preprocess import OnIsleme, ornek_agirliklari, sinif_agirliklari
from research.walkforward import Pencere, dilim, pencereler, tablo_hazirla
from shared.features import GOSTERGE_ADLARI, ISINMA

KAYIT_KOKU = PROJE_KOKU / "artifacts" / "runs"
DENEME_SAYISI = 30
MODELLER = ("B0", "B1", "M1", "M2", "M3", "A1", "A2")
# Eğitilen son modelleri dışarı vermek için kanca (yalnızca kilitli_test.py kullanır; None = kapalı).
# Çağrı: MODEL_KANCASI(model_adi, modeller, bilgi)  -> bilgi: ayar, on_isleme, sutunlar, dikkat
MODEL_KANCASI = None


def _yaz(yol: Path, veri: dict) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".tmp")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    gecici.replace(yol)                       # yarım yazılmış dosya kalmasın


def _oku(yol: Path) -> dict | None:
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else None


# ---------------------------------------------------------------- B1: basit kural
def b1_olasilik(d: pd.DataFrame) -> np.ndarray:
    """ret_4 > θ -> YÜKSELİŞ, < -θ -> DÜŞÜŞ, aksi YATAY; tahmin edilen sınıfın olasılığı 1."""
    sinif = np.where(d["ret_4"] > d["theta"], 2, np.where(d["ret_4"] < -d["theta"], 0, 1))
    p = np.zeros((len(d), 3))
    p[np.arange(len(d)), sinif] = 1.0
    return p


# ---------------------------------------------------------------- M1: ayar araması
def m1_ayar_bul(pen: Pencere, X_fit, y_fit, w_fit, X_dog, y_dog, klasor: Path,
                deneme_sayisi: int, yaz=print):
    """Arama penceresinde 30 deneme; her deneme ayrı dosyaya. Dönüş: (en iyi ayar, model|None)."""
    rng = np.random.default_rng(xgb.TOHUM + pen.no)
    en_iyi, en_iyi_model = None, None
    for k in range(deneme_sayisi):
        ayar = xgb.ayar_ornekle(rng)                 # dosya olsa da sıra bozulmasın diye çekilir
        yol = klasor / f"arama_P{pen.no:02d}" / f"deneme_{k:02d}.json"
        kayit = _oku(yol)
        model = None
        if kayit is None:
            t0 = time.time()
            model = xgb.egit(X_fit, y_fit, w_fit, ayar)
            f1 = tahmin_olcutleri(y_dog, xgb.olasilik(model, X_dog).argmax(1))["macro_f1"]
            kayit = {"deneme": k, "ayar": ayar, "dog_macro_f1": f1, "sure_sn": time.time() - t0}
            _yaz(yol, kayit)
            yaz(f"    deneme {k + 1:2d}/{deneme_sayisi}: F1={f1:.4f} "
                f"(derinlik {ayar['max_depth']}, ağaç {ayar['n_estimators']}, "
                f"{kayit['sure_sn']:.1f} sn)")
        if en_iyi is None or kayit["dog_macro_f1"] > en_iyi["dog_macro_f1"]:
            en_iyi, en_iyi_model = kayit, model
    _yaz(klasor / f"arama_P{pen.no:02d}" / "secilen.json", en_iyi)
    return en_iyi["ayar"], en_iyi_model


# ---------------------------------------------------------------- M3/A1: XGBoost önem sırası
def onem_sirasi(pen: Pencere, X_fit, y_fit, w_fit, yaz=print) -> list[str]:
    """FIT verisiyle (o pencerenin M1 ayarlarıyla) XGBoost eğitir, göstergeleri 'gain'e göre sıralar."""
    yol = KAYIT_KOKU / "onem" / f"P{pen.no:02d}.json"
    if (kayit := _oku(yol)) is not None:
        return kayit["sira"]
    m1_ayar = _oku(KAYIT_KOKU / "M1" / f"arama_P{pen.arama_penceresi:02d}" / "secilen.json")
    if m1_ayar is None:
        raise RuntimeError("M3/A1 için önce M1 çalıştırılmalı (gösterge seçimi M1 ayarlarını kullanır).")
    model = xgb.egit(X_fit, y_fit, w_fit, m1_ayar["ayar"])
    skor = model.get_booster().get_score(importance_type="gain")
    adlar = list(GOSTERGE_ADLARI)
    kazanc = {ad: float(skor.get(f"f{j}", 0.0)) for j, ad in enumerate(adlar)}
    sira = sorted(adlar, key=lambda a: (-kazanc[a], adlar.index(a)))
    _yaz(yol, {"sira": sira, "gain": kazanc, "m1_ayar": m1_ayar["ayar"]})
    yaz(f"  P{pen.no:02d}: önem sırası (ilk 5): {', '.join(sira[:5])}")
    return sira


# ---------------------------------------------------------------- M2/M3/A1/A2
def sinir_olasiliklari(model_adi, pen, tablo, fit, dog, dog_tum, test_tum, klasor,
                       deneme_sayisi, yaz=print):
    secimli, dikkat = sinir.MODEL_TANIMI[model_adi]
    adlar = list(GOSTERGE_ADLARI)
    on = OnIsleme().ogren(fit[adlar].to_numpy())
    Z = on.uygula(tablo[adlar].to_numpy())                      # tüm tablo, FIT parametreleriyle
    en_kucuk = ISINMA + sinir.SEKANS - 1                        # 60 saatlik geçmiş tam olmalı
    fit = fit[fit.index >= en_kucuk]
    y_fit, y_dog = fit["etiket"].to_numpy(), dog["etiket"].to_numpy()
    w_sinif = sinif_agirliklari(y_fit)
    fit_idx, dog_idx = fit.index.to_numpy(), dog.index.to_numpy()

    sira = None
    if secimli:
        X_fit = on.uygula(fit[adlar].to_numpy())
        sira = onem_sirasi(pen, X_fit, y_fit, ornek_agirliklari(y_fit), yaz)
    seks_onbellek = {}

    def sekans(ayar):
        k = ayar.get("K")
        if k not in seks_onbellek:
            sutun = None if k is None else [adlar.index(a) for a in sira[:k]]
            seks_onbellek[k] = sinir.Sekanslar(Z, sutun)
        return seks_onbellek[k]

    def tek_egitim(ayar):
        return sinir.egit(sekans(ayar), fit_idx, y_fit, w_sinif, dog_idx, y_dog, ayar, dikkat)

    model, ayar = None, None
    if pen.arama_yapilir:
        yaz(f"  P{pen.no:02d}: ayar araması ({deneme_sayisi} deneme)")
        rng = np.random.default_rng(sinir.TOHUM + pen.no)
        en_iyi = None
        for k in range(deneme_sayisi):
            a = sinir.ayar_ornekle(rng, secimli)
            yol = klasor / f"arama_P{pen.no:02d}" / f"deneme_{k:02d}.json"
            kayit, m = _oku(yol), None
            if kayit is None:
                t0 = time.time()
                m, bilgi = tek_egitim(a)
                f1 = tahmin_olcutleri(y_dog, sinir.olasilik(m, sekans(a), dog_idx).argmax(1))["macro_f1"]
                kayit = {"deneme": k, "ayar": a, "dog_macro_f1": f1, **bilgi,
                         "sure_sn": time.time() - t0}
                _yaz(yol, kayit)
                yaz(f"    deneme {k + 1:2d}/{deneme_sayisi}: F1={f1:.4f} (katman {a['katman']}, "
                    f"gizli {a['gizli']}{', K ' + str(a['K']) if 'K' in a else ''}, "
                    f"{bilgi['en_iyi_tur']}/{bilgi['tur']} tur, {kayit['sure_sn']:.0f} sn)")
            if en_iyi is None or kayit["dog_macro_f1"] > en_iyi["dog_macro_f1"]:
                en_iyi, model = kayit, m
        _yaz(klasor / f"arama_P{pen.no:02d}" / "secilen.json", en_iyi)
        ayar = en_iyi["ayar"]
    else:
        secilen = _oku(klasor / f"arama_P{pen.arama_penceresi:02d}" / "secilen.json")
        if secilen is None:
            raise RuntimeError(f"P{pen.arama_penceresi:02d} araması yok; pencereler sırayla "
                               "çalıştırılmalı.")
        ayar = secilen["ayar"]
    if model is None:
        model, _ = tek_egitim(ayar)

    # Topluluk (v2): aynı ayarla farklı tohumlarla eğitilen modellerin olasılık ortalaması
    modeller = [model] + [sinir.egit(sekans(ayar), fit_idx, y_fit, w_sinif, dog_idx, y_dog, ayar,
                                     dikkat, tohum=sinir.TOHUM + s)[0]
                          for s in range(1, sinir.TOPLULUK)]
    if len(modeller) > 1:
        yaz(f"  P{pen.no:02d}: {len(modeller)} tohumlu topluluk")
    p_dog_tum = np.mean([sinir.olasilik(m, sekans(ayar), dog_tum.index.to_numpy())
                         for m in modeller], axis=0)
    p_test_tum = np.mean([sinir.olasilik(m, sekans(ayar), test_tum.index.to_numpy())
                          for m in modeller], axis=0)
    if MODEL_KANCASI is not None:
        MODEL_KANCASI(model_adi, modeller, {
            "ayar": ayar, "on_isleme": on.sozluk(), "dikkat": dikkat,
            "sutunlar": sira[:ayar["K"]] if secimli else adlar})
    ek = {"ayar": ayar, "ayar_kaynagi": f"P{pen.arama_penceresi:02d}", "on_isleme": on.sozluk(),
          "topluluk": len(modeller),
          "sinif_dagilimi_fit": np.bincount(y_fit, minlength=3).tolist()}
    if secimli:
        ek["secilen_gostergeler"] = sira[:ayar["K"]]
    return p_dog_tum, p_test_tum, ek


# ---------------------------------------------------------------- tek pencere
def pencere_calistir(model_adi: str, pen: Pencere, tablo: pd.DataFrame, klasor: Path,
                     deneme_sayisi: int = DENEME_SAYISI, yaz=print) -> dict:
    sonuc_yolu = klasor / f"P{pen.no:02d}.json"
    if (eski := _oku(sonuc_yolu)) is not None:
        yaz(f"  P{pen.no:02d} zaten bitmiş, atlanıyor.")
        return eski

    t0 = time.time()
    test_tum = dilim(tablo, pen.test_bas, pen.test_bit, yalniz_gecerli=False)
    sonuc = {"model": model_adi, "pencere": pen.no, "ozet": pen.ozet()}

    if model_adi == "B0":
        r = al_ve_tut_serisi(test_tum["o"].to_numpy())
        sonuc["test_islem"] = islem_olcutleri(r, 1)
        np.save(klasor / f"P{pen.no:02d}_seri.npy", r)
        _yaz(sonuc_yolu, sonuc)
        return sonuc

    fit = dilim(tablo, pen.fit_bas, pen.fit_bit)
    dog = dilim(tablo, pen.dog_bas, pen.dog_bit)
    dog_tum = dilim(tablo, pen.dog_bas, pen.dog_bit, yalniz_gecerli=False)
    adlar = list(GOSTERGE_ADLARI)

    if model_adi == "B1":
        p_dog_tum, p_test_tum = b1_olasilik(dog_tum), b1_olasilik(test_tum)
    elif model_adi in sinir.MODEL_TANIMI:
        p_dog_tum, p_test_tum, ek = sinir_olasiliklari(model_adi, pen, tablo, fit, dog, dog_tum,
                                                       test_tum, klasor, deneme_sayisi, yaz)
        sonuc.update(ek)
    else:  # M1
        on = OnIsleme().ogren(fit[adlar].to_numpy())
        X_fit, X_dog = on.uygula(fit[adlar].to_numpy()), on.uygula(dog[adlar].to_numpy())
        y_fit, y_dog = fit["etiket"].to_numpy(), dog["etiket"].to_numpy()
        w_fit = ornek_agirliklari(y_fit)

        model = None
        if pen.arama_yapilir:
            yaz(f"  P{pen.no:02d}: ayar araması ({deneme_sayisi} deneme)")
            ayar, model = m1_ayar_bul(pen, X_fit, y_fit, w_fit, X_dog, y_dog, klasor,
                                      deneme_sayisi, yaz)
        else:
            secilen = _oku(klasor / f"arama_P{pen.arama_penceresi:02d}" / "secilen.json")
            if secilen is None:
                raise RuntimeError(f"P{pen.arama_penceresi:02d} araması yok; pencereler sırayla "
                                   "çalıştırılmalı.")
            ayar = secilen["ayar"]
        if model is None:
            model = xgb.egit(X_fit, y_fit, w_fit, ayar)
        if MODEL_KANCASI is not None:
            MODEL_KANCASI("M1", [model], {"ayar": ayar, "on_isleme": on.sozluk(), "sutunlar": adlar})
        p_dog_tum = xgb.olasilik(model, on.uygula(dog_tum[adlar].to_numpy()))
        p_test_tum = xgb.olasilik(model, on.uygula(test_tum[adlar].to_numpy()))
        sonuc.update(ayar=ayar, ayar_kaynagi=f"P{pen.arama_penceresi:02d}",
                     on_isleme=on.sozluk(),
                     sinif_dagilimi_fit=np.bincount(y_fit, minlength=3).tolist())

    # p* seçimi (DOĞRULAMA) ve test
    p_star, p_tablosu = p_star_sec(dog_tum["o"].to_numpy(), p_dog_tum[:, 0], p_dog_tum[:, 2])
    gecerli_dog = dog_tum["gecerli"].to_numpy()
    gecerli_test = test_tum["gecerli"].to_numpy()
    r, k = strateji_serisi(test_tum["o"].to_numpy(), p_test_tum[:, 0], p_test_tum[:, 2], p_star)

    sonuc.update(
        p_star=p_star, p_star_tablosu=p_tablosu,
        dog_tahmin=tahmin_olcutleri(dog_tum["etiket"].to_numpy()[gecerli_dog],
                                    p_dog_tum[gecerli_dog].argmax(1)),
        test_tahmin=tahmin_olcutleri(test_tum["etiket"].to_numpy()[gecerli_test],
                                     p_test_tum[gecerli_test].argmax(1)),
        test_islem=islem_olcutleri(r, k),
        sure_sn=round(time.time() - t0, 1),
    )
    pd.DataFrame({"t": test_tum["t"].to_numpy(), "etiket": test_tum["etiket"].to_numpy(),
                  "gecerli": gecerli_test, "p_dusus": p_test_tum[:, 0],
                  "p_yatay": p_test_tum[:, 1], "p_yukselis": p_test_tum[:, 2]}
                 ).to_parquet(klasor / f"P{pen.no:02d}_tahmin.parquet", index=False)
    np.save(klasor / f"P{pen.no:02d}_seri.npy", r)
    _yaz(sonuc_yolu, sonuc)
    return sonuc


# ---------------------------------------------------------------- birleşik özet
def ozet_cikar(model_adi: str, klasor: Path, pens: list[Pencere]) -> dict:
    seri = np.concatenate([np.load(klasor / f"P{p.no:02d}_seri.npy") for p in pens])
    sonuclar = [_oku(klasor / f"P{p.no:02d}.json") for p in pens]
    ozet = {"model": model_adi, "pencere_sayisi": len(pens),
            "birlesik_islem": islem_olcutleri(seri, sum(s["test_islem"]["islem_sayisi"]
                                                         for s in sonuclar))}
    if model_adi != "B0":
        tah = pd.concat([pd.read_parquet(klasor / f"P{p.no:02d}_tahmin.parquet") for p in pens])
        tah = tah[tah.gecerli]
        ozet["birlesik_tahmin"] = tahmin_olcutleri(
            tah.etiket, tah[["p_dusus", "p_yatay", "p_yukselis"]].to_numpy().argmax(1))
        ozet["p_star_listesi"] = [s["p_star"] for s in sonuclar]
    ozet["pencereler"] = [{"P": s["pencere"], "sharpe": round(s["test_islem"]["sharpe"], 3),
                           "islem": s["test_islem"]["islem_sayisi"],
                           "macro_f1": round(s["test_tahmin"]["macro_f1"], 4)
                           if "test_tahmin" in s else None} for s in sonuclar]
    _yaz(klasor / "ozet.json", ozet)
    return ozet


def calistir(model_adi: str, tablo: pd.DataFrame, klasor: Path, pens: list[Pencere],
             deneme_sayisi: int = DENEME_SAYISI, yaz=print) -> dict:
    klasor.mkdir(parents=True, exist_ok=True)
    for pen in pens:
        yaz(pen.ozet())
        s = pencere_calistir(model_adi, pen, tablo, klasor, deneme_sayisi, yaz)
        satir = f"  -> test Sharpe {s['test_islem']['sharpe']:+.2f}, işlem {s['test_islem']['islem_sayisi']}"
        if "test_tahmin" in s:
            satir += f", Macro-F1 {s['test_tahmin']['macro_f1']:.4f}, MCC {s['test_tahmin']['mcc']:+.4f}, p*={s['p_star']}"
        yaz(satir)
    return ozet_cikar(model_adi, klasor, pens)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Walk-forward: B0, B1, M1, M2, M3, A1, A2")
    ap.add_argument("--model", required=True, choices=MODELLER)
    ap.add_argument("--deneme", type=int, default=DENEME_SAYISI)
    ap.add_argument("--surum", default="v1", choices=["v1", "v2"],
                    help="v1: ilk eğitim (artifacts/runs), v2: yeniden eğitim (artifacts/runs_v2; "
                         "yalnızca sinir ağları; M1 ayarı ve önem sırası v1'den okunur)")
    args = ap.parse_args(argv)
    if args.surum != "v1" and args.model not in sinir.MODEL_TANIMI:
        ap.error("--surum v2 yalnızca sinir ağları içindir (M2, M3, A1, A2)")

    t0 = time.time()
    print("Veri yükleniyor (parmak izi kontrolü)...")
    tablo = tablo_hazirla(donmus_veriyi_yukle())
    cikti_koku = KAYIT_KOKU
    if args.surum != "v1":
        sinir.surum_ayarla(args.surum)
        cikti_koku = PROJE_KOKU / "artifacts" / f"runs_{args.surum}"
        print(f"  sürüm {args.surum}: sabır={sinir.SABIR}, öğrenme hızı aralığı={sinir.LR_ARALIK}")
    ozet = calistir(args.model, tablo, cikti_koku / args.model, pencereler(), args.deneme)
    b = ozet["birlesik_islem"]
    print(f"\n=== {args.model} — 20 PENCERE BİRLEŞİK ===")
    print(f"  Sharpe {b['sharpe']:+.3f} | MDD %{b['mdd'] * 100:.1f} | işlem {b['islem_sayisi']} | "
          f"toplam log getiri {b['toplam_log_getiri']:+.3f}")
    if "birlesik_tahmin" in ozet:
        bt = ozet["birlesik_tahmin"]
        print(f"  Macro-F1 {bt['macro_f1']:.4f} | MCC {bt['mcc']:+.4f} | n={bt['n']}")
    print(f"  süre: {(time.time() - t0) / 60:.1f} dk  ->  {cikti_koku / args.model}")


if __name__ == "__main__":
    main()
