"""
research/kilitli_test.py — KİLİTLİ TEST (TEK SEFER) + canlı model paketi için son eğitim   [spec 6.5]
=====================================================================================================

Kilitli dönem (Eylül-Kasım 2026) proje boyunca hiç kullanılmadı. Bu betik onu BİR KEZ kullanır.

Düzen ("P21" = 20 walk-forward penceresinin bir ay sonrası; Günlük #30):

    [==== FIT: 01.09.2025 - 30.07.2026 ====][24s][== DOĞ: Ağustos 2026 ==][24s][== TEST: Eyl-Kas 2026 ==]

  - Spec 6.5'teki "son 12 ay" = 11 ay FIT + 1 ay DOĞRULAMA (her walk-forward penceresi gibi):
    doğrulama ayı erken durdurma ve p* eşiği için gerekir.
  - Ayar araması YOK: her model en son arama penceresinin (P19) seçili ayarını kullanır (P20'deki kural).
    M1 -> artifacts/runs/M1, sinir ağları -> artifacts/runs_v2 (v2: 3 seed ortalaması; karar #29).
  - M3/A1 gösterge seçimi walk-forward'daki gibi: FIT verisiyle M1 ayarlarıyla XGBoost önem sırası.
  - Hesap walk-forward'la AYNI fonksiyondan geçer (run_wf.pencere_calistir); ayrı bir kod yolu yok.

TEK SEFER KİLİDİ: sonuç artifacts/kilitli/sonuc.json'a yazılır. Dosya varsa betik yeniden ÇALIŞMAZ,
yalnızca kayıtlı sonucu gösterir. (Yarıda kesilirse yeniden çalıştırınca biten modeller atlanır.)

Çıktılar:
  artifacts/kilitli/<MODEL>/P21.json, P21_tahmin.parquet, P21_seri.npy   (walk-forward'la aynı biçim)
  artifacts/kilitli/modeller/<MODEL>/  eğitilmiş son modeller (canlı paketi / ONNX için)
  artifacts/kilitli/sonuc.json         özet tablo

Çalıştırma (proje klasöründe, venv açıkken):   python -m research.kilitli_test
Kayıtlı sonucu görmek:                         python -m research.kilitli_test --goster
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

from research import run_wf
from research.data.fetch import PROJE_KOKU, donmus_veriyi_yukle
from research.models import sinir
from research.walkforward import BOSLUK_MS, Pencere, _ay_basi, tablo_hazirla
from shared.candles import KILITLI_TEST_BASLANGIC_MS, SAAT_MS, ms_metin

KILITLI_KOK = PROJE_KOKU / "artifacts" / "kilitli"
SONUC = KILITLI_KOK / "sonuc.json"
MODEL_KLASORU = KILITLI_KOK / "modeller"
SURUM = "v2"                                   # karar #29
AYAR_PENCERESI = 19                            # en son arama penceresi


def kilitli_pencere() -> Pencere:
    test_bas = KILITLI_TEST_BASLANGIC_MS        # 01.09.2026 00:00 UTC
    test_bit = _ay_basi(2026, 12)               # 01.12.2026 00:00 UTC (hariç)
    dog_bas = _ay_basi(2026, 8)
    return Pencere(no=21, fit_bas=_ay_basi(2025, 9), fit_bit=dog_bas - BOSLUK_MS,
                   dog_bas=dog_bas, dog_bit=test_bas - BOSLUK_MS,
                   test_bas=test_bas, test_bit=test_bit, arama_penceresi=AYAR_PENCERESI)


def ayar_kaynagi(model_adi: str):
    kok = "runs" if model_adi == "M1" else f"runs_{SURUM}"
    return PROJE_KOKU / "artifacts" / kok / model_adi / f"arama_P{AYAR_PENCERESI:02d}" / "secilen.json"


def ayarlari_kopyala(kok=KILITLI_KOK) -> None:
    """P19'da seçilen ayarları kilitli klasöre kopyalar (pencere_calistir oradan okur)."""
    for m in ("M1",) + tuple(sinir.MODEL_TANIMI):
        kaynak = ayar_kaynagi(m)
        if not kaynak.exists():
            raise RuntimeError(f"{m}: {kaynak} yok (walk-forward tamamlanmalı).")
        hedef = kok / m / f"arama_P{AYAR_PENCERESI:02d}" / "secilen.json"
        hedef.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(kaynak, hedef)


def model_kaydet(model_adi: str, modeller: list, bilgi: dict, kok=None) -> None:
    """run_wf.MODEL_KANCASI: son eğitilen modelleri diske yazar (canlı paketi / ONNX için)."""
    klasor = (kok or MODEL_KLASORU) / model_adi
    klasor.mkdir(parents=True, exist_ok=True)
    if model_adi == "M1":
        modeller[0].save_model(str(klasor / "M1.json"))
        dosyalar = ["M1.json"]
    else:
        import torch
        dosyalar = []
        for i, m in enumerate(modeller):
            ad = f"tohum_{sinir.TOHUM + i}.pt"
            torch.save(m.state_dict(), klasor / ad)
            dosyalar.append(ad)
        bilgi = {**bilgi, "sekans": sinir.SEKANS, "surum": SURUM}
    run_wf._yaz(klasor / "bilgi.json", {"model": model_adi, "dosyalar": dosyalar, **bilgi})


def _ozet(s: dict) -> dict:
    o = {"sharpe": s["test_islem"]["sharpe"], "mdd": s["test_islem"]["mdd"],
         "islem": s["test_islem"]["islem_sayisi"],
         "toplam_log_getiri": s["test_islem"]["toplam_log_getiri"]}
    if "test_tahmin" in s:
        o.update(macro_f1=s["test_tahmin"]["macro_f1"], mcc=s["test_tahmin"]["mcc"], p_star=s["p_star"])
    return o


def tablo_yaz(kayit: dict) -> None:
    print(f"\n=== KİLİTLİ TEST (Eyl-Kas 2026) — {kayit.get('calisma_zamani', '')} ===")
    print(f"{'Model':<6}{'Macro-F1':>9}{'MCC':>9}{'Sharpe':>9}{'MDD':>8}{'İşlem':>7}{'log getiri':>12}")
    for m, o in kayit["sonuclar"].items():
        f1 = f"{o['macro_f1']:.4f}" if "macro_f1" in o else "–"
        mcc = f"{o['mcc']:+.4f}" if "mcc" in o else "–"
        print(f"{m:<6}{f1:>9}{mcc:>9}{o['sharpe']:>+9.2f}{o['mdd'] * 100:>7.1f}%{o['islem']:>7}"
              f"{o['toplam_log_getiri']:>+12.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kilitli test (tek sefer, spec 6.5)")
    ap.add_argument("--goster", action="store_true", help="kayıtlı sonucu göster (çalıştırmaz)")
    args = ap.parse_args(argv)

    if SONUC.exists():
        if not args.goster:
            print("KİLİTLİ TEST DAHA ÖNCE ÇALIŞTIRILDI — tek sefer kuralı gereği tekrar çalışmaz.")
        tablo_yaz(json.loads(SONUC.read_text(encoding="utf-8")))
        return 0 if args.goster else 1
    if args.goster:
        print("Kilitli test henüz çalıştırılmadı.")
        return 1

    t0 = time.time()
    pen = kilitli_pencere()
    print("KİLİTLİ TEST başlıyor (TEK SEFER).")
    print(pen.ozet().replace("P21", "P21 (kilitli)") + f"..{ms_metin(pen.test_bit - SAAT_MS)[:7]}")
    print("Veri yükleniyor (parmak izi kontrolü)...")
    df = donmus_veriyi_yukle()
    if df.t.max() < pen.test_bit - SAAT_MS:
        raise RuntimeError("Dondurulmuş veri kilitli dönemin sonuna kadar uzanmıyor.")
    tablo = tablo_hazirla(df, kilitli_dahil=True)

    sinir.surum_ayarla(SURUM)
    run_wf.KAYIT_KOKU = KILITLI_KOK            # önem sırası ve M1 ayarı kilitli klasörden okunur
    run_wf.MODEL_KANCASI = model_kaydet
    ayarlari_kopyala()

    sonuclar = {}
    for m in run_wf.MODELLER:
        print(f"\n===== {m} =====")
        klasor = KILITLI_KOK / m
        klasor.mkdir(parents=True, exist_ok=True)
        s = run_wf.pencere_calistir(m, pen, tablo, klasor)
        sonuclar[m] = _ozet(s)
        print(f"  -> Sharpe {sonuclar[m]['sharpe']:+.2f}, işlem {sonuclar[m]['islem']}"
              + (f", Macro-F1 {sonuclar[m]['macro_f1']:.4f}, MCC {sonuclar[m]['mcc']:+.4f}"
                 if "macro_f1" in sonuclar[m] else ""))

    kayit = {"calisma_zamani": time.strftime("%Y-%m-%d %H:%M"), "surum_sinir": SURUM,
             "ayar_penceresi": f"P{AYAR_PENCERESI:02d}", "pencere": pen.ozet(),
             "sure_dk": round((time.time() - t0) / 60, 1), "sonuclar": sonuclar}
    run_wf._yaz(SONUC, kayit)
    tablo_yaz(kayit)
    print(f"\nsüre: {kayit['sure_dk']} dk  ->  {KILITLI_KOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
