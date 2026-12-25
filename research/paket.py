"""
research/paket.py — Canlı model paketi: artifacts/kilitli/modeller -> model_package/   [spec 7.4]
=====================================================================================================

  M1          : XGBoost -> ONNX (onnxmltools)
  M2/M3/A1/A2 : 3 seed'li PyTorch modeli -> TEK ONNX dosyası; dosyanın içinde 3 modelin softmax
                olasılıklarının ortalaması alınır (araştırmadaki topluluk ile aynı; Günlük #31-a)
  B0, B1      : kural (ONNX yok); manifest'te tür olarak yazılır
  manifest.json   : sürüm, veri parmak izi, her modelin türü/dosyası/girdi-çıkış adları/sütunları/p*
  preprocess.json : her ONNX modelinin kırpma sınırları + ölçekleme ortalama/std (FIT'ten)

DOĞRULAMA (spec 7.4: fark < 1e-5): kilitli testin 2.183 saatinin TAMAMI için ONNX çıktısı, kilitli
testte PyTorch/XGBoost ile kaydedilen olasılıklarla (artifacts/kilitli/<M>/P21_tahmin.parquet)
karşılaştırılır. Fark eşiği aşarsa paket YAZILMAZ (eski paket korunur).

Çalıştırma (proje klasöründe, venv açıkken):   python -m research.paket
"""

from __future__ import annotations

import json
import shutil
import time

import numpy as np
import pandas as pd

from research.data.fetch import OZET_DOSYASI, PROJE_KOKU, VARSAYILAN_KLASOR, donmus_veriyi_yukle
from research.kilitli_test import KILITLI_KOK, MODEL_KLASORU, SURUM, kilitli_pencere
from research.models import sinir
from research.walkforward import dilim, tablo_hazirla
from shared.features import GOSTERGE_ADLARI, ISINMA

PAKET = PROJE_KOKU / "model_package"
ESIK = 1e-5
SINIR_AGLARI = ("M2", "M3", "A1", "A2")


def _oku(yol):
    return json.loads(yol.read_text(encoding="utf-8"))


def sinir_onnx(m: str, bilgi: dict, hedef) -> dict:
    import torch

    n_girdi = len(bilgi["sutunlar"])
    aglar = []
    for d in bilgi["dosyalar"]:
        ag = sinir.model_kur(n_girdi, bilgi["ayar"], bilgi["dikkat"])
        ag.load_state_dict(torch.load(MODEL_KLASORU / m / d, map_location="cpu"))
        aglar.append(ag.eval())

    class Topluluk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.aglar = torch.nn.ModuleList(aglar)

        def forward(self, x):
            return torch.stack([torch.softmax(a(x), dim=-1) for a in self.aglar]).mean(dim=0)

    top = Topluluk().eval()
    x = torch.zeros(1, bilgi["sekans"], n_girdi)
    arg = dict(input_names=["girdi"], output_names=["olasilik"], opset_version=17,
               dynamic_axes={"girdi": {0: "batch"}, "olasilik": {0: "batch"}})
    with torch.no_grad():
        try:
            torch.onnx.export(top, x, str(hedef), dynamo=False, **arg)
        except TypeError:                                  # eski torch: dynamo parametresi yok
            torch.onnx.export(top, x, str(hedef), **arg)
    return {"girdi": "girdi", "cikis": "olasilik", "sekans": bilgi["sekans"], "seed_sayisi": len(aglar)}


def xgb_onnx(hedef) -> dict:
    import onnxruntime as ort
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    from xgboost import XGBClassifier

    x = XGBClassifier()
    x.load_model(str(MODEL_KLASORU / "M1" / "M1.json"))
    onx = convert_xgboost(x, initial_types=[("girdi", FloatTensorType([None, len(GOSTERGE_ADLARI)]))],
                          target_opset=15)
    hedef.write_bytes(onx.SerializeToString())
    cikislar = ort.InferenceSession(str(hedef), providers=["CPUExecutionProvider"]).get_outputs()
    olasilik = [c.name for c in cikislar if "float" in c.type]
    if len(olasilik) != 1:
        raise RuntimeError(f"M1 ONNX çıkışları beklenmedik: {[(c.name, c.type) for c in cikislar]}")
    return {"girdi": "girdi", "cikis": olasilik[0], "sekans": 0}


def dogrula(klasor, manifest, onisleme, tablo, test_idx) -> dict:
    """Her ONNX modeli için kilitli testin tüm saatlerinde |ONNX − kaydedilen| en büyük farkı."""
    import onnxruntime as ort

    adlar = list(GOSTERGE_ADLARI)
    X = tablo[adlar].to_numpy(float)
    farklar = {}
    for m, b in manifest["modeller"].items():
        if b["tur"] != "onnx":
            continue
        p = {k: np.asarray(v, float) for k, v in onisleme[m].items()}
        Z = (np.clip(X, p["alt"], p["ust"]) - p["ortalama"]) / p["std"]
        Z = Z[:, [adlar.index(a) for a in b["sutunlar"]]].astype(np.float32)
        s = ort.InferenceSession(str(klasor / b["dosya"]), providers=["CPUExecutionProvider"])
        if b["sekans"]:
            cikis = np.concatenate([s.run([b["cikis"]], {b["girdi"]: Z[i - b["sekans"] + 1:i + 1][None]})[0]
                                    for i in test_idx])          # canlıdaki gibi tek tek
        else:
            cikis = s.run([b["cikis"]], {b["girdi"]: Z[test_idx]})[0]
        ref = pd.read_parquet(KILITLI_KOK / m / "P21_tahmin.parquet")
        if not np.array_equal(ref.t.to_numpy(), tablo.t.to_numpy()[test_idx]):
            raise RuntimeError(f"{m}: kilitli test saatleri hizalı değil")
        farklar[m] = float(np.abs(cikis - ref[["p_dusus", "p_yatay", "p_yukselis"]].to_numpy()).max())
        print(f"  {m}: {len(test_idx)} saat, en büyük fark {farklar[m]:.2e}"
              f"  {'TAMAM' if farklar[m] < ESIK else 'EŞİK AŞILDI'}")
    return farklar


def main() -> int:
    if not (KILITLI_KOK / "sonuc.json").exists():
        raise RuntimeError("Önce kilitli test çalıştırılmalı (python -m research.kilitli_test).")
    t0 = time.time()
    gecici = PROJE_KOKU / "model_package_yeni"
    if gecici.exists():
        shutil.rmtree(gecici)
    gecici.mkdir()

    modeller, onisleme = {"B0": {"tur": "al_tut", "p_star": None}}, {}
    p21 = {m: _oku(KILITLI_KOK / m / "P21.json") for m in ("B1", "M1") + SINIR_AGLARI}
    modeller["B1"] = {"tur": "kural", "p_star": p21["B1"]["p_star"]}
    print("M1 -> ONNX ...")
    bilgi = _oku(MODEL_KLASORU / "M1" / "bilgi.json")
    modeller["M1"] = {"tur": "onnx", "dosya": "M1.onnx", **xgb_onnx(gecici / "M1.onnx"),
                      "sutunlar": bilgi["sutunlar"], "p_star": p21["M1"]["p_star"]}
    onisleme["M1"] = bilgi["on_isleme"]
    for m in SINIR_AGLARI:
        print(f"{m} -> ONNX (seed'ler tek dosyada) ...")
        bilgi = _oku(MODEL_KLASORU / m / "bilgi.json")
        modeller[m] = {"tur": "onnx", "dosya": f"{m}.onnx", **sinir_onnx(m, bilgi, gecici / f"{m}.onnx"),
                       "sutunlar": bilgi["sutunlar"], "dikkat": bilgi["dikkat"], "p_star": p21[m]["p_star"]}
        onisleme[m] = bilgi["on_isleme"]

    manifest = {
        "surum": f"{SURUM}-kilitli-{time.strftime('%Y%m%d')}",
        "olusturma": time.strftime("%Y-%m-%d %H:%M"),
        "kaynak": "artifacts/kilitli (P21: FIT 2025-09..2026-07, DOĞ 2026-08; ayarlar P19; sinir ağları v2)",
        "veri_parmak_izi": (VARSAYILAN_KLASOR / OZET_DOSYASI).read_text(encoding="utf-8").split()[0],
        "gostergeler": list(GOSTERGE_ADLARI), "isinma": ISINMA, "modeller": modeller,
    }
    (gecici / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (gecici / "preprocess.json").write_text(json.dumps(onisleme, indent=1), encoding="utf-8")

    print("Doğrulama: ONNX = kilitli testte kaydedilen olasılıklar mı? (eşik 1e-5)")
    tablo = tablo_hazirla(donmus_veriyi_yukle(), kilitli_dahil=True)
    pen = kilitli_pencere()
    test_idx = dilim(tablo, pen.test_bas, pen.test_bit, yalniz_gecerli=False).index.to_numpy()
    farklar = dogrula(gecici, manifest, onisleme, tablo, test_idx)
    if max(farklar.values()) >= ESIK:
        print(f"\nDOĞRULAMA BAŞARISIZ -> paket yazılmadı ({gecici} incelenebilir).")
        return 1
    manifest["dogrulama_en_buyuk_fark"] = farklar
    (gecici / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if PAKET.exists():
        shutil.rmtree(PAKET)
    gecici.rename(PAKET)
    boyut = sum(f.stat().st_size for f in PAKET.iterdir()) / 1e6
    print(f"\nPaket hazır: {PAKET}  ({boyut:.1f} MB, {time.time() - t0:.0f} sn)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
