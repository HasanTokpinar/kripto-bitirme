"""
H1 DENEMESİ: ONNX dönüşümü ve eğitim süresi ölçümü
==================================================

NEDEN BU DENEME?
  Mimarideki iki riski ve şartnamedeki S5 kararını erkenden test eder:
  1) "Attention katmanı ONNX'e çevrilemez" riski
  2) "Model ve kütüphaneler Lambda'ya sığmaz" riski (dosya boyutları)
  3) S5: Ayar araması ne sıklıkla yapılabilir? -> bir eğitimin süresi

  GERÇEK VERİ KULLANILMAZ. Rastgele (sahte) sayılar kullanılır, çünkü burada
  modelin doğruluğunu değil, "çalışıyor mu, ne kadar sürüyor" sorusunu ölçüyoruz.
  Boyutlar gerçek projeyle aynıdır: ~8.000 örnek, 60 saat, 35 gösterge, 3 sınıf.

ÇALIŞTIRMA (Windows, proje klasöründe, sanal ortam açıkken):
  python experiments\\h1_onnx_ve_sure_testi.py

ÇIKTI:
  Ekrana bir özet yazar ve experiments\\h1_sonuc.json dosyasına kaydeder.
"""

import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Gerçek projeyle aynı boyutlar (spec Bölüm 5)
# ---------------------------------------------------------------------------
N_ORNEK = 8000      # bir walk-forward penceresindeki FIT örnek sayısı (~11 ay)
PENCERE = 60        # LSTM'in baktığı saat sayısı
N_GOSTERGE = 35     # gösterge havuzu
K_SECILEN = 15      # hibrit modelde seçilen gösterge sayısı (en büyük değer)
N_SINIF = 3         # düşüş / yatay / yükseliş
OLCUM_TURU = 3      # süre ölçümü için kaç tur (epoch) eğitilecek
TOHUM = 42

SONUC = {"bilgisayar": platform.platform(), "python": platform.python_version()}
CIKTI_DOSYASI = Path(__file__).with_name("h1_sonuc.json")


def baslik(metin):
    print("\n" + "=" * 70 + f"\n{metin}\n" + "=" * 70)


def boyut_kb(yol):
    return round(Path(yol).stat().st_size / 1024, 1)


rng = np.random.default_rng(TOHUM)
gecici = Path(tempfile.mkdtemp(prefix="h1_"))

# ---------------------------------------------------------------------------
# BÖLÜM A: XGBoost (M1) -> ONNX
# ---------------------------------------------------------------------------
baslik("A) XGBoost: eğitim süresi + ONNX dönüşümü")
try:
    import onnxruntime as ort
    import xgboost as xgb
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType

    X = rng.normal(size=(N_ORNEK, N_GOSTERGE)).astype(np.float32)
    y = rng.integers(0, N_SINIF, size=N_ORNEK)

    # Ayar aralığının EN PAHALI ucu: 600 ağaç, derinlik 8 -> en kötü durum süresi
    model = xgb.XGBClassifier(
        n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.8,
        objective="multi:softprob", tree_method="hist", random_state=TOHUM,
    )
    t0 = time.perf_counter()
    model.fit(X, y)
    xgb_sure = time.perf_counter() - t0
    print(f"  Eğitim süresi (en pahalı ayar): {xgb_sure:.1f} sn")

    onnx_model = convert_xgboost(
        model, initial_types=[("girdi", FloatTensorType([None, N_GOSTERGE]))],
        target_opset=15,
    )
    yol = gecici / "M1.onnx"
    yol.write_bytes(onnx_model.SerializeToString())

    oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
    cikislar = oturum.run(None, {"girdi": X[:500]})
    p_onnx = np.asarray(cikislar[1] if len(cikislar) > 1 else cikislar[0])
    if p_onnx.dtype == object:  # bazı sürümler olasılığı sözlük listesi döndürür
        p_onnx = np.array([[d[i] for i in range(N_SINIF)] for d in p_onnx])
    p_orij = model.predict_proba(X[:500])
    fark = float(np.max(np.abs(p_onnx - p_orij)))
    print(f"  ONNX dosya boyutu: {boyut_kb(yol)} KB")
    print(f"  En büyük olasılık farkı (orijinal - ONNX): {fark:.2e}  "
          f"-> {'GEÇTİ' if fark < 1e-5 else 'KALDI'} (eşik 1e-5)")
    SONUC["xgboost"] = {"durum": "ok", "egitim_sn": round(xgb_sure, 1),
                        "onnx_kb": boyut_kb(yol), "max_fark": fark,
                        "gecti": fark < 1e-5}
except Exception as e:  # deneme amaçlı: hatayı kaydet, devam et
    print(f"  HATA: {type(e).__name__}: {e}")
    SONUC["xgboost"] = {"durum": "hata", "hata": f"{type(e).__name__}: {e}"}

# ---------------------------------------------------------------------------
# BÖLÜM B: Attention-LSTM (M3) ve düz LSTM (M2) -> ONNX + süre
# ---------------------------------------------------------------------------
baslik("B) LSTM ve Attention-LSTM: eğitim süresi + ONNX dönüşümü")
try:
    import onnxruntime as ort
    import torch
    from torch import nn

    torch.manual_seed(TOHUM)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    class AttentionLSTM(nn.Module):
        """spec 5.2: skor = v^T * tanh(W*h), softmax ile ağırlık, ağırlıklı toplam.
        Yalnızca standart katmanlar -> ONNX'e çevrilebilmeli."""

        def __init__(self, n_girdi, gizli=128, katman=2, dropout=0.3, dikkat=True):
            super().__init__()
            self.dikkat = dikkat
            self.lstm = nn.LSTM(n_girdi, gizli, num_layers=katman, batch_first=True,
                                dropout=dropout if katman > 1 else 0.0)
            self.W = nn.Linear(gizli, gizli)
            self.v = nn.Linear(gizli, 1, bias=False)
            self.cikis = nn.Linear(gizli, N_SINIF)

        def forward(self, x):                        # x: (batch, 60, n_girdi)
            h, _ = self.lstm(x)                      # h: (batch, 60, gizli)
            if self.dikkat:
                skor = self.v(torch.tanh(self.W(h)))         # (batch, 60, 1)
                agirlik = torch.softmax(skor, dim=1)          # saatlerin önemi
                ozet = (agirlik * h).sum(dim=1)               # (batch, gizli)
            else:
                ozet = h[:, -1, :]                   # düz LSTM: son saatin çıktısı
            return torch.softmax(self.cikis(ozet), dim=-1)

    def olc_ve_donustur(ad, n_girdi, dikkat):
        X = torch.randn(N_ORNEK, PENCERE, n_girdi)
        y = torch.randint(0, N_SINIF, (N_ORNEK,))
        # Ayar aralığının EN PAHALI ucu: 2 katman, 128 gizli birim
        model = AttentionLSTM(n_girdi, gizli=128, katman=2, dikkat=dikkat)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        kayip_fn = nn.NLLLoss()

        model.train()
        t0 = time.perf_counter()
        for _ in range(OLCUM_TURU):
            for i in range(0, N_ORNEK, 256):          # batch = 256 (spec 5.4)
                opt.zero_grad()
                p = model(X[i:i + 256])
                kayip = kayip_fn(torch.log(p + 1e-9), y[i:i + 256])
                kayip.backward()
                opt.step()
        tur_sn = (time.perf_counter() - t0) / OLCUM_TURU
        print(f"  [{ad}] 1 tur (epoch) süresi: {tur_sn:.1f} sn")

        model.eval()
        ornek = X[:500]
        yol = gecici / f"{ad}.onnx"
        argumanlar = dict(input_names=["girdi"], output_names=["olasilik"],
                          dynamic_axes={"girdi": {0: "batch"}, "olasilik": {0: "batch"}},
                          opset_version=17)
        try:   # yeni PyTorch sürümlerinde eski (güvenilir) dışa aktarıcıyı seç
            torch.onnx.export(model, ornek[:1], str(yol), dynamo=False, **argumanlar)
        except TypeError:
            torch.onnx.export(model, ornek[:1], str(yol), **argumanlar)

        oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        p_onnx = oturum.run(None, {"girdi": ornek.numpy()})[0]
        with torch.no_grad():
            p_orij = model(ornek).numpy()
        fark = float(np.max(np.abs(p_onnx - p_orij)))
        print(f"  [{ad}] ONNX boyutu: {boyut_kb(yol)} KB, en büyük fark: {fark:.2e} "
              f"-> {'GEÇTİ' if fark < 1e-5 else 'KALDI'}")
        return {"durum": "ok", "tur_sn": round(tur_sn, 2), "onnx_kb": boyut_kb(yol),
                "max_fark": fark, "gecti": fark < 1e-5}

    SONUC["lstm_M2"] = olc_ve_donustur("M2_LSTM", N_GOSTERGE, dikkat=False)
    SONUC["attn_lstm_M3"] = olc_ve_donustur("M3_AttnLSTM", K_SECILEN, dikkat=True)
    SONUC["attn_lstm_A2"] = olc_ve_donustur("A2_AttnLSTM_tum", N_GOSTERGE, dikkat=True)
except Exception as e:
    print(f"  HATA: {type(e).__name__}: {e}")
    SONUC["lstm"] = {"durum": "hata", "hata": f"{type(e).__name__}: {e}"}

# ---------------------------------------------------------------------------
# BÖLÜM C: S5 kararı için toplam süre tahmini
# ---------------------------------------------------------------------------
baslik("C) S5 için tahmin: ayar araması ne kadar sürer?")
ORT_TUR = 20     # erken durdurma ile beklenen ortalama tur (en fazla 50)
DENEME = 30      # her modele 30 ayar denemesi
PENCERE_SAYISI = 20
NN_MODELLER = ["lstm_M2", "attn_lstm_M3", "attn_lstm_A2"]  # A1 ~ M3 kadar sürer
turlar = [SONUC[m]["tur_sn"] for m in NN_MODELLER if SONUC.get(m, {}).get("durum") == "ok"]
if turlar:
    # en pahalı ayarla ölçüldü; ortalama ayar yaklaşık yarı maliyetli kabul edilir
    bir_egitim_dk = (np.mean(turlar) * 0.5 * ORT_TUR) / 60
    nn_model_sayisi = 4                               # M2, M3, A1, A2
    senaryolar = {"her_pencerede": PENCERE_SAYISI, "her_3_pencerede": 7, "yalnizca_ilk": 1}
    tahmin = {}
    for ad, arama_sayisi in senaryolar.items():
        arama = arama_sayisi * DENEME * nn_model_sayisi * bir_egitim_dk
        yeniden = PENCERE_SAYISI * nn_model_sayisi * bir_egitim_dk  # seçilen ayarla her pencere
        tahmin[ad] = round((arama + yeniden) / 60, 1)
        print(f"  {ad:<16}: ~{tahmin[ad]} saat (sinir ağları, tek bilgisayar)")
    print(f"  (1 sinir ağı eğitimi ortalama ~{bir_egitim_dk:.1f} dk varsayıldı)")
    SONUC["s5_tahmin_saat"] = tahmin
    SONUC["bir_egitim_dk"] = round(bir_egitim_dk, 2)
else:
    print("  Sinir ağı ölçümü yok, tahmin yapılamadı.")

# ---------------------------------------------------------------------------
# Özet
# ---------------------------------------------------------------------------
baslik("ÖZET")
onnx_boyut = sum(v.get("onnx_kb", 0) for v in SONUC.values() if isinstance(v, dict))
print(f"  Toplam ONNX boyutu (4 model): ~{onnx_boyut:.0f} KB "
      f"(Lambda sınırı 250 MB -> sorun {'yok' if onnx_boyut < 50_000 else 'olabilir'})")
CIKTI_DOSYASI.write_text(json.dumps(SONUC, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"  Sonuçlar kaydedildi: {CIKTI_DOSYASI}")
print("  Bu dosyanın içeriğini Claude'a gönder.")
