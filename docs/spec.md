# Teknik Şartname — Hibrit ML ile BTC/USDT 4 Saatlik Yön Tahmini

> **Bu belge nedir?** Projedeki her kuralın TEK ve KESİN tanımı.
> Kod bu belgeye göre yazılır. Kod ile belge çelişirse belge düzeltilir ya da kod düzeltilir;
> ikisi asla farklı kalmaz. Her değişiklik `Proje_Gunlugu.txt` → DEĞİŞİKLİKLER'e yazılır.
>
> Sürüm: **1.0** · Başlangıç: 2026-11-20 · Onay: 2026-11-25 · Durum: Bölüm 1–7 onaylandı (yalnızca S5 süre ölçümünü bekliyor)

| Bölüm | Konu | Kodda karşılığı | Durum |
|---|---|---|---|
| 1 | Sabitler ve veri | `research/data/fetch.py`, `shared/candles.py` | ✅ onaylandı |
| 2 | Etiket (hedef) | `shared/labels.py` | ✅ taslak |
| 3 | Maliyet ve alım-satım kuralı | `shared/trading_rule.py` | ✅ onaylandı |
| 4 | Gösterge havuzu | `shared/features.py` | ✅ onaylandı |
| 5 | Walk-forward, modeller, ayar araması | `research/` | ✅ onaylandı (S5 süre ölçümünü bekliyor) |
| 6 | Ölçütler ve istatistik | `research/metrics.py` | ✅ onaylandı |
| 7 | Canlı sistem: Firestore, 8 uç nokta, model paketi | `live/` | ✅ onaylandı |

---

## 1. Sabitler ve Veri

### 1.1 Sabitler
> ✅ Tarihler onaylandı (2026-11-20).

| Ad | Değer | Açıklama |
|---|---|---|
| `SYMBOL` | `BTCUSDT` | İşlem çifti |
| `CATEGORY` | `spot` | **Mutlaka gönderilmeli.** Bybit'te varsayılan `linear` (vadeli) — unutulursa yanlış piyasanın verisi gelir |
| `INTERVAL` | `60` | 1 saatlik mum |
| `TZ` | UTC | Tüm zaman damgaları UTC, milisaniye |
| `DATA_START` | 2024-01-01 00:00 UTC | Veri başlangıcı (~2 yıl 11 ay) |
| `DATA_END` | 2026-11-30 23:00 UTC | Dondurma noktası (son mumun açılış saati) |
| `LOCKED_TEST` | 2026-09-01 00:00 → 2026-11-30 23:00 UTC | Kilitli test, son 3 ay. Model seçimi bitene kadar DOKUNULMAZ |

Beklenen satır sayısı: ≈ 25.550 saat (göstergeler ve etiket sonrası bir miktar azalır).

### 1.2 Veri kaynağı
- Uç nokta: `GET /v5/market/kline` (herkese açık, anahtar gerekmez)
- Parametreler: `category=spot&symbol=BTCUSDT&interval=60&start=<ms>&end=<ms>&limit=1000`
- Tek istekte en fazla **1000 mum** → veri parça parça çekilir.
- Dönen her mum: `[startTime, open, high, low, close, volume, turnover]` (hepsi metin, sayıya çevrilir).
- **Dikkat:** liste **yeniden eskiye** sıralı gelir → birleştirmeden sonra `startTime`'a göre artan sıralanır.

### 1.3 Mum tanımı
`t` indisli mum, `startTime = T` ise `[T, T+1 saat)` aralığını kapsar.
- `O(t)` açılış, `H(t)` en yüksek, `L(t)` en düşük, `C(t)` kapanış, `V(t)` hacim (BTC).
- Bir mum **ancak bitiş zamanı geçtikten sonra** "kapanmış" sayılır. Henüz bitmemiş mum hiçbir hesapta kullanılmaz (canlıda Bybit son satırda açık mumu da döndürür → atılır).

### 1.4 Kalite kontrolleri (sırasıyla)
1. Zaman damgaları UTC'ye çevrilir.
2. Aynı `startTime`'a sahip yinelenen satırlar silinir (ilk kayıt tutulur).
3. Eksik saat kontrolü: beklenen saat listesiyle karşılaştırılır. Eksik mum **doldurulmaz**, sayısı ve tarihleri raporlanır.
4. Hatalı satır işaretleme: `H < L`, `O` veya `C` [L, H] dışında, `V < 0`, fiyat ≤ 0.
5. Çıktı: `data/quality_report.json` (toplam satır, eksik saatler, işaretli satırlar).

### 1.5 Dondurma
- Temiz veri tek dosya: `data/btcusdt_1h_frozen.parquet`
- Dosyanın SHA-256 özeti `data/FROZEN_HASH.txt` içine yazılır. Her eğitim betiği başlarken özeti kontrol eder; tutmazsa çalışmaz.
- Neden: tüm modellerin birebir aynı veriyle eğitildiği kanıtlanabilsin (yeniden üretilebilirlik).

---

## 2. Etiket (Tahmin Hedefi)

### 2.1 Zaman çizelgesi
Karar, `t` mumu kapandıktan hemen sonra verilir.
```
   ... t-1 | t (son kapanmış) | t+1 | t+2 | t+3 | t+4 | ...
                          ^karar   ^giriş O(t+1)          ^çıkış C(t+4)
```

### 2.2 Getiri
`r(t) = ln( C(t+4) / O(t+1) )`
Dönem içindeki en yüksek/en düşük fiyatlar kullanılmaz; her saate tek etiket.

### 2.3 Dinamik eşik
- Saatlik log getiri: `g(i) = ln( C(i) / C(i-1) )`
- `σ(t)` = `g(t-167) … g(t)` değerlerinin standart sapması (son 168 saat = 7 gün). **Yalnızca t'ye kadar kapanmış mumlar.** Örneklem standart sapması (ddof = 1).
- `θ(t) = max( k · 2 · σ(t) , c )`
  - `2 = √4` → saatlik oynaklık 4 saate taşınır
  - `k = 0.50` (duyarlılık analizi: 0.25, 0.50, 0.75 — yalnızca eğitim dilimlerinde)
  - `c = 0.0030` → bir tam turun maliyeti (Bölüm 3). Log cinsinden `ln(1.0015/0.9985) ≈ 0.0030`, yani tam olarak başa baş noktası.

### 2.4 Sınıflar
| Kod | Ad | Koşul |
|---|---|---|
| 0 | DÜŞÜŞ | `r(t) < −θ(t)` |
| 1 | YATAY | `−θ(t) ≤ r(t) ≤ θ(t)` |
| 2 | YÜKSELİŞ | `r(t) > θ(t)` |

- İlk 168 satırda σ hesaplanamaz → atılır. Son 4 satırın geleceği yoktur → etiketsiz, atılır.
- Etiket sınıf dağılımı her pencerede raporlanır (YATAY'ın çok büyümesi beklenen bir risk).

### 2.5 Kontrol örneği (birim testi olarak da yazılacak)
σ = 0.0040 → θ = max(0.5·2·0.0040, 0.0030) = 0.0040
O(t+1)=60 000, C(t+4)=60 300 → r ≈ 0.00499 → **YÜKSELİŞ**
O(t+1)=60 000, C(t+4)=59 880 → r ≈ −0.00200 → **YATAY**

---

## 3. Maliyet ve Alım-Satım Kuralı

### 3.1 Maliyet
- Komisyon %0,10 + kayma %0,05 = her yönde %0,15
- Etkin alım fiyatı = `fiyat × 1.0015`, etkin satış fiyatı = `fiyat × 0.9985`
- Tam tur ≈ %0,30. Backtest, kâğıt kazanç ve `/whatif` **aynı fonksiyonu** kullanır.

### 3.2 Model çıktısı
Her saat, her model 3 olasılık üretir: `p_dusus, p_yatay, p_yukselis` (toplamı 1).

### 3.3 Kural (durum makinesi)
İki durum var: **NAKİT** (elde BTC yok) ve **POZİSYON** (elde BTC var).
`t` kapandıktan sonra karar verilir, emir `O(t+1)` fiyatından gerçekleşir.

| Durum | Koşul | Eylem |
|---|---|---|
| NAKİT | `p_yukselis > p*` | Tüm bakiyeyle AL @ O(t+1) → POZİSYON, sayaç = 0 |
| NAKİT | aksi | Bekle |
| POZİSYON | `p_dusus > p*` | SAT @ O(t+1) → NAKİT |
| POZİSYON | sayaç = 4 (4 saat doldu) | SAT @ O(t+1) → NAKİT |
| POZİSYON | aksi | Tut, sayaç += 1 |

- Uygulama notu: Pozisyondayken her karar anında bir saat daha tamamlanmış sayılır (`tamamlanan = sayaç + 1`); `tamamlanan ≥ 4` ise satılır. Örnek: t=9'da AL (O(10)'dan), t=13'te SAT (O(14)'ten) → 10, 11, 12, 13 mumları = 4 saat; etiketin O(t+1) → C(t+4) aralığıyla aynı.

- Her saat **bağımsız** karar verilir; sinyaller saatten saate taşınmaz.
- NAKİT durumunda DÜŞÜŞ sinyali hiçbir eylem doğurmaz. Özet: NAKİT → yalnızca YÜKSELİŞ dinlenir; POZİSYON → yalnızca DÜŞÜŞ ve sayaç dinlenir.
- Süre dolduğu için satış yapılan saatte yeni alım yapılmaz (S2).

- `p* = 0.50` başlangıç; yalnızca doğrulama dilimlerinde 0.40–0.70, 0.05 adımla ayarlanır.
- Yalnızca spot, kaldıraç yok, açığa satış yok.
- Aynı mum için ikinci emir verilmez (canlıda mumun `startTime`'ı emir kimliği olarak kullanılır).

### 3.4 AÇIK SORULAR (Hasan karar verecek)
- **S1 — Sayaç sıfırlanır mı?** ✅ KARAR (2026-11-20): **Hayır.** Pozisyon alımdan itibaren en fazla 4 saat tutulur; pozisyondayken gelen YÜKSELİŞ sinyalleri sayacı etkilemez. Gerekçe: tahmin ufku = işlem süresi = 4 saat; işlem sonucu doğrudan tahminin doğruluğunu ölçer. (Günlük: DEĞİŞİKLİKLER #7)
- **S2 — Aynı saatte sat-al?** ✅ KARAR (2026-11-20): **Hayır.** Süre dolduğu için satılan saatte alım yapılmaz; o saatin sinyali sonraki saate taşınmaz. Sonraki saatten itibaren her saat yeni tahminle normal kural uygulanır. Gerekçe: aynı fiyattan sat-al hiçbir şey değiştirmeden %0,30 masraf ödetir ve S1'i dolaylı olarak bozar. (Günlük: DEĞİŞİKLİKLER #8)

---

## 4. Gösterge Havuzu (Bağımsız Değişkenler) — pilot sonrası 33 gösterge

### 4.1 Temel kurallar
> ✅ Bölüm 4 onaylandı (2026-11-20).

1. **Yalnızca geçmiş:** Her gösterge `t` anında yalnızca `t` ve öncesindeki kapanmış mumlarla hesaplanır. Ortalanmış pencere, geleceğe bakan dolgu (backfill) YASAK.
2. **Fiyat düzeyinden bağımsız:** Ham fiyat (ör. 60 000) modele verilmez. Her gösterge oran, getiri ya da 0–100 gibi sınırlı bir ölçeğe çevrilir. Neden: 2024'te 40 bin, 2026'da 100 bin civarındaki fiyatlar model için "hiç görmediği sayılar" olur; oranlar ise dönemler arasında karşılaştırılabilir kalır.
3. **Tek kod:** Tüm göstergeler `shared/features.py` içinde **numpy** ile yazılır. Eğitim, backtest ve canlı bot aynı fonksiyonu çağırır. (Neden numpy: Lambda paket boyutu küçük kalır; harici gösterge kütüphanesi yalnızca `tests/` içinde doğrulama için kullanılır.)
4. **Isınma (warm-up):** En uzun pencere EMA-200'dür. EMA'nın oturması için ilk **600 satır** atılır (σ'nın 168 satırını da kapsar). Canlıda alınan son 1000 mum bu yüzden yeterlidir.

### 4.2 Havuz (35 gösterge, 6 grup)
Notasyon: `EMA_n` üssel hareketli ortalama, `SMA_n` basit hareketli ortalama.

| # | Grup | Gösterge | Formül / not |
|---|---|---|---|
| 1–5 | Getiri | `ret_1, ret_4, ret_12, ret_24, ret_72` | `ln(C(t)/C(t-n))` |
| 6–9 | Fiyat/Trend | `dist_ema_9, _21, _50, _200` | `C(t)/EMA_n − 1` |
| 10 | Fiyat/Trend | `ema_9_21` | `EMA_9/EMA_21 − 1` (kısa-orta kesişim) |
| 11–13 | Fiyat/Trend | `macd, macd_signal, macd_hist` | MACD(12,26,9), her biri `C(t)`'ye bölünür |
| 14 | Fiyat/Trend | `keltner_pos` | `(C − KC_orta)/(KC_üst − KC_orta)`, KC(20, ATR10, 2) |
| 15–16 | Momentum | `rsi_7, rsi_14` | RSI (0–100) |
| 17–18 | Momentum | `stoch_k, stoch_d` | Stokastik %K(14), %D(3) |
| 19 | Momentum | `cci_20` | CCI(20) |
| 20 | Momentum | `willr_14` | Williams %R(14) |
| 21 | Momentum | `roc_12` | `C(t)/C(t-12) − 1` |
| 22 | Oynaklık | `atr_14` | ATR(14)/C(t) |
| 23–24 | Oynaklık | `bb_pctb, bb_width` | Bollinger(20,2): %B ve (üst−alt)/orta |
| 25–26 | Oynaklık | `vol_24, vol_168` | Saatlik log getirilerin std'si (24 ve 168 saat; 168 = etiketteki σ) |
| 27 | Oynaklık | `range_1` | `(H(t) − L(t))/C(t)` |
| 28 | Hacim | `vol_ratio_24` | `ln(V(t)/SMA_24(V))` |
| 29 | Hacim | `obv_slope_24` | `(OBV(t) − OBV(t-24)) / Σ V son 24 saat` |
| 30 | Hacim | `mfi_14` | Para Akışı Endeksi (0–100) |
| 31 | Hacim | `cmf_20` | Chaikin Para Akışı (−1…1) |
| 32 | Hacim | `dist_vwap_24` | `C(t)/VWAP_24 − 1` |
| 33–35 | Trend gücü | `adx_14, plus_di_14, minus_di_14` | ADX ve yön göstergeleri (0–100) |

> Not: OBV'nin kendisi sürekli büyüyen bir sayı olduğu için doğrudan verilmez; 24 saatlik eğimi kullanılır. Ayrıca OBV birikimli olduğundan değeri **sayıma nereden başlandığına** bağlıdır: eğitimde 2024'ten, canlıda son 1000 mumdan başlanır → ham OBV iki yerde farklı çıkar. Eğim ise başlangıç noktasından bağımsızdır.

### 4.3 Ön işleme sırası (her walk-forward penceresinde ayrı)
1. Göstergeler hesaplanır → ısınma satırları ve NaN içeren satırlar atılır.
2. **Uç değer kırpma (winsorizing):** her gösterge için %1 ve %99 sınırları **yalnızca eğitim diliminden** öğrenilir; doğrulama/test/canlı veride bu sınırlar aynen uygulanır. (Günlük: DEĞİŞİKLİKLER #6)
3. **Ölçekleme:** ortalama 0, std 1 (StandardScaler). Parametreler **yalnızca eğitim diliminden** öğrenilir.
4. Kırpma sınırları ve ölçekleme parametreleri model paketine yazılır (canlıda aynısı kullanılır).

### 4.4 Ön deneme (pilot)
Havuz küçük bir veri diliminde denenir: çok NaN üreten, sabit kalan veya başka bir göstergeyle neredeyse aynı (korelasyon > 0,98) olan göstergeler raporlanır ve gerekçesiyle çıkarılır. Pilot sonuçları bilimsel bulgu olarak sunulmaz.

> ✅ **Pilot sonucu (2026-12-07, Günlük #26):** Dilim Şub–Kas 2024 (7.440 satır, test verisinden önce). NaN veya sabit gösterge yok. Eşiği (0,98) aşan iki çift: `stoch_k`–`willr_14` (1,0000; Williams %R = %K − 100) ve `ret_12`–`roc_12` (0,9997). **`willr_14` ve `roc_12` çıkarıldı → havuz 33 gösterge.** Rapor: `data/pilot_report.json`, betik: `research/pilot_features.py`.

### 4.5 Doğrulama testi
`tests/test_features.py`: (a) numpy göstergeleri harici bir kütüphaneyle aynı sonucu veriyor mu, (b) **gelecek sızıntısı testi:** veri `t` noktasında kesilip yeniden hesaplandığında `t` satırının değerleri değişmemeli.

---

## 5. Walk-Forward, Modeller ve Ayar Araması

### 5.1 Pencere düzeni
Her test ayı `i` (i = 1…20; Ocak 2025 … Ağustos 2026) için:
```
[======== FIT (~11 ay) ========][24s][== DOĞRULAMA (1 ay) ==][24s][== TEST (ay i) ==]
 model ağırlıklarını öğrenir           ayar + p* seçilir              sonuç ölçülür
```
- FIT + DOĞRULAMA = test ayından önceki 12 ay.
- **Purge/embargo:** her sınırda 24 saat boşluk. Etiketi bir sonraki dilime taşan satırlar (dilim sonundaki son 4 satır) zaten bu boşluğun içinde kalır.
- Pencere türü: ✅ **KAYAN** (2026-11-25) — her test ayı için önceki 12 ay. Sınırlılıkları: pencere başına veri az, 12 aydan eski nadir olaylar unutulur, 12 ay uzunluğu denenmeden seçildi. (Günlük #9)
- Kırpma sınırları, ölçekleme ve (M3 için) özellik seçimi yalnızca FIT diliminden öğrenilir.
- Kilitli test (Eyl–Kas 2026) bu döngüye dahil DEĞİLDİR; Bölüm 6'da tek sefer.

### 5.2 Karşılaştırılan yöntemler
| Kod | Ad | Girdi | Tanım |
|---|---|---|---|
| B0 | Al-ve-tut | — | Test ayının ilk saatinde al, son saatinde sat. Tek tur maliyet. Sınıf tahmini yok. |
| B1 | Basit kural | `ret_4` | `ret_4(t) > θ(t)` → YÜKSELİŞ, `< −θ(t)` → DÜŞÜŞ, aksi YATAY ("son 4 saat yükseldiyse devam eder"). Tahmin edilen sınıfın olasılığı 1 kabul edilir; aynı alım-satım kuralı uygulanır. |
| M1 | XGBoost | `t` anındaki 35 gösterge (tek satır) | Çok sınıflı (softprob). |
| M2 | LSTM | Son 60 saat × 35 gösterge | LSTM → Dense → softmax(3) |
| M3 | Hibrit | Son 60 saat × K seçilmiş gösterge | XGBoost önem sırası (gain) ile FIT diliminde ilk K gösterge seçilir → Attention-LSTM |
| A1 | Ara model 1 | 60 × K seçilmiş | Dikkat katmanı YOK (seçimin katkısını ölçer) |
| A2 | Ara model 2 | 60 × 35 | Dikkat katmanı VAR, seçim YOK (dikkatin katkısını ölçer) |

**Dikkat (attention) katmanı:** LSTM'in 60 saatlik her adımdaki çıktısına bir puan verilir (`skor = vᵀ·tanh(W·h)`), puanlar softmax ile ağırlığa çevrilir, ağırlıklı toplam sınıflandırıcıya gider. Yalnızca standart katmanlarla (Linear, tanh, softmax, matris çarpımı) yazılır → ONNX'e çevrilebilir.

**Kütüphaneler:** XGBoost (`xgboost`), sinir ağları PyTorch. Sabit tohum (seed = 42).

### 5.3 Sınıf dengesizliği
YATAY sınıfının büyük olması beklenir. ✅ **KARAR (2026-11-25):** Eğitimde sınıf ağırlıkları = FIT dilimindeki sınıf sıklığının tersi (`w_c = N / (3 · N_c)`). Tüm modellere aynı uygulanır. XGBoost'ta `sample_weight`, PyTorch'ta `CrossEntropyLoss(weight=...)`. (Günlük #10)

### 5.4 Ayar araması (hiperparametre)
- Rastgele arama, **her modele 30 deneme** (adil yarış).
- Aralıklar:
  - XGBoost: max_depth 3–8, learning_rate 0,01–0,3 (log), n_estimators 100–600, subsample 0,6–1,0
  - LSTM tabanlılar: katman 1–2, gizli birim 32–128, dropout 0,1–0,5, learning_rate 1e-4–1e-2 (log); M3/A1 için ayrıca K ∈ {10, 12, 15}
- Seçim ölçütü: DOĞRULAMA diliminde **Macro-F1**.
- Sinir ağları: Adam, batch 256, en fazla 50 tur (epoch), doğrulama kaybı 5 tur iyileşmezse erken durdurma.
- Arama sıklığı: ✅ **HER 3 PENCEREDE BİR** (2026-11-25, Günlük #19). Pencere 1, 4, 7, 10, 13, 16, 19'da 30 denemelik arama yapılır; seçilen ayarlar o pencere ve sonraki 2 pencerede kullanılır. Model **ağırlıkları her pencerede** yeniden eğitilir. Ayarlar her zaman geçmiş veriden seçildiği için sızıntı yoktur. XGBoost hızlı olduğu için (en pahalı ayar ~22 sn) aynı düzen ona da uygulanır (adil yarış).
- **Kaldığı yerden devam:** Her deneme ve her pencere sonucu bittiği anda diske yazılır (`artifacts/runs/`). Betik yeniden başlatılınca biten işler atlanır. Laptop kapanır/uyursa kayıp yalnızca o anki eğitimdir.

### 5.5 p* olasılık eşiği
- Ayarlar seçildikten sonra DOĞRULAMA diliminde 0,40–0,70 (0,05 adım) denenir.
- ✅ **KARAR (2026-11-25):** Seçim ölçütü maliyet sonrası Sharpe; **en az 10 işlem** şartıyla. Şartı sağlayan değer yoksa p* = 0,50. (Günlük #11)

---

## 6. Ölçütler, İstatistik ve Kilitli Test

### 6.1 Tahmin ölçütleri (sınıflandırma)
- **Macro-F1:** her sınıfın F1'i ayrı hesaplanır, basit ortalaması alınır (sınıflar eşit ağırlıklı).
- **MCC (çok sınıflı):** −1…1; 0 = rastgele düzey. Dengesiz sınıflarda doğruluktan güvenilir.
- Karışıklık matrisi (confusion matrix) her model için.
- Raporlama: her test penceresi ayrı + 20 pencerenin birleşik sonucu.
- B0 sınıf tahmini üretmez → bu ölçütlerde yer almaz.

### 6.2 İşlem ölçütleri (maliyet sonrası)
- Strateji saatlik getiri serisi: pozisyondayken o saatin log getirisi, nakitteyken 0; alım/satım saatlerinde maliyet (Bölüm 3.1) düşülür.
- **Sharpe** = ortalama / std × √8760 (yıllıklaştırılmış, risksiz faiz = 0).
- **Azami düşüş (MDD):** sermaye eğrisinin önceki zirvesinden en büyük yüzde düşüş.
- **İşlem sayısı**, kazanan işlem oranı, işlem başına ortalama getiri, piyasada kalma oranı.

### 6.3 Anlamlılık: blok bootstrap
**Amaç:** "M3, M1'den iyi çıktı" farkı gerçek mi, şans mı?
1. 20 test penceresinin saatleri uç uca eklenir (~14.600 saat).
2. Seri **L saatlik ardışık bloklara** bölünür. ✅ **L = 168 saat** (2026-11-25). Duyarlılık analizi: L = 24 ve 72 ile de tekrarlanır. (Günlük #12)
3. Bloklar iadeli rastgele seçilip yeni bir seri kurulur; iki modelin aynı saatleri **birlikte** taşınır (eşli karşılaştırma).
4. Her yeni seride fark (ΔMacro-F1, ΔMCC, ΔSharpe) hesaplanır; **2000 tekrar**.
5. Farkın %95 güven aralığı 0'ı içermiyorsa fark anlamlıdır.
- Neden blok: saatler birbirinden bağımsız değildir (örtüşen 4 saatlik etiketler, oynaklık kümelenmesi). Tek tek saat seçmek bu bağı koparır ve güveni yapay olarak artırır.
- Çoklu karşılaştırma: H1, M3'ün **tüm** karşılaştırmalarda üstün olmasını istediği için (birleşim-kesişim testi) ek düzeltme gerekmez.

### 6.4 Karşılaştırmalar
| Karşılaştırma | Ölçütler | Ne gösterir? |
|---|---|---|
| M3 vs M1, M2, B1 | Macro-F1, MCC, Sharpe | Ana hipotez (H1) |
| M3 vs B0 | Sharpe, MDD | Al-ve-tut'u geçiyor mu? |
| M3 vs A1 | hepsi | Dikkat katmanının katkısı |
| M3 vs A2 | hepsi | Özellik seçiminin katkısı |

### 6.5 Kilitli test (tek sefer)
1. Tüm ayarlar ve karşılaştırmalar bittikten sonra her model, seçilen ayarlarla **Eyl 2025 – Ağu 2026** (son 12 ay) verisinde son kez eğitilir. ⚠️ (2026-12-23, Günlük #30) 12 ay = **11 ay FIT (Eyl 2025–Tem 2026) + 1 ay DOĞRULAMA (Ağu 2026)**, aralarda 24 saat boşluk; her walk-forward penceresi gibi ("P21"). Doğrulama ayı erken durdurma ve p* için gerekir. Ayarlar: en son arama penceresi P19'un seçimi; sinir ağları **v2** (3 seed ortalaması, karar #29). Betik: `python -m research.kilitli_test` (sonuç dosyası varsa tekrar çalışmaz).
2. Eyl–Kas 2026 üzerinde **bir kez** çalıştırılır; sonuç ne çıkarsa raporlanır.
3. Bu son eğitilmiş modeller canlıya gidecek model paketidir.
4. ~~✅ KARAR (2026-11-25, Günlük #13): Bybit Demo'da emir verecek "seçilen model": 20 walk-forward penceresinde maliyet sonrası Sharpe'ı en yüksek ML modeli.~~ ⚠️ **Değişti (2026-12-18, karar #28, danışman önerisi):** tek model seçilmez; **tüm modeller** canlıda çalışır ve her biri Bybit Demo'da ayrı kayıtla işlem yapar; panel canlı performansa göre sıralar.

---

## 7. Canlı Sistem

### 7.1 Bileşenler
| Bileşen | Hizmet | Ayar |
|---|---|---|
| Zamanlayıcı | EventBridge Scheduler | `cron(1 * * * ? *)` UTC → her saat başı +1 dk |
| Bot | AWS Lambda (Python 3.13), `eu-north-1` Stockholm (⚠️ mimaride Frankfurt; Günlük #20) | bellek 1024 MB, zaman aşımı 120 sn |
| API | AWS Lambda + API Gateway **HTTP API** | kısıtlama: saniyede 5 istek (ücretsiz kotaları korumak için) |
| Veritabanı | Firebase Firestore (Spark, ücretsiz) | günde 50.000 okuma / 20.000 yazma, 1 GiB |
| Giriş | Firebase Authentication | API Gateway **JWT yetkilendirici** Firebase jetonunu doğrular |
| Gizli anahtarlar | ✅ SSM Parameter Store (SecureString, standart) | Bybit anahtarı, Firebase servis hesabı |
| Panel | React → GitHub Pages | — |
| CI/CD | GitHub Actions | ⚠️ (2026-12-25, Günlük #32) CI: her push'ta test + Lambda paketi (artifact); CD ELLE (konsoldan zip yükleme). Neden: AWS ücretsiz planı OIDC kimlik sağlayıcısına izin vermiyor; kalıcı anahtar güvenlik gereği kullanılmıyor. Panel: GitHub Pages'e otomatik yayın |

### 7.2 Bot akışı (her saat)
1. `bot/status.enabled` kapalıysa çık.
2. Bybit'ten son **1000 kapanmış** spot mumu al; açık (bitmemiş) mumu at.
3. **Çift çalışma kilidi:** `runs/{t}` belgesini "yoksa oluştur" ile yaz. Belge zaten varsa → bu mum işlendi, çık. (Aynı mum için iki emir verilemez.)
4. `shared/features.py` ile göstergeleri hesapla → kırpma + ölçekleme (model paketindeki değerlerle).
5. Paketteki **tüm** modeller ONNX ile tahmin üretir → kaydet.
6. Seçilen model için `shared/trading_rule.py` → eylem varsa Bybit Demo'ya **piyasa emri**; gerçekleşen fiyat kaydedilir (canlı kayma = gerçekleşen fiyat / O(t+1) − 1).
7. Diğer modeller için aynı kural kâğıt üzerinde işletilir (durumları `paper_state/{model}`).
8. `bot/status` ve `performance/{model}` güncellenir; `runs/{t}` = başarılı.
- Hata: Bybit/Firestore çağrıları 3 kez, artan beklemeyle yeniden denenir. Başarısızlık `runs/{t}.error` alanına yazılır.
- Başarı ölçütü: saatlik çalışmaların **≥ %95**'i hatasız (`runs` koleksiyonundan hesaplanır).

### 7.3 Firestore yapısı — ✅ günlük belgeler (Günlük #14)
> Erişim: Firestore REST API + google-auth (Günlük #22). Saatlik veriler günlük belgede **harita** olarak tutulur; her saat yalnızca kendi alanını günceller (`updateMask`), diğer saatlere dokunmaz. Aynı saat tekrar yazılırsa üzerine yazar (idempotent).
Firestore **belge sayısı** üzerinden ücretlendirir/kota sayar. Her saati ayrı belge yaparsak paneldeki 30 günlük bir grafik 720 okuma eder. Bu yüzden saatlik veriler **günlük belgelerde** toplanır:

| Koleksiyon / belge | İçerik |
|---|---|
| `candles/{YYYY-MM-DD}` | `mumlar` haritası: anahtar = UTC saat ("00"–"23"), değer = {t,o,h,l,c,v} |
| `predictions/{YYYY-MM-DD}` | `tahminler` haritası: anahtar = UTC saat, değer = {model: {p_dusus, p_yatay, p_yukselis, sinif}} |
| `trades/{id}` | seçilen modelin Demo işlemleri (alış/satış zamanı, beklenen ve gerçekleşen fiyat, masraf, getiri) |
| `paper_state/{model}` | her modelin kâğıt üzerindeki durumu (NAKİT/POZİSYON, sayaç) |
| `performance/{model}` | canlı özet: getiri, Sharpe, MDD, işlem sayısı (bot her saat günceller) |
| `demo_state/{model}` | seçilen modelin açık Bybit Demo pozisyonu (alınan BTC, giriş fiyatı, kayma) — Günlük 08.12 |
| `demo_tests/{zaman}` | `{"demo_test": true}` ile yapılan deneme emirleri — Günlük 08.12 |
| `runs/{t}` | çalışma kaydı + çift çalışma kilidi (durum, süre, hata) |
| `bot/status` | `enabled, selected_model, model_version, last_run, last_candle_t` |
| `comparison/backtest` | Bölüm 6 sonuç tablosu (CI yükler) |

Tahmini kullanım: bot ~15 yazma/saat ≈ 360/gün; 30 günlük grafik ≈ 60 okuma. Kotanın çok altında.

### 7.4 Model paketi
```
model_package/
├─ manifest.json   ← sürüm, tarih, seçilen model, her modelin p*'si,
│                     seçilen göstergeler (K), k ve c, veri özeti (hash)
├─ preprocess.json ← her model için kırpma sınırları + ölçekleme ortalama/std
├─ M1.onnx  M2.onnx  M3.onnx  A1.onnx  A2.onnx
```
- Paket Lambda koduyla birlikte GitHub Actions tarafından yüklenir. Canlıda yeniden eğitim yok.
- Kontrol testi: aynı girdiyle PyTorch/XGBoost çıktısı ile ONNX çıktısı arasındaki fark < 1e-5.

### 7.5 REST API (8 uç nokta)
Tüm yanıtlar JSON. Zamanlar UTC milisaniye.

| Uç nokta | Giriş | Parametreler | Yanıt (özet) |
|---|---|---|---|
| `GET /candles` | herkes | `from, to` | `[{t,o,h,l,c,v}]` |
| `GET /predictions` | herkes | `model, from, to` | `[{t, p_dusus, p_yatay, p_yukselis, sinif}]` |
| `GET /trades` | herkes | `model?, from?, to?` | `[{giris_t, cikis_t, giris_fiyat, cikis_fiyat, getiri, demo:bool}]` |
| `GET /performance` | herkes | `model` | `{getiri, sharpe, mdd, islem_sayisi, gun_sayisi}` |
| `GET /comparison` | herkes | — | Bölüm 6 tablosu |
| `POST /whatif` | giriş yapan | `{model, komisyon, kayma, p_star, from, to}` | `/performance` biçimi + işlem listesi |
| `GET /bot/status` | ⚠️ giriş yapan herkes (2026-12-29, Günlük #33; eskiden yalnızca yönetici) | — | `bot/status` belgesi + `yonetici` |
| `PUT /bot/status` | yalnızca yönetici | `{enabled?, demo_emir?}` | `bot/status` belgesi |
| `POST /bot/run` | yalnızca yönetici | — | bot Lambda'sını bir kez tetikler |

- `/whatif` hiçbir modeli çalıştırmaz: **kayıtlı olasılıklar** üzerinde `shared/trading_rule.py`'yi yeni ayarlarla yeniden işletir. Botun gerçek işlemlerini etkilemez.
- Yönetici kontrolü: Lambda, jetondaki `uid` değerini `ADMIN_UID` ile karşılaştırır.
- Postman koleksiyonu `docs/postman/` altında tutulur.

### 7.6 Panel sayfaları
1. **Genel bakış:** fiyat grafiği + tahmin işaretleri + işlemler, botun durumu.
2. **Karşılaştırma:** canlı performans (tüm modeller) + backtest tablosu.
3. **Ya olsaydı:** komisyon/kayma/p* kaydırıcıları → `/whatif`.
4. **Yönetim** (yalnızca Hasan): botu aç/kapat, elle çalıştır.

### 7.7 CI/CD (GitHub Actions)
- Her gönderimde: `pytest` (kayıtlı örnek verilerle; Bybit'e bağlanmaz).
- `main` dalında: Lambda'lar + model paketi paketlenip yüklenir; React derlenip GitHub Pages'e yayınlanır.

### 7.8 Maliyet güvenliği
- AWS bütçe alarmı: 1 $.
- Secrets Manager KULLANILMAZ (sır başına aylık 0,40 $); SSM Parameter Store standart parametreler ücretsiz. Lambda anahtarı soğuk başlatmada bir kez okur ve bellekte tutar.
