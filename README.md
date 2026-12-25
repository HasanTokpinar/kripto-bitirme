# Hibrit ML ile Kripto Para Yön Tahmini

BTC/USDT için **sonraki 4 saatin yönünü** (yükseliş / yatay / düşüş) tahmin eden yöntemleri
aynı veri, aynı kurallar ve aynı işlem maliyetleriyle karşılaştıran; en iyi modeli bulutta
her saat çalışan bir sanal işlem botu ve etkileşimli bir web paneliyle izleyen proje.

**Hasan Tokpınar** · Bartın Üniversitesi · BSM 318 Bitirme Projesi

| Yöntem | Açıklama |
|---|---|
| B0 | Al ve tut |
| B1 | Basit kural (son 4 saat yükseldiyse devam eder) |
| M1 | XGBoost |
| M2 | LSTM |
| M3 | Hibrit: XGBoost ile gösterge seçimi + Attention-LSTM |

> Amaç kâr vaat etmek değil; yöntemler arasındaki farkın, işlem maliyetleri düşüldükten
> sonra da anlamlı olup olmadığını dürüstçe ölçmektir. Gerçek para kullanılmaz.

## Klasörler
| Klasör | İçerik |
|---|---|
| `docs/` | Teknik şartname (`spec.md`) — tüm kuralların tek kaynağı |
| `shared/` | Eğitimde VE canlıda ortak kullanılan kod (göstergeler, etiket, alım-satım kuralı) |
| `research/` | Veri çekme, walk-forward, model eğitimi, backtest, istatistik (yerelde çalışır) |
| `live/bot/` | Her saat çalışan bot (AWS Lambda) |
| `live/api/` | REST API, 8 uç nokta (AWS Lambda + API Gateway) |
| `web/` | React web paneli (GitHub Pages) |
| `tests/` | Otomatik testler |
| `experiments/` | Tek seferlik denemeler (ör. H1 ONNX/süre testi) |
