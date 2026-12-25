# shared/ — Ortak kod

Buradaki kod **hem eğitimde/backtest'te hem de canlı botta** aynen kullanılır.
"Tek kural, iki yer" ilkesi: bir kural iki ayrı yerde iki kez yazılmaz.

Planlanan dosyalar (spec bölümleri):
- `candles.py` — mum verisi yapısı, kapanmış mum kontrolü (Bölüm 1)
- `labels.py` — θ(t) eşiği ve 3 sınıflı etiket (Bölüm 2)
- `trading_rule.py` — maliyet modeli ve alım-satım durum makinesi (Bölüm 3)
- `features.py` — 35 gösterge, numpy ile (Bölüm 4)
