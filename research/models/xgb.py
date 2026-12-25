"""
research/models/xgb.py — M1: XGBoost çok sınıflı sınıflandırıcı                        [spec 5.2, 5.4]
=====================================================================================================

Girdi : t anındaki 33 gösterge (tek satır, ön işlemeden geçmiş).
Çıktı : 3 sınıf olasılığı [p_düşüş, p_yatay, p_yükseliş] (softprob).
Ayar aralıkları (rastgele arama, 30 deneme):
  max_depth 3-8, learning_rate 0,01-0,3 (log ölçek), n_estimators 100-600, subsample 0,6-1,0
"""

from __future__ import annotations

import numpy as np

TOHUM = 42


def ayar_ornekle(rng: np.random.Generator) -> dict:
    return {
        "max_depth": int(rng.integers(3, 9)),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
        "n_estimators": int(rng.integers(100, 601)),
        "subsample": float(rng.uniform(0.6, 1.0)),
    }


def egit(X, y, agirlik, ayar: dict):
    from xgboost import XGBClassifier

    model = XGBClassifier(objective="multi:softprob", num_class=3, tree_method="hist",
                          random_state=TOHUM, n_jobs=-1, verbosity=0, **ayar)
    model.fit(X, y, sample_weight=agirlik)
    return model


def olasilik(model, X) -> np.ndarray:
    return model.predict_proba(X)
