# -*- coding: utf-8 -*-
"""
STAGE 0 — воспроизводит чемпиона 0.2.8 (0.2.2 + H2, H2 добавлен ТОЛЬКО к финальным
деревьям, НЕ к входу стека — L4) в двух схемах: full-train (для теста) и
holdout (Jan-May -> June, для валидации). Плюс OOF Jan-May (fold-safe) для
пре-скрининга новых гипотез (H7/H8) и decay-анализа (H10).
Ожидаемое время: ~30-35 минут (2 полных fold-safe CDF-13 стека).
"""
import os, time, pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
import common as C

t0 = time.time()
train_df, test_df = C.load_data()
y_np, w_np = train_df['target'].values, train_df['w'].values
val_mask = (train_df['dt'] == '2024-06-30').values
print(f'[{time.time()-t0:.0f}s] data loaded: train {train_df.shape}, test {test_df.shape}')

Xb_train, Xb_test, CAT_IN, folds_full, eng_train, eng_test = C.build_base(train_df, test_df)
print(f'[{time.time()-t0:.0f}s] base features built: {Xb_train.shape[1]} cols, CAT_IN={CAT_IN}')

h2_train, h2_test = C.build_h2(train_df), C.build_h2(test_df)

# ============================================================ FULL-TRAIN (для теста)
THR, S_train_full, S_test_full = C.build_cdf_stack(train_df, test_df, Xb_train, Xb_test, CAT_IN, folds_full, y_np)
Sm_train_full, Sm_test_full = C.monotonize(S_train_full), C.monotonize(S_test_full)
F_train_full = C.cdf_features(Sm_train_full, THR, train_df.index)
F_test_full = C.cdf_features(Sm_test_full, THR, test_df.index)
X1_train_full = pd.concat([Xb_train[C.M1_BASE], F_train_full, h2_train], axis=1)
X1_test_full = pd.concat([Xb_test[C.M1_BASE], F_test_full, h2_test], axis=1)
X2_train_full = pd.concat([Xb_train, F_train_full, h2_train], axis=1)
X2_test_full = pd.concat([Xb_test, F_test_full, h2_test], axis=1)
print(f'[{time.time()-t0:.0f}s] full-train CDF stack (+H2 tree-only) done')

predict_full, _ = C.train_tree_blend(X1_train_full, X1_test_full, X2_train_full, X2_test_full, y_np, w_np, CAT_IN)
test_pred_champion = predict_full(X1_test_full, X2_test_full)
print(f'[{time.time()-t0:.0f}s] full-train tree blend done; test pred describe:')
print(pd.Series(test_pred_champion).describe())

pickle.dump(dict(THR=THR, X1_train=X1_train_full, X1_test=X1_test_full,
                  X2_train=X2_train_full, X2_test=X2_test_full,
                  test_pred_champion=test_pred_champion, CAT_IN=CAT_IN,
                  Xb_train=Xb_train, Xb_test=Xb_test, folds_full=folds_full),
            open(os.path.join(C.CACHE, 'full_train_artifacts.pkl'), 'wb'))

# ============================================================ HOLDOUT (Jan-May -> June)
ho_mask = ~val_mask
train_ho = train_df[ho_mask].reset_index(drop=True)
val_ho = train_df[val_mask].reset_index(drop=True)
y_ho, w_ho = y_np[ho_mask], w_np[ho_mask]
yv, wv = y_np[val_mask], w_np[val_mask]

Xb_train_ho = Xb_train[ho_mask].reset_index(drop=True)
Xb_val_ho = Xb_train[val_mask].reset_index(drop=True)
h2_train_ho = h2_train[ho_mask].reset_index(drop=True)
h2_val_ho = h2_train[val_mask].reset_index(drop=True)

kf5 = KFold(5, shuffle=True, random_state=C.SEED)
folds_ho = list(kf5.split(train_ho))

THR2, S_train_ho, S_val_ho = C.build_cdf_stack(train_ho, val_ho, Xb_train_ho, Xb_val_ho, CAT_IN, folds_ho, y_ho)
Sm_train_ho, Sm_val_ho = C.monotonize(S_train_ho), C.monotonize(S_val_ho)
F_train_ho = C.cdf_features(Sm_train_ho, THR2, train_ho.index)
F_val_ho = C.cdf_features(Sm_val_ho, THR2, val_ho.index)
X1_train_ho = pd.concat([Xb_train_ho[C.M1_BASE], F_train_ho, h2_train_ho], axis=1)
X1_val_ho = pd.concat([Xb_val_ho[C.M1_BASE], F_val_ho, h2_val_ho], axis=1)
X2_train_ho = pd.concat([Xb_train_ho, F_train_ho, h2_train_ho], axis=1)
X2_val_ho = pd.concat([Xb_val_ho, F_val_ho, h2_val_ho], axis=1)
print(f'[{time.time()-t0:.0f}s] holdout CDF stack (+H2 tree-only) done')

predict_ho, _ = C.train_tree_blend(X1_train_ho, X1_val_ho, X2_train_ho, X2_val_ho, y_ho, w_ho, CAT_IN)
val_pred_champion = predict_ho(X1_val_ho, X2_val_ho)
ho_wmae = C.wmae_np(yv, val_pred_champion, wv)
print(f'[{time.time()-t0:.0f}s] CHAMPION 0.2.8 HOLDOUT WMAE (tree-only, June) = {ho_wmae:.1f}')

# OOF regression predictions on Jan-May (fold-safe), для H7/H8 prescreen и H10 decay
oof_pred = np.zeros(len(train_ho))
for tri, vai in folds_ho:
    d1 = lgb.Dataset(X1_train_ho.iloc[tri], y_ho[tri], weight=w_ho[tri], categorical_feature=CAT_IN)
    m1 = lgb.train(dict(C.LGB_MAIN, seed=42), d1, 300)
    d2 = lgb.Dataset(X2_train_ho.iloc[tri], y_ho[tri], weight=w_ho[tri], categorical_feature=CAT_IN)
    m2 = lgb.train(dict(C.LGB_MAIN, seed=42), d2, 300)
    p1 = m1.predict(X1_train_ho.iloc[vai])
    p2 = m2.predict(X2_train_ho.iloc[vai])
    oof_pred[vai] = 0.5 * p1 + 0.5 * p2
oof_wmae = C.wmae_np(y_ho, oof_pred, w_ho)
print(f'[{time.time()-t0:.0f}s] OOF (Jan-May) WMAE = {oof_wmae:.1f}')

pickle.dump(dict(THR=THR2, X1_train=X1_train_ho, X1_val=X1_val_ho, X2_train=X2_train_ho, X2_val=X2_val_ho,
                  val_pred_champion=val_pred_champion, oof_pred=oof_pred, ho_wmae=ho_wmae, oof_wmae=oof_wmae,
                  train_ho_idx=train_df.index[ho_mask], val_idx=train_df.index[val_mask], CAT_IN=CAT_IN,
                  Xb_train_ho=Xb_train_ho, Xb_val_ho=Xb_val_ho, folds_ho=folds_ho),
            open(os.path.join(C.CACHE, 'holdout_artifacts.pkl'), 'wb'))

print(f'[{time.time()-t0:.0f}s] ALL ARTIFACTS CACHED')
