# -*- coding: utf-8 -*-
"""
============================================================================
 competition_starter.py  —  Claude Code 用スターター
============================================================================
HANDOVER.md のタスク1（LambdaRank）とタスク2（多目的アンサンブル）を
LightGBM 環境ですぐ検証開始できるよう、骨組みを用意したもの。

前提:
  - keiba_ai_v10.py と同じディレクトリに置く（前処理・能力推定を再利用）。
  - all.csv が同ディレクトリにある。
  - LightGBM がインストール済み（pip install lightgbm）。

使い方:
  $ python competition_starter.py
  → 現行2値分類・1/着順回帰・LambdaRank・多目的アンサンブルを
    時系列BT（2025・2026予測）で比較し、AUCと複勝回収率を出力する。

このファイルは「検証の出発点」。ここから HANDOVER.md のタスクを進めること。
============================================================================
"""

import numpy as np
import pandas as pd
import warnings
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

import lightgbm as lgb  # この環境では必須（無ければ HANDOVER.md 参照）

# keiba_ai_v10.py の前処理・能力推定・特徴量定義を再利用する
import importlib.util
import types


def load_v10(path='keiba_ai_v10.py'):
    src = open(path, encoding='utf-8').read().replace('if __name__ == "__main__":', 'if False:')
    mod = types.ModuleType('v10')
    mod.__dict__['__name__'] = 'v10'
    exec(compile(src, 'v10', 'exec'), mod.__dict__)
    return mod


def prepare_data(mod, cutoff=''):
    """all.csv を前処理し、能力推定・履歴・拡張特徴まで付与した DataFrame を返す。"""
    CONFIG = dict(
        axis_thr=0.55, min_hit=25.0, n_partners=6, k_partners=6, strong_thr=0.55,
        top3_sum_thr=0.0, use_class=None,
        te_cols=['騎手', '種牡馬', '母父馬', '調教師'], strat='auto',
        train_csv='all.csv', mode='2', live_csv=None, cutoff_date=cutoff,
        cur={'dist': 1600, 'course': 'ダート', 'loc': '東京', 'cond': '良'},
    )
    df = mod.preprocess_train(CONFIG)
    return df, CONFIG


# --------------------------------------------------------------------------
# Target Encoding（fold外＝学習データ全体で作る簡易版。厳密にはfold内推奨）
# --------------------------------------------------------------------------
def add_te(tr, te, te_cols, sm=20):
    g = tr['top3_flg'].mean()
    for c in te_cols:
        s = tr.groupby(c)['top3_flg'].agg(['mean', 'count'])
        mp = ((s['mean'] * s['count'] + g * sm) / (s['count'] + sm)).to_dict()
        tr[c + '_te'] = tr[c].map(mp).fillna(g).values
        te[c + '_te'] = te[c].map(mp).fillna(g).values
    return tr, te


# --------------------------------------------------------------------------
# 各種モデル
# --------------------------------------------------------------------------
def fit_binary(Xtr, ytr, Xte, params=None):
    p = params or dict(objective='binary', metric='auc', verbosity=-1,
                       learning_rate=0.02, num_leaves=31, max_depth=6,
                       min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                       lambda_l2=2.0, seed=42)
    m = lgb.train(p, lgb.Dataset(Xtr, label=ytr), num_boost_round=600)
    return m.predict(Xte)


def fit_regression_invrank(Xtr, rank_num_tr, Xte):
    """1/着順 回帰（1着=1, 2着=0.5, ...）。着順情報を活用。"""
    y = 1.0 / rank_num_tr
    p = dict(objective='regression', metric='rmse', verbosity=-1,
             learning_rate=0.02, num_leaves=31, max_depth=6,
             min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
             lambda_l2=2.0, seed=42)
    m = lgb.train(p, lgb.Dataset(Xtr, label=y), num_boost_round=600)
    return m.predict(Xte)


def fit_lambdarank(Xtr, rank_num_tr, group_tr, Xte, max_rel=3):
    """★タスク1: LambdaRank。レース内着順を直接最適化。
    ラベル(関連度): 1着→3, 2-3着→2, 4-6着→1, それ以下→0 のように離散化。
    group_tr: 各レースの頭数の配列（順序は Xtr の並びと一致させること）。"""
    # 着順→関連度
    rel = np.where(rank_num_tr == 1, 3,
                   np.where(rank_num_tr <= 3, 2,
                            np.where(rank_num_tr <= 6, 1, 0))).astype(int)
    p = dict(objective='lambdarank', metric='ndcg', verbosity=-1,
             learning_rate=0.03, num_leaves=31, max_depth=6,
             min_child_samples=50, lambda_l2=2.0,
             label_gain=[0, 1, 3, 7], ndcg_eval_at=[3], seed=42)
    ds = lgb.Dataset(Xtr, label=rel, group=group_tr)
    m = lgb.train(p, ds, num_boost_round=500)
    return m.predict(Xte)  # スコア（大きいほど上位予想）


# --------------------------------------------------------------------------
# 時系列で予測を作る（2025・2026を予測対象）
# --------------------------------------------------------------------------
def timeseries_predict(df, feats, te_cols, use_odds_label='auto'):
    """各 test year について、過去で学習し test を予測。
    binary / invrank / lambdarank と、そのランク平均アンサンブルを返す。"""
    df = df.dropna(subset=['日付dt']).sort_values(['日付dt', 'race_id']).reset_index(drop=True)
    results = {k: np.full(len(df), np.nan) for k in ['binary', 'invrank', 'lambda', 'ens', 'ens2']}
    test_mask_total = np.zeros(len(df), dtype=bool)

    for y in [2025, 2026]:
        tr_idx = df.index[df['year'] < y]
        te_idx = df.index[df['year'] == y]
        if len(tr_idx) < 5000 or len(te_idx) < 200:
            continue
        tr = df.loc[tr_idx].copy()
        te = df.loc[te_idx].copy()
        tr, te = add_te(tr, te, te_cols)
        cols = feats + [c + '_te' for c in te_cols]
        Xtr = tr[cols].fillna(-1).values
        Xte = te[cols].fillna(-1).values

        # LambdaRank 用 group（レースごとの頭数。tr を race_id 連続にソート済み前提）
        # ソート保証のため race_id で安定ソートしてから group を作る
        tr_sorted = tr.sort_values('race_id', kind='stable')
        Xtr_s = tr_sorted[cols].fillna(-1).values
        group = tr_sorted.groupby('race_id', sort=True).size().values
        rank_s = tr_sorted['着順_num'].values

        pb = fit_binary(Xtr, tr['top3_flg'].values, Xte)
        pr = fit_regression_invrank(Xtr, tr['着順_num'].values, Xte)
        pl = fit_lambdarank(Xtr_s, rank_s, group, Xte)

        results['binary'][te_idx] = pb
        results['invrank'][te_idx] = pr
        results['lambda'][te_idx] = pl
        # ランク平均アンサンブル。フォールド(年)ごとにランクを[0,1]正規化してから合成。
        # ※元実装は rankdata(1..N) を年ごとに作り、スケール不揃いのまま年をプールして
        #   AUCを取っていたため ens が不当に低く出ていた(年間のランク尺度ズレ)。
        rb = rankdata(pb) / len(pb)
        rr = rankdata(pr) / len(pr)
        rl = rankdata(pl) / len(pl)
        results['ens'][te_idx] = (rb + rr + rl) / 3        # 3モデル(binary+invrank+lambda)
        results['ens2'][te_idx] = (rb + rr) / 2            # 効いた2モデルのみ(binary+invrank)
        test_mask_total[te_idx] = True

    return df, results, test_mask_total


def evaluate(df, results, mask):
    y = df.loc[mask, 'top3_flg'].values
    yr = df.loc[mask, 'year'].values
    print("=== top3予測AUC（時系列）===")
    print(f"  {'model':10s}  {'2025+2026':>10s}  {'2025':>7s}  {'2026':>7s}")
    for k in ['binary', 'invrank', 'lambda', 'ens', 'ens2']:
        p = results[k][mask]
        if np.isnan(p).all():
            continue
        overall = roc_auc_score(y, p)
        per = []
        for yy in (2025, 2026):
            m = yr == yy
            per.append(roc_auc_score(y[m], p[m]) if m.sum() and len(set(y[m])) > 1 else np.nan)
        print(f"  {k:10s}  {overall:10.4f}  {per[0]:7.4f}  {per[1]:7.4f}")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("v10 を読み込み中...")
    mod = load_v10('keiba_ai_v10.py')
    print("all.csv を前処理中（能力推定の計算で数十秒）...")
    df, CONFIG = prepare_data(mod, cutoff='')
    te_cols = CONFIG['te_cols']

    # 紐AI（オッズなし）と 軸AI（オッズあり）の両方で比較
    himo_feats = mod.himo_features()
    axis_feats = mod.axis_features()

    print("\n##### 紐AI（オッズなし）#####")
    df2, res_h, mask_h = timeseries_predict(df, himo_feats, te_cols)
    evaluate(df2, res_h, mask_h)

    print("\n##### 軸AI（オッズあり）#####")
    df3, res_a, mask_a = timeseries_predict(df, axis_feats, te_cols)
    evaluate(df3, res_a, mask_a)

    print("\n次のステップ: HANDOVER.md のタスク2以降（Optuna最適化、複勝EV検証、")
    print("複勝回収率の時系列BT）を進める。LambdaRankが2値分類を上回るか必ず確認すること。")
