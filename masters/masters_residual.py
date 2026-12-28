# -*- coding: utf-8 -*-
"""
masters_residual.py -- 残差モデル検定: 公開特徴は「確定オッズを超える情報」を持つか。

α=0仮説の最も直接的な検定。
  M0: p_market = レース内正規化 1/odds (市場そのもの)
  M1: LGBM( log(odds) のみ )          — 市場の再表現(較正差の基準)
  M2: LGBM( log(odds) + 全公開特徴 )   — 残差情報があれば M1 を上回る

判定:
  (a) 確率品質: logloss/AUC を M1 vs M2 で比較(レース単位クラスタbootstrapでΔのCI)。
  (b) 経済性: M2のオーバーレイ(p2 > p_market×margin の馬を単勝)のROI。
      残差情報が「控除を超える」ならROI>100%になるはず(α=0ならROI≈70-80%)。
学習2017-2020 / 評価2021-2024。リーク修正済み基盤(摂動テストPASS)上で実行。
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

import masters_data as md
import masters_model as mm

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260707


def norm_by_race(p, race_ids):
    s = pd.Series(np.clip(p, 1e-9, None))
    g = s.groupby(pd.Series(race_ids), sort=False)
    return (s / g.transform("sum")).to_numpy()


def train_bin(df, features, feat_cat, lo, hi):
    m = df[mm._mask_years(df, lo, hi)]
    y = (m["target"] == 0).astype(int)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63,
                  min_child_samples=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42)
    cats = [c for c in feat_cat if c in features]
    dtrain = lgb.Dataset(m[features], label=y, categorical_feature=cats)
    return lgb.train(params, dtrain, num_boost_round=400)


def cluster_boot_delta_ll(y, p_a, p_b, race_ids, n_boot=1000, seed=SEED):
    """Δlogloss = LL(a) - LL(b) のレース単位クラスタbootstrap 95%CI。正=bが良い。"""
    la = -(y * np.log(p_a) + (1 - y) * np.log(1 - p_a))
    lb = -(y * np.log(p_b) + (1 - y) * np.log(1 - p_b))
    d = la - lb
    codes, _ = pd.factorize(pd.Series(race_ids), sort=False)
    R = codes.max() + 1
    dsum = np.zeros(R); cnt = np.zeros(R)
    np.add.at(dsum, codes, d); np.add.at(cnt, codes, 1.0)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, R, R)
        out[b] = dsum[pick].sum() / cnt[pick].sum()
    return float(d.mean()), (float(np.percentile(out, 2.5)),
                             float(np.percentile(out, 97.5)))


def overlay_roi(p_model, p_market, odds, won, dates, margin):
    buy = p_model > p_market * margin
    n = int(buy.sum())
    if n == 0:
        return dict(margin=margin, n=0)
    roi = float((odds[buy] * won[buy]).sum() / n)
    hits = int(won[buy].sum())
    exp_hits = float(p_market[buy].sum())
    # 日次クラスタbootstrap CI
    d = dates[buy]; ret = odds[buy] * won[buy]
    uniq, inv = np.unique(d, return_inverse=True)
    dr = np.zeros(len(uniq)); dn = np.zeros(len(uniq))
    np.add.at(dr, inv, ret); np.add.at(dn, inv, 1.0)
    rng = np.random.default_rng(SEED)
    rois = np.empty(1000)
    for b in range(1000):
        pick = rng.integers(0, len(uniq), len(uniq))
        c = dn[pick].sum()
        rois[b] = dr[pick].sum() / c if c else np.nan
    lo, hi = np.nanpercentile(rois, [2.5, 97.5])
    return dict(margin=margin, n=n, roi=roi, hits=hits, exp_hits=exp_hits,
                ci=(float(lo), float(hi)))


def main():
    t0 = time.time()
    assert mm.leak_perturbation_test(), "leak perturbation test FAILED"
    df, features, feat_cat = mm.prepare()
    df["log_odds"] = np.log(df["odds_win"].clip(lower=1.0))

    ev = df[mm._mask_years(df, 2021, 2024)].copy()
    rid = ev["race_id"].to_numpy()
    y = (ev["target"] == 0).astype(int).to_numpy()
    odds = ev["odds_win"].to_numpy(np.float64)
    won = (ev["finish_rank"].to_numpy() == 1).astype(np.int64)
    dates = ev["date"].astype(str).to_numpy(object)

    p_mkt = norm_by_race(1.0 / odds, rid)

    print("[train] M1: log(odds)のみ ...", flush=True)
    m1 = train_bin(df, ["log_odds"], feat_cat, 2017, 2020)
    p1 = norm_by_race(m1.predict(ev[["log_odds"]]), rid)

    print("[train] M2: log(odds)+全公開特徴 ...", flush=True)
    f2 = ["log_odds"] + features
    m2 = train_bin(df, f2, feat_cat, 2017, 2020)
    p2 = norm_by_race(m2.predict(ev[f2]), rid)

    res = {}
    for name, p in [("M0_market", p_mkt), ("M1_odds_lgbm", p1), ("M2_odds_feat", p2)]:
        pc = np.clip(p, 1e-9, 1 - 1e-9)
        res[name] = dict(auc=float(roc_auc_score(y, pc)),
                         logloss=float(log_loss(y, pc, labels=[0, 1])))
        print(f"[{name}] auc={res[name]['auc']:.4f} logloss={res[name]['logloss']:.5f}")

    p1c = np.clip(p1, 1e-9, 1 - 1e-9); p2c = np.clip(p2, 1e-9, 1 - 1e-9)
    p0c = np.clip(p_mkt, 1e-9, 1 - 1e-9)
    d10, ci10 = cluster_boot_delta_ll(y, p0c, p1c, rid)
    d21, ci21 = cluster_boot_delta_ll(y, p1c, p2c, rid)
    print(f"\nΔlogloss M0→M1 = {d10:+.5f}  95%CI={ci10}  (正=M1が市場より良い)")
    print(f"Δlogloss M1→M2 = {d21:+.5f}  95%CI={ci21}  (正=特徴に残差情報あり)")
    res["delta_ll_m0_m1"] = dict(mean=d10, ci=ci10)
    res["delta_ll_m1_m2"] = dict(mean=d21, ci=ci21)

    print("\n[overlay] M2のオーバーレイ単勝 (p2 > p_market×margin):")
    res["overlay"] = []
    for margin in [1.1, 1.25, 1.5, 2.0]:
        r = overlay_roi(p2, p_mkt, odds, won, dates, margin)
        res["overlay"].append(r)
        if r["n"]:
            print(f"  margin={margin}: n={r['n']} ROI={r['roi']*100:.1f}% "
                  f"CI=({r['ci'][0]*100:.1f}%,{r['ci'][1]*100:.1f}%) "
                  f"的中{r['hits']} vs 市場期待{r['exp_hits']:.1f}")
        else:
            print(f"  margin={margin}: 該当なし")

    with open(os.path.join(HERE, "masters_residual_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    print(f"\nsaved: masters_residual_results.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
