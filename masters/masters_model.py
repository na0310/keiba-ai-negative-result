# -*- coding: utf-8 -*-
"""
masters_model.py  --  冷や飯式 単勝ベット検証用 「勝率モデル」(★オッズ非依存)

冷や飯式は  EV = p_win^n × 確定単勝オッズ  を使う。
その p_win を出す LightGBM 勝率モデルをここで作る。設計方針:

  * ★オッズ・人気・確定着順・賞金・現走の走破内容(着差/タイム/通過/上がり/PCI/脚質)は
    特徴に使わない。これらは「市場情報」か「現走の結果=リーク」だから。
    -> p_win がオッズを織り込むと EV=p_win×odds が循環し、ROI検証が無意味になる。
  * 現走の走破内容(PCI/脚質/上がり等)は【過去走集計】の材料としてのみ使う
    (各馬の“それ以前のレース”だけを厳密に参照。リーク0)。
  * LightGBM 多クラス4分類: 0=1着 / 1=2-3着 / 2=中位 / 3=下位。
  * 時系列分離: 学習 2017-2020 / 予測 2021-2024。過去走集計のため 2014- を読み込む。

出力:
  * predictions_2021_2024.csv (全対象馬に p_win を付与)
  * AUC(1着) / multiclass logloss をレポート

usage:
  python masters_model.py            # 学習→予測→保存
  python masters_model.py --selftest # 小規模健全性チェック
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

import masters_data as md

OUT_DIR = "."

HISTORY_START = 2014   # 過去走集計の助走
TRAIN_YEARS = (2017, 2020)
PRED_YEARS = (2021, 2024)

# 脚質(現走)-> 過去走集計用の順序コード
# ★注意: running_style は「現走の結果」由来ラベル(差し/追込=後方から好走した、を含む)。
#   現走行の特徴には絶対に使わず、厳密に過去走の集計材料としてのみ使う。
#   さらに全ラベルを漏れなくマップすること — 未マップ→NaN→_cum_prior_mean の
#   NaN伝播で「現走が差し/追込」という結果情報が特徴量の欠損パターンとして
#   リークした事故(2026-07-07検出, ROI1013%の正体)の再発防止。
RUNNING_STYLE_MAP = {"逃げ": 1, "先行": 2, "中団": 3, "ﾏｸﾘ": 3, "マクリ": 3,
                     "差し": 3, "追込": 4, "後方": 4}

# ---- 事前情報(pre-race)のみで構成する特徴 --------------------------------
STATIC_NUM = ["n_horses", "waku", "umaban", "distance", "corner_count",
              "age", "kinryo", "horse_weight", "weight_change", "weight_code",
              "race_no", "kaiji", "nichiji", "mm"]
STATIC_CAT = ["place", "class_code", "track_code", "baba", "weather",
              "race_type", "sex"]
# 過去走集計(各馬 or 各騎手の“それ以前”のみ; リーク0)
PAST_NUM = ["n_past", "past_win_rate", "past_top3_rate", "past_mean_ranknorm",
            "past_best_ranknorm", "past_mean_pci", "past_mean_last3f",
            "past_mean_style", "past_mean_ave3f", "days_since_last",
            "past_mean_distance", "jky_n_past", "jky_win_rate", "blinker_bin"]


def _cum_prior_mean(df, key, val):
    """key ごとに『現走を含まない』有効値のみの累積平均を返す。リーク0。
    ★現走値が NaN でも結果が NaN にならない実装であること(旧実装は
      csum = cumsum - df[val] のため現走NaNが出力NaNに伝播し、
      「現走の値が欠けている」という情報 — running_style 未マップ経由で
      現走の結果 — が欠損パターンとしてリークした)。"""
    v = df[val]
    isv = v.notna().astype(float)
    filled = v.fillna(0.0)
    cnt = isv.groupby(df[key], sort=False).cumsum() - isv      # 現走を除く有効過去数
    s = filled.groupby(df[key], sort=False).cumsum() - filled  # 現走を除く有効過去和
    return s / cnt.replace(0, np.nan)


def _cum_prior_count(df, key):
    return df.groupby(key, sort=False).cumcount()


def build_features(df):
    """全期間 df からリーク0の特徴を構築して返す。"""
    df = df.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True)

    # --- 現走の“結果”を過去集計の材料に(まだ特徴化しない) ---
    df["_win"] = (df["finish_rank"] == 1).astype(float)
    df["_top3"] = (df["finish_rank"].between(1, 3)).astype(float)
    df["_ranknorm"] = df["finish_rank"] / df["n_horses"]      # 小さいほど好走
    df.loc[df["finish_rank"] == 0, ["_win", "_top3", "_ranknorm"]] = np.nan
    df["_style"] = df["running_style"].map(RUNNING_STYLE_MAP)
    # ★未マップラベルは黙ってNaNにせず即失敗(欠損パターン・リークの再発防止)
    _unmapped = df.loc[df["running_style"].notna() & df["_style"].isna(),
                       "running_style"]
    if len(_unmapped):
        raise AssertionError(
            f"running_style 未マップラベル {sorted(_unmapped.unique())[:10]} "
            f"({len(_unmapped)}行) — RUNNING_STYLE_MAP に追加せよ")

    key = "blood_reg_no"
    # それ以前(現走を除く)の各種平均・件数
    df["n_past"] = _cum_prior_count(df, key)
    df["past_win_rate"] = _cum_prior_mean(df, key, "_win")
    df["past_top3_rate"] = _cum_prior_mean(df, key, "_top3")
    df["past_mean_ranknorm"] = _cum_prior_mean(df, key, "_ranknorm")
    df["past_mean_pci"] = _cum_prior_mean(df, key, "pci")
    df["past_mean_last3f"] = _cum_prior_mean(df, key, "last3f")
    df["past_mean_style"] = _cum_prior_mean(df, key, "_style")
    df["past_mean_ave3f"] = _cum_prior_mean(df, key, "ave3f")
    df["past_mean_distance"] = _cum_prior_mean(df, key, "distance")

    # 過去最好走(ranknorm最小)を現走を除いて取得: cummin - 自分の影響除去は近似不可なので
    # 現走を含む cummin を1行シフト。★NaN(取消走)で cummin 出力が NaN になり
    # 過去情報が失われるのを防ぐため +inf で埋めてから計算し、最後に NaN へ戻す。
    g = df.groupby(key, sort=False)
    _rn_filled = df["_ranknorm"].fillna(np.inf)
    _best = _rn_filled.groupby(df[key], sort=False).cummin().groupby(
        df[key], sort=False).shift(1)
    df["past_best_ranknorm"] = _best.replace(np.inf, np.nan)

    # 前走からの経過日数
    df["_prev_date"] = g["date"].shift(1)
    df["days_since_last"] = (df["date"] - df["_prev_date"]).dt.days

    # 騎手の“それ以前”勝率
    jkey = "jockey_code"
    df["jky_n_past"] = _cum_prior_count(df, jkey)
    df["jky_win_rate"] = _cum_prior_mean(df, jkey, "_win")

    # ブリンカー
    df["blinker_bin"] = (df["blinker"].fillna("").str.strip() != "").astype(int)

    return df


def make_target(df):
    """4クラス: 0=1着 / 1=2-3着 / 2=中位 / 3=下位。取消(rank0)は NaN。"""
    r = df["finish_rank"]
    nh = df["n_horses"]
    y = pd.Series(np.nan, index=df.index)
    y[r == 1] = 0
    y[r.between(2, 3)] = 1
    mid = (r > 3) & (r <= (nh / 2.0))
    y[mid] = 2
    y[(r > 3) & (r > (nh / 2.0))] = 3
    return y


def prepare():
    years = list(range(HISTORY_START, PRED_YEARS[1] + 1))
    print(f"[load] years {years[0]}-{years[-1]} (cp932)")
    frames = [md.load_year(y) for y in years]
    df = pd.concat(frames, ignore_index=True)
    print(f"[load] total rows={len(df):,}")
    df = build_features(df)
    df["target"] = make_target(df)

    feat_num = STATIC_NUM + PAST_NUM
    feat_cat = STATIC_CAT
    for c in feat_cat:
        df[c] = df[c].astype("string").fillna("NA").astype("category")
    features = feat_num + feat_cat
    return df, features, feat_cat


def _mask_years(df, lo, hi):
    return (df["year"] >= lo) & (df["year"] <= hi) & df["target"].notna()


def train_predict(df, features, feat_cat, verbose=True):
    tr = df[_mask_years(df, *TRAIN_YEARS)].copy()
    pr = df[_mask_years(df, *PRED_YEARS)].copy()
    if verbose:
        print(f"[split] train {TRAIN_YEARS} rows={len(tr):,} | "
              f"predict {PRED_YEARS} rows={len(pr):,}")

    Xtr, ytr = tr[features], tr["target"].astype(int)
    Xpr, ypr = pr[features], pr["target"].astype(int)

    params = dict(objective="multiclass", num_class=4, learning_rate=0.05,
                  num_leaves=63, min_child_samples=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42)
    dtrain = lgb.Dataset(Xtr, label=ytr, categorical_feature=feat_cat)
    # 時系列の内側検証(2020を早期停止用に使う手もあるが、単純に固定木数)
    model = lgb.train(params, dtrain, num_boost_round=400)

    proba = model.predict(Xpr)                # (n,4)
    p_win = proba[:, 0]                        # 1着確率
    pr = pr.copy()
    pr["p_win"] = p_win
    for k in range(4):
        pr[f"p_class{k}"] = proba[:, k]

    # レース内で p_win を正規化(冷や飯は素の p_win を使うが健全性の参考に併記)
    pr["p_win_norm"] = pr.groupby("race_id")["p_win"].transform(
        lambda s: s / s.sum())

    # 評価
    y_bin = (ypr == 0).astype(int)
    auc = roc_auc_score(y_bin, p_win)
    ll = log_loss(ypr, proba, labels=[0, 1, 2, 3])
    if verbose:
        print(f"[eval 2021-2024] AUC(1着)={auc:.4f}  multiclass_logloss={ll:.4f}")
        # 特徴重要度
        imp = pd.DataFrame({"f": features,
                            "gain": model.feature_importance("gain")}
                           ).sort_values("gain", ascending=False)
        print("[top15 gain]\n", imp.head(15).to_string(index=False))
    return model, pr, dict(auc=auc, logloss=ll)


def sanity(pr, verbose=True):
    """健全性: 1着率分布と市場人気との整合。"""
    res = {}
    # レースごとの p_win 最大馬(EVでなく素のp_winで)の的中率
    idx = pr.groupby("race_id")["p_win"].idxmax()
    top = pr.loc[idx]
    res["model_top1_hitrate"] = float((top["finish_rank"] == 1).mean())
    # 1番人気の的中率(ベンチ)
    fav = pr[pr["popularity"] == 1]
    res["fav_top1_hitrate"] = float((fav["finish_rank"] == 1).mean())
    # p_win と popularity の順位相関(負=人気馬ほど高p_win=整合)
    sub = pr[pr["popularity"].notna()]
    res["spearman_pwin_pop"] = float(
        sub[["p_win", "popularity"]].corr(method="spearman").iloc[0, 1])
    # p_win_norm の合計(≈レース数)
    res["mean_pwin"] = float(pr["p_win"].mean())
    res["base_rate_1chaku"] = float((pr["finish_rank"] == 1).mean())
    if verbose:
        print("[sanity]")
        for k, v in res.items():
            print(f"   {k}={v:.4f}")
    return res


def leak_perturbation_test():
    """★摂動リークテスト: 現走の結果列(RESULT_COLS)を全てNaNに置換しても、
    その行の特徴量が1つも変わらないことを確認する。
    対象=データ最終日の最終レース(未来行が無いので他行への正当な波及もない)。
    これが破れる=現走の結果が値または欠損パターンとして特徴に混入している。"""
    print("=== leak perturbation test (現走結果マスクで特徴不変) ===")
    frames = [md.load_year(y) for y in range(2019, 2022)]
    df = pd.concat(frames, ignore_index=True)
    last_date = df["date"].max()
    last_race = df.loc[df["date"] == last_date, "race_id"].max()

    base = build_features(df.copy())
    pert_src = df.copy()
    pert_src.loc[pert_src["race_id"] == last_race, md.RESULT_COLS] = np.nan
    pert = build_features(pert_src)

    cols = PAST_NUM
    a = base.loc[base["race_id"] == last_race].sort_values("umaban")[cols]
    b = pert.loc[pert["race_id"] == last_race].sort_values("umaban")[cols]
    a = a.reset_index(drop=True).fillna(-9e18)
    b = b.reset_index(drop=True).fillna(-9e18)
    diff_cols = [c for c in cols if not np.allclose(a[c], b[c], equal_nan=True)]
    ok = not diff_cols
    print(f"対象レース={last_race} 頭数={len(a)} 比較特徴={len(cols)}個 -> "
          f"{'不変=PASS' if ok else 'リーク疑い: ' + str(diff_cols)}")
    return ok


def selftest():
    """小規模(2019-2022のみ)で pipeline が通り、指標が妥当域か確認。"""
    if not leak_perturbation_test():
        print("=== selftest: FAIL (leak perturbation) ===")
        return False
    print("=== masters_model selftest (2016-2022 縮小) ===")
    global HISTORY_START
    frames = [md.load_year(y) for y in range(2016, 2023)]
    df = pd.concat(frames, ignore_index=True)
    df = build_features(df)
    df["target"] = make_target(df)
    feat_num = STATIC_NUM + PAST_NUM
    feat_cat = STATIC_CAT
    for c in feat_cat:
        df[c] = df[c].astype("string").fillna("NA").astype("category")
    features = feat_num + feat_cat

    tr = df[(df.year.between(2017, 2019)) & df.target.notna()]
    pr = df[(df.year.between(2020, 2021)) & df.target.notna()]
    params = dict(objective="multiclass", num_class=4, learning_rate=0.1,
                  num_leaves=31, min_child_samples=100, verbose=-1, seed=0)
    dtrain = lgb.Dataset(tr[features], tr.target.astype(int),
                         categorical_feature=feat_cat)
    m = lgb.train(params, dtrain, num_boost_round=150)
    proba = m.predict(pr[features])
    auc = roc_auc_score((pr.target == 0).astype(int), proba[:, 0])
    ll = log_loss(pr.target.astype(int), proba, labels=[0, 1, 2, 3])
    print(f"AUC(1着)={auc:.4f} logloss={ll:.4f}")
    # リークが無ければ AUC は 0.6-0.75 程度に収まる想定(オッズ非依存)
    ok = (0.55 < auc < 0.85) and np.isfinite(ll)
    # リーク検査: 現走結果列が特徴に混ざっていないこと
    leak = md.FORBIDDEN_AS_FEATURE & set(features)
    print("forbidden-in-features:", leak or "none")
    ok = ok and not leak
    print("=== selftest:", "PASS" if ok else "FAIL", "===")
    return ok


def main():
    df, features, feat_cat = prepare()
    print(f"[features] n={len(features)}  cat={feat_cat}")
    # リーク検査(禁止列が特徴に無いこと)
    leak = md.FORBIDDEN_AS_FEATURE & set(features)
    assert not leak, f"LEAK: {leak}"
    model, pr, metrics = train_predict(df, features, feat_cat)
    sn = sanity(pr)

    out_cols = ["race_id", "race_horse_id", "date", "year", "place", "race_no",
                "umaban", "horse_name", "n_horses", "finish_rank",
                "odds_win", "popularity", "p_win", "p_win_norm",
                "p_class0", "p_class1", "p_class2", "p_class3"]
    outp = os.path.join(OUT_DIR, "predictions_2021_2024.csv")
    pr[out_cols].to_csv(outp, index=False, encoding="utf-8-sig")
    print(f"[save] {outp}  rows={len(pr):,}")

    # メトリクスも保存
    mp = os.path.join(OUT_DIR, "model_metrics.txt")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("== 勝率モデル(オッズ非依存) 2021-2024 ==\n")
        for k, v in metrics.items():
            f.write(f"{k}={v:.6f}\n")
        for k, v in sn.items():
            f.write(f"{k}={v:.6f}\n")
    print(f"[save] {mp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    main()
