# -*- coding: utf-8 -*-
"""
masters_data.py  --  AI競馬予想マスターズ (電通大生大会) 成績データローダ

record_data_YYYY.csv:
  cp932 / ヘッダ無し / 47列 / 1986-2024
列マッピング(0始まり)は仕様書順(1始まり)に対応。--selftest で実データ検証する。

このモジュールの役割:
  * cp932 で正しく読み、47列に命名する
  * 列マッピングを実データで検証(確定着順 1..頭数、オッズ>0、人気の範囲、日付整合)
  * 後段モデル(masters_model.py)が使う DataFrame を返す

usage:
  python masters_data.py --selftest
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("MASTERS_DATA_DIR", "data")

# 0始まりCSV位置 -> 列名 (仕様書順)
COLUMNS = [
    "race_horse_id",   # 0  レースID(18桁: 先頭16桁=レース, 末尾2桁=馬番)
    "yy",              # 1  年2桁
    "mm",              # 2  月
    "dd",              # 3  日
    "kaiji",           # 4  回次
    "place",           # 5  場所
    "nichiji",         # 6  日次
    "race_no",         # 7  レース番号
    "horse_name",      # 8  馬名
    "jockey_code",     # 9  騎手コード
    "n_horses",        # 10 頭数
    "waku",            # 11 枠番
    "umaban",          # 12 馬番
    "class_code",      # 13 クラスコード
    "track_code",      # 14 トラックコード
    "corner_count",    # 15 コーナー回数
    "distance",        # 16 距離
    "baba",            # 17 馬場状態
    "weather",         # 18 天候
    "race_type",       # 19 競走種別
    "sex",             # 20 性別
    "age",             # 21 年齢
    "kinryo",          # 22 斤量
    "blinker",         # 23 ブリンカー
    "horse_weight",    # 24 馬体重
    "weight_change",   # 25 増減
    "weight_code",     # 26 重量コード
    "odds_win",        # 27 ★確定単勝オッズ
    "finish_rank",     # 28 ★確定着順(0=取消/除外/非入線)
    "chakusa",         # 29 着差              [レース結果: 予測に使用禁止]
    "time",            # 30 走破タイム         [結果]
    "pass1",           # 31 通過順1角          [結果]
    "pass2",           # 32 通過順2角          [結果]
    "pass3",           # 33 通過順3角          [結果]
    "pass4",           # 34 通過順4角          [結果]
    "last3f",          # 35 上がり3F           [結果]
    "last3f_rank",     # 36 上がり3F順位       [結果]
    "ave3f",           # 37 Ave-3F            [結果]
    "pci",             # 38 PCI               [結果]
    "diff3f",          # 39 -3F差             [結果]
    "running_style",   # 40 脚質               [結果]
    "popularity",      # 41 ★人気
    "prize",           # 42 賞金
    "abnormal_code",   # 43 異常コード
    "sire",            # 44 父馬名
    "dam",             # 45 母馬名
    "blood_reg_no",    # 46 血統登録番号10桁
]
assert len(COLUMNS) == 47

# レース結果由来(現走の走破内容)= 現走着順予測には使用禁止(リーク)。
# 過去走集計の材料としてのみ利用可。
RESULT_COLS = ["finish_rank", "chakusa", "time", "pass1", "pass2", "pass3", "pass4",
               "last3f", "last3f_rank", "ave3f", "pci", "diff3f", "running_style"]
# オッズ・人気・賞金 = 市場/結果情報 = 特徴禁止(循環/リーク)
FORBIDDEN_AS_FEATURE = set(RESULT_COLS) | {"odds_win", "popularity", "prize"}


def _to_num(s):
    return pd.to_numeric(s, errors="coerce")


def load_year(year, data_dir=DATA_DIR):
    """1年分を読み cp932->命名->型変換した DataFrame を返す。"""
    path = os.path.join(data_dir, f"record_data_{year}.csv")
    df = pd.read_csv(path, header=None, names=COLUMNS, encoding="cp932",
                     dtype=str, keep_default_na=False, na_values=[""])
    # 数値化
    for c in ["yy", "mm", "dd", "kaiji", "nichiji", "race_no", "n_horses",
              "waku", "umaban", "class_code", "track_code", "corner_count",
              "distance", "race_type", "age", "weight_code", "finish_rank",
              "last3f_rank", "popularity", "prize"]:
        df[c] = _to_num(df[c]).astype("Int64")
    for c in ["kinryo", "horse_weight", "weight_change", "odds_win", "time",
              "last3f", "ave3f", "pci", "diff3f",
              "pass1", "pass2", "pass3", "pass4"]:
        df[c] = _to_num(df[c])
    # レースID(先頭16桁)= レース単位キー
    df["race_id"] = df["race_horse_id"].str[:16]
    # 完全な年(ファイル名優先)と日付
    df["year"] = int(year)
    df["date"] = pd.to_datetime(
        {"year": df["year"], "month": df["mm"].astype("float"),
         "day": df["dd"].astype("float")}, errors="coerce")
    return df


def validate(df, year, verbose=True):
    """列マッピングを実データで検証。問題行数を dict で返す。"""
    rep = {}
    n = len(df)
    rep["rows"] = n
    fin = df["finish_rank"]
    scr = (fin == 0).sum()
    rep["scratch_rank0"] = int(scr)
    # 確定着順は 0(取消/除外)または 1..頭数
    runners = df[fin > 0]
    bad_rank = ((runners["finish_rank"] < 1) |
                (runners["finish_rank"] > runners["n_horses"])).sum()
    rep["bad_rank_out_of_range"] = int(bad_rank)
    # 出走馬(着順>0)はオッズ>0
    bad_odds = ((runners["odds_win"].isna()) | (runners["odds_win"] <= 0)).sum()
    rep["bad_odds_nonpos"] = int(bad_odds)
    # 人気は 1..頭数(欠損許容)
    pop = runners["popularity"]
    bad_pop = (((pop < 1) | (pop > runners["n_horses"])) & pop.notna()).sum()
    rep["bad_popularity_range"] = int(bad_pop)
    # 日付整合(月1..12, 日1..31)
    bad_date = df["date"].isna().sum()
    rep["bad_date"] = int(bad_date)
    # 馬番と race_horse_id末尾2桁の整合
    tail = df["race_horse_id"].str[-2:].astype(int)
    rep["umaban_mismatch"] = int((tail != df["umaban"].astype("Int64")).sum())
    # レースID先頭8桁の年 == ファイル年
    id_year = df["race_horse_id"].str[:4].astype(int)
    rep["id_year_mismatch"] = int((id_year != int(year)).sum())
    if verbose:
        print(f"[{year}] " + "  ".join(f"{k}={v}" for k, v in rep.items()))
    return rep


def selftest():
    print("=== masters_data selftest: 列マッピング実データ検証 ===")
    ok = True
    for year in [2017, 2020, 2021, 2024]:
        df = load_year(year)
        rep = validate(df, year)
        # 許容: dead-heat/DQ以外の致命的マッピング崩れは0であるべき
        for k in ["bad_rank_out_of_range", "bad_odds_nonpos",
                  "umaban_mismatch", "id_year_mismatch"]:
            if rep[k] != 0:
                ok = False
                print(f"   !! {year} {k}={rep[k]} (0でない: マッピング疑い)")
    # サンプル値の意味検証: 1番人気の平均着順 < 最下位人気の平均着順
    df = load_year(2021)
    r = df[df["finish_rank"] > 0]
    fav = r[r["popularity"] == 1]["finish_rank"].mean()
    worst = r.groupby("race_id").apply(
        lambda g: g.loc[g["popularity"] == g["popularity"].max(), "finish_rank"].mean()
    ).mean()
    print(f"[意味検証2021] 1番人気平均着順={fav:.2f}  最低人気平均着順={worst:.2f} "
          f"(前者<後者なら人気列は妥当)")
    if not (fav < worst):
        ok = False
    # オッズと人気の単調性: 人気1の平均オッズ < 人気5の平均オッズ
    o1 = r[r["popularity"] == 1]["odds_win"].mean()
    o5 = r[r["popularity"] == 5]["odds_win"].mean()
    print(f"[意味検証2021] 人気1平均オッズ={o1:.2f} < 人気5平均オッズ={o5:.2f} : "
          f"{'OK' if o1 < o5 else 'NG'}")
    if not (o1 < o5):
        ok = False
    print("=== selftest:", "PASS" if ok else "FAIL", "===")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    else:
        df = load_year(2021)
        print(df.head())
        print("shape", df.shape)
