# -*- coding: utf-8 -*-
"""確率校正の計測(F-14/F-15 = OPT-01 step2)。
月次walk-forward予測(assembled/_ov_pred_2026{03,04,05,06}.csv)の p_axis / p_himo を
DBの確定着順(se pos335)と突合し、複勝(3着内/2着内)実現率に対する校正状態を計測する。

- 10分位の信頼度曲線 / Brierスコア
- gate通過帯(p_axis>=0.75)の過大評価幅(F-14)
- 頭数別 Σp / 実現数(F-15)
- 温度スケーリング(2026-03,04で選択→05,06で確認)

賭け行動は一切変更しない(記録・計測のみ)。既存ファイルは読取専用で参照。
出力: results/calibration_2026.json / results/calibration_2026.md / results/trial_ledger.csv追記
"""
import os
import csv
import json
import sqlite3
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

BASE = r"."
DB = os.path.join(BASE, "jv_race.db")
RESULTS = os.path.join(BASE, "results")
PRED_FILES = {
    "202603": os.path.join(BASE, "assembled", "_ov_pred_202603.csv"),
    "202604": os.path.join(BASE, "assembled", "_ov_pred_202604.csv"),
    "202605": os.path.join(BASE, "assembled", "_ov_pred_202605.csv"),
    "202606": os.path.join(BASE, "assembled", "_ov_pred_202606.csv"),
}

# 場所名→場コード(keiba_ai.py JYO_CODE / jv_card.py JYO_NAME と一致)
JYO_NAME = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
            "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
NAME_JYO = {v: k for k, v in JYO_NAME.items()}


# ---- 生バイト参照(jv_card.py と同じ1始まり位置スライス) ----
def bs(b, pos, ln):
    return b[pos - 1:pos - 1 + ln]


def fnum(b, pos, ln):
    return bs(b, pos, ln).decode("cp932", "replace").strip()


def fukuline(n):
    """出走頭数 n → 複勝対象の最大着順(≥8頭=3着 / 5-7頭=2着 / ≤4頭=複勝なし0)。"""
    return 3 if n >= 8 else (2 if n >= 5 else 0)


# ---- 突合: (日付, 場コード, R) → racekey、racekey → {馬番: 着順}, 出走頭数 ----
def build_match(con, dates):
    """予測に現れる日付ごとに ra/se を1回ずつ読んで突合テーブルを構築。
    ra pos20(場コード2桁)/pos26(R2桁)/pos884(出走頭数2桁)。se pos29(馬番)/pos335(着順)。"""
    rk_map = {}       # (date, jyo, R:int) -> racekey
    n_map = {}        # racekey -> 出走頭数(int)
    chaku_map = {}    # racekey -> {umaban:int -> chaku:int|None}
    for date in dates:
        cur = con.execute("SELECT racekey, raw FROM ra WHERE date=?", (date,))
        for (k, raw) in cur:
            b = bytes(raw)
            jyo = fnum(b, 20, 2)
            rr = fnum(b, 26, 2)
            if not rr.isdigit():
                continue
            n = int(fnum(b, 884, 2)) if fnum(b, 884, 2).isdigit() else 0
            rk_map[(date, jyo, int(rr))] = k
            n_map[k] = n
    # 突合できた racekey についてのみ se を読む
    wanted = set(rk_map.values())
    for rk in wanted:
        d = {}
        for (raw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
            s = bytes(raw)
            ban = fnum(s, 29, 2)
            ch = fnum(s, 335, 2)
            if ban.isdigit():
                d[int(ban)] = int(ch) if (ch.isdigit() and int(ch) > 0) else None
        chaku_map[rk] = d
    return rk_map, n_map, chaku_map


def load_predictions():
    frames = []
    for month, path in PRED_FILES.items():
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"日付": str})
        df["month"] = month
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def join_outcomes(df, rk_map, n_map, chaku_map):
    """各予測行に 着順・出走頭数・複勝ライン・placed(3着内実現=1/0) を付与。突合統計も返す。"""
    ys, ns, lines, matched = [], [], [], []
    reason = {"no_race": 0, "no_horse": 0, "chaku_none": 0, "no_place_ge": 0}
    for row in df.itertuples(index=False):
        date = str(row.日付).strip()
        loc = str(row.場所).strip()
        R = int(row.R)
        ban = int(row.馬番)
        jyo = NAME_JYO.get(loc, "")
        rk = rk_map.get((date, jyo, R))
        if rk is None:
            ys.append(np.nan); ns.append(np.nan); lines.append(np.nan); matched.append(False)
            reason["no_race"] += 1
            continue
        n = n_map.get(rk, 0)
        ln = fukuline(n)
        ch = chaku_map.get(rk, {}).get(ban, "MISS")
        if ch == "MISS":
            ys.append(np.nan); ns.append(n); lines.append(ln); matched.append(False)
            reason["no_horse"] += 1
            continue
        if ch is None:
            ys.append(np.nan); ns.append(n); lines.append(ln); matched.append(False)
            reason["chaku_none"] += 1
            continue
        if ln == 0:  # ≤4頭=複勝なし → 校正対象外
            ys.append(np.nan); ns.append(n); lines.append(ln); matched.append(False)
            reason["no_place_ge"] += 1
            continue
        ys.append(1 if ch <= ln else 0)
        ns.append(n); lines.append(ln); matched.append(True)
    out = df.copy()
    out["y"] = ys
    out["n_tosu"] = ns
    out["fukuline"] = lines
    out["matched"] = matched
    return out, reason


# ---- 校正メトリクス ----
def brier(p, y):
    p = np.asarray(p, float); y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def reliability_curve(p, y, nbins=10):
    """10分位の信頼度曲線: bin別に予測平均・実現率・件数。"""
    p = np.asarray(p, float); y = np.asarray(y, float)
    try:
        cats = pd.qcut(p, nbins, duplicates="drop")
    except ValueError:
        cats = pd.qcut(p, min(nbins, len(np.unique(p))), duplicates="drop")
    dfb = pd.DataFrame({"p": p, "y": y, "bin": cats})
    rows = []
    for b, g in dfb.groupby("bin", observed=True):
        rows.append({
            "bin_lo": float(g["p"].min()),
            "bin_hi": float(g["p"].max()),
            "pred_mean": float(g["p"].mean()),
            "obs_rate": float(g["y"].mean()),
            "count": int(len(g)),
            "gap": float(g["p"].mean() - g["y"].mean()),  # 正=過大評価
        })
    return rows


def gate_band(p, y, thr=0.75):
    p = np.asarray(p, float); y = np.asarray(y, float)
    m = p >= thr
    cnt = int(m.sum())
    if cnt == 0:
        return {"thr": thr, "count": 0, "pred_mean": None, "obs_rate": None, "overest": None}
    return {
        "thr": thr,
        "count": cnt,
        "pred_mean": float(p[m].mean()),
        "obs_rate": float(y[m].mean()),
        "overest": float(p[m].mean() - y[m].mean()),  # 正=過大評価(F-14)
    }


def headcount_bands(df, col):
    """頭数別 Σp / 実現数(F-15)。5-7 / 8-11 / 12-15 / 16-18 頭。"""
    bands = [("5-7", 5, 7), ("8-11", 8, 11), ("12-15", 12, 15), ("16-18", 16, 18)]
    out = []
    for name, lo, hi in bands:
        g = df[(df["n_tosu"] >= lo) & (df["n_tosu"] <= hi)]
        if len(g) == 0:
            out.append({"band": name, "count": 0, "sum_p": None, "sum_y": None, "ratio": None})
            continue
        sp = float(g[col].sum()); sy = float(g["y"].sum())
        out.append({
            "band": name,
            "count": int(len(g)),
            "sum_p": sp,
            "sum_y": sy,
            "ratio": (sp / sy) if sy > 0 else None,  # >1=Σpが実現数を過大予測
        })
    return out


# ---- 温度スケーリング ----
def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_temperature(p_fit, y_fit):
    """logit(p)/T にシグモイドを掛けた確率のlog-lossを最小化するTをフィット。"""
    z = _logit(p_fit)
    y = np.asarray(y_fit, float)

    def nll(T):
        q = np.clip(_sig(z / T), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize_scalar(nll, bounds=(0.2, 8.0), method="bounded")
    return float(res.x)


def apply_temperature(p, T):
    return _sig(_logit(p) / T)


def temperature_scaling(df_sel, df_conf, col):
    """選択期でTをフィットし、確認期でBrier改善(校正前後)を測定。"""
    T = fit_temperature(df_sel[col].values, df_sel["y"].values)
    p_conf = df_conf[col].values
    y_conf = df_conf["y"].values
    b_before = brier(p_conf, y_conf)
    p_cal = apply_temperature(p_conf, T)
    b_after = brier(p_cal, y_conf)
    # 参考: 確認期のgate帯過大評価も校正前後で
    g_before = gate_band(p_conf, y_conf) if col == "p_axis" else None
    g_after = gate_band(p_cal, y_conf) if col == "p_axis" else None
    return {
        "T": T,
        "n_select": int(len(df_sel)),
        "n_confirm": int(len(df_conf)),
        "brier_before": b_before,
        "brier_after": b_after,
        "brier_improve": b_before - b_after,           # 正=改善
        "brier_improve_pct": (100 * (b_before - b_after) / b_before) if b_before > 0 else None,
        "gate_before": g_before,
        "gate_after": g_after,
    }


def main():
    os.makedirs(RESULTS, exist_ok=True)
    df = load_predictions()
    n_all = len(df)

    con = sqlite3.connect(DB)
    dates = sorted(set(str(x).strip() for x in df["日付"].tolist()))
    rk_map, n_map, chaku_map = build_match(con, dates)
    con.close()

    joined, reason = join_outcomes(df, rk_map, n_map, chaku_map)
    m = joined[joined["matched"]].copy()
    n_matched = len(m)
    match_rate = n_matched / n_all if n_all else 0.0

    result = {
        "generated": "2026-07-02",
        "n_pred_rows": n_all,
        "n_matched": n_matched,
        "match_rate": match_rate,
        "unmatched_reason": reason,
        "note": "y=複勝圏内(3着内/8頭以上,2着内/5-7頭)実現=1。≤4頭は複勝なしで除外。",
    }

    metrics = {}
    for col in ["p_axis", "p_himo"]:
        p = m[col].values
        y = m["y"].values
        metrics[col] = {
            "brier": brier(p, y),
            "pred_mean": float(np.mean(p)),
            "obs_rate": float(np.mean(y)),
            "reliability": reliability_curve(p, y, 10),
            "gate_band_0.75": gate_band(p, y, 0.75),
            "headcount_bands": headcount_bands(m, col),
        }
    result["metrics"] = metrics

    # 温度スケーリング: 03,04=選択 / 05,06=確認
    df_sel = m[m["month"].isin(["202603", "202604"])]
    df_conf = m[m["month"].isin(["202605", "202606"])]
    temp = {}
    for col in ["p_axis", "p_himo"]:
        temp[col] = temperature_scaling(df_sel, df_conf, col)
    result["temperature_scaling"] = temp

    # ---- 保存: json ----
    jpath = os.path.join(RESULTS, "calibration_2026.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---- 保存: md 要約 ----
    md = build_md(result)
    mpath = os.path.join(RESULTS, "calibration_2026.md")
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(md)

    # ---- trial_ledger.csv 追記 ----
    append_ledger(result)

    # ---- コンソール要点 ----
    ga = metrics["p_axis"]["gate_band_0.75"]
    print("突合率 %.1f%% (%d/%d)" % (100 * match_rate, n_matched, n_all))
    print("gate帯(p_axis>=0.75) 予測%.3f 実現%.3f 過大評価%.3f (n=%d)" %
          (ga["pred_mean"], ga["obs_rate"], ga["overest"], ga["count"]))
    for col in ["p_axis", "p_himo"]:
        t = temp[col]
        print("%s: Brier=%.4f  T=%.3f  Brier改善=%.5f (%.1f%%)" %
              (col, metrics[col]["brier"], t["T"], t["brier_improve"],
               t["brier_improve_pct"] if t["brier_improve_pct"] is not None else 0.0))
    print("保存: %s / %s" % (jpath, mpath))


def build_md(r):
    L = []
    L.append("# 確率校正の計測 (F-14/F-15, OPT-01 step2)  2026-07-02")
    L.append("")
    L.append("対象: 月次walk-forward予測 2026-03..06 の複勝確率 p_axis / p_himo を確定着順と突合。")
    L.append("突合率 **%.1f%%** (%d/%d)。y=複勝圏内実現(8頭以上=3着内 / 5-7頭=2着内 / ≤4頭は除外)。"
             % (100 * r["match_rate"], r["n_matched"], r["n_pred_rows"]))
    if r["match_rate"] < 0.95:
        L.append("")
        L.append("**注意: 突合率が95%未満。** 未突合内訳: %s" % json.dumps(r["unmatched_reason"], ensure_ascii=False))
    L.append("")
    for col in ["p_axis", "p_himo"]:
        m = r["metrics"][col]
        g = m["gate_band_0.75"]
        L.append("## %s" % col)
        L.append("- 全体: 予測平均 %.3f vs 実現率 %.3f (%s%.3f) / Brier %.4f"
                 % (m["pred_mean"], m["obs_rate"],
                    "過大+" if m["pred_mean"] >= m["obs_rate"] else "過小-",
                    abs(m["pred_mean"] - m["obs_rate"]), m["brier"]))
        if col == "p_axis" and g["count"]:
            L.append("- **gate帯 p>=0.75 (F-14の核心)**: 予測 %.3f vs 実現 %.3f → 過大評価 **%.3f** (n=%d)"
                     % (g["pred_mean"], g["obs_rate"], g["overest"], g["count"]))
        L.append("- 頭数別 Σp/実現数 (F-15, >1=Σpが過大):")
        for hb in m["headcount_bands"]:
            if hb["count"]:
                L.append("    - %s頭: Σp=%.1f 実現=%.0f 比=%.3f (n=%d)"
                         % (hb["band"], hb["sum_p"], hb["sum_y"], hb["ratio"], hb["count"]))
        L.append("- 信頼度曲線(10分位, 予測平均→実現率):")
        for b in m["reliability"]:
            L.append("    - [%.3f-%.3f] 予測%.3f 実現%.3f gap%+.3f (n=%d)"
                     % (b["bin_lo"], b["bin_hi"], b["pred_mean"], b["obs_rate"], b["gap"], b["count"]))
        L.append("")
    L.append("## 温度スケーリング (選択=2026-03,04 / 確認=2026-05,06)")
    for col in ["p_axis", "p_himo"]:
        t = r["temperature_scaling"][col]
        L.append("- %s: T=%.3f / 確認期Brier %.4f→%.4f (改善 %+.5f, %+.1f%%)"
                 % (col, t["T"], t["brier_before"], t["brier_after"],
                    t["brier_improve"],
                    t["brier_improve_pct"] if t["brier_improve_pct"] is not None else 0.0))
        if col == "p_axis" and t["gate_before"] and t["gate_after"] and t["gate_before"]["overest"] is not None:
            L.append("    - gate帯過大評価 校正前 %+.3f → 校正後 %+.3f"
                     % (t["gate_before"]["overest"], t["gate_after"]["overest"]))
    L.append("")
    # 所見
    ta = r["temperature_scaling"]["p_axis"]
    ga = r["metrics"]["p_axis"]["gate_band_0.75"]
    L.append("## 所見")
    over = ga["overest"] if ga["count"] else None
    if over is not None and over > 0.02:
        L.append("- gate帯 p_axis>=0.75 は実現率を **%.1fpt 過大評価**。KellyやEV計算に生のp_axisを使うと賭け過ぎ方向のバイアス。"
                 % (100 * over))
    elif over is not None and over < -0.02:
        L.append("- gate帯 p_axis>=0.75 は実現率を %.1fpt 過小評価。" % (-100 * over))
    else:
        L.append("- gate帯 p_axis>=0.75 の過大/過小評価は小さい(±2pt以内)。")
    if ta["brier_improve"] > 0 and (ta["brier_improve_pct"] or 0) >= 1.0:
        L.append("- 温度スケーリング T=%.3f が確認期でBrierを %.1f%% 改善 → 配分・Kelly用途には**校正が有効**。生pではなく校正pを推奨。"
                 % (ta["T"], ta["brier_improve_pct"]))
    else:
        L.append("- 温度スケーリングの確認期改善は限定的(<1%)。単一Tでは大きな効果は無く、賭け行動変更は要慎重検証。")
    L.append("- 本計測は記録・診断のみ。gate値・銘柄選択・配分ロジックは未変更。")
    L.append("")
    return "\n".join(L)


def append_ledger(r):
    path = os.path.join(RESULTS, "trial_ledger.csv")
    header = "date,script,config,period_select,period_confirm,metric,value,notes"
    exists = os.path.exists(path)
    rows = []
    ta = r["temperature_scaling"]["p_axis"]
    th = r["temperature_scaling"]["p_himo"]
    ga = r["metrics"]["p_axis"]["gate_band_0.75"]
    base = ("2026-07-02", "calibration_check.py", "F-14/F-15 OPT-01 step2",
            "2026-03,04", "2026-05,06")
    rows.append(base + ("match_rate", "%.4f" % r["match_rate"],
                        "突合行 %d/%d" % (r["n_matched"], r["n_pred_rows"])))
    rows.append(base + ("gate_overest_p_axis", "%.4f" % (ga["overest"] if ga["count"] else float("nan")),
                        "p_axis>=0.75 予測-実現(F-14) n=%d" % ga["count"]))
    rows.append(base + ("brier_p_axis", "%.4f" % r["metrics"]["p_axis"]["brier"], "全期間"))
    rows.append(base + ("brier_p_himo", "%.4f" % r["metrics"]["p_himo"]["brier"], "全期間"))
    rows.append(base + ("temp_T_p_axis", "%.4f" % ta["T"],
                        "確認期Brier改善 %.5f (%.1f%%)" % (ta["brier_improve"], ta["brier_improve_pct"] or 0)))
    rows.append(base + ("temp_T_p_himo", "%.4f" % th["T"],
                        "確認期Brier改善 %.5f (%.1f%%)" % (th["brier_improve"], th["brier_improve_pct"] or 0)))
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header.split(","))
        for row in rows:
            w.writerow(row)


if __name__ == "__main__":
    main()
