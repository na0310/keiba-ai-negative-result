# -*- coding: utf-8 -*-
"""alpha_refit_v2.py — 実験A step4-6: v2予測で市場ブレンド α を再フィットし判定を統合。

反証可能実験の中核:
  prob_blend の fit ロジック(GRID/尤度/CV とも完全同一)を、v1予測ではなく v2予測
  (assembled/_ov_pred_v2_YYYYMM.csv, race_id衝突481→76修正済モデル)に向けて実行する。
  load_pred_races だけを v2 版に差し替える(monkeypatch)=本番 prob_blend.py は無改変。

  ・選択窓 2026-03..04 の確定1-2-3着 対数尤度で α をMLE(★確認窓は fit で不使用=凍結規律)。
  ・λ2=0.86/λ3=0.72 固定, p_himo は温度T校正(既存 calibration_2026.json)。
  ・α=1 純モデル / α=0 純市場。

判定基準(事前固定):
  α_v2 >= 0.05 かつ 選択窓尤度が純市場(α=0)より内点で改善 → 「モデルが市場に情報を足す道は開いた」
  それ未満(α_v2≈0 の端点解) → 「モデル単独の道クローズ」

出力: results/prob_blend_v2.json(v1の prob_blend.json は無改変)
      results/alpha_refit_v2.json / .md(α_v1=0.00 vs α_v2, 尤度, AUC/Brier差, 判定 を統合)
      trial_ledger.csv(script=alpha_refit_v2.py の旧行を除去して再記帳=非冪等対策)
"""
import os
import sys
import csv
import json
from datetime import datetime

import numpy as np

KEIBA = r"."
ASSEMBLED = os.path.join(KEIBA, "assembled")
RESULT = os.path.join(KEIBA, "results")
sys.path.insert(0, KEIBA)
import prob_blend as pb  # noqa: E402

BLEND_V2 = os.path.join(RESULT, "prob_blend_v2.json")
BLEND_V1 = os.path.join(RESULT, "prob_blend.json")
MODEL_CMP = os.path.join(RESULT, "model_v2_vs_v1.json")
OUT_JSON = os.path.join(RESULT, "alpha_refit_v2.json")
OUT_MD = os.path.join(RESULT, "alpha_refit_v2.md")
ALPHA_OPEN = 0.05   # 事前固定の判定閾値


def load_pred_races_v2(months):
    """prob_blend.load_pred_races の v2 差し替え: _ov_pred_v2_YYYYMM.csv を読む。"""
    rmap = {}
    for m in months:
        path = os.path.join(ASSEMBLED, "_ov_pred_v2_%s.csv" % m)
        if not os.path.exists(path):
            sys.stderr.write("[alpha_refit_v2] v2予測CSV無し: %s\n" % path)
            continue
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            key = ((r.get("日付") or "").strip(),
                   (r.get("場所") or "").strip(),
                   (r.get("R") or "").strip())
            rmap.setdefault(key, []).append(r)
    return rmap


# ★monkeypatch: build_fit_races が呼ぶ module-global を v2 版へ
pb.load_pred_races = load_pred_races_v2


def fit_v2():
    lam2, lam3 = pb.load_lambdas()
    T = pb.load_himo_temperature()
    print("固定 λ2=%.2f λ3=%.2f / p_himo温度T=%.4f / 選択窓=%s" %
          (lam2, lam3, T, pb.SELECT_LABEL))
    con = pb.J.db_open(pb.DB)
    races, stats = pb.build_fit_races(con, pb.SELECT_MONTHS, lam2, lam3, T)
    con.close()
    if len(races) < 30:
        raise RuntimeError("使用レースが少なすぎる(%d)" % len(races))
    n = len(races)
    ll_model = pb.total_loglik(races, pb._global_vec(1.0), lam2, lam3)
    ll_market = pb.total_loglik(races, pb._global_vec(0.0), lam2, lam3)
    a_star, ll_star, curve = pb.fit_global(races, lam2, lam3)
    band_alpha, ll_band = pb.fit_banded(races, lam2, lam3, init=a_star)
    cv = pb.cv_compare(races, lam2, lam3)
    adopted = "banded" if cv["cv_banded"] > cv["cv_global"] + 1e-6 else "global"
    out = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        purpose="実験A: race_id修正v2予測で市場ブレンドα再フィット(strength幾何ブレンド)",
        model_version="axis-stack-v2", pred_source="assembled/_ov_pred_v2_YYYYMM.csv",
        period_select=pb.SELECT_LABEL, select_months=pb.SELECT_MONTHS,
        n_races=n, load_stats=stats, lam2=lam2, lam3=lam3, temperature_T=T,
        grid=pb.GRID, adopted=adopted, alpha=a_star, alpha_by_band=band_alpha,
        band_names=pb.BAND_NAMES,
        loglik=dict(
            pure_model_alpha1=ll_model, pure_market_alpha0=ll_market,
            best_global=ll_star, banded=ll_band,
            avg_pure_model=ll_model / n, avg_pure_market=ll_market / n,
            avg_best_global=ll_star / n, avg_banded=ll_band / n,
            avg_gain_global_vs_model=(ll_star - ll_model) / n,
            avg_gain_global_vs_market=(ll_star - ll_market) / n),
        cv=cv,
        global_curve={str(k): v for k, v in sorted(curve.items())},
        note=("実験A: v2予測(race_id衝突481→76修正)でαをMLE。確認窓2026-05..06はfitで不使用。"
              "prob_blend.py本体は無改変(load_pred_racesのみv2差替monkeypatch)。"))
    os.makedirs(RESULT, exist_ok=True)
    with open(BLEND_V2, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("-> %s" % BLEND_V2)
    return out


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def integrate(v2):
    v1 = load_json(BLEND_V1)
    cmp_ = load_json(MODEL_CMP)
    n = v2["n_races"]
    a2 = v2["alpha"]
    ll = v2["loglik"]
    gain_vs_market = ll["avg_gain_global_vs_market"]
    a1 = float(v1["alpha"]) if v1 else None
    # 判定: α_v2>=0.05 かつ 内点で純市場より改善
    door_open = bool(a2 >= ALPHA_OPEN and gain_vs_market > 1e-6)
    verdict = "OPEN(モデルが市場に情報を足す道)" if door_open else "CLOSED(モデル単独の道クローズ)"

    # AUC/Brier 差(compare_v1_v2 由来)を拾う
    cmp_summary = {}
    if cmp_:
        for w in cmp_.get("windows", []):
            cmp_summary[w["window"]] = {
                "n_common": w["n_common"],
                "p_himo_delta": w["p_himo"]["delta_v2_minus_v1"],
                "p_axis_delta": w["p_axis"]["delta_v2_minus_v1"],
                "p_himo_v1": w["p_himo"]["v1"], "p_himo_v2": w["p_himo"]["v2"],
                "p_axis_v1": w["p_axis"]["v1"], "p_axis_v2": w["p_axis"]["v2"],
            }

    integ = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        experiment="実験A: race_id修正済みv2モデルの再学習→予測再生成→α再フィット(モデル単独の道の最終判定)",
        criterion="α_v2>=0.05 かつ 選択窓尤度が純市場(α=0)より内点で改善 → 道OPEN; それ未満 → CLOSED",
        alpha_open_threshold=ALPHA_OPEN,
        alpha_v1=a1, alpha_v2=a2,
        alpha_v1_adopted=(v1.get("adopted") if v1 else None),
        alpha_v2_adopted=v2["adopted"],
        n_races_select=n,
        loglik_v2=dict(
            avg_pure_model=ll["avg_pure_model"], avg_pure_market=ll["avg_pure_market"],
            avg_best_global=ll["avg_best_global"],
            avg_gain_vs_market=gain_vs_market,
            avg_gain_vs_model=ll["avg_gain_global_vs_model"]),
        loglik_v1=(dict(
            avg_pure_model=v1["loglik"]["avg_pure_model"],
            avg_pure_market=v1["loglik"]["avg_pure_market"],
            avg_best_global=v1["loglik"]["avg_best_global"]) if v1 else None),
        model_quality_v1_vs_v2=cmp_summary,
        door_open=door_open,
        verdict=verdict,
        confirmation_bt=("実施(α_v2>=0.05)" if door_open
                         else "省略(α_v2≈0=端点解のためクローズ判定。確認窓は温存=凍結規律)"),
        note=("α=1純モデル,α=0純市場。α_v2が0.05未満の端点解なら、race_id構造バグ修正後もp_himoは"
              "市場複勝インプライドに情報を足せない=モデル単独の道は正式クローズ。"))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(integ, f, ensure_ascii=False, indent=1)
    print("-> %s" % OUT_JSON)
    write_md(integ, v2)
    return integ


def write_md(integ, v2):
    L = []
    L.append("# 実験A 最終判定: race_id修正v2モデルは市場に情報を足すか")
    L.append("")
    L.append("生成: %s" % integ["generated"])
    L.append("")
    L.append("## 判定: **%s**" % integ["verdict"])
    L.append("")
    L.append("- 事前固定基準: %s" % integ["criterion"])
    L.append("- α_v1(v1純モデル起点, race_idバグあり) = **%s**" %
             ("%.2f" % integ["alpha_v1"] if integ["alpha_v1"] is not None else "NA"))
    L.append("- α_v2(v2, race_id衝突481→76修正) = **%.2f** (adopted=%s)" %
             (integ["alpha_v2"], integ["alpha_v2_adopted"]))
    L.append("")
    lv = integ["loglik_v2"]
    L.append("## 選択窓 2026-03..04 対数尤度/レース (n=%d, v2)" % integ["n_races_select"])
    L.append("")
    L.append("| 構成 | 平均logP/レース |")
    L.append("|---|---|")
    L.append("| α=1 純モデル | %.5f |" % lv["avg_pure_model"])
    L.append("| α=0 純市場 | %.5f |" % lv["avg_pure_market"])
    L.append("| α*=%.2f 最良 | %.5f |" % (integ["alpha_v2"], lv["avg_best_global"]))
    L.append("| 内点改善(最良 − 純市場) | %+.5f |" % lv["avg_gain_vs_market"])
    L.append("| 参考: 純モデル − 純市場 | %+.5f |" %
             (lv["avg_pure_model"] - lv["avg_pure_market"]))
    L.append("")
    if integ["model_quality_v1_vs_v2"]:
        L.append("## モデル品質 v1 vs v2 (同一標本, 複勝圏 top3)")
        L.append("")
        L.append("| 窓 | 指標 | p_himo v1→v2 (Δ) | p_axis v1→v2 (Δ) |")
        L.append("|---|---|---|---|")
        for wname, d in integ["model_quality_v1_vs_v2"].items():
            for met in ("auc", "brier", "logloss"):
                ph1 = d["p_himo_v1"][met]; ph2 = d["p_himo_v2"][met]
                pa1 = d["p_axis_v1"][met]; pa2 = d["p_axis_v2"][met]
                dph = d["p_himo_delta"][met]; dpa = d["p_axis_delta"][met]
                fmt = lambda x: ("%.4f" % x) if x is not None else "NA"
                L.append("| %s(n=%d) | %s | %s→%s (%s) | %s→%s (%s) |" %
                         (wname, d["n_common"], met, fmt(ph1), fmt(ph2),
                          ("%+.4f" % dph) if dph is not None else "NA",
                          fmt(pa1), fmt(pa2),
                          ("%+.4f" % dpa) if dpa is not None else "NA"))
        L.append("")
    L.append("## 確認窓の扱い")
    L.append("")
    L.append("- %s" % integ["confirmation_bt"])
    L.append("")
    L.append("## 解釈")
    L.append("")
    if integ["door_open"]:
        L.append("- α_v2 が内点(>=0.05)で純市場を上回った=race_id構造バグ修正後の p_himo は "
                 "市場複勝インプライドに**情報を足す**。確認窓で一発検証する価値がある。")
    else:
        L.append("- α_v2 は端点(≈0=純市場)。race_id 衝突(481→76)を修正しても、p_himo→q_ω の "
                 "着順予測尤度は市場を改善しない。**モデル単独の道は正式にクローズ**。")
        L.append("- v1(α=0.00, 純モデルは-0.474 nats/レース劣後)と同結論。構造バグは着順尤度の"
                 "劣後の主因ではなかった=エッジ源泉は市場側にある(監査F-02と整合)。")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("-> %s" % OUT_MD)


def ledger(integ, v2):
    today = datetime.now().strftime("%Y-%m-%d")
    cfg = "実験A v2予測αフィット(strength幾何ブレンド, load_pred_races v2差替)"
    lv = integ["loglik_v2"]
    rows = [
        dict(date=today, script="alpha_refit_v2.py", config=cfg,
             period_select=pb.SELECT_LABEL, period_confirm="",
             metric="alpha_global_v2", value="%.2f" % integ["alpha_v2"],
             notes="v2(race_id481→76修正)予測でMLE, n=%d; α=1純モデル,0純市場。v1=%.2f" %
                   (integ["n_races_select"],
                    integ["alpha_v1"] if integ["alpha_v1"] is not None else -1)),
        dict(date=today, script="alpha_refit_v2.py", config=cfg,
             period_select=pb.SELECT_LABEL, period_confirm="",
             metric="avg_loglik_gain_v2_vs_market", value="%.5f" % lv["avg_gain_vs_market"],
             notes="v2最良αの平均logP改善/レース(純市場α=0比; 内点改善=道が開くかの本体)"),
        dict(date=today, script="alpha_refit_v2.py", config=cfg,
             period_select=pb.SELECT_LABEL, period_confirm="",
             metric="avg_loglik_v2_pure_model_minus_market",
             value="%.5f" % (lv["avg_pure_model"] - lv["avg_pure_market"]),
             notes="v2純モデル−純市場(負=モデル劣後)。v1は約-0.474"),
        dict(date=today, script="alpha_refit_v2.py", config=cfg,
             period_select=pb.SELECT_LABEL, period_confirm="",
             metric="verdict", value=("OPEN" if integ["door_open"] else "CLOSED"),
             notes=integ["verdict"] + " / 判定閾値 α>=%.2f" % ALPHA_OPEN),
    ]
    # AUC差(select窓 p_himo)も記帳
    cmp_ = integ.get("model_quality_v1_vs_v2", {})
    for wname, d in cmp_.items():
        dph = d["p_himo_delta"]; dpa = d["p_axis_delta"]
        rows.append(dict(date=today, script="alpha_refit_v2.py", config=cfg,
                         period_select=(pb.SELECT_LABEL if "select" in wname else ""),
                         period_confirm=("" if "select" in wname else "2026-05..06"),
                         metric="AUC_delta_v2_minus_v1_%s" % wname,
                         value=("%+.4f" % dph["auc"]) if dph["auc"] is not None else "NA",
                         notes="p_himo複勝圏AUC v2-v1(同一標本 n=%d); p_axis AUCΔ=%s" %
                               (d["n_common"], ("%+.4f" % dpa["auc"]) if dpa["auc"] is not None else "NA")))
    pb._rewrite_ledger(rows, "alpha_refit_v2.py")
    print("-> trial_ledger.csv 追記(alpha_refit_v2.py 旧行は除去して再記帳)")


def main():
    print("=== alpha_refit_v2 : v2予測で市場ブレンドα再フィット ===")
    v2 = fit_v2()
    integ = integrate(v2)
    ledger(integ, v2)
    print("\n=== 判定: %s ===" % integ["verdict"])
    print("α_v1=%s → α_v2=%.2f / 内点改善(vs純市場)=%+.5f nats/レース" %
          (("%.2f" % integ["alpha_v1"]) if integ["alpha_v1"] is not None else "NA",
           integ["alpha_v2"], integ["loglik_v2"]["avg_gain_vs_market"]))


if __name__ == "__main__":
    main()
