# -*- coding: utf-8 -*-
"""monitor.py — 運用モニタ(F-10 gateドリフト検知 / F-04・F-20 機械的停止ルールの計器盤)

背景(なぜこの計器盤か / 設計書の位置づけ):
  公開データの定量シグナルは全てクローズ済み(α=0)。本番の賭け行動(gate値・銘柄・配分)は
  凍結され「変更禁止」。よって本モジュールは “判断を一切変えず、ただ観測する” 計器盤に徹する。
  役割は2つだけ:
    (F-10) 予想を回すたび、gate(p_axis>=0.75)の通過率が普段と大きくズレていないかを見張る
           = モデル/データ配管が壊れた・馬場や開催が偏った等の「静かな異常」を早期検知。
    (F-04/F-20) 週次で “実測ROI vs 期待値” の乖離を CUSUM で積み上げ、事前固定した停止閾値
           (資金の-20%相当)を割ったら「停止検討」を機械的に表示 = 感情でなくルールで止める。
  本モジュールは記録・警告のみ。gate値・買い目・配分・投票安全装置は一切変更しない。

入力:
  --after-run:
    assembled/_gui_preds.csv(または --preds 指定) 列 = 日付,場所,R,馬番,p_himo,p_axis,複勝mid
    .keiba_ai_models.pkl(メタ=sigのみを pickle 先頭から安全に読取。全ロードしない)
    → results/run_manifest.csv に1行追記(非冪等=実行履歴。直近5実行と比べgate通過率±50%超で警告)
  --weekly:
    results/settle_history.csv 列 = 実行日時,対象行数,突合成功数,的中数,投下,払戻,ROI(--settleが追記)
    bet_log.csv(--settle 後に 確定着順/実払戻 列が入る)+ opinions.csv(意見由来ベットの分離集計)
    → 累積実測ROI と CUSUM 乖離を算出。閾値超で「停止検討」表示。

依存: 標準ライブラリのみ(numpy不使用=numpy2.5クラッシュ回避)。JV-Link COM は呼ばない。
      pkl は pickletools.genops で先頭の 'sig' 文字列だけを読み、sklearn/lightgbm 実体は生成しない。

CLI(運用ループに沿って):
  ② 予想を回した直後:   python monitor.py --after-run
  週末 --settle した後:  python monitor.py --weekly
  検証(実ファイル非接触): python monitor.py --selftest
"""
import os
import sys
import csv
import argparse
from datetime import datetime

try:                                   # 日本語stdout(cp932クラッシュ回避)。PYTHONUTF8=1想定だが二重保険
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PREDS = os.path.join(_HERE, "assembled", "_gui_preds.csv")
DEFAULT_PKL = os.path.join(_HERE, ".keiba_ai_models.pkl")
RESULTS_DIR = os.path.join(_HERE, "results")
DEFAULT_MANIFEST = os.path.join(RESULTS_DIR, "run_manifest.csv")
DEFAULT_SETTLE = os.path.join(RESULTS_DIR, "settle_history.csv")
DEFAULT_BETLOG = os.path.join(_HERE, "bet_log.csv")
DEFAULT_OPINIONS = os.path.join(_HERE, "opinions.csv")
# ★実購入(即PAT投票内容照会の取込)= 週次ROIの【主】源。ipat_history.py が生成/清算。
DEFAULT_IPAT_BETS = os.path.join(_HERE, "ipat_bets.csv")                  # 実購入台帳(--settle済で結果列が入る)
DEFAULT_IPAT_SETTLE = os.path.join(RESULTS_DIR, "ipat_settle_history.csv")  # 実購入清算の履歴(CUSUMの主系列)

GATE_THR = 0.75          # 軸gate(keiba_ai.axis_thr と同値)。ここは観測用の定数=本番gateは変更しない
DRIFT_REL = 0.50         # gate通過率が直近平均から ±50% 超で警告(F-10)
RECENT_N = 5             # ドリフト比較に使う直近実行数
DEFAULT_EXPECT = 93.8    # 期待ROI(%)=実払戻バックテスト基準。--expect で変更可
DEFAULT_BANKROLL = 150000  # 停止閾値の基準資金(backtest_period の --bankroll と同値)
STOP_REL = 0.20          # CUSUM が資金の -20% 相当を割ったら「停止検討」(F-04/F-20・事前固定)

RUN_MANIFEST_HEADER = [
    "実行日時", "preds", "レース数", "gate通過数", "gate通過率",
    "p_axis平均", "p_axis_p50", "p_axis_p90",
    "model_ver", "model_sig", "model_meta_src", "model_mtime", "model_size",
    "drift警告",
]


# ----------------------------------------------------------------------------
# 小道具(numpy不使用)
# ----------------------------------------------------------------------------
def _to_float(x):
    try:
        s = str(x).strip()
        return float(s) if s != "" else None
    except (ValueError, TypeError):
        return None


def _to_int(x):
    try:
        return int(float(str(x).strip()))
    except (ValueError, TypeError):
        return None


def _percentile(sorted_vals, q):
    """線形補間パーセンタイル(q∈[0,1])。sorted_vals は昇順。空なら None。"""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


# ----------------------------------------------------------------------------
# モデルメタ(pklの先頭 'sig' だけを安全に読む=全ロードしない)
# ----------------------------------------------------------------------------
def read_model_meta(pkl_path=DEFAULT_PKL):
    """.keiba_ai_models.pkl から sig(=data_signature|cutoff|MODEL_VERSION)を
    pickletools.genops で先頭数十バイトだけ舐めて取得する。sklearn/lightgbm の実体は生成しない。
    先頭で見つからない/失敗時は mtime+サイズにフォールバック。
    返り値: {sig, version, source, mtime, size}。"""
    meta = {"sig": None, "version": None, "source": "no_pkl", "mtime": None, "size": None}
    if not os.path.exists(pkl_path):
        return meta
    try:
        st = os.stat(pkl_path)
        meta["mtime"] = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
        meta["size"] = st.st_size
    except OSError:
        pass
    meta["source"] = "mtime+size"
    try:
        import pickletools
        want_val = False
        with open(pkl_path, "rb") as f:
            for op, arg, pos in pickletools.genops(f):
                if pos is not None and pos > 8192:   # sig はdict先頭=ごく近傍。安全に打ち切り
                    break
                if isinstance(arg, str):
                    if want_val:                      # 'sig' 直後の文字列=その値
                        meta["sig"] = arg
                        break
                    if arg == "sig":
                        want_val = True
        if meta["sig"]:
            meta["source"] = "pickle-sig"
            parts = meta["sig"].split("|")
            if len(parts) >= 3:                       # data_signature | cutoff | MODEL_VERSION
                meta["version"] = parts[-1]
    except Exception:
        pass   # フォールバック(mtime+size)のまま
    return meta


# ----------------------------------------------------------------------------
# --after-run: gate通過率とp_axis分布を run_manifest.csv に記録し、ドリフトを警告(F-10)
# ----------------------------------------------------------------------------
def summarize_preds(preds_path):
    """_gui_preds.csv を (日付,場所,R) 単位に畳み、レースごとの max(p_axis) を軸候補とみなす。
    返り値: {races, gate_pass, gate_rate, axis_vals(昇順), mean, p50, p90}。空なら races=0。"""
    per_race = {}     # (日付,場所,R) -> max p_axis
    if os.path.exists(preds_path):
        try:
            for r in csv.DictReader(open(preds_path, encoding="utf-8-sig")):
                pa = _to_float(r.get("p_axis"))
                if pa is None:
                    continue
                key = ((r.get("日付") or "").strip(),
                       (r.get("場所") or "").strip(),
                       (r.get("R") or "").strip())
                if key[0] == "" and key[1] == "" and key[2] == "":
                    continue
                if key not in per_race or pa > per_race[key]:
                    per_race[key] = pa
        except Exception as e:
            print("preds読取失敗: %s" % e)
    axis_vals = sorted(per_race.values())
    races = len(axis_vals)
    gate_pass = sum(1 for v in axis_vals if v >= GATE_THR)
    out = {
        "races": races,
        "gate_pass": gate_pass,
        "gate_rate": (gate_pass / races) if races else 0.0,
        "axis_vals": axis_vals,
        "mean": (sum(axis_vals) / races) if races else None,
        "p50": _percentile(axis_vals, 0.50),
        "p90": _percentile(axis_vals, 0.90),
    }
    return out


def _recent_gate_rates(manifest_path, n=RECENT_N):
    """run_manifest.csv の直近 n 実行の gate通過率(float)を返す(古い→新しいの順)。"""
    if not os.path.exists(manifest_path):
        return []
    try:
        rows = list(csv.DictReader(open(manifest_path, encoding="utf-8-sig")))
    except Exception:
        return []
    rates = []
    for r in rows:
        v = _to_float(r.get("gate通過率"))
        if v is not None:
            rates.append(v)
    return rates[-n:]


def cmd_after_run(preds_path=DEFAULT_PREDS, pkl_path=DEFAULT_PKL,
                  manifest_path=DEFAULT_MANIFEST):
    """②予想の実行直後に呼ぶ。gate通過率/p_axis分布/モデルメタを run_manifest.csv に追記し、
    直近5実行と比べ通過率が±50%超変動していたらドリフト警告を表示(F-10)。"""
    s = summarize_preds(preds_path)
    meta = read_model_meta(pkl_path)
    recent = _recent_gate_rates(manifest_path)   # 追記前=過去のみ

    # ドリフト判定(F-10)
    warn = ""
    if s["races"] == 0:
        warn = "predsが空/未検出=gate評価不可"
    elif recent:
        base = sum(recent) / len(recent)
        cur = s["gate_rate"]
        if base <= 1e-9:
            if cur > 1e-9:
                warn = "gate通過率が過去0%→%.0f%%へ急変(ドリフト疑い)" % (100 * cur)
        else:
            rel = (cur - base) / base
            if abs(rel) > DRIFT_REL:
                warn = "gate通過率 直近平均%.0f%% → 今回%.0f%% (%+.0f%%変動>±50%%=F-10ドリフト警告)" % (
                    100 * base, 100 * cur, 100 * rel)

    now = datetime.now().isoformat(timespec="seconds")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    newfile = not os.path.exists(manifest_path)
    with open(manifest_path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if newfile:
            w.writerow(RUN_MANIFEST_HEADER)
        w.writerow([
            now, os.path.basename(preds_path), s["races"], s["gate_pass"],
            "%.4f" % s["gate_rate"],
            "" if s["mean"] is None else "%.4f" % s["mean"],
            "" if s["p50"] is None else "%.4f" % s["p50"],
            "" if s["p90"] is None else "%.4f" % s["p90"],
            meta["version"] or "", meta["sig"] or "", meta["source"],
            meta["mtime"] or "", meta["size"] if meta["size"] is not None else "",
            warn,
        ])

    # 画面表示
    print("=== monitor --after-run (%s) ===" % now)
    print("  preds: %s" % preds_path)
    print("  レース数 %d  gate(p_axis>=%.2f)通過 %d (%.0f%%)" % (
        s["races"], GATE_THR, s["gate_pass"], 100 * s["gate_rate"]))
    if s["mean"] is not None:
        print("  軸p_axis分布: 平均%.3f  p50 %.3f  p90 %.3f  (max %.3f)" % (
            s["mean"], s["p50"], s["p90"], s["axis_vals"][-1]))
    print("  モデル: ver=%s src=%s" % (meta["version"] or "?", meta["source"]))
    print("          sig=%s" % (meta["sig"] or "(取得不可)"))
    print("          mtime=%s size=%s" % (meta["mtime"] or "?", meta["size"]))
    if recent:
        print("  直近%d実行のgate通過率平均: %.0f%%" % (len(recent), 100 * sum(recent) / len(recent)))
    if warn:
        print("  [!] %s" % warn)
    else:
        print("  ドリフト警告なし。")
    print("  → 履歴を %s に追記。" % manifest_path)
    return {"summary": s, "meta": meta, "warn": warn, "recent": recent}


# ----------------------------------------------------------------------------
# --weekly: 累積実測ROIとCUSUM乖離(F-04/F-20)。意見由来ベットは別集計
# ----------------------------------------------------------------------------
def _load_settle(settle_path):
    """settle_history.csv を時系列順(=ファイル順)で読み、(ts,投下,払戻) のリストを返す。"""
    if not os.path.exists(settle_path):
        return []
    try:
        rows = list(csv.DictReader(open(settle_path, encoding="utf-8-sig")))
    except Exception:
        return []
    out = []
    for r in rows:
        s = _to_int(r.get("投下"))
        p = _to_int(r.get("払戻"))
        if s is None or p is None:
            continue
        out.append({"ts": (r.get("実行日時") or "").strip(), "stake": s, "payout": p})
    return out


def cusum_series(records, expect_frac, bankroll):
    """records=[{stake,payout}] を時系列に、期待払戻=expect_frac*stake との乖離を CUSUM 化。
    反射式の下側CUSUM L_i = min(0, L_{i-1} + (payout-expect*stake)) を積み、最小値と停止判定を返す。
    停止閾値 h = STOP_REL * bankroll。返り値: {tot_stake,tot_payout,roi,cum_dev,min_cusum,threshold,stop}。"""
    tot_s = tot_p = 0
    cum_dev = 0.0     # 単純累積乖離(参考)
    lower = 0.0       # 反射式・下側CUSUM
    min_cusum = 0.0
    steps = []
    for rec in records:
        s, p = rec["stake"], rec["payout"]
        tot_s += s
        tot_p += p
        dev = p - expect_frac * s
        cum_dev += dev
        lower = min(0.0, lower + dev)
        if lower < min_cusum:
            min_cusum = lower
        steps.append({"ts": rec.get("ts", ""), "stake": s, "payout": p,
                      "dev": dev, "cum_dev": cum_dev, "cusum": lower})
    threshold = -STOP_REL * bankroll
    return {
        "n": len(records),
        "tot_stake": tot_s,
        "tot_payout": tot_p,
        "roi": (100.0 * tot_p / tot_s) if tot_s else None,
        "cum_dev": cum_dev,
        "min_cusum": min_cusum,
        "cur_cusum": lower,
        "threshold": threshold,
        "stop": (min_cusum <= threshold),
        "steps": steps,
    }


def _load_opinion_keys(opinions_path):
    """opinions.csv から (race_id, 馬番int) 集合を返す(declared_p 欠損行は無効)。存在しなければ空集合。"""
    keys = set()
    if not os.path.exists(opinions_path):
        return keys
    try:
        rows = list(csv.DictReader(open(opinions_path, encoding="utf-8-sig")))
    except Exception:
        return keys
    for r in rows:
        rid = (r.get("race_id") or "").strip()
        ban = _to_int(r.get("馬番"))
        dp = _to_float(r.get("declared_p"))
        if len(rid) == 12 and rid.isdigit() and ban is not None and dp is not None:
            keys.add((rid, ban))
    return keys


def _pick_col(fieldnames, candidates):
    for c in candidates:
        if c in fieldnames:
            return c
    return None


def opinion_roi(opinions_path, betlog_path):
    """bet_log.csv の (race_id,馬番) が opinions.csv と一致し 実払戻列が埋まった行=意見由来の清算済ベット。
    その分だけ stake/payout/ROI を分離集計。旧形式(race_id/実払戻列なし)は available=False+理由。"""
    info = {"available": False, "reason": "", "matched": 0, "settled": 0,
            "stake": 0, "payout": 0, "roi": None}
    keys = _load_opinion_keys(opinions_path)
    if not keys:
        info["reason"] = "opinions.csvが無い/空=意見由来ベットなし"
        return info
    if not os.path.exists(betlog_path):
        info["reason"] = "bet_logが無い"
        return info
    try:
        rows = list(csv.DictReader(open(betlog_path, encoding="utf-8-sig")))
    except Exception as e:
        info["reason"] = "bet_log読取失敗: %s" % e
        return info
    if not rows:
        info["reason"] = "bet_logが空"
        return info
    fn = list(rows[0].keys())
    rid_col = _pick_col(fn, ["race_id"])
    ban_col = _pick_col(fn, ["馬番"])
    stake_col = _pick_col(fn, ["stake", "金額", "投下", "掛金"])
    pay_col = _pick_col(fn, ["実払戻", "払戻", "return", "payout"])
    if rid_col is None or ban_col is None:
        info["reason"] = "bet_logにrace_id/馬番列なし(旧形式)=意見突合不可"
        return info
    tot_s = tot_p = 0
    for r in rows:
        rid = (r.get(rid_col) or "").strip()
        ban = _to_int(r.get(ban_col))
        if ban is None or (rid, ban) not in keys:
            continue
        info["matched"] += 1
        s = _to_int(r.get(stake_col)) if stake_col else None
        p = _to_float(r.get(pay_col)) if pay_col else None
        if s is None or p is None:     # 実払戻未記入=未清算はROIから除外
            continue
        info["settled"] += 1
        tot_s += s
        tot_p += p
    if info["settled"] == 0:
        info["reason"] = "意見由来の清算済ベットなし(matched=%d)" % info["matched"]
        return info
    info["available"] = True
    info["stake"] = tot_s
    info["payout"] = tot_p
    info["roi"] = (100.0 * tot_p / tot_s) if tot_s else None
    return info


def ipat_realized_roi(ipat_bets_path=DEFAULT_IPAT_BETS):
    """★実購入台帳 ipat_bets.csv(即PAT投票内容照会の取込・--settle済)から、
    清算済(的中列が0/1で埋まった)行のみで stake/payout/ROI を集計=【本番の実測ROIの主源】。
    列: race_id,場,R,式別,買い目,金額,確定着順,実払戻,的中。無い/未清算は available=False+理由。"""
    info = {"available": False, "reason": "", "rows": 0, "settled": 0, "hit": 0,
            "stake": 0, "payout": 0, "roi": None, "per_shiki": {}}
    if not os.path.exists(ipat_bets_path):
        info["reason"] = "ipat_bets.csvが無い(ipat_history.py --commit/--settle 未実行)"
        return info
    try:
        rows = list(csv.DictReader(open(ipat_bets_path, encoding="utf-8-sig")))
    except Exception as e:
        info["reason"] = "ipat_bets読取失敗: %s" % e
        return info
    info["rows"] = len(rows)
    for r in rows:
        atari = (r.get("的中") or "").strip()
        if atari == "":                         # 未清算(--settle前)は集計から除外
            continue
        s = _to_int(r.get("金額"))
        p = _to_int(r.get("実払戻"))
        if s is None or p is None:
            continue
        info["settled"] += 1
        info["hit"] += 1 if atari == "1" else 0
        info["stake"] += s
        info["payout"] += p
        sk = (r.get("式別") or "?").strip() or "?"
        ps = info["per_shiki"].setdefault(sk, {"n": 0, "hit": 0, "stake": 0, "payout": 0})
        ps["n"] += 1
        ps["hit"] += 1 if atari == "1" else 0
        ps["stake"] += s
        ps["payout"] += p
    if info["settled"] == 0:
        info["reason"] = "清算済の実購入なし(rows=%d)。ipat_history.py --settle 実行後に集計されます。" % info["rows"]
        return info
    info["available"] = True
    info["roi"] = (100.0 * info["payout"] / info["stake"]) if info["stake"] else None
    return info


def _median(vals):
    """昇順不問の数値リスト→中央値。空なら None。"""
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def ipat_purchase_odds_haircut(ipat_bets_path=DEFAULT_IPAT_BETS):
    """★F-05実測ヘアカット: ipat_bets.csv の「購入時点オッズ vs 確定オッズ」の乖離を集計する。
    確定オッズ = 実払戻/金額(=parimutuelの最終払戻倍率)。的中(的中=1・実払戻>0)でのみ定義できる
    ため対象は的中行に限る(不的中は複勝オッズ未定義)。購入時オッズ(purchase_odds が突合済):
      単勝=購入時単勝オッズ / 複勝=(下限+上限)/2 / ワイド=購入時ワイドオッズ。
    乖離 dev = 確定 − 購入時、乖離率 = dev/購入時。『購入時が確定を上回った率(=板が楽観)』も出す。
    F-05=実払戻BTが確定(=楽観側)オッズを使うことのヘアカットを実測する1次統計。無記録は除外し件数報告。
    返り値: {available, reason, n, mean_dev, median_dev, mean_dev_pct, median_dev_pct,
             fav_rate(購入時>確定), unfav_rate(購入時<確定), even, excl_*, per_shiki, samples}。"""
    info = {"available": False, "reason": "", "n": 0,
            "mean_dev": None, "median_dev": None, "mean_dev_pct": None, "median_dev_pct": None,
            "fav_rate": None, "unfav_rate": None, "even": 0,
            "excl_unsettled": 0, "excl_not_hit": 0, "excl_no_odds": 0, "excl_unsupported": 0,
            "per_shiki": {}, "samples": []}
    if not os.path.exists(ipat_bets_path):
        info["reason"] = "ipat_bets.csvが無い(ipat_history.py --commit/--match-odds 未実行)"
        return info
    try:
        rows = list(csv.DictReader(open(ipat_bets_path, encoding="utf-8-sig")))
    except Exception as e:
        info["reason"] = "ipat_bets読取失敗: %s" % e
        return info
    devs = []
    dev_pcts = []
    fav = unfav = even = 0
    for r in rows:
        atari = (r.get("的中") or "").strip()
        if atari == "":                              # 未清算(--settle前)は対象外
            info["excl_unsettled"] += 1
            continue
        stake = _to_int(r.get("金額"))
        payout = _to_int(r.get("実払戻"))
        if atari != "1" or not payout or not stake:  # 非的中=確定オッズ(実払戻/金額)を定義できない
            info["excl_not_hit"] += 1
            continue
        shiki = (r.get("式別") or "").strip()
        if shiki == "単勝":
            p = _to_float(r.get("購入時単勝オッズ"))
        elif shiki == "複勝":
            lo = _to_float(r.get("購入時複勝下限"))
            hi = _to_float(r.get("購入時複勝上限"))
            p = None if (lo is None and hi is None) else ((lo or hi) + (hi or lo)) / 2.0
        elif shiki == "ワイド":
            p = _to_float(r.get("購入時ワイドオッズ"))
        else:                                        # 馬連/馬単/三連複/三連単=購入時オッズ専用列なし
            info["excl_unsupported"] += 1
            continue
        if p is None or p <= 0:                      # 購入時オッズ未記録(no_snapshot 等)
            info["excl_no_odds"] += 1
            continue
        f = payout / float(stake)                    # 確定オッズ(実払戻倍率)
        dev = f - p
        dev_pct = 100.0 * dev / p
        devs.append(dev)
        dev_pcts.append(dev_pct)
        if p > f:
            fav += 1                                 # 購入時が確定より高い=板が楽観だった
        elif p < f:
            unfav += 1
        else:
            even += 1
        ps = info["per_shiki"].setdefault(shiki, {"n": 0, "fav": 0, "unfav": 0})
        ps["n"] += 1
        ps["fav"] += 1 if p > f else 0
        ps["unfav"] += 1 if p < f else 0
        info["samples"].append({"race_id": (r.get("race_id") or "").strip(), "式別": shiki,
                                "買い目": (r.get("買い目") or "").strip(),
                                "purchase": p, "final": f, "dev": dev, "dev_pct": dev_pct})
    n = len(devs)
    info["n"] = n
    if n == 0:
        info["reason"] = ("的中×購入時オッズ記録済の実購入なし"
                          "(未清算 %d / 非的中 %d / 購入時オッズ未記録 %d / 対象外券種 %d)" % (
                              info["excl_unsettled"], info["excl_not_hit"],
                              info["excl_no_odds"], info["excl_unsupported"]))
        return info
    info["available"] = True
    info["mean_dev"] = sum(devs) / n
    info["median_dev"] = _median(devs)
    info["mean_dev_pct"] = sum(dev_pcts) / n
    info["median_dev_pct"] = _median(dev_pcts)
    info["even"] = even
    info["fav_rate"] = 100.0 * fav / n
    info["unfav_rate"] = 100.0 * unfav / n
    return info


def cmd_weekly(settle_path=DEFAULT_SETTLE, betlog_path=DEFAULT_BETLOG,
               opinions_path=DEFAULT_OPINIONS, expect=DEFAULT_EXPECT,
               bankroll=DEFAULT_BANKROLL,
               ipat_bets_path=DEFAULT_IPAT_BETS, ipat_settle_path=DEFAULT_IPAT_SETTLE):
    """週次(--settle後)。【主=実購入(ipat_bets/ipat_settle_history)】の累積実測ROIと CUSUM 乖離を算出。
    停止閾値(資金の-20%相当)超で『停止検討』(F-04/F-20)。CUSUMは実購入系列を主に使い、
    実購入清算がまだ無い時のみ従来の前向き台帳(settle_history)へフォールバック。
    前向き台帳(bet_log/settle_history)と意見由来ベットは【併記】。"""
    expect_frac = expect / 100.0
    ip = ipat_realized_roi(ipat_bets_path)               # 主: 実購入の実測ROI
    hc = ipat_purchase_odds_haircut(ipat_bets_path)      # F-05: 購入時 vs 確定オッズの実測乖離
    ipat_series = _load_settle(ipat_settle_path)         # 主: 実購入清算の履歴(CUSUM系列)
    legacy = _load_settle(settle_path)                   # 併記: 前向き台帳の清算履歴
    op = opinion_roi(opinions_path, betlog_path)

    # CUSUMは実購入系列を主に。実購入清算がまだ無ければ従来settle_historyにフォールバック。
    if ipat_series:
        cs = cusum_series(ipat_series, expect_frac, bankroll)
        cusum_src = "実購入 %s (%d回分)" % (ipat_settle_path, cs["n"])
        is_ipat_cusum = True
    else:
        cs = cusum_series(legacy, expect_frac, bankroll)
        cusum_src = "前向き台帳 %s (%d回分)※実購入清算が未取込のため暫定" % (settle_path, cs["n"])
        is_ipat_cusum = False

    print("=== monitor --weekly (%s) ===" % datetime.now().isoformat(timespec="seconds"))
    # --- 主: 実購入(即PAT取込)の実測ROI ---
    print("  【主】実購入(即PAT投票内容照会の取込): %s" % ipat_bets_path)
    if ip["available"]:
        print("    清算済 %d点(的中 %d)  投下 %d円 → 払戻 %d円  実測ROI %.1f%% (期待 %.1f%%)" % (
            ip["settled"], ip["hit"], ip["stake"], ip["payout"], ip["roi"], expect))
        for sk, ps in sorted(ip["per_shiki"].items()):
            sroi = 100.0 * ps["payout"] / ps["stake"] if ps["stake"] else 0.0
            print("      [%s] %d点 的中%d 投下%d→払戻%d ROI %.1f%%" % (
                sk, ps["n"], ps["hit"], ps["stake"], ps["payout"], sroi))
    else:
        print("    %s" % ip["reason"])

    # --- F-05: 購入時点オッズ vs 確定オッズ の実測乖離(ヘアカット) ---
    print("  【F-05】購入時点オッズ vs 確定オッズ(=実払戻/金額)の乖離: %s" % ipat_bets_path)
    if hc["available"]:
        print("    対象(的中×購入時オッズ記録) %d点  平均乖離 %+.2f倍 (中央値 %+.2f倍)"
              " / 平均乖離率 %+.1f%% (中央値 %+.1f%%)" % (
                  hc["n"], hc["mean_dev"], hc["median_dev"],
                  hc["mean_dev_pct"], hc["median_dev_pct"]))
        print("    購入時が確定を上回った(板が楽観=実現ヘアカット) %.0f%% / 下回った %.0f%% / 同値 %d点" % (
            hc["fav_rate"], hc["unfav_rate"], hc["even"]))
        for sk, ps in sorted(hc["per_shiki"].items()):
            print("      [%s] %d点 (板楽観 %d / 板保守 %d)" % (sk, ps["n"], ps["fav"], ps["unfav"]))
        print("    除外: 未清算 %d / 非的中(確定オッズ未定義) %d / 購入時オッズ未記録 %d / 対象外券種 %d" % (
            hc["excl_unsettled"], hc["excl_not_hit"], hc["excl_no_odds"], hc["excl_unsupported"]))
    else:
        print("    %s" % hc["reason"])

    # --- CUSUM(主=実購入系列。無ければ前向き台帳にフォールバック) ---
    print("  CUSUM系列: %s" % cusum_src)
    if cs["n"] == 0:
        print("    清算履歴が空/未検出=CUSUM集計不可。ipat_history.py --settle(または jv_card --settle)後に再度どうぞ。")
    else:
        print("    累積: 投下 %d円 → 払戻 %d円  実測ROI %.1f%% (期待 %.1f%%)%s" % (
            cs["tot_stake"], cs["tot_payout"], cs["roi"], expect,
            "" if is_ipat_cusum else "  ※前向き台帳ベース"))
        print("    CUSUM(期待払戻=期待%.1f%%×投下 との乖離累積):" % expect)
        print("      単純累積乖離 %+.0f円 / 反射式下側CUSUM 現在 %+.0f円・最小 %+.0f円" % (
            cs["cum_dev"], cs["cur_cusum"], cs["min_cusum"]))
        print("      停止閾値 %.0f円 (=資金%d円の-%.0f%%)" % (
            cs["threshold"], bankroll, 100 * STOP_REL))
        if cs["stop"]:
            print("  [!!] 停止検討: CUSUMが停止閾値を割りました(実測が期待を機械的判定で有意に下回る)。")
            print("       → 事前固定ルールに従い、賭けを一旦停止し要因点検を推奨(F-04/F-20)。")
        else:
            print("    停止シグナルなし(閾値内)。運用継続。")

    # --- 併記: 前向き台帳(bet_log→settle_history) ---
    print("  --- 併記: 前向き台帳(bet_log→jv_card --settle→settle_history) ---")
    if legacy:
        cl = cusum_series(legacy, expect_frac, bankroll)
        print("    履歴 %d回分  累積 投下 %d円 → 払戻 %d円  実測ROI %.1f%%" % (
            cl["n"], cl["tot_stake"], cl["tot_payout"], cl["roi"]))
    else:
        print("    settle_historyが空/未検出(前向き台帳の清算なし)。")

    # --- 併記: 意見由来ベット ---
    print("  --- 併記: 意見由来ベット(opinions.csv × bet_log 一致) ---")
    if op["available"]:
        print("    一致 %d行 / 清算済 %d行  投下 %d円 → 払戻 %d円  実測ROI %.1f%%" % (
            op["matched"], op["settled"], op["stake"], op["payout"], op["roi"]))
    else:
        print("    %s" % op["reason"])
    return {"cusum": cs, "cusum_is_ipat": is_ipat_cusum, "ipat": ip, "haircut": hc,
            "legacy": legacy, "opinion": op, "expect": expect, "bankroll": bankroll}


# ----------------------------------------------------------------------------
# --selftest: 合成データで全経路検証(実ファイル非接触)
# ----------------------------------------------------------------------------
def _selftest():
    import tempfile
    import shutil
    ok = True

    def check(name, cond):
        nonlocal ok
        print("  [%s] %s" % ("OK" if cond else "NG", name))
        if not cond:
            ok = False

    tmp = tempfile.mkdtemp(prefix="monitor_selftest_")
    try:
        # --- summarize_preds: 3レース max p_axis = 0.80/0.50/0.90 → gate通過2/3 ---
        preds = os.path.join(tmp, "preds.csv")
        with open(preds, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["日付", "場所", "R", "馬番", "p_himo", "p_axis", "複勝mid"])
            w.writerow(["20260628", "函館", "1", "1", "0.4", "0.80", "1.5"])
            w.writerow(["20260628", "函館", "1", "2", "0.3", "0.60", "2.0"])
            w.writerow(["20260628", "函館", "2", "1", "0.2", "0.50", "3.0"])
            w.writerow(["20260628", "函館", "3", "1", "0.5", "0.90", "1.2"])
            w.writerow(["20260628", "函館", "3", "2", "0.1", "0.20", "5.0"])
        s = summarize_preds(preds)
        check("preds: 3レース検出", s["races"] == 3)
        check("preds: gate通過2 (0.80,0.90)", s["gate_pass"] == 2)
        check("preds: gate通過率2/3", abs(s["gate_rate"] - 2.0 / 3) < 1e-9)
        check("preds: 軸p_axis平均=(0.8+0.5+0.9)/3", abs(s["mean"] - (0.8 + 0.5 + 0.9) / 3) < 1e-9)

        # 空predsは races=0
        empty = os.path.join(tmp, "empty.csv")
        with open(empty, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(["日付", "場所", "R", "馬番", "p_himo", "p_axis", "複勝mid"])
        check("空preds: races=0", summarize_preds(empty)["races"] == 0)

        # --- after-run + ドリフト: 過去3実行(低通過率0.10)→今回0.667で±50%超警告 ---
        mani = os.path.join(tmp, "run_manifest.csv")
        with open(mani, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(RUN_MANIFEST_HEADER)
            for _ in range(3):
                w.writerow(["2026-06-01T00:00:00", "x.csv", 10, 1, "0.1000",
                            "0.3", "0.3", "0.3", "v", "sig", "mtime+size", "", 0, ""])
        r = cmd_after_run(preds_path=preds, pkl_path=os.path.join(tmp, "nope.pkl"),
                          manifest_path=mani)
        check("after-run: ドリフト警告が出る(0.10→0.667)", r["warn"] != "")
        rows = list(csv.DictReader(open(mani, encoding="utf-8-sig")))
        check("after-run: manifestに1行追記(3→4)", len(rows) == 4)
        check("after-run: pkl無し→meta src=no_pkl", r["meta"]["source"] == "no_pkl")

        # ドリフトなしケース: 過去が今回と同水準
        mani2 = os.path.join(tmp, "run_manifest2.csv")
        with open(mani2, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(RUN_MANIFEST_HEADER)
            for _ in range(3):
                w.writerow(["2026-06-01T00:00:00", "x.csv", 3, 2, "0.6667",
                            "0.7", "0.7", "0.7", "v", "sig", "mtime+size", "", 0, ""])
        r2 = cmd_after_run(preds_path=preds, pkl_path=os.path.join(tmp, "nope.pkl"),
                           manifest_path=mani2)
        check("after-run: 同水準ならドリフト警告なし", r2["warn"] == "")

        # --- read_model_meta: 実pklがあれば sig を先頭から取得 ---
        if os.path.exists(DEFAULT_PKL):
            m = read_model_meta(DEFAULT_PKL)
            check("read_model_meta: 実pklからsig取得(pickle-sig)",
                  m["source"] == "pickle-sig" and m["sig"] is not None)

        # --- CUSUM: 期待93.8%。全て期待ちょうどなら乖離0 ---
        recs_even = [{"stake": 10000, "payout": 9380} for _ in range(5)]
        ce = cusum_series(recs_even, 0.938, 150000)
        check("cusum: 期待ちょうど→cum_dev≈0", abs(ce["cum_dev"]) < 1e-6)
        check("cusum: 期待ちょうど→停止なし", ce["stop"] is False)

        # 連敗(払戻0)→ CUSUM が閾値割れ→停止検討
        recs_lose = [{"stake": 10000, "payout": 0} for _ in range(5)]  # 乖離 -9380×5=-46900 < -30000
        cl = cusum_series(recs_lose, 0.938, 150000)
        check("cusum: 全敗→min_cusum<=閾値", cl["min_cusum"] <= cl["threshold"])
        check("cusum: 全敗→停止検討True", cl["stop"] is True)
        check("cusum: 全敗→実測ROI 0%", abs(cl["roi"]) < 1e-9)

        # 反射式リセット: 大勝後に小負けで停止しない
        recs_mix = [{"stake": 10000, "payout": 50000}, {"stake": 10000, "payout": 0}]
        cm = cusum_series(recs_mix, 0.938, 150000)
        check("cusum: 大勝→下側CUSUMは0に反射(停止なし)", cm["stop"] is False)

        # --- settle_history 読取 + weekly 経路 ---
        settle = os.path.join(tmp, "settle_history.csv")
        with open(settle, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["実行日時", "対象行数", "突合成功数", "的中数", "投下", "払戻", "ROI"])
            w.writerow(["2026-07-01T10:00:00", 5, 5, 2, 10000, 8000, "80.0"])
            w.writerow(["2026-07-02T10:00:00", 5, 5, 3, 10000, 12000, "120.0"])
        sr = _load_settle(settle)
        check("settle: 2行読取", len(sr) == 2)
        cs2 = cusum_series(sr, 0.938, 150000)
        check("settle: 累積ROI=(8000+12000)/20000=100%", abs(cs2["roi"] - 100.0) < 1e-9)

        # --- opinion_roi: 新形式bet_log(race_id/実払戻)で一致集計 ---
        op_csv = os.path.join(tmp, "opinions.csv")
        with open(op_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts", "race_id", "馬番", "馬名", "market_p", "declared_p", "note", "source"])
            w.writerow(["2026-07-01T09:00:00", "202606280101", "3", "テスト馬", "0.3", "0.6", "", "cli"])
        blog = os.path.join(tmp, "bet_log.csv")
        with open(blog, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "race_id", "馬番", "馬名", "stake", "確定着順", "実払戻"])
            w.writerow(["r1", "202606280101", "3", "テスト馬", "5000", "1", "8500"])   # 一致・清算済
            w.writerow(["r1", "202606280101", "7", "他馬", "5000", "5", "0"])            # 不一致
        op = opinion_roi(op_csv, blog)
        check("opinion: 一致1・清算1", op["available"] and op["matched"] == 1 and op["settled"] == 1)
        check("opinion: ROI=8500/5000=170%", abs(op["roi"] - 170.0) < 1e-9)

        # 旧形式bet_log(race_id列なし)→突合不可
        blog_old = os.path.join(tmp, "bet_log_old.csv")
        with open(blog_old, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "card", "cond", "馬番", "馬名", "stake", "result_chaku"])
            w.writerow(["r1", "c", "良", "3", "テスト馬", "5000", "1"])
        op_old = opinion_roi(op_csv, blog_old)
        check("opinion: 旧形式→available=False", op_old["available"] is False)

        # opinions無し→意見なし
        op_none = opinion_roi(os.path.join(tmp, "no_op.csv"), blog)
        check("opinion: opinions無し→available=False", op_none["available"] is False)

        # --- ipat_realized_roi: 実購入台帳(清算済/未清算混在)で主ROI集計 ---
        ipbets = os.path.join(tmp, "ipat_bets.csv")
        with open(ipbets, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts", "race_id", "場", "R", "式別", "買い目", "金額", "確定着順", "実払戻", "的中"])
            w.writerow(["t", "202607040511", "東京", "11", "複勝", "5", "500", "1", "750", "1"])   # 的中
            w.writerow(["t", "202607040511", "東京", "11", "単勝", "5", "200", "1", "0", "0"])      # 外れ
            w.writerow(["t", "202607040511", "東京", "11", "複勝", "9", "100", "8", "", ""])         # 未清算(除外)
        ipr = ipat_realized_roi(ipbets)
        check("ipat: 清算済2点/的中1", ipr["available"] and ipr["settled"] == 2 and ipr["hit"] == 1)
        check("ipat: 投下700→払戻750", ipr["stake"] == 700 and ipr["payout"] == 750)
        check("ipat: ROI=750/700", abs(ipr["roi"] - 750.0 / 700 * 100) < 1e-9)
        check("ipat: 式別内訳に複勝/単勝", set(ipr["per_shiki"]) == {"複勝", "単勝"})
        ipr_none = ipat_realized_roi(os.path.join(tmp, "no_ipat.csv"))
        check("ipat: ファイル無し→available=False", ipr_none["available"] is False)

        # --- ipat_purchase_odds_haircut(F-05): 購入時 vs 確定オッズの乖離集計 ---
        hcbets = os.path.join(tmp, "ipat_bets_odds.csv")
        hc_cols = ["ts", "race_id", "場", "R", "式別", "買い目", "金額", "受付時刻",
                   "確定着順", "実払戻", "的中", "購入時単勝オッズ", "購入時複勝下限",
                   "購入時複勝上限", "購入時ワイドオッズ", "オッズ突合ts", "オッズ突合方式"]
        with open(hcbets, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(hc_cols)
            # A: 複勝 的中 実払戻150/金額100→確定1.5, 購入時(1.1,1.3)→中点1.2 → dev+0.3(板保守=unfav)
            w.writerow(["t", "202607040511", "東京", "11", "複勝", "5", "100", "05:30",
                        "1", "150", "1", "", "1.1", "1.3", "", "2026-07-04T05:29:00", "at_or_before"])
            # B: 単勝 的中 実払戻460/金額100→確定4.6, 購入時5.0 → dev-0.4(板楽観=fav)
            w.writerow(["t", "202607040511", "東京", "11", "単勝", "5", "100", "05:30",
                        "1", "460", "1", "5.0", "", "", "", "2026-07-04T05:29:00", "at_or_before"])
            # C: 複勝 非的中(実払戻0)→確定オッズ未定義=除外(excl_not_hit)
            w.writerow(["t", "202607040511", "東京", "11", "複勝", "9", "100", "05:30",
                        "8", "0", "0", "", "2.2", "2.8", "", "2026-07-04T05:29:00", "at_or_before"])
            # D: 複勝 的中だが購入時オッズ未記録(no_snapshot)→除外(excl_no_odds)
            w.writerow(["t", "202607040512", "東京", "12", "複勝", "3", "100", "05:40",
                        "1", "180", "1", "", "", "", "", "", "no_snapshot"])
            # E: 三連複 的中だが専用列なし→除外(excl_unsupported)
            w.writerow(["t", "202607040512", "東京", "12", "三連複", "1=2=3", "100", "05:40",
                        "1=2=3", "3800", "1", "", "", "", "", "2026-07-04T05:39:00", "at_or_before"])
            # F: 複勝 未清算(的中空)→除外(excl_unsettled)
            w.writerow(["t", "202607040513", "東京", "1", "複勝", "4", "100", "05:00",
                        "", "", "", "", "1.5", "1.9", "", "2026-07-04T04:59:00", "at_or_before"])
        hc = ipat_purchase_odds_haircut(hcbets)
        check("haircut: 対象2点(複勝A・単勝B)", hc["available"] and hc["n"] == 2)
        check("haircut: 平均乖離=(+0.3-0.4)/2=-0.05", abs(hc["mean_dev"] - (-0.05)) < 1e-9)
        check("haircut: 板楽観(fav)率50%(単勝Bのみ)", abs(hc["fav_rate"] - 50.0) < 1e-9)
        check("haircut: 板保守(unfav)率50%(複勝Aのみ)", abs(hc["unfav_rate"] - 50.0) < 1e-9)
        check("haircut: 除外 未清算1/非的中1/未記録1/対象外1",
              hc["excl_unsettled"] == 1 and hc["excl_not_hit"] == 1
              and hc["excl_no_odds"] == 1 and hc["excl_unsupported"] == 1)
        check("haircut: 式別内訳に複勝/単勝", set(hc["per_shiki"]) == {"複勝", "単勝"})
        hc_none = ipat_purchase_odds_haircut(os.path.join(tmp, "no.csv"))
        check("haircut: ファイル無し→available=False", hc_none["available"] is False)
        check("_median: 偶数個は平均", _median([1, 3]) == 2 and _median([4]) == 4)

        # --- weekly: CUSUMは実購入系列(ipat_settle_history)を主に使う ---
        ipsettle = os.path.join(tmp, "ipat_settle_history.csv")
        with open(ipsettle, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["実行日時", "対象行数", "突合成功数", "的中数", "投下", "払戻", "ROI"])
            w.writerow(["2026-07-04T20:00:00", 2, 2, 1, 700, 750, "107.1"])
        wk = cmd_weekly(settle_path=settle, betlog_path=blog, opinions_path=op_csv,
                        ipat_bets_path=ipbets, ipat_settle_path=ipsettle)
        check("weekly: CUSUMは実購入系列を主に採用", wk["cusum_is_ipat"] is True)
        check("weekly: 主=実購入ROI available", wk["ipat"]["available"] is True)
        check("weekly: 実購入CUSUM 1回分", wk["cusum"]["n"] == 1)
        check("weekly: F-05 haircut を返す", "haircut" in wk)
        wk_hc = cmd_weekly(settle_path=settle, betlog_path=blog, opinions_path=op_csv,
                           ipat_bets_path=hcbets, ipat_settle_path=ipsettle)
        check("weekly: haircut付き台帳で乖離集計 available", wk_hc["haircut"]["available"] is True
              and wk_hc["haircut"]["n"] == 2)

        # 実購入清算が無い時は従来settle_historyへフォールバック
        wk2 = cmd_weekly(settle_path=settle, betlog_path=blog, opinions_path=op_csv,
                         ipat_bets_path=os.path.join(tmp, "no.csv"),
                         ipat_settle_path=os.path.join(tmp, "no_settle.csv"))
        check("weekly: 実購入清算なし→CUSUMは前向き台帳にフォールバック", wk2["cusum_is_ipat"] is False)

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("")
    print("selftest: %s" % ("全経路OK" if ok else "NG あり"))
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="運用モニタ(F-10 gateドリフト / F-04・F-20 停止ルール)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--after-run", action="store_true", help="②予想直後: gate通過率/p_axis分布/モデルメタを記録しドリフト警告")
    g.add_argument("--weekly", action="store_true", help="週次(--settle後): 累積実測ROIとCUSUM乖離→停止検討判定")
    g.add_argument("--selftest", action="store_true", help="合成データで全経路検証(実ファイル非接触)")
    ap.add_argument("--preds", default=DEFAULT_PREDS, help="_gui_preds.csv のパス(--after-run)")
    ap.add_argument("--pkl", default=DEFAULT_PKL, help="モデルpklのパス(--after-run)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help="run_manifest.csv のパス(--after-run)")
    ap.add_argument("--settle", default=DEFAULT_SETTLE, help="settle_history.csv のパス(--weekly・併記)")
    ap.add_argument("--betlog", default=DEFAULT_BETLOG, help="bet_log.csv のパス(--weekly)")
    ap.add_argument("--opinions", default=DEFAULT_OPINIONS, help="opinions.csv のパス(--weekly)")
    ap.add_argument("--ipat-bets", dest="ipat_bets", default=DEFAULT_IPAT_BETS,
                    help="実購入台帳 ipat_bets.csv のパス(--weekly・主ROI源)")
    ap.add_argument("--ipat-settle", dest="ipat_settle", default=DEFAULT_IPAT_SETTLE,
                    help="実購入清算履歴 ipat_settle_history.csv のパス(--weekly・CUSUM主系列)")
    ap.add_argument("--expect", type=float, default=DEFAULT_EXPECT, help="期待ROI(%%, 既定93.8=実払戻BT基準)")
    ap.add_argument("--bankroll", type=int, default=DEFAULT_BANKROLL, help="停止閾値の基準資金(既定150000)")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if args.after_run:
        cmd_after_run(preds_path=args.preds, pkl_path=args.pkl, manifest_path=args.manifest)
        return 0
    if args.weekly:
        cmd_weekly(settle_path=args.settle, betlog_path=args.betlog,
                   opinions_path=args.opinions, expect=args.expect, bankroll=args.bankroll,
                   ipat_bets_path=args.ipat_bets, ipat_settle_path=args.ipat_settle)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
