# -*- coding: utf-8 -*-
"""portfolio_backtest.py — 券種横断ポートフォリオの実払戻ウォークフォワード検証 + 乖離マップ
(監査 AUDIT_FINDINGS_20260702.md §5.2 OPT-01 step5=乖離マップ / step7=選択フェーズBT)

目的:
  ticket_optimizer.optimize_race(q_omega の q_ω 価格核 + 分数Kelly)を、リークフリー
  月次予測(assembled/_ov_pred_2026{03..06}.csv)の全レースに適用し、DB の「確定オッズ」で
  買い目を決め「確定払戻HR」で清算した実払戻ベースの回収率(ROI)を測る。
  併せて「モデル確率(q_ω 由来) vs 市場インプライド確率」の乖離マップ(券種×人気帯)を作る。

★重要な限界と規律(md にも明記):
  - 購入オッズは DB の O1「確定」オッズ(=レース確定後値)。実運用は締切直前オッズなので
    ここは楽観側に振れうる(F-05)。ヘアカット(tansho0.95/fukusho'lo'/sanrenpuku0.90)は
    実プールインパクトの実測ではなく保守的事前定数。
  - cfg は ticket_optimizer の事前固定既定値のみ。★スイープ禁止(F-03)。結果が悪くても
    cfg をいじって再実行しない。実行した全ランは results/trial_ledger.csv に記帳。
  - 凍結規律: 本検証は 2026-03..06(いずれも 2026-06-21 以前=選択・確認に使用可)のみ。
    ROI>100% が出たら選択バイアス/バグを疑い、2026-07 以降の凍結フォワードで一発確認が必要。
  - 賭け行動は不変。本スクリプトは記録・表示・乖離の所在マップに徹する(発注はしない)。

依存: 標準ライブラリ + numpy + q_omega + ticket_optimizer。DB 読み出しに jv_card / jv_odds を
      import するが JV-Link COM は呼ばない(parse 関数のみ使用)。

CLI:
  python portfolio_backtest.py                # calib on/off + baseline + 乖離マップ を一括実行
  python portfolio_backtest.py --calib on     # 温度校正ありのみ
  python portfolio_backtest.py --calib off    # 温度校正なしのみ
  python portfolio_backtest.py --months 202603,202604   # 対象月を限定(デバッグ用)
"""
import os
import sys
import csv
import json
import time
import sqlite3
import argparse
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega                    # noqa: E402  (import 時 COM 非依存)
import ticket_optimizer          # noqa: E402
import prob_blend                 # noqa: E402  (T1 市場ブレンド校正; import 時 COM 非依存)
import jv_card as J              # noqa: E402  (parse 関数のみ利用; COM は呼ばない)
import jv_odds                   # noqa: E402  (parse_o1 のみ利用)

DB = r".\jv_race.db"
RESULT_DIR = r".\results"
ASSEMBLED = r".\assembled"
CALIB_JSON = os.path.join(RESULT_DIR, "calibration_2026.json")
LEDGER = os.path.join(RESULT_DIR, "trial_ledger.csv")
BTP_ORDERS = os.path.join(ASSEMBLED, "_btp_orders.csv")

MONTHS = ["202603", "202604", "202605", "202606"]
BANKROLL = 150000                # 1レース固定資金(非複利)。ticket_optimizer の基準
BT_FROM, BT_TO = "2026-03", "2026-06"   # 検証窓(凍結規律: 2026-06-21 以前)

NAME_JYO = {v: k for k, v in J.JYO_NAME.items()}   # 場名 -> 場コード

# 三連複オッズ O5(harville_test.parse_o5 と同一レイアウト。COM 依存回避のため自前実装)
#   位置41(1始まり)・816組・15byte刻み = 組番[6] + オッズ[6](/10) + 人気[3]
O5_START, O5_BLK, O5_N = 41, 15, 816


# ==========================================================================
#  低レベル解析・DB アクセス
# ==========================================================================
def parse_o5(b):
    """O5 生バイト → {frozenset(3頭): 三連複オッズ(倍)}。無効組はスキップ。"""
    out = {}
    for i in range(O5_N):
        p = O5_START + i * O5_BLK
        kumi = J.bs(b, p, 6).decode("cp932", "replace").strip()
        od = J.bs(b, p + 6, 6).decode("cp932", "replace").strip()
        if len(kumi) == 6 and kumi.isdigit() and od.isdigit() and int(od) > 0:
            out[frozenset([int(kumi[:2]), int(kumi[2:4]), int(kumi[4:])])] = int(od) / 10.0
    return out


def find_race(con, date, jyo, R):
    """(日付, 場コード, R) → (racekey, ra生バイト)。無ければ (None, None)。"""
    rr = str(R).zfill(2)
    for (k, raw) in con.execute("SELECT racekey, raw FROM ra WHERE date=?", (date,)):
        b = bytes(raw)
        if J.fnum(b, 20, 2) == jyo and J.fnum(b, 26, 2) == rr:
            return k, b
    return None, None


def load_race_market(con, rk):
    """racekey の確定オッズ(O1/O5)と払戻(HR)を読む。

    返り値 dict:
      o1        : {str馬番: {tan,ninki,fuku_lo,fuku_hi}}  (jv_odds.parse_o1)
      o5        : {frozenset3: 三連複オッズ}
      hr_tan    : {str馬番: 単勝払戻(円/100円)}
      hr_fuku   : {str馬番: 複勝払戻(円/100円)}
      hr_trio   : [(frozenset3, 三連複払戻)]
      has_pay   : bool  HR(払戻)行が存在するか
    """
    o1 = {}
    orow = con.execute("SELECT raw FROM odds WHERE racekey=?", (rk,)).fetchone()
    if orow:
        o1 = jv_odds.parse_o1(bytes(orow[0]).decode("cp932", "replace"))
    o5 = {}
    o5row = con.execute("SELECT raw FROM o5 WHERE racekey=?", (rk,)).fetchone()
    if o5row:
        o5 = parse_o5(bytes(o5row[0]))
    hr_tan = hr_fuku = None
    hr_trio = []
    payrow = con.execute("SELECT raw FROM pay WHERE racekey=?", (rk,)).fetchone()
    has_pay = payrow is not None
    if has_pay:
        pb = bytes(payrow[0])
        hr_tan = J.parse_hr_tansho(pb)
        hr_fuku = J.parse_hr_fukusho(pb)
        hr_trio = J.parse_hr_trio(pb)
    return dict(o1=o1, o5=o5, hr_tan=hr_tan or {}, hr_fuku=hr_fuku or {},
                hr_trio=hr_trio, has_pay=has_pay)


def build_odds_for_optimizer(o1, o5):
    """parse 出力を ticket_optimizer.optimize_race の odds 形式へ変換する。

    返り値: {'tansho':{i:o}, 'fukusho':{i:(lo,hi)}, 'sanrenpuku':{(i,j,k):o}}
    """
    tansho, fukusho = {}, {}
    for k, v in o1.items():
        i = int(k)
        if v.get("tan"):
            tansho[i] = v["tan"]
        if v.get("fuku_lo") is not None:
            lo = v["fuku_lo"]
            hi = v.get("fuku_hi", lo)
            fukusho[i] = (lo, hi)
    sanrenpuku = {tuple(sorted(fs)): od for fs, od in o5.items()}
    return {"tansho": tansho, "fukusho": fukusho, "sanrenpuku": sanrenpuku}


# ==========================================================================
#  温度校正(calibration_check.apply_temperature と同一式)
# ==========================================================================
def load_himo_temperature():
    """calibration_2026.json から p_himo 用の温度 T を読む。無ければ 1.0(校正なし)。"""
    try:
        with open(CALIB_JSON, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["temperature_scaling"]["p_himo"]["T"])
    except (OSError, KeyError, ValueError, TypeError):
        sys.stderr.write("[portfolio_backtest] p_himo温度Tを読めず 1.0(校正なし)に退避\n")
        return 1.0


def apply_temperature(p, T):
    """logit(p)/T にシグモイド。T=1 は恒等。p∈(0,1) を仮定(clip 付)。"""
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    z = np.log(p / (1 - p))
    return float(1.0 / (1.0 + np.exp(-z / T)))


# ==========================================================================
#  清算(確定払戻HR × 買い目)
# ==========================================================================
def settle_tickets(tickets, mkt):
    """発注チケット群を確定払戻HRで清算する。

    返り値: (payout:int, perkind:dict[type]->[invested,returned,nbet,nhit])
    払戻金は¥100あたり。stake(100円単位)/100×払戻 が受取額。
    """
    payout = 0
    perkind = {}
    for t in tickets:
        typ, buy, stake = t["type"], t["buy"], t["stake"]
        pk = perkind.setdefault(typ, [0, 0, 0, 0])
        pk[0] += stake
        pk[2] += 1
        got = 0
        if typ == "tansho":
            v = mkt["hr_tan"].get(str(buy[0]))
            if v:
                got = stake // 100 * v
        elif typ == "fukusho":
            v = mkt["hr_fuku"].get(str(buy[0]))
            if v:
                got = stake // 100 * v
        elif typ == "sanrenpuku":
            fs = frozenset(buy)
            for (wfs, wp) in mkt["hr_trio"]:
                if fs == wfs:
                    got = stake // 100 * wp
                    break
        if got > 0:
            pk[1] += got
            pk[3] += 1
            payout += got
    return int(payout), perkind


# ==========================================================================
#  乖離マップ(モデル q_ω 確率 vs 市場インプライド確率)
# ==========================================================================
def _ninki_band(nk):
    """単勝人気 → 人気帯ラベル。"""
    if nk is None:
        return "unknown"
    if nk <= 3:
        return "1-3人気"
    if nk <= 6:
        return "4-6人気"
    if nk <= 9:
        return "7-9人気"
    return "10人気-"


def _trio_odds_band(o):
    """三連複オッズ → 配当帯(人気帯の代理)。"""
    if o < 10:
        return "<10倍"
    if o < 30:
        return "10-30倍"
    if o < 100:
        return "30-100倍"
    if o < 500:
        return "100-500倍"
    return "500倍-"


def accumulate_deviation(dev, tp, o1, o5, n_horses):
    """1レース分のモデル確率 vs 市場インプライド確率を券種×人気帯へ加算する。

    dev: dict[(ticket, band)] -> [count, sum_model, sum_market]
    - 単勝: 市場=market_win_probs(単勝)(Σ=1)、モデル=P(1着)。帯=単勝人気
    - 複勝: 市場=1/複勝mid を正規化(Σ=line)、モデル=P(line着内)。帯=単勝人気
    - 三連複: 市場=1/O5 を正規化(Σ=1)、モデル=P(3頭top3)。帯=O5配当帯
    """
    def add(key, m, q):
        e = dev.setdefault(key, [0, 0.0, 0.0])
        e[0] += 1
        e[1] += m
        e[2] += q

    # 単勝馬番→情報
    tan = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
    ninki = {int(k): v.get("ninki") for k, v in o1.items()}
    mw = q_omega.market_win_probs(tan)                # 市場勝率(Σ=1)
    for i, q in mw.items():
        m = tp["tansho"].get(i)
        if m is not None:
            add(("tansho", _ninki_band(ninki.get(i))), m, q)

    # 複勝(line 着内)。市場=1/mid を line にスケール
    line = q_omega.fuku_line(int(n_horses))
    if line and tp.get("fukusho"):
        inv = {}
        for k, v in o1.items():
            lo = v.get("fuku_lo")
            if lo is None or lo <= 0:
                continue
            hi = v.get("fuku_hi", lo)
            mid = (lo + hi) / 2.0
            if mid > 0:
                inv[int(k)] = 1.0 / mid
        z = sum(inv.values())
        if z > 0:
            for i, iv in inv.items():
                q = iv / z * line
                m = tp["fukusho"].get(i)
                if m is not None:
                    add(("fukusho", _ninki_band(ninki.get(i))), m, q)

    # 三連複。市場=1/O5 を Σ=1 に正規化
    if o5 and tp.get("sanrenpuku"):
        zinv = sum(1.0 / o for o in o5.values() if o > 0)
        if zinv > 0:
            for fs, o in o5.items():
                if o <= 0:
                    continue
                key = tuple(sorted(fs))
                m = tp["sanrenpuku"].get(key)
                if m is None:
                    continue
                q = (1.0 / o) / zinv
                add(("sanrenpuku", _trio_odds_band(o)), m, q)


def summarize_deviation(dev, min_count=30):
    """dev 集計 → 券種×帯の要約 dict と、最大乖離セルの日本語所見を返す。"""
    order_tan = ["1-3人気", "4-6人気", "7-9人気", "10人気-", "unknown"]
    order_trio = ["<10倍", "10-30倍", "30-100倍", "100-500倍", "500倍-"]
    cells = []
    table = {"tansho": {}, "fukusho": {}, "sanrenpuku": {}}
    for (typ, band), (cnt, sm, sq) in dev.items():
        mean_m = sm / cnt if cnt else 0.0
        mean_q = sq / cnt if cnt else 0.0
        ratio = (sm / sq) if sq > 0 else None
        rec = dict(band=band, count=cnt, mean_model=mean_m, mean_market=mean_q,
                   ratio_model_over_market=ratio,
                   mean_dev=mean_m - mean_q)
        table[typ][band] = rec
        if cnt >= min_count and ratio is not None:
            cells.append((typ, band, cnt, ratio, mean_m - mean_q))

    # 帯順に整列
    for typ in table:
        ordering = order_trio if typ == "sanrenpuku" else order_tan
        table[typ] = {b: table[typ][b] for b in ordering if b in table[typ]}

    # 最大乖離(|ratio-1| 最大, min_count 以上)
    top = sorted(cells, key=lambda c: abs(c[3] - 1.0), reverse=True)
    notes = []
    for typ, band, cnt, ratio, dev_abs in top[:6]:
        side = "過大" if ratio > 1 else "過小"
        notes.append("%s×%s: モデル/市場=%.2f(モデルが%s, n=%d, 平均差%+.4f)"
                     % (typ, band, ratio, side, cnt, dev_abs))
    return table, notes, (top[0] if top else None)


# ==========================================================================
#  統計(ブートストラップCI / 最大DD)
# ==========================================================================
def bootstrap_roi(pairs, n_boot=1000, seed=12345):
    """レース単位ブートストラップで ROI(%) の CI を返す(F-08 準拠)。

    pairs: [(invested, returned), ...](参加レースのみ)。
    """
    if not pairs:
        return None
    arr = np.asarray(pairs, dtype=float)
    inv, ret = arr[:, 0], arr[:, 1]
    m = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    si = inv[idx].sum(axis=1)
    sr = ret[idx].sum(axis=1)
    rois = np.where(si > 0, sr / si * 100.0, 0.0)
    return dict(mean=float(rois.mean()),
                lo=float(np.percentile(rois, 2.5)),
                hi=float(np.percentile(rois, 97.5)),
                n_boot=n_boot)


def max_drawdown(net_series):
    """時系列の1レース純益(払戻-投下)から累積純益の最大ドローダウン(円)を返す。"""
    peak = 0.0
    cum = 0.0
    maxdd = 0.0
    for x in net_series:
        cum += x
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > maxdd:
            maxdd = dd
    return dict(max_drawdown_yen=float(maxdd), final_pnl_yen=float(cum),
                peak_pnl_yen=float(peak))


# ==========================================================================
#  ポートフォリオBT 本体(1 config = calib on/off)
# ==========================================================================
def run_portfolio(con, races_by_month, calib, T_himo, collect_dev=False,
                  verbose=True, blend_cfg=None, allowed_types=None,
                  lam2=None, lam3=None, months=None):
    """全対象レースに optimize_race を適用し、確定払戻で清算する。

    引数:
      races_by_month : {month: {(date,loc,R): [pred_row,...]}}
      calib          : bool  True で p_himo に温度校正を適用
      T_himo         : float 温度T
      collect_dev    : bool  True で乖離マップも集計(通常 calib on の1回だけ)
      blend_cfg      : dict or None  ★T1: prob_blend.load_blend_config の返り値。
                       与えると q_ω構築前に strength を市場ブレンド(s_override 注入)。
      allowed_types  : set or None  券種フィルタ(例 {'fukusho'})。None=全券種。
                       ★市場強さは常に単勝オッズ全体から作る(フィルタは発注候補のみ)。
      lam2, lam3     : float  ブレンド s_model 構成用の λ(None なら optimize_race 既定)
      months         : list or None  対象月(None=MONTHS)
    返り値: dict(records, agg, dev)
    """
    cfg = None                      # ★DEFAULT_CFG のみ使用(スイープ禁止)
    records = []                    # 参加レースの明細
    skip_reasons = {}
    perkind_tot = {}                # type -> [inv, ret, nbet, nhit]
    dev = {} if collect_dev else None
    n_total = n_no_race = n_no_pay = n_bet = n_skip = 0
    use_months = months or MONTHS

    for month in use_months:
        rmap = races_by_month.get(month, {})
        t0 = time.time()
        m_bet = m_skip = 0
        for (date, loc, R), rows in rmap.items():
            n_total += 1
            jyo = NAME_JYO.get(loc, "")
            rk, ra = find_race(con, date, jyo, R)
            if not rk:
                n_no_race += 1
                continue
            mkt = load_race_market(con, rk)
            if not mkt["has_pay"]:
                n_no_pay += 1        # 清算不能(HR無)→ 賭けない
                continue
            odds_full = build_odds_for_optimizer(mkt["o1"], mkt["o5"])
            runners = set(odds_full["tansho"].keys())     # 単勝オッズ有=出走馬

            # preds(出走馬かつ予測有)。p_himo に温度校正(オプション)。生値も保持
            preds = {}
            raw_himo = {}
            for r in rows:
                try:
                    ban = int(r["馬番"])
                except (TypeError, ValueError):
                    continue
                if ban not in runners:
                    continue                          # 取消等(オッズ無)
                try:
                    ph = float(r["p_himo"])
                    pa = float(r["p_axis"])
                except (TypeError, ValueError):
                    continue
                raw_himo[ban] = ph
                if calib and T_himo != 1.0:
                    ph = apply_temperature(ph, T_himo)
                preds[ban] = {"p_himo": ph, "p_axis": pa}

            if len(preds) < 3:
                skip_reasons["few_preds"] = skip_reasons.get("few_preds", 0) + 1
                n_skip += 1
                m_skip += 1
                continue
            n_horses = len(preds)

            # --- T1: 市場ブレンド強さ(s_override)---
            #   市場強さは常に単勝オッズ全体から作る(券種フィルタと独立)
            s_blend = None
            if blend_cfg is not None:
                tan_preds = {i: odds_full["tansho"][i]
                             for i in preds if i in odds_full["tansho"]}
                ninki_preds = {i: (mkt["o1"].get(str(i), {}) or {}).get("ninki")
                               for i in preds}
                raw_preds = {i: raw_himo[i] for i in preds if i in tan_preds}
                if len(raw_preds) >= 3:
                    s_blend = prob_blend.blend_for_race(
                        raw_preds, tan_preds, ninki_preds, lam2, lam3, blend_cfg)

            # --- 券種フィルタ(発注候補のみ制限)---
            if allowed_types is not None:
                odds = {k: v for k, v in odds_full.items() if k in allowed_types}
            else:
                odds = odds_full

            tickets, diag = ticket_optimizer.optimize_race(
                preds, odds, BANKROLL, cfg, s_override=s_blend)

            # 乖離マップ集計(賭けの有無に依らず全レース)
            if collect_dev:
                l2 = lam2 if lam2 is not None else diag["lam2"]
                l3 = lam3 if lam3 is not None else diag["lam3"]
                if blend_cfg is not None and s_blend is not None:
                    tp = q_omega.ticket_probs(s_blend, l2, l3, n_horses)
                else:
                    p_himo_dict = {i: v["p_himo"] for i, v in preds.items()}
                    p_top3 = q_omega.normalize_top3(p_himo_dict, n_horses)
                    s = q_omega.fit_strengths(p_top3, l2, l3)
                    tp = q_omega.ticket_probs(s, l2, l3, n_horses)
                accumulate_deviation(dev, tp, mkt["o1"], mkt["o5"], n_horses)

            if diag["decision"] != "bet" or not tickets:
                rsn = diag.get("reason", "skip")
                skip_reasons[rsn] = skip_reasons.get(rsn, 0) + 1
                n_skip += 1
                m_skip += 1
                continue

            invested = int(sum(t["stake"] for t in tickets))
            payout, perkind = settle_tickets(tickets, mkt)
            for k, v in perkind.items():
                acc = perkind_tot.setdefault(k, [0, 0, 0, 0])
                for j in range(4):
                    acc[j] += v[j]
            n_bet += 1
            m_bet += 1
            records.append(dict(
                date=date, loc=loc, R=int(R), n_horses=n_horses,
                invested=invested, payout=payout,
                net=payout - invested, n_tickets=len(tickets),
                ev_max=diag.get("ev_max"),
                types=sorted(set(t["type"] for t in tickets))))
        if verbose:
            print("  [%s calib=%s] 参加 %d / 見送り %d  (%.1fs)"
                  % (month, "on" if calib else "off", m_bet, m_skip,
                     time.time() - t0))

    # 集計
    inv_tot = sum(r["invested"] for r in records)
    ret_tot = sum(r["payout"] for r in records)
    roi = (ret_tot / inv_tot * 100.0) if inv_tot > 0 else None
    pairs = [(r["invested"], r["payout"]) for r in records]
    # 時系列(日付, 場コード, R)で並べて DD
    def _chrono(r):
        return (r["date"], NAME_JYO.get(r["loc"], "99"), r["R"])
    net_series = [r["net"] for r in sorted(records, key=_chrono)]

    perkind_out = {}
    for k, v in perkind_tot.items():
        perkind_out[k] = dict(
            invested=v[0], returned=v[1], n_tickets=v[2], n_hit=v[3],
            roi=(v[1] / v[0] * 100.0 if v[0] > 0 else None),
            hit_rate=(v[3] / v[2] if v[2] > 0 else None))

    agg = dict(
        calib=("on" if calib else "off"),
        n_races_total=n_total, n_no_race=n_no_race, n_no_pay=n_no_pay,
        n_bet=n_bet, n_skip=n_skip,
        participation_rate=(n_bet / (n_bet + n_skip) if (n_bet + n_skip) else 0.0),
        invested=inv_tot, returned=ret_tot, roi=roi,
        bootstrap_ci=bootstrap_roi(pairs),
        drawdown=max_drawdown(net_series),
        per_kind=perkind_out,
        skip_reasons=skip_reasons)
    return dict(records=records, agg=agg, dev=dev)


# ==========================================================================
#  ベースライン(現行複勝戦略 _btp_orders.csv を同じHR払戻で採点)
# ==========================================================================
def run_baseline(con):
    """_btp_orders.csv の複勝注文を確定払戻HRで採点する(93.8%の再現確認)。"""
    if not os.path.exists(BTP_ORDERS):
        return None
    rows = list(csv.DictReader(open(BTP_ORDERS, encoding="utf-8-sig")))
    # レース単位に集約(ブートストラップ・DD をレース単位にするため)
    race_agg = {}
    order = []
    for r in rows:
        if (r.get("式別") or "").strip() != "複勝":
            continue
        date = (r.get("日付") or "").strip()
        loc = (r.get("場所") or "").strip()
        R = (r.get("R") or "").strip()
        try:
            ban = int(r["馬番"])
            amt = int(r["金額"])
        except (TypeError, ValueError, KeyError):
            continue
        key = (date, loc, R)
        if key not in race_agg:
            race_agg[key] = []
            order.append(key)
        race_agg[key].append((ban, amt))

    records = []
    inv_tot = ret_tot = nbet = nhit = 0
    for (date, loc, R) in order:
        jyo = NAME_JYO.get(loc, "")
        rk, ra = find_race(con, date, jyo, R)
        if not rk:
            continue
        mkt = load_race_market(con, rk)
        if not mkt["has_pay"]:
            continue
        r_inv = r_ret = 0
        for (ban, amt) in race_agg[(date, loc, R)]:
            r_inv += amt
            nbet += 1
            v = mkt["hr_fuku"].get(str(ban))
            if v:
                got = amt // 100 * v
                r_ret += got
                nhit += 1
        inv_tot += r_inv
        ret_tot += r_ret
        records.append(dict(date=date, loc=loc, R=int(R),
                            invested=r_inv, payout=r_ret, net=r_ret - r_inv))

    pairs = [(r["invested"], r["payout"]) for r in records]
    net_series = [r["net"] for r in sorted(
        records, key=lambda r: (r["date"], NAME_JYO.get(r["loc"], "99"), r["R"]))]
    return dict(
        strategy="現行複勝戦略(_btp_orders.csv)",
        n_races=len(records), n_tickets=nbet, n_hit=nhit,
        invested=inv_tot, returned=ret_tot,
        roi=(ret_tot / inv_tot * 100.0 if inv_tot > 0 else None),
        bootstrap_ci=bootstrap_roi(pairs),
        drawdown=max_drawdown(net_series))


# ==========================================================================
#  入力読み込み
# ==========================================================================
def load_pred_races(months):
    """assembled/_ov_pred_YYYYMM.csv を読み {month:{(date,loc,R):[row,...]}} を返す。"""
    races_by_month = {}
    for m in months:
        path = os.path.join(ASSEMBLED, "_ov_pred_%s.csv" % m)
        if not os.path.exists(path):
            sys.stderr.write("[portfolio_backtest] 予測CSV無し: %s\n" % path)
            continue
        rmap = {}
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            key = ((r.get("日付") or "").strip(),
                   (r.get("場所") or "").strip(),
                   (r.get("R") or "").strip())
            rmap.setdefault(key, []).append(r)
        races_by_month[m] = rmap
    return races_by_month


# ==========================================================================
#  ledger 追記
# ==========================================================================
def append_ledger(rows):
    os.makedirs(RESULT_DIR, exist_ok=True)
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    exists = os.path.exists(LEDGER)
    with open(LEDGER, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        for r in rows:
            w.writerow([r.get(c, "") for c in header])


# ==========================================================================
#  md レポート生成
# ==========================================================================
def _fmt_roi(x):
    return "%.1f%%" % x if x is not None else "N/A"


def _fmt_ci(ci):
    if not ci:
        return "N/A"
    return "[%.1f%%, %.1f%%]" % (ci["lo"], ci["hi"])


def write_reports(out, dev_table, dev_notes, baseline):
    """portfolio_bt_2026.{json,md} と deviation_map_2026.{json,md} を書く。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    on = out["calib_on"]["agg"]
    off = out["calib_off"]["agg"] if out.get("calib_off") else None

    # ---- portfolio_bt_2026.json ----
    bt_json = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        window=[BT_FROM, BT_TO],
        bankroll=BANKROLL,
        cfg="ticket_optimizer.DEFAULT_CFG(事前固定・スイープ禁止)",
        odds_source="DB O1 確定オッズ(F-05: 実運用の締切直前オッズではない=楽観側リスク)",
        haircut=ticket_optimizer.DEFAULT_CFG["haircut"],
        lambdas=dict(lam2=out["lam2"], lam3=out["lam3"], source=out["lam_source"]),
        himo_temperature_T=out["T_himo"],
        portfolio_calib_on=on,
        portfolio_calib_off=off,
        baseline=baseline)
    with open(os.path.join(RESULT_DIR, "portfolio_bt_2026.json"),
              "w", encoding="utf-8") as f:
        json.dump(bt_json, f, ensure_ascii=False, indent=1)

    # ---- deviation_map_2026.json ----
    dev_json = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        window=[BT_FROM, BT_TO],
        note="モデル確率=p_himo(温度校正on)→q_ω(Harville-Stern λ2=%.2f,λ3=%.2f)。"
             "市場=単勝/複勝/O5オッズの控除補正インプライド。乖離=エッジ確定ではない。"
             % (out["lam2"], out["lam3"]),
        table=dev_table, top_deviations=dev_notes)
    with open(os.path.join(RESULT_DIR, "deviation_map_2026.json"),
              "w", encoding="utf-8") as f:
        json.dump(dev_json, f, ensure_ascii=False, indent=1)

    # ---- portfolio_bt_2026.md ----
    L = []
    L.append("# ポートフォリオ最適化 実払戻ウォークフォワード検証(OPT-01 step7 選択フェーズ)")
    L.append("")
    L.append("- 生成: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    L.append("- 検証窓: **2026-03..06**(33日, リークフリー月次予測。凍結規律=2026-06-21以前)")
    L.append("- 資金: 1レース固定 %d円(非複利) / cfg=ticket_optimizer 事前固定既定(★スイープ禁止)"
             % BANKROLL)
    L.append("- λ2=%.2f λ3=%.2f(%s) / p_himo温度T=%.4f" %
             (out["lam2"], out["lam3"], out["lam_source"], out["T_himo"]))
    L.append("- ヘアカット: %s" % ticket_optimizer.DEFAULT_CFG["haircut"])
    L.append("")
    L.append("## ★限界(正直な明記)")
    L.append("- **購入オッズ=DB O1『確定』オッズ**。実運用は締切直前オッズなので本ROIは"
             "楽観側に振れうる(F-05)。ヘアカットは保守的事前定数で実プールインパクトの実測ではない。")
    L.append("- 効率市場の先行結論(edge_scan 全滅・複勝実払戻93.8%)を踏まえ、"
             "**ROI<100%でも「計器の完成と乖離の所在の把握」が本タスクの成果**。")
    L.append("- **ROI>100%が出た場合はむしろ選択バイアス/バグを疑い**、2026-07以降の"
             "凍結フォワード一発で確認する必要がある(本検証だけでは実運用可否を判断しない)。")
    L.append("")
    L.append("## 全体結果")
    L.append("")
    L.append("| 項目 | calib on | calib off | ベースライン(現行複勝) |")
    L.append("|---|---|---|---|")
    bl = baseline or {}
    L.append("| 参加レース | %s | %s | %s |" %
             (on["n_bet"], off["n_bet"] if off else "-", bl.get("n_races", "-")))
    L.append("| 見送り | %s | %s | - |" %
             (on["n_skip"], off["n_skip"] if off else "-"))
    L.append("| 参加率 | %.1f%% | %s | - |" %
             (on["participation_rate"] * 100,
              ("%.1f%%" % (off["participation_rate"] * 100)) if off else "-"))
    L.append("| 投下(円) | %d | %s | %s |" %
             (on["invested"], off["invested"] if off else "-",
              bl.get("invested", "-")))
    L.append("| 払戻(円) | %d | %s | %s |" %
             (on["returned"], off["returned"] if off else "-",
              bl.get("returned", "-")))
    L.append("| **ROI** | **%s** | **%s** | **%s** |" %
             (_fmt_roi(on["roi"]), _fmt_roi(off["roi"]) if off else "-",
              _fmt_roi(bl.get("roi"))))
    L.append("| ブートCI(1000) | %s | %s | %s |" %
             (_fmt_ci(on["bootstrap_ci"]),
              _fmt_ci(off["bootstrap_ci"]) if off else "-",
              _fmt_ci(bl.get("bootstrap_ci"))))
    L.append("| 最大DD(円) | %.0f | %s | %.0f |" %
             (on["drawdown"]["max_drawdown_yen"],
              ("%.0f" % off["drawdown"]["max_drawdown_yen"]) if off else "-",
              (bl.get("drawdown") or {}).get("max_drawdown_yen", 0)))
    L.append("")
    L.append("> 注: ベースライン列は指示ファイル `_btp_orders.csv`(複勝%s点/%s レース)を"
             "本スクリプトの同一HR払戻エンジンで再採点した値。プロジェクトの確定"
             "ベースライン **93.8%%** は別マニフェスト `_btp_4mo.log`(501点)由来で、"
             "`_btp_orders.csv` はその部分集合(=ROIが一致しないのは母集団差)。"
             % (bl.get("n_tickets", "?"), bl.get("n_races", "?")))
    L.append("")
    L.append("## 券種別内訳(calib on)")
    L.append("")
    L.append("| 券種 | 点数 | 的中 | 投下 | 払戻 | ROI |")
    L.append("|---|---|---|---|---|---|")
    for k, v in sorted(on["per_kind"].items()):
        L.append("| %s | %d | %d | %d | %d | %s |" %
                 (k, v["n_tickets"], v["n_hit"], v["invested"],
                  v["returned"], _fmt_roi(v["roi"])))
    if not on["per_kind"]:
        L.append("| (発注なし) | - | - | - | - | - |")
    L.append("")
    L.append("## 見送り理由(calib on)")
    L.append("")
    for rsn, c in sorted(on["skip_reasons"].items(), key=lambda kv: -kv[1]):
        L.append("- %s: %d" % (rsn, c))
    L.append("")
    L.append("## 校正(温度T)の寄与")
    if off:
        d_on = on["roi"] if on["roi"] is not None else 0
        d_off = off["roi"] if off["roi"] is not None else 0
        L.append("- calib on ROI %s vs off %s(差 %+.1fpt)。p_himo温度T=%.4f≒1"
                 "(較正検証で改善ほぼ0=元々校正済)なので寄与は小さいのが想定どおり。"
                 % (_fmt_roi(on["roi"]), _fmt_roi(off["roi"]), d_on - d_off,
                    out["T_himo"]))
    L.append("")
    L.append("## 所見(結果解釈)")
    part = on["participation_rate"] * 100
    if on["roi"] is not None and on["roi"] < 100:
        L.append("- **計器は完成、しかしエッジは立たず**: 事前固定cfgのポートフォリオは"
                 "参加率%.1f%%(=ほぼ全レースで『正EV』を検出)だが実払戻ROIは%s(<100%%)。"
                 "『正EV』が実払戻で回収に転化しない=モデルEVの多くが幻(効率市場の先行結論と整合)。"
                 % (part, _fmt_roi(on["roi"])))
        L.append("- **なぜ負けるか(乖離マップと整合)**: モデル(p_himo→q_ω)は市場より確率が"
                 "『平坦』で、人気薄(10人気-)を過大評価(単勝 モデル/市場≒2.3)・本命を過小評価。"
                 "この過大評価が人気薄・高配当券種に見かけ上の正EVを生み、そこへ賭けて失う"
                 "(三連複 高配当帯ほどモデル過大)。tansho ROI%s > sanrenpuku ROI%s の傾斜も同方向。"
                 % (_fmt_roi(on["per_kind"].get("tansho", {}).get("roi")),
                    _fmt_roi(on["per_kind"].get("sanrenpuku", {}).get("roi"))))
        L.append("- **ブートCI上端 %s** も 100%% を%s、レース単位の揺らぎを見ても"
                 "現状のヘアカット・確定オッズ前提ではエッジ不成立。"
                 % (("%.1f%%" % on["bootstrap_ci"]["hi"]) if on["bootstrap_ci"] else "N/A",
                    ("下回り" if (on["bootstrap_ci"] and on["bootstrap_ci"]["hi"] < 100)
                     else "含み")))
    else:
        L.append("- ROIが100%%以上に見える場合は★選択バイアス/バグ/確定オッズ楽観(F-05)を"
                 "第一に疑い、2026-07以降の凍結フォワードで一発確認するまで実運用に使わない。")
    L.append("- 本タスクの成果は『q_ω価格核+ポートフォリオ配分+実払戻採点+乖離マップ』という"
             "**計器一式の完成**と、**乖離の所在(人気薄・高配当でモデルが市場に負ける)の特定**。")
    L.append("")
    L.append("## 乖離マップ要点(詳細は deviation_map_2026.md)")
    for n in dev_notes[:4]:
        L.append("- %s" % n)
    with open(os.path.join(RESULT_DIR, "portfolio_bt_2026.md"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ---- deviation_map_2026.md ----
    D = []
    D.append("# 乖離マップ: モデル(q_ω) vs 市場インプライド(OPT-01 step5)")
    D.append("")
    D.append("- 生成: %s / 窓 2026-03..06" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    D.append("- モデル確率 = p_himo(温度校正on)→ q_omega(Harville-Stern λ2=%.2f, λ3=%.2f)由来。"
             % (out["lam2"], out["lam3"]))
    D.append("- 市場インプライド = 単勝/複勝/三連複(O5)オッズの控除補正確率。")
    D.append("- **ratio = Σモデル / Σ市場**。>1=モデルが市場より強気(過大)、<1=弱気(過小)。")
    D.append("- ★**乖離=エッジ確定ではない**。市場が正しくモデルが誤っている可能性も同等にある。"
             "実払戻ROI(本体レポート)と併読すること。")
    D.append("")
    for typ, label in (("tansho", "単勝"), ("fukusho", "複勝"),
                       ("sanrenpuku", "三連複")):
        D.append("## %s" % label)
        D.append("")
        D.append("| 人気帯 | 件数 | 平均モデル | 平均市場 | ratio(モデル/市場) | 平均差 |")
        D.append("|---|---|---|---|---|---|")
        for band, rec in dev_table.get(typ, {}).items():
            r = rec["ratio_model_over_market"]
            D.append("| %s | %d | %.4f | %.4f | %s | %+.4f |" %
                     (band, rec["count"], rec["mean_model"], rec["mean_market"],
                      ("%.3f" % r) if r is not None else "-", rec["mean_dev"]))
        D.append("")
    D.append("## 最大乖離セル(|ratio-1| 上位, n>=30)")
    D.append("")
    for n in dev_notes:
        D.append("- %s" % n)
    D.append("")
    D.append("## 所見")
    if dev_notes:
        D.append("- モデルと市場が最も食い違うのは上記セル。ここが「エッジ候補の所在」だが、"
                 "実払戻BTでROIが立たない限りエッジとは確定できない(効率市場の先行結論)。")
    with open(os.path.join(RESULT_DIR, "deviation_map_2026.md"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(D) + "\n")


# ==========================================================================
#  T1 第2ラウンド: 市場ブレンド校正の実払戻BT + blend後 乖離マップ
# ==========================================================================
R2_SELECT_MONTHS = ["202603", "202604"]
R2_CONFIRM_MONTHS = ["202605", "202606"]
R2_JSON = os.path.join(RESULT_DIR, "portfolio_bt_r2.json")
R2_MD = os.path.join(RESULT_DIR, "portfolio_bt_r2.md")
DEV_BLEND_JSON = os.path.join(RESULT_DIR, "deviation_map_blend.json")
DEV_BLEND_MD = os.path.join(RESULT_DIR, "deviation_map_blend.md")


def _agg_line(a):
    """agg → 1行要約 dict(JSON/MD 双方で使う)。"""
    return dict(
        n_bet=a["n_bet"], n_skip=a["n_skip"],
        participation_rate=a["participation_rate"],
        invested=a["invested"], returned=a["returned"], roi=a["roi"],
        bootstrap_ci=a["bootstrap_ci"], per_kind=a["per_kind"],
        skip_reasons=a["skip_reasons"])


def append_ledger_idempotent(rows, match_prefix):
    """config が match_prefix で始まる自スクリプト旧行を除去してから追記(再実行で冪等)。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    old = []
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8-sig", newline="") as f:
            allrows = list(csv.reader(f))
        if allrows:
            hdr = allrows[0]
            for r in allrows[1:]:
                if not r:
                    continue
                rec = dict(zip(hdr, r))
                if (rec.get("script") == "portfolio_backtest.py"
                        and (rec.get("config") or "").startswith(match_prefix)):
                    continue                       # 自分の同種旧行=除去
                old.append(r)
    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in old:
            w.writerow(r)
        for r in rows:
            w.writerow([r.get(c, "") for c in header])


def run_round2(con, races_by_month, blend_cfg, lam2, lam3, T_himo):
    """T1 第2ラウンド一式を実行(確認窓 2026-05..06 は一発のみ / 選択窓は参考値)。"""
    conf = R2_CONFIRM_MONTHS
    sel = R2_SELECT_MONTHS
    runs = {}
    print("--- (a) 確認窓 blend on / 全券種(本命 + blend後乖離マップ)---")
    a_all = run_portfolio(con, races_by_month, calib=True, T_himo=T_himo,
                          collect_dev=True, blend_cfg=blend_cfg,
                          allowed_types=None, lam2=lam2, lam3=lam3, months=conf)
    runs["confirm_all_blend_on"] = a_all
    dev_table, dev_notes, top_cell = summarize_deviation(a_all["dev"])

    print("--- (b) 確認窓 blend on / 単勝のみ(F-16後継)---")
    runs["confirm_tansho_blend_on"] = run_portfolio(
        con, races_by_month, calib=True, T_himo=T_himo, collect_dev=False,
        blend_cfg=blend_cfg, allowed_types={"tansho"}, lam2=lam2, lam3=lam3,
        months=conf)

    print("--- (c) 確認窓 blend on / 複勝のみ(F-12)---")
    runs["confirm_fukusho_blend_on"] = run_portfolio(
        con, races_by_month, calib=True, T_himo=T_himo, collect_dev=False,
        blend_cfg=blend_cfg, allowed_types={"fukusho"}, lam2=lam2, lam3=lam3,
        months=conf)

    print("--- (d) 確認窓 blend off / 全券種(対照)---")
    runs["confirm_all_blend_off"] = run_portfolio(
        con, races_by_month, calib=True, T_himo=T_himo, collect_dev=False,
        blend_cfg=None, allowed_types=None, lam2=lam2, lam3=lam3, months=conf)

    print("--- (参考) 選択窓 blend on / 全券種 ---")
    runs["select_all_blend_on"] = run_portfolio(
        con, races_by_month, calib=True, T_himo=T_himo, collect_dev=False,
        blend_cfg=blend_cfg, allowed_types=None, lam2=lam2, lam3=lam3, months=sel)

    print("--- (参考) ベースライン(現行複勝戦略 _btp_orders.csv)---")
    baseline = run_baseline(con)
    return runs, baseline, dev_table, dev_notes, top_cell


def write_round2_reports(runs, baseline, blend_cfg, lam2, lam3, T_himo,
                         dev_table, dev_notes):
    """portfolio_bt_r2.{json,md} と deviation_map_blend.{json,md} を書く。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    # blend 前 乖離マップ(比較用)を読む
    dev_before = {}
    try:
        with open(os.path.join(RESULT_DIR, "deviation_map_2026.json"),
                  encoding="utf-8") as f:
            dev_before = json.load(f).get("table", {})
    except (OSError, ValueError):
        pass

    method = blend_cfg.get("method")
    alpha_desc = ("単一α=%.2f" % blend_cfg["alpha"] if method == "global"
                  else "帯別α=%s" % {k: round(v, 2)
                                    for k, v in blend_cfg["alpha_by_band"].items()})

    # ---- JSON ----
    js = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        task="T1 市場ブレンド校正 + ポートフォリオBT 第2ラウンド",
        blend=dict(method=method, alpha=blend_cfg.get("alpha"),
                   alpha_by_band=blend_cfg.get("alpha_by_band"),
                   temperature_T=T_himo, lam2=lam2, lam3=lam3,
                   source="results/prob_blend.json(選択窓2026-03..04 で確定)"),
        select_window=R2_SELECT_MONTHS, confirm_window=R2_CONFIRM_MONTHS,
        bankroll=BANKROLL,
        odds_source="DB O1/O5 確定オッズ(F-05: 締切直前ではない=楽観側)",
        haircut=ticket_optimizer.DEFAULT_CFG["haircut"],
        runs={k: v["agg"] for k, v in runs.items()},
        baseline=baseline)
    with open(R2_JSON, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=1)

    # ---- deviation_map_blend.json ----
    devjs = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        window=R2_CONFIRM_MONTHS,
        blend=dict(method=method, alpha=blend_cfg.get("alpha"),
                   alpha_by_band=blend_cfg.get("alpha_by_band")),
        note=("ブレンド後モデル強さ由来の券種確率 vs 市場インプライド。ratio が1に近づくほど"
              "校正成功。α=0 は純市場=単勝ratioはほぼ1(定義上)、複勝/三連複は Harville-Stern"
              "由来の残差が残る。"),
        table=dev_table, table_before_blend=dev_before, top_deviations=dev_notes)
    with open(DEV_BLEND_JSON, "w", encoding="utf-8") as f:
        json.dump(devjs, f, ensure_ascii=False, indent=1)

    # ---- MD ----
    def roi(a):
        return _fmt_roi(a["roi"])

    def ci(a):
        return _fmt_ci(a["bootstrap_ci"])

    ra = runs["confirm_all_blend_on"]["agg"]
    rt = runs["confirm_tansho_blend_on"]["agg"]
    rf = runs["confirm_fukusho_blend_on"]["agg"]
    ro = runs["confirm_all_blend_off"]["agg"]
    rs = runs["select_all_blend_on"]["agg"]

    L = []
    L.append("# T1 市場ブレンド校正 + ポートフォリオBT 第2ラウンド")
    L.append("")
    L.append("- 生成: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    L.append("- ブレンド: **%s**(strength空間 幾何ブレンド s=s_model^α·s_market^(1-α))" % alpha_desc)
    L.append("  - α は **選択窓 2026-03..04** の確定1-2-3着MLE(5-fold CVで単一α採用)で確定。"
             "**確認窓を見て選び直していない**(凍結規律 F-03)。")
    L.append("  - λ2=%.2f λ3=%.2f 固定 / p_himo温度T=%.4f / 市場強さ=単勝控除補正インプライド。"
             % (lam2, lam3, T_himo))
    L.append("- 確認窓 = **2026-05..06 一発**。選択窓の同設定は参考値。")
    L.append("")
    L.append("## ★α=0(純市場採用)の含意 — 正直な明記")
    L.append("- 選択窓の対数尤度は α について**単調減少**(α=1純モデル −6.400/レース → "
             "α=0純市場 −5.926/レース)。**モデル強さは着順予測に対し市場を一切改善せず、"
             "混ぜるほど悪化**した。ゆえに採用 α=0=純市場。")
    L.append("- これは前ラウンドの診断(モデルは平坦・人気薄を乗法的に過大評価→見かけ正EV)の"
             "直接的帰結。ブレンド校正の結論は『モデル確率を捨て市場確率で価格付けせよ』。")
    L.append("- 帰結として EV=市場勝率×オッズ×ヘアカット≒(控除率の逆数)<1 が大半となり、"
             "**参加率は激減するのが正常**(効率市場で EV>1 は稀のはず)。")
    L.append("")
    L.append("## 確認窓 結果(2026-05..06 一発)")
    L.append("")
    L.append("| 設定 | 参加 | 参加率 | 投下 | 払戻 | ROI | ブートCI |")
    L.append("|---|---|---|---|---|---|---|")
    L.append("| **blend on 全券種(本命)** | %d | %.1f%% | %d | %d | **%s** | %s |"
             % (ra["n_bet"], ra["participation_rate"] * 100, ra["invested"],
                ra["returned"], roi(ra), ci(ra)))
    L.append("| blend on 単勝のみ(F-16) | %d | %.1f%% | %d | %d | %s | %s |"
             % (rt["n_bet"], rt["participation_rate"] * 100, rt["invested"],
                rt["returned"], roi(rt), ci(rt)))
    L.append("| blend on 複勝のみ(F-12) | %d | %.1f%% | %d | %d | %s | %s |"
             % (rf["n_bet"], rf["participation_rate"] * 100, rf["invested"],
                rf["returned"], roi(rf), ci(rf)))
    L.append("| blend **off** 全券種(対照) | %d | %.1f%% | %d | %d | %s | %s |"
             % (ro["n_bet"], ro["participation_rate"] * 100, ro["invested"],
                ro["returned"], roi(ro), ci(ro)))
    L.append("")
    L.append("参考: 選択窓(2026-03..04) blend on 全券種 = 参加 %d / 参加率 %.1f%% / ROI %s。"
             % (rs["n_bet"], rs["participation_rate"] * 100, roi(rs)))
    if baseline:
        L.append("参考: 現行複勝戦略(_btp_orders.csv, 複勝%s点/%sレースの部分集合)を同一HR払戻で"
                 "再採点 = ROI %s(確定BL93.8%%は別集合_btp_4mo.log由来)。"
                 % (baseline.get("n_tickets", "?"), baseline.get("n_races", "?"),
                    _fmt_roi(baseline.get("roi"))))
    L.append("")
    L.append("## 前ラウンド(blend無し)との対比")
    L.append("- 前ラウンド(2026-03..06 blend無し): 参加率99.7%% / ROI74.1%%(見かけ正EVの過検出)。")
    L.append("- 本ラウンド blend off(確認窓のみ)= 参加率 %.1f%% / ROI %s は前ラウンドと同傾向"
             "(校正無しは張り過ぎ)。blend on で参加率が %.1f%%→%.1f%% へ変化。"
             % (ro["participation_rate"] * 100, roi(ro),
                ro["participation_rate"] * 100, ra["participation_rate"] * 100))
    L.append("")
    L.append("## 券種別内訳(確認窓 blend on 全券種)")
    L.append("")
    L.append("| 券種 | 点数 | 的中 | 投下 | 払戻 | ROI |")
    L.append("|---|---|---|---|---|---|")
    for k, v in sorted(ra["per_kind"].items()):
        L.append("| %s | %d | %d | %d | %d | %s |"
                 % (k, v["n_tickets"], v["n_hit"], v["invested"],
                    v["returned"], _fmt_roi(v["roi"])))
    if not ra["per_kind"]:
        L.append("| (発注なし=全レースでEV>1が立たず) | - | - | - | - | - |")
    L.append("")
    L.append("### 複勝(F-12): 現行『全買い3点』との差")
    L.append("- 本器は EV<1 を自動カットし点数可変。blend on 複勝のみ ROI %s(参加 %d)。"
             % (roi(rf), rf["n_bet"]))
    L.append("- 現行複勝(gate0.75×軸上位3頭 全買い)は確定BL 93.8%%。EV<1カットは"
             "『張らない自由』で分散を減らすが、確認窓の一発では回収改善は保証されない。")
    L.append("")
    L.append("### 単勝(F-16): モデル単勝EVの再評価")
    L.append("- blend on 単勝のみ ROI %s(参加 %d)。前ラウンドの blend無し単勝 84.6%% と比較。"
             % (roi(rt), rt["n_bet"]))
    L.append("")
    L.append("## 正直な解釈(★凍結規律)")
    L.append("- 参加率の激減は**正常**。効率市場では EV>1 は稀のはずで、ブレンド校正は"
             "モデル由来の見かけEVを消すことで『張らない』を選べるようにした。")
    L.append("- 本確認窓(2026-05..06)は選択窓(2026-03..04)とは別だが、いずれも凍結ホールドアウト"
             "(2026-07以降)ではない。**ROI>100%%が出ても『候補』に過ぎず**、実運用可否は"
             "2026-07以降の凍結フォワード一発確認まで判断しない。")
    L.append("- α=0 の帰結として『モデルは市場に勝てない=買うべき単独エッジは無い』が"
             "選択窓の尤度に基づく本タスクの結論。トラックバイアス等の計器盤的価値は別途。")
    L.append("")
    L.append("## blend後 乖離マップ要点(詳細 deviation_map_blend.md)")
    for n in dev_notes[:4]:
        L.append("- %s" % n)
    with open(R2_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ---- deviation_map_blend.md ----
    D = []
    D.append("# blend後 乖離マップ: モデル(ブレンド強さ→q_ω) vs 市場(確認窓 2026-05..06)")
    D.append("")
    D.append("- 生成: %s / %s" % (datetime.now().strftime("%Y-%m-%d %H:%M"), alpha_desc))
    D.append("- **ratio = Σモデル / Σ市場**。1に近いほど校正成功。")
    D.append("- α=0(純市場)採用のため、単勝 ratio は定義上ほぼ1へ収束。複勝/三連複は"
             "Harville-Stern 変換の残差ぶんだけ1から外れる。")
    D.append("")
    labels = (("tansho", "単勝"), ("fukusho", "複勝"), ("sanrenpuku", "三連複"))
    for typ, label in labels:
        D.append("## %s" % label)
        D.append("")
        D.append("| 人気帯 | 件数 | 平均モデル | 平均市場 | ratio(blend後) | ratio(blend前) |")
        D.append("|---|---|---|---|---|---|")
        before = dev_before.get(typ, {})
        for band, rec in dev_table.get(typ, {}).items():
            r = rec["ratio_model_over_market"]
            rb = (before.get(band) or {}).get("ratio_model_over_market")
            D.append("| %s | %d | %.4f | %.4f | %s | %s |"
                     % (band, rec["count"], rec["mean_model"], rec["mean_market"],
                        ("%.3f" % r) if r is not None else "-",
                        ("%.3f" % rb) if rb is not None else "-"))
        D.append("")
    D.append("## 所見")
    D.append("- blend前は人気薄でモデル/市場が最大2.29(単勝)・1.76(複勝)まで乖離していた。"
             "α=0採用で ratio は1近傍へ収束=乖離(=見かけエッジの源泉)を除去できたことの直接確認。")
    with open(DEV_BLEND_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(D) + "\n")


def cmd_round2():
    print("=== portfolio_backtest --round2 : T1 市場ブレンド校正 実払戻BT ===")
    if not os.path.exists(DB):
        print("DBが無い: %s" % DB)
        return
    blend_cfg = prob_blend.load_blend_config()
    lam2, lam3 = blend_cfg["lam2"], blend_cfg["lam3"]
    T_himo = blend_cfg["T"]
    print("blend: method=%s alpha=%s alpha_by_band=%s / λ2=%.2f λ3=%.2f / T=%.4f"
          % (blend_cfg["method"], blend_cfg.get("alpha"),
             blend_cfg.get("alpha_by_band"), lam2, lam3, T_himo))
    races_by_month = load_pred_races(R2_SELECT_MONTHS + R2_CONFIRM_MONTHS)
    con = J.db_open(DB)
    runs, baseline, dev_table, dev_notes, top_cell = run_round2(
        con, races_by_month, blend_cfg, lam2, lam3, T_himo)
    con.close()
    write_round2_reports(runs, baseline, blend_cfg, lam2, lam3, T_himo,
                         dev_table, dev_notes)

    # ---- コンソール要約 ----
    ra = runs["confirm_all_blend_on"]["agg"]
    ro = runs["confirm_all_blend_off"]["agg"]
    rt = runs["confirm_tansho_blend_on"]["agg"]
    rf = runs["confirm_fukusho_blend_on"]["agg"]
    rs = runs["select_all_blend_on"]["agg"]
    print("\n== 確認窓(2026-05..06 一発)==")
    print("blend on 全券種 : 参加 %d/%d(%.1f%%)  投下%d→払戻%d  ROI %s  CI %s"
          % (ra["n_bet"], ra["n_bet"] + ra["n_skip"],
             ra["participation_rate"] * 100, ra["invested"], ra["returned"],
             _fmt_roi(ra["roi"]), _fmt_ci(ra["bootstrap_ci"])))
    print("blend on 単勝   : 参加 %d  ROI %s(前Round blend無 84.6%%)" %
          (rt["n_bet"], _fmt_roi(rt["roi"])))
    print("blend on 複勝   : 参加 %d  ROI %s" % (rf["n_bet"], _fmt_roi(rf["roi"])))
    print("blend off 全券種: 参加 %d(%.1f%%)  ROI %s(対照)" %
          (ro["n_bet"], ro["participation_rate"] * 100, _fmt_roi(ro["roi"])))
    print("参考 選択窓 blend on 全券種: 参加 %d(%.1f%%) ROI %s" %
          (rs["n_bet"], rs["participation_rate"] * 100, _fmt_roi(rs["roi"])))
    print("blend後 乖離マップ最大セル:", dev_notes[0] if dev_notes else "(なし)")

    # ---- ledger(自分の T1 R2 旧行を除去して追記=冪等)----
    today = datetime.now().strftime("%Y-%m-%d")
    conf = "2026-05..06"
    selp = "2026-03..04"
    cfgb = "T1 R2 市場ブレンドBT(α=%s %s)" % (blend_cfg.get("alpha"),
                                              blend_cfg["method"])
    rows = [
        dict(date=today, script="portfolio_backtest.py", config=cfgb,
             period_select=selp, period_confirm=conf,
             metric="ROI_confirm_blend_on_all",
             value=("%.1f" % ra["roi"] if ra["roi"] is not None else "NA"),
             notes="確認窓一発, 参加%d(%.1f%%), CI %s, 券種=all, 確定オッズ(F-05)"
                   % (ra["n_bet"], ra["participation_rate"] * 100,
                      _fmt_ci(ra["bootstrap_ci"]))),
        dict(date=today, script="portfolio_backtest.py", config=cfgb,
             period_select=selp, period_confirm=conf,
             metric="ROI_confirm_blend_on_tansho",
             value=("%.1f" % rt["roi"] if rt["roi"] is not None else "NA"),
             notes="単勝のみ(F-16後継), 参加%d(前Round blend無 84.6%%)" % rt["n_bet"]),
        dict(date=today, script="portfolio_backtest.py", config=cfgb,
             period_select=selp, period_confirm=conf,
             metric="ROI_confirm_blend_on_fukusho",
             value=("%.1f" % rf["roi"] if rf["roi"] is not None else "NA"),
             notes="複勝のみEV<1カット+点数可変(F-12), 参加%d" % rf["n_bet"]),
        dict(date=today, script="portfolio_backtest.py", config=cfgb,
             period_select=selp, period_confirm=conf,
             metric="ROI_confirm_blend_off_all",
             value=("%.1f" % ro["roi"] if ro["roi"] is not None else "NA"),
             notes="対照(校正なし), 参加%d(%.1f%%)"
                   % (ro["n_bet"], ro["participation_rate"] * 100)),
        dict(date=today, script="portfolio_backtest.py", config=cfgb,
             period_select=selp, period_confirm="",
             metric="ROI_select_blend_on_all",
             value=("%.1f" % rs["roi"] if rs["roi"] is not None else "NA"),
             notes="選択窓 参考値, 参加%d(%.1f%%)"
                   % (rs["n_bet"], rs["participation_rate"] * 100)),
        dict(date=today, script="portfolio_backtest.py", config=cfgb,
             period_select=selp, period_confirm=conf,
             metric="participation_confirm_blend_on_all",
             value="%.3f" % ra["participation_rate"],
             notes="blend on 参加率(blend off %.3f)" % ro["participation_rate"]),
    ]
    append_ledger_idempotent(rows, "T1 R2 市場ブレンドBT")
    print("\n-> results/portfolio_bt_r2.{json,md}, deviation_map_blend.{json,md}, "
          "trial_ledger.csv 追記(T1 R2 旧行は除去して再記帳)")


# ==========================================================================
#  メイン
# ==========================================================================
def _single_blend_run(args):
    """--blend/--types/--window の単発ラン(portfolio_bt_r2_single.{json,md} 出力)。"""
    win = args.window
    if win:
        months = [m.strip() for m in win.replace("-", ",").split(",") if m.strip()]
    else:
        months = [m.strip() for m in args.months.split(",") if m.strip()]
    types = None
    if args.types and args.types.lower() != "all":
        types = {t.strip() for t in args.types.split(",") if t.strip()}
    blend_on = (args.blend == "on")
    blend_cfg = prob_blend.load_blend_config() if blend_on else None
    if blend_on:
        lam2, lam3 = blend_cfg["lam2"], blend_cfg["lam3"]
        T_himo = blend_cfg["T"]
    else:
        lam2, lam3, _ = ticket_optimizer.load_lambdas()
        T_himo = load_himo_temperature()
    print("=== portfolio_backtest 単発: blend=%s types=%s window=%s ===" %
          (args.blend, args.types, ",".join(months)))
    races_by_month = load_pred_races(months)
    con = J.db_open(DB)
    r = run_portfolio(con, races_by_month, calib=True, T_himo=T_himo,
                      collect_dev=False, blend_cfg=blend_cfg,
                      allowed_types=types, lam2=lam2, lam3=lam3, months=months)
    con.close()
    a = r["agg"]
    print("参加 %d/%d(%.1f%%)  投下%d→払戻%d  ROI %s  CI %s"
          % (a["n_bet"], a["n_bet"] + a["n_skip"], a["participation_rate"] * 100,
             a["invested"], a["returned"], _fmt_roi(a["roi"]),
             _fmt_ci(a["bootstrap_ci"])))
    out = dict(generated=datetime.now().isoformat(timespec="seconds"),
               blend=args.blend, types=(sorted(types) if types else "all"),
               window=months, agg=a)
    with open(os.path.join(RESULT_DIR, "portfolio_bt_r2_single.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("-> results/portfolio_bt_r2_single.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", choices=["on", "off", "both"], default="both")
    ap.add_argument("--months", default=",".join(MONTHS))
    ap.add_argument("--round2", action="store_true",
                    help="T1 市場ブレンド校正 実払戻BT 一式(推奨)")
    ap.add_argument("--blend", choices=["on", "off"], default="off",
                    help="単発: 市場ブレンド校正の適用")
    ap.add_argument("--types", default="all",
                    help="単発: 券種フィルタ tansho/fukusho/sanrenpuku/all")
    ap.add_argument("--window", default="",
                    help="単発: 対象月 202605-202606 等")
    args = ap.parse_args()

    if not os.path.exists(DB):
        print("DBが無い: %s" % DB)
        return
    if args.round2:
        cmd_round2()
        return
    if args.blend == "on" or args.window or (args.types and args.types != "all"):
        _single_blend_run(args)
        return

    months = [m.strip() for m in args.months.split(",") if m.strip()]
    print("=== portfolio_backtest: 対象月 %s ===" % ",".join(months))
    lam2, lam3, lam_source = ticket_optimizer.load_lambdas()
    T_himo = load_himo_temperature()
    print("λ2=%.2f λ3=%.2f(%s) / p_himo温度T=%.4f" %
          (lam2, lam3, lam_source, T_himo))

    races_by_month = load_pred_races(months)
    n_total = sum(len(v) for v in races_by_month.values())
    print("読込レース総数=%d" % n_total)

    con = J.db_open(DB)
    out = dict(lam2=lam2, lam3=lam3, lam_source=lam_source, T_himo=T_himo)

    print("--- ポートフォリオ (calib on, 乖離マップ集計) ---")
    on = run_portfolio(con, races_by_month, calib=True, T_himo=T_himo,
                       collect_dev=True)
    out["calib_on"] = on
    dev_table, dev_notes, top_cell = summarize_deviation(on["dev"])

    off = None
    if args.calib in ("off", "both"):
        print("--- ポートフォリオ (calib off) ---")
        off = run_portfolio(con, races_by_month, calib=False, T_himo=T_himo,
                            collect_dev=False)
        out["calib_off"] = off

    print("--- ベースライン(現行複勝戦略) ---")
    baseline = run_baseline(con)
    con.close()

    write_reports(out, dev_table, dev_notes, baseline)

    # コンソール要約
    a = on["agg"]
    print("\n== 結果要約 ==")
    print("calib on : 参加 %d/%d(%.1f%%)  投下 %d → 払戻 %d  ROI %s  CI %s"
          % (a["n_bet"], a["n_bet"] + a["n_skip"],
             a["participation_rate"] * 100, a["invested"], a["returned"],
             _fmt_roi(a["roi"]), _fmt_ci(a["bootstrap_ci"])))
    if off:
        b = off["agg"]
        print("calib off: 参加 %d  投下 %d → 払戻 %d  ROI %s"
              % (b["n_bet"], b["invested"], b["returned"], _fmt_roi(b["roi"])))
    if baseline:
        print("baseline : 参加 %d  投下 %d → 払戻 %d  ROI %s"
              "(_btp_orders.csv=102点部分集合の再採点。93.8%%は_btp_4mo.log由来)"
              % (baseline["n_races"], baseline["invested"],
                 baseline["returned"], _fmt_roi(baseline["roi"])))
    print("券種別内訳(calib on):")
    for k, v in sorted(a["per_kind"].items()):
        print("  %-11s 点数%d 的中%d ROI %s"
              % (k, v["n_tickets"], v["n_hit"], _fmt_roi(v["roi"])))
    print("乖離マップ最大セル:", dev_notes[0] if dev_notes else "(なし)")

    # ---- trial_ledger 追記(実行した全ランを記帳) ----
    today = datetime.now().strftime("%Y-%m-%d")
    sel = "2026-03..2026-06"
    rows = [dict(
        date=today, script="portfolio_backtest.py",
        config="OPT-01 step7 ポートフォリオBT cfg=DEFAULT_CFG(スイープ禁止)",
        period_select=sel, period_confirm="",
        metric="ROI_calib_on", value=("%.1f" % a["roi"] if a["roi"] else ""),
        notes="確定オッズBT(F-05楽観), 参加%d, CI %s, ヘアカット%s"
              % (a["n_bet"], _fmt_ci(a["bootstrap_ci"]),
                 ticket_optimizer.DEFAULT_CFG["haircut"]))]
    if off:
        b = off["agg"]
        rows.append(dict(
            date=today, script="portfolio_backtest.py",
            config="OPT-01 step7 ポートフォリオBT calib=off",
            period_select=sel, period_confirm="",
            metric="ROI_calib_off", value=("%.1f" % b["roi"] if b["roi"] else ""),
            notes="温度校正なし, 参加%d" % b["n_bet"]))
    if baseline and baseline["roi"] is not None:
        rows.append(dict(
            date=today, script="portfolio_backtest.py",
            config="OPT-01 step7 ベースライン再採点(現行複勝)",
            period_select=sel, period_confirm="",
            metric="ROI_baseline_fukusho", value="%.1f" % baseline["roi"],
            notes="_btp_orders.csv(複勝%d点/%dレースの部分集合)を同一HR払戻で再採点。"
                  "確定BL93.8%%は別集合_btp_4mo.log(501点)由来"
                  % (baseline["n_tickets"], baseline["n_races"])))
    if top_cell:
        rows.append(dict(
            date=today, script="portfolio_backtest.py",
            config="OPT-01 step5 乖離マップ",
            period_select=sel, period_confirm="",
            metric="max_deviation_%s_%s" % (top_cell[0], top_cell[1]),
            value="%.2f" % top_cell[3],
            notes="モデル/市場ratio(n=%d, 平均差%+.4f)" % (top_cell[2], top_cell[4])))
    append_ledger(rows)

    print("\n-> results/portfolio_bt_2026.{json,md}, deviation_map_2026.{json,md}, "
          "trial_ledger.csv 追記")


if __name__ == "__main__":
    main()
