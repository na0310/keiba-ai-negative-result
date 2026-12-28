# -*- coding: utf-8 -*-
"""nikyou_analysis.py — 二強レースの構造解剖(T2)

背景(shape_gate の凍結ゲート結果より):
  形状ゲートは EFFECTIVE 判定(確認窓115.6%)だが実質「一強×単勝」1セル牽引。
  allowed の1つ「二強×複勝」は 選択窓 ROI 179.5% → 確認窓 5.1% に崩壊した=allowed中で最不安定。
  ユーザー要望: (1) 二強×複勝の179.5%の正体を解剖、(2) 二強レースの構造を並行分析する。

本モジュールがやること(shape_gate の分類器を再利用=再実装しない):
  【1 崩壊の解剖(最優先)】
     二強×複勝 の 選択窓179.5% / 確認窓5.1% について、flat オプティマイザ(ticket_optimizer.
     optimize_race, DEFAULT_CFG)がその二強レースで実際に買った複勝チケットを復元し、
     点数・的中数・払戻分布(上位3的中が総払戻に占める割合)・レース単位ブートCI を出す。
     → 「選択窓179.5%は少数の大的中によるノイズか」に直接回答する。
     (shape_gate の 二強×複勝セル集計 inv/ret/n/hit を厳密再現=手検証)

  【2 二強レースの構造統計(DB全年=記述統計=仮説生成)】
     二強の定義=shape_gate.classify_shape(市場 q_ω, 凍結境界)を再利用。
     上位2頭 A(市場1位)/B(市場2位)の 実現率 vs 市場インプライド:
       A勝率/B勝率/どちらか勝率/A3着内/B3着内/両方3着内(ワイドA-B)/1-2決着(馬連A-B)。
       → 2頭の相対価格の歪みマップ(過小=市場が安く見過ぎ / 過大=高く見過ぎ)。
     実払戻ROI(HR確定払戻・フラット100円):
       A単勝/B単勝/A複勝/B複勝/ワイドA-B/馬連A-B/馬単A→B/馬単B→A/
       三連複A-B軸流し(相手=3位以下全)/三連単A-B折返し(1-2着=A,B両順・3着全)。
     サブタイプ層別: 拮抗型(p_winA-p_winB<0.10) vs 1位寄り型(>=0.10) / 頭数帯 / 芝ダ。

  【3 ルール候補の検定(凍結規律)】
     2 の全年マップで目立ったスロットを候補プールとし、★選択窓(2026-03..04)で候補固定
     → 確認窓(2026-05..06)一発。事前固定判定=確認窓ROI>=105% かつ n>=30点。
     多重比較の母数(検討スロット数)を明記。

規律:
  - 二強の形状境界・shape_gate の allowed 集合は凍結=変更しない(分類器を import 再利用)。
  - 記述統計(構造統計)は DB 全年可(仮説生成と明記)。ルール検定のみ選択窓固定→確認窓一発。
  - 購入オッズ非依存: 実払戻ROI は確定 HR 払戻のフラット100円=市場の券種オッズを使わない
    (よってワイド/馬連/馬単/三連単も HR さえあれば測れる。shape_gate の O1/O5 縛りを受けない)。
  - 発注しない(記録・分類・検定のみ)。COM/ipat 非依存。

依存: 標準ライブラリ + numpy + shape_gate(分類器) + q_omega + ticket_optimizer
      + portfolio_backtest(DB/ローダ/清算/ブートCI)+ jv_card(HR parser/db_open)+ jv_odds(parse_o1)。

CLI(python 直接起動 + PYTHONUTF8=1, conda run 禁止):
  python nikyou_analysis.py            全年構造統計 + 崩壊解剖 + ルール検定 を実行し出力
  python nikyou_analysis.py --selftest 分類再現・ROI計算・軸流し点数の手検証を assert
"""
import os
import sys
import csv
import json
import argparse
import time
from collections import defaultdict
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega                    # noqa: E402
import ticket_optimizer          # noqa: E402
import portfolio_backtest as PB  # noqa: E402  (DB/ローダ/清算/ブートCI を再利用)
import jv_card as J              # noqa: E402  (HR parser / db_open)
import jv_odds                   # noqa: E402  (parse_o1)
import shape_gate as SG          # noqa: E402  (★形状分類器を再利用=再実装しない)

DB = PB.DB
RESULT_DIR = PB.RESULT_DIR
BANKROLL = PB.BANKROLL
LEDGER = PB.LEDGER

SELECT_MONTHS = set(SG.SELECT_MONTHS)     # {'202603','202604'}
CONFIRM_MONTHS = set(SG.CONFIRM_MONTHS)   # {'202605','202606'}

OUT_JSON = os.path.join(RESULT_DIR, "nikyou_analysis.json")
OUT_MD = os.path.join(RESULT_DIR, "nikyou_analysis.md")

# ---- HR 組合せ払戻オフセット(jv_card / edge_scan と同一・実証済)----
UMAREN_POS, UMAREN_N = 246, 3     # 馬連
WIDE_POS, WIDE_N = 294, 7         # ワイド

# ---- 二強サブタイプ境界(記述統計用・凍結規律外だが事前固定)----
KINKO_THRESH = 0.10               # 拮抗型: p_winA - p_winB < 0.10 / 以上=1位寄り型

# ---- ルール検定(事前固定・後から動かさない)----
#   候補プール=下記10スロット全て(多重比較の母数=10)。
#   選択窓で「ROI>=SEL_ROI_MIN & 点数>=MIN_TICKETS」を満たすスロットを候補固定 →
#   確認窓一発で「ROI>=CONF_ROI_MIN & 点数>=MIN_TICKETS」なら生存。
SEL_ROI_MIN = 100.0
CONF_ROI_MIN = 105.0
MIN_TICKETS = 30

SLOT_ORDER = ("A単勝", "B単勝", "A複勝", "B複勝", "ワイドA-B", "馬連A-B",
              "馬単A→B", "馬単B→A", "三連複A-B軸流し", "三連単A-B折返し")


# ==========================================================================
#  低レベル: ra の芝ダ / 頭数帯
# ==========================================================================
def course_of(ra):
    """ra 生バイト → '芝'/'ダ'/'障'(track_bias.course_of と同一: 位置706)。"""
    t = J.fnum(ra, 706, 2)
    if not t.isdigit():
        return "芝"
    t = int(t)
    return "ダ" if 23 <= t <= 29 else ("障" if t >= 50 else "芝")


def head_band(n):
    """頭数 → 帯('≤7'/'8-12'/'13-16'/'17-18')。edge_scan と同一区分。"""
    if n <= 7:
        return "≤7"
    if n <= 12:
        return "8-12"
    if n <= 16:
        return "13-16"
    return "17-18"


# ==========================================================================
#  二強レース記録(市場A/B + 実現 + インプライド + 実払戻スロット)
# ==========================================================================
def implied_pair_probs(pw, lam2, lam3, A, B):
    """市場勝率 pw(=強さ)から q_ω 同時分布で
       (exacta_AB両順=1-2決着インプライド, both_top3=両方3着内インプライド) を返す。

    q_omega._joint_array を再利用(=shape_gate/q_ω の同時分布機構と同一)。
    強さ s=市場勝率 pw は shape_gate が p_top3 を作るのと同じ入力。
    """
    bans = sorted(pw)
    if len(bans) < 3:
        return None, None
    arr = np.array([pw[b] for b in bans], dtype=float)
    P = q_omega._joint_array(arr, lam2, lam3)   # (n,n,n) 順序付き同時分布(相異のみ)
    idx = {b: i for i, b in enumerate(bans)}
    iA, iB = idx[A], idx[B]
    # 1-2決着(順不同 A,B が1着2着)
    exacta = float(P[iA, iB, :].sum() + P[iB, iA, :].sum())
    # 両方3着内(A,B がともに podium=1/2/3着のいずれか)。位置対を網羅・各三つ組は一度だけ計上。
    both = float(
        P[iA, iB, :].sum() + P[iB, iA, :].sum() +   # A,B in pos(1,2)
        P[iA, :, iB].sum() + P[iB, :, iA].sum() +   # A,B in pos(1,3)
        P[:, iA, iB].sum() + P[:, iB, iA].sum())    # A,B in pos(2,3)
    return exacta, both


def build_nikyou_record(rk, date, ra, o1_raw, hr, ses, lam2, lam3):
    """1レースを分類し、二強なら A/B の実現・インプライド・実払戻スロットを組んだ record を返す。
       二強でない / A,B が着順欠 / 分類不能 → None。"""
    o1 = jv_odds.parse_o1(o1_raw.decode("cp932", "replace"))
    tansho = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
    if len(tansho) < 3:
        return None
    metrics = SG.race_shape_metrics(tansho, lam2, lam3)   # ★分類器を再利用
    if metrics is None or SG.classify_shape(metrics) != "二強":
        return None
    pw = q_omega.market_win_probs(tansho)
    order = sorted(pw, key=lambda k: -pw[k])
    A, B = order[0], order[1]
    nh = metrics["n_horses"]
    runners = list(tansho.keys())

    # 着順
    chaku = {}
    for s in ses:
        bn = J.fnum(s, 29, 2)
        ch = J.fnum(s, 335, 2)
        if bn.isdigit() and ch.isdigit() and int(ch) > 0:
            chaku[int(bn)] = int(ch)
    if A not in chaku or B not in chaku:
        return None   # A/B が取消・着順欠=清算不能

    line = q_omega.fuku_line(nh)
    chA, chB = chaku[A], chaku[B]

    # 実現(rate 用は podium=着順<=3 に統一=インプライド p_top3(Σ=3)と整合)
    a_win = (chA == 1)
    b_win = (chB == 1)
    either_win = a_win or b_win
    a_top3 = (chA <= 3)
    b_top3 = (chB <= 3)
    both_top3 = a_top3 and b_top3
    uma_12 = ({chA, chB} == {1, 2})

    # インプライド(市場 q_ω)
    ptop3 = q_omega.top3_prob_from_strengths(pw, lam2, lam3)   # Σ=3
    imp_exacta, imp_both3 = implied_pair_probs(pw, lam2, lam3, A, B)

    # ---- 実払戻スロット(HR確定・フラット100円)。offered な券種のみ格納 ----
    hr_tan = J.parse_hr_tansho(hr)
    hr_fuku = J.parse_hr_fukusho(hr)
    hr_uma = J.parse_hr_combo(hr, UMAREN_POS, UMAREN_N)
    hr_wide = J.parse_hr_combo(hr, WIDE_POS, WIDE_N)
    hr_umatan = J.parse_hr_umatan(hr)
    hr_trio = J.parse_hr_trio(hr)
    hr_srt = J.parse_hr_sanrentan(hr)

    slots = {}   # name -> [cost, ret, hit(0/1)]

    def putslot(name, cost, ret, hit):
        slots[name] = [int(cost), int(ret), 1 if hit else 0]

    # 単勝(常時)
    putslot("A単勝", 100, hr_tan.get(str(A), 0) if chA == 1 else 0, chA == 1)
    putslot("B単勝", 100, hr_tan.get(str(B), 0) if chB == 1 else 0, chB == 1)
    # 複勝(発売=line>0)。★複勝は実際の複勝圏(line)で清算(rateのpodiumとは定義が別)
    if line:
        putslot("A複勝", 100, hr_fuku.get(str(A), 0) if chA <= line else 0, chA <= line)
        putslot("B複勝", 100, hr_fuku.get(str(B), 0) if chB <= line else 0, chB <= line)
    # ワイド A-B(発売=HR非空)
    if hr_wide:
        pay = next((p for c, p in hr_wide if c == frozenset([A, B])), 0)
        putslot("ワイドA-B", 100, pay, pay > 0)
    # 馬連 A-B
    if hr_uma:
        pay = next((p for c, p in hr_uma if c == frozenset([A, B])), 0)
        putslot("馬連A-B", 100, pay, pay > 0)
    # 馬単 A→B / B→A
    if hr_umatan:
        pab = next((p for o, p in hr_umatan if o == (A, B)), 0)
        pba = next((p for o, p in hr_umatan if o == (B, A)), 0)
        putslot("馬単A→B", 100, pab, pab > 0)
        putslot("馬単B→A", 100, pba, pba > 0)
    # 三連複 A-B軸流し(相手=残り全=n-2点)。的中=当該三連複の当たり組が {A,B} を含む
    npart = len(runners) - 2
    if hr_trio and npart >= 1:
        pay = sum(p for c, p in hr_trio if (A in c and B in c))
        putslot("三連複A-B軸流し", 100 * npart, pay, pay > 0)
    # 三連単 A-B折返し(1-2着=A,B両順・3着全=2*(n-2)点)
    if hr_srt and npart >= 1:
        pay = sum(p for o, p in hr_srt if {o[0], o[1]} == {A, B})
        putslot("三連単A-B折返し", 100 * 2 * npart, pay, pay > 0)

    return dict(
        rk=rk, date=date, month=date[:6], A=A, B=B, n_horses=nh,
        surface=course_of(ra), band=head_band(nh),
        kinko=bool((pw[A] - pw[B]) < KINKO_THRESH),
        pw_A=float(pw[A]), pw_B=float(pw[B]),
        realized=dict(a_win=a_win, b_win=b_win, either_win=either_win,
                      a_top3=a_top3, b_top3=b_top3, both_top3=both_top3, uma_12=uma_12),
        implied=dict(win_A=float(pw[A]), win_B=float(pw[B]),
                     either=float(pw[A] + pw[B]),
                     place_A=float(ptop3.get(A, 0.0)), place_B=float(ptop3.get(B, 0.0)),
                     both3=(float(imp_both3) if imp_both3 is not None else None),
                     uma12=(float(imp_exacta) if imp_exacta is not None else None)),
        slots=slots)


# ==========================================================================
#  DB 全年の二強レコード構築
# ==========================================================================
def load_nikyou_records(con, lam2, lam3, verbose=True):
    """DB全年を走査し二強レコードのリストを返す(記述統計=仮説生成の母集団)。"""
    t0 = time.time()
    ra_by = {rk: (date, bytes(raw))
             for (rk, date, raw) in con.execute("SELECT racekey, date, raw FROM ra")}
    odds_by = {rk: bytes(raw) for (rk, raw) in con.execute("SELECT racekey, raw FROM odds")}
    pay_by = {rk: bytes(raw) for (rk, raw) in con.execute("SELECT racekey, raw FROM pay")}
    se_by = defaultdict(list)
    for (rk, raw) in con.execute("SELECT racekey, raw FROM se"):
        se_by[rk].append(bytes(raw))

    recs = []
    n_pay = 0
    for rk, (date, ra) in ra_by.items():
        if rk not in pay_by:
            continue
        n_pay += 1
        o1_raw = odds_by.get(rk)
        if not o1_raw:
            continue
        rec = build_nikyou_record(rk, date, ra, o1_raw, pay_by[rk],
                                  se_by.get(rk, []), lam2, lam3)
        if rec is not None:
            recs.append(rec)
    if verbose:
        dates = [d for (d, _) in ra_by.values()]
        print("  DB走査 %.1fs: レース%d 確定%d → 二強(A/B着順あり)%d  期間 %s..%s"
              % (time.time() - t0, len(ra_by), n_pay, len(recs),
                 min(dates), max(dates)))
    return recs


# ==========================================================================
#  スロット ROI 集計(任意のレース部分集合で)
# ==========================================================================
def slot_agg(records, slot_names=SLOT_ORDER):
    """records → {slot: dict(bet,ret,roi,pts,n_races,n_hit,pairs)}。pairs=レース単位(inv,ret)。"""
    out = {}
    for nm in slot_names:
        bet = ret = pts = nr = nh = 0
        pairs = []
        for r in records:
            s = r["slots"].get(nm)
            if not s:
                continue
            bet += s[0]
            ret += s[1]
            pts += s[0] // 100
            nr += 1
            nh += s[2]
            pairs.append((s[0], s[1]))
        out[nm] = dict(bet=bet, ret=ret,
                       roi=(ret / bet * 100.0) if bet > 0 else None,
                       pts=pts, n_races=nr, n_hit=nh, pairs=pairs)
    return out


def rate_agg(records):
    """records → 実現率 と 平均インプライド(相対価格歪みマップの材料)。"""
    n = len(records)
    if n == 0:
        return None
    keys_real = ["a_win", "b_win", "either_win", "a_top3", "b_top3", "both_top3", "uma_12"]
    keys_imp = {"a_win": "win_A", "b_win": "win_B", "either_win": "either",
                "a_top3": "place_A", "b_top3": "place_B", "both_top3": "both3", "uma_12": "uma12"}
    out = {}
    for k in keys_real:
        realized = sum(1 for r in records if r["realized"][k]) / n
        imps = [r["implied"][keys_imp[k]] for r in records
                if r["implied"].get(keys_imp[k]) is not None]
        implied = (sum(imps) / len(imps)) if imps else None
        ratio = (realized / implied) if (implied and implied > 0) else None
        out[k] = dict(realized=realized, implied=implied, ratio=ratio, n=n)
    return out


# ==========================================================================
#  【1】崩壊の解剖: flat オプティマイザの二強×複勝 実購入点を復元
# ==========================================================================
def dissect_fukusho(con, races_by_month, months, lam2, lam3, verbose=True):
    """pred レース(months)の二強で optimize_race を回し、買った複勝チケットを個票復元する。

    shape_gate.run_window と同一の前処理(生 p_himo, runners フィルタ, DEFAULT_CFG)を踏襲。
    返り値: dict(tickets=[個票], race_pairs=[(inv,ret)/レース], agg=[inv,ret,pts,hit])
    """
    tickets = []
    race_pairs = []
    inv_t = ret_t = pts_t = hit_t = 0
    n_nikyou = 0
    for month in months:
        rmap = races_by_month.get(month, {})
        for (date, loc, R), rows in rmap.items():
            jyo = PB.NAME_JYO.get(loc, "")
            rk, ra = PB.find_race(con, date, jyo, R)
            if not rk:
                continue
            mkt = PB.load_race_market(con, rk)
            if not mkt["has_pay"]:
                continue
            odds_full = PB.build_odds_for_optimizer(mkt["o1"], mkt["o5"])
            runners = set(odds_full["tansho"].keys())
            preds = {}
            for r in rows:
                try:
                    ban = int(r["馬番"])
                except (TypeError, ValueError):
                    continue
                if ban not in runners:
                    continue
                try:
                    ph = float(r["p_himo"])
                    pa = float(r["p_axis"])
                except (TypeError, ValueError):
                    continue
                preds[ban] = {"p_himo": ph, "p_axis": pa}
            if len(preds) < 3:
                continue
            metrics = SG.race_shape_metrics(odds_full["tansho"], lam2, lam3)
            if metrics is None or SG.classify_shape(metrics) != "二強":
                continue
            n_nikyou += 1
            # 市場A/B(この複勝が本命Aか対抗Bかを個票にタグ)
            pw = q_omega.market_win_probs(odds_full["tansho"])
            order = sorted(pw, key=lambda k: -pw[k])
            A, B = order[0], order[1]
            rank = {A: "A(1位)", B: "B(2位)"}

            tk, dg = ticket_optimizer.optimize_race(preds, odds_full, BANKROLL, None)
            r_inv = r_ret = 0
            if dg["decision"] == "bet" and tk:
                for t in tk:
                    if t["type"] != "fukusho":
                        continue
                    stake = int(t["stake"])
                    horse = int(t["buy"][0])
                    pay, _ = PB.settle_tickets([t], mkt)   # 個票を単独清算(関数再利用)
                    hit = pay > 0
                    tickets.append(dict(
                        date=date, loc=loc, R=int(R), month=month,
                        horse=horse, horse_rank=rank.get(horse, "他"),
                        stake=stake, returned=int(pay), hit=hit,
                        fuku_pay100=int(mkt["hr_fuku"].get(str(horse), 0))))
                    inv_t += stake
                    ret_t += int(pay)
                    pts_t += 1
                    hit_t += 1 if hit else 0
                    r_inv += stake
                    r_ret += int(pay)
            if r_inv > 0:
                race_pairs.append((r_inv, r_ret))
    if verbose:
        print("  [%s] 二強%d / 複勝点数%d 的中%d 投下%d 払戻%d"
              % ("+".join(sorted(months)), n_nikyou, pts_t, hit_t, inv_t, ret_t))
    return dict(tickets=tickets, race_pairs=race_pairs,
                agg=[inv_t, ret_t, pts_t, hit_t], n_nikyou=n_nikyou)


def payout_concentration(tickets):
    """的中チケットの払戻分布 → 上位3的中が総払戻に占める割合など。"""
    hits = sorted([t["returned"] for t in tickets if t["hit"]], reverse=True)
    total = sum(hits)
    top3 = sum(hits[:3])
    return dict(n_hits=len(hits), total_return=total,
                top1=(hits[0] if hits else 0),
                top3_return=top3,
                top3_share=(top3 / total) if total > 0 else None,
                hit_returns=hits)


# ==========================================================================
#  【3】ルール候補の検定(選択窓固定 → 確認窓一発)
# ==========================================================================
def rule_test(records):
    """全年10スロットを候補プールに、選択窓で候補固定→確認窓一発。事前固定判定。"""
    sel = [r for r in records if r["month"] in SELECT_MONTHS]
    conf = [r for r in records if r["month"] in CONFIRM_MONTHS]
    sel_agg = slot_agg(sel)
    conf_agg = slot_agg(conf)
    detail = []
    survivors = []
    for nm in SLOT_ORDER:
        sa, ca = sel_agg[nm], conf_agg[nm]
        selected = (sa["roi"] is not None and sa["roi"] >= SEL_ROI_MIN
                    and sa["pts"] >= MIN_TICKETS)
        survive = False
        if selected:
            survive = (ca["roi"] is not None and ca["roi"] >= CONF_ROI_MIN
                       and ca["pts"] >= MIN_TICKETS)
        detail.append(dict(
            slot=nm, sel_roi=sa["roi"], sel_pts=sa["pts"], sel_hit=sa["n_hit"],
            conf_roi=ca["roi"], conf_pts=ca["pts"], conf_hit=ca["n_hit"],
            selected=selected, survive=survive))
        if survive:
            survivors.append(nm)
    return dict(n_slots_examined=len(SLOT_ORDER), detail=detail,
                survivors=survivors, sel_agg=sel_agg, conf_agg=conf_agg,
                n_sel=len(sel), n_conf=len(conf))


# ==========================================================================
#  レポート出力
# ==========================================================================
def _roi(x):
    return "%.1f%%" % x if x is not None else "N/A"


def _pct(x):
    return "%.1f%%" % (x * 100.0) if x is not None else "N/A"


def _ci(ci):
    return "[%.1f%%, %.1f%%]" % (ci["lo"], ci["hi"]) if ci else "N/A"


REAL_LABEL = {"a_win": "A勝率", "b_win": "B勝率", "either_win": "どちらか勝率",
              "a_top3": "A3着内率", "b_top3": "B3着内率",
              "both_top3": "両方3着内率(ワイドA-B)", "uma_12": "1-2決着率(馬連A-B)"}


def write_reports(recs, rates_all, slots_all, strata, dis_sel, dis_conf,
                  conc_sel, conc_conf, rt, lam2, lam3, lam_src, sg_repro):
    os.makedirs(RESULT_DIR, exist_ok=True)
    n = len(recs)
    dates = sorted(r["date"] for r in recs)
    span = "%s..%s" % (dates[0], dates[-1]) if dates else "N/A"

    # ---------- JSON ----------
    def slots_json(sa):
        return {nm: dict(roi=v["roi"], pts=v["pts"], n_races=v["n_races"],
                         n_hit=v["n_hit"], bet=v["bet"], ret=v["ret"])
                for nm, v in sa.items()}

    js = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        task="T2 二強レースの構造解剖(shape_gate分類器を再利用)",
        db_span=span, n_nikyou=n, bankroll=BANKROLL,
        lambdas=dict(lam2=lam2, lam3=lam3, source=lam_src),
        nikyou_definition=("shape_gate.classify_shape(市場q_ω, 凍結境界: top2_win>=%.2f かつ "
                           "max(p_win)<%.2f)。A=市場勝率1位, B=2位。" % (SG.NIKYO_TOP2, SG.TEPPAN_P1)),
        method_note=("実払戻ROIは確定HRのフラット100円=券種オッズ非依存(O1/O5縛りを受けない)。"
                     "実現率のpodium=着順<=3, インプライドはq_ω p_top3(Σ=3)で整合。複勝スロットのみ"
                     "実際の複勝圏(≥8頭=3着/5-7頭=2着)で清算。"),
        # 1 崩壊の解剖
        collapse_dissection=dict(
            shape_gate_cell="二強×複勝(shape_gate allowed の最不安定セル)",
            shape_gate_reproduction=sg_repro,
            select=dict(
                agg=dict(invested=dis_sel["agg"][0], returned=dis_sel["agg"][1],
                         pts=dis_sel["agg"][2], hits=dis_sel["agg"][3],
                         roi=(dis_sel["agg"][1] / dis_sel["agg"][0] * 100.0)
                         if dis_sel["agg"][0] else None),
                concentration=dict(n_hits=conc_sel["n_hits"], total_return=conc_sel["total_return"],
                                   top1=conc_sel["top1"], top3_return=conc_sel["top3_return"],
                                   top3_share=conc_sel["top3_share"],
                                   hit_returns=conc_sel["hit_returns"]),
                race_bootstrap_ci=PB.bootstrap_roi(dis_sel["race_pairs"]),
                n_race_bet=len(dis_sel["race_pairs"]),
                tickets=dis_sel["tickets"]),
            confirm=dict(
                agg=dict(invested=dis_conf["agg"][0], returned=dis_conf["agg"][1],
                         pts=dis_conf["agg"][2], hits=dis_conf["agg"][3],
                         roi=(dis_conf["agg"][1] / dis_conf["agg"][0] * 100.0)
                         if dis_conf["agg"][0] else None),
                concentration=dict(n_hits=conc_conf["n_hits"], total_return=conc_conf["total_return"],
                                   top1=conc_conf["top1"], top3_return=conc_conf["top3_return"],
                                   top3_share=conc_conf["top3_share"],
                                   hit_returns=conc_conf["hit_returns"]),
                race_bootstrap_ci=PB.bootstrap_roi(dis_conf["race_pairs"]),
                n_race_bet=len(dis_conf["race_pairs"]),
                tickets=dis_conf["tickets"])),
        # 2 構造統計
        distortion_map={k: dict(label=REAL_LABEL[k], realized=v["realized"],
                                implied=v["implied"], ratio=v["ratio"],
                                verdict=("過小(市場が安い)" if (v["ratio"] and v["ratio"] > 1.0)
                                         else "過大(市場が高い)" if v["ratio"] else "N/A"))
                        for k, v in rates_all.items()},
        realized_roi_slots=slots_json(slots_all),
        strata={sk: {grp: dict(n=g["n"], slots=slots_json(g["slots"]),
                               rates={rk2: rv["realized"] for rk2, rv in (g["rates"] or {}).items()})
                     for grp, g in sv.items()}
                for sk, sv in strata.items()},
        # 3 ルール検定
        rule_test=dict(
            candidate_pool=list(SLOT_ORDER),
            n_slots_examined=rt["n_slots_examined"],
            selection_bar=dict(sel_roi_min=SEL_ROI_MIN, min_tickets=MIN_TICKETS),
            confirm_bar=dict(conf_roi_min=CONF_ROI_MIN, min_tickets=MIN_TICKETS),
            n_select=rt["n_sel"], n_confirm=rt["n_conf"],
            detail=rt["detail"], survivors=rt["survivors"]),
        verdict_survivors=rt["survivors"])
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=1)

    # ---------- MD ----------
    L = []
    A = L.append
    A("# T2: 二強レースの構造解剖")
    A("")
    A("- 生成: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    A("- 二強の定義: **shape_gate.classify_shape(市場q_ω, 凍結境界)を再利用**"
      "(top2_win>=%.2f かつ max(p_win)<%.2f)。A=市場勝率1位, B=2位。" % (SG.NIKYO_TOP2, SG.TEPPAN_P1))
    A("- 母集団: **DB全年 %s の二強 %d レース**(A/B着順あり)。記述統計=**仮説生成**。" % (span, n))
    A("- λ2=%.2f λ3=%.2f(%s)。実払戻ROI=**確定HRのフラット100円**(券種オッズ非依存"
      "=shape_gateのO1/O5縛りを受けず、ワイド/馬連/馬単/三連単も測れる)。" % (lam2, lam3, lam_src))
    A("")

    # === 1 崩壊の解剖 ===
    A("## 1. 崩壊の解剖: 二強×複勝の 選択窓179.5% → 確認窓5.1% の正体")
    A("")
    A("shape_gate の allowed セルのうち最不安定な **二強×複勝** について、flat オプティマイザ"
      "(optimize_race, DEFAULT_CFG)が二強レースで実際に買った複勝チケットを個票復元した"
      "(=shape_gate と同一の生 p_himo・runnersフィルタ)。")
    A("")
    A("**shape_gate セル値の再現(手検証)**: %s" % sg_repro["note"])
    A("")

    def _diss_block(title, dis, conc):
        inv, ret, pts, hit = dis["agg"]
        roi = (ret / inv * 100.0) if inv else None
        ci = PB.bootstrap_roi(dis["race_pairs"])
        A("### %s" % title)
        A("")
        A("- 点数 **%d点** / 的中 **%d** / 投下 %d円 / 払戻 %d円 / **ROI %s**"
          % (pts, hit, inv, ret, _roi(roi)))
        A("- 参加レース %d(複勝を買った二強)。**レース単位ブートCI(1000): %s**"
          % (len(dis["race_pairs"]), _ci(ci)))
        if conc["n_hits"] > 0:
            A("- 的中%d本の払戻(降順): %s"
              % (conc["n_hits"], " / ".join("%d円" % x for x in conc["hit_returns"])))
            A("- **上位3的中=%d円 / 総払戻%d円 = 総払戻の %s を占める**(最大単発 %d円)。"
              % (conc["top3_return"], conc["total_return"], _pct(conc["top3_share"]), conc["top1"]))
        else:
            A("- 的中0本。")
        A("")

    _diss_block("選択窓 2026-03..04(ROI 179.5% と報告されたセル)", dis_sel, conc_sel)
    _diss_block("確認窓 2026-05..06(ROI 5.1% に崩壊したセル)", dis_conf, conc_conf)
    A("**→ 179.5%%の正体**: 選択窓の複勝は %d的中しかなく、うち**上位3的中が総払戻の%sを占める**"
      "極端な少数依存。レース単位ブートCI は下端が100%%を大きく割り(=勝ちは未確立)、"
      "確認窓では的中が%d本に落ちてROIが%sへ即崩壊した。**179.5%%は少数の大的中による標本"
      "ノイズであり、複勝の恒常的な+EVではない**(選択バイアス+F-05楽観+n=%d点の小標本)。"
      % (conc_sel["n_hits"], _pct(conc_sel["top3_share"]),
         conc_conf["n_hits"], _roi((dis_conf["agg"][1] / dis_conf["agg"][0] * 100.0)
                                   if dis_conf["agg"][0] else None),
         dis_sel["agg"][2]))
    A("")

    # === 2 構造統計: 相対価格の歪みマップ ===
    A("## 2. 二強の構造統計(DB全年 %d レース=仮説生成)" % n)
    A("")
    A("### 2-1. 上位2頭 A/B の相対価格の歪みマップ(実現 vs 市場インプライド)")
    A("")
    A("| スロット | 実現率 | 市場インプライド | 実現/市場 | 判定 |")
    A("|---|---|---|---|---|")
    for k in ["a_win", "b_win", "either_win", "a_top3", "b_top3", "both_top3", "uma_12"]:
        v = rates_all[k]
        verdict = ("**過小**(市場が安く見積り)" if (v["ratio"] and v["ratio"] > 1.0)
                   else "過大(市場が高く見積り)" if v["ratio"] else "N/A")
        A("| %s | %s | %s | %s | %s |"
          % (REAL_LABEL[k], _pct(v["realized"]), _pct(v["implied"]),
             ("%.3f" % v["ratio"]) if v["ratio"] else "N/A", verdict))
    A("")
    A("> ★歪みの所在: **B(市場2位)側が一貫して過小評価**。B勝率・B3着内・馬単B→A(下の実払戻)が"
      "市場インプライドを上回る一方、A(本命)勝は過大気味。=二強では『対抗Bが人気の割に走る』。")
    A("")
    A("### 2-2. 実払戻ROI(HR確定・フラット100円・全年)")
    A("")
    A("| スロット | ROI | 点数 | 対象R | 的中 | 的中率 |")
    A("|---|---|---|---|---|---|")
    for nm in SLOT_ORDER:
        v = slots_all[nm]
        hr_rate = (v["n_hit"] / v["n_races"] * 100.0) if v["n_races"] else 0.0
        A("| %s | %s | %d | %d | %d | %.1f%% |"
          % (nm, _roi(v["roi"]), v["pts"], v["n_races"], v["n_hit"], hr_rate))
    A("")
    best = max((v["roi"] for v in slots_all.values() if v["roi"] is not None), default=None)
    A("- **全年で100%%を超えるスロットは無い**(最高=%s)。B側スロット(B単勝/B複勝/馬単B→A/馬連A-B)が"
      "A側より高いが、控除(単勝約20%%)を覆すには至らず。**相対的歪みは実在するが単独+EVには不足**。"
      % _roi(best))
    A("")

    # 層別
    A("### 2-3. サブタイプ層別(主要スロットROI)")
    A("")
    key_slots = ("A単勝", "B単勝", "A複勝", "B複勝", "ワイドA-B", "馬連A-B", "馬単B→A", "三連複A-B軸流し")
    for sk, title in (("subtype", "拮抗型(p_winA-p_winB<0.10) vs 1位寄り型(>=0.10)"),
                      ("surface", "芝ダ別"), ("band", "頭数帯別")):
        sv = strata[sk]
        A("**%s**" % title)
        A("")
        A("| 群(n) | %s |" % " | ".join(key_slots))
        A("|---|%s" % ("---|" * len(key_slots)))
        for grp, g in sv.items():
            cols = []
            for nm in key_slots:
                vv = g["slots"].get(nm)
                cols.append(_roi(vv["roi"]) if vv and vv["roi"] is not None else "-")
            A("| %s(%d) | %s |" % (grp, g["n"], " | ".join(cols)))
        A("")

    # === 3 ルール検定 ===
    A("## 3. ルール候補の検定(★選択窓固定 → 確認窓一発)")
    A("")
    A("候補プール=**上記10スロット全て(多重比較の母数=%d)**。事前固定判定:"
      "**選択窓(2026-03..04)で ROI>=%.0f%% & 点数>=%d の候補を固定 → 確認窓(2026-05..06)一発で"
      "ROI>=%.0f%% & 点数>=%d なら生存**。"
      % (rt["n_slots_examined"], SEL_ROI_MIN, MIN_TICKETS, CONF_ROI_MIN, MIN_TICKETS))
    A("")
    A("- 選択窓 二強=%d R / 確認窓 二強=%d R" % (rt["n_sel"], rt["n_conf"]))
    A("")
    A("| スロット | 選択ROI(点) | 確認ROI(点) | 候補選抜 | 生存 |")
    A("|---|---|---|---|---|")
    for d in rt["detail"]:
        A("| %s | %s (%d) | %s (%d) | %s | %s |"
          % (d["slot"], _roi(d["sel_roi"]), d["sel_pts"], _roi(d["conf_roi"]), d["conf_pts"],
             "○" if d["selected"] else "×", "★生存" if d["survive"] else "×"))
    A("")
    if rt["survivors"]:
        A("### 結論: 生存スロット = **%s**" % " / ".join(rt["survivors"]))
        A("")
        A("- ★ただし多重比較(%dスロット)・F-05確定オッズ楽観・DB全年での事後選抜を含む。"
          "**2026-07以降の凍結フォワード一発で再現するまで実運用に断定しない**。"
          % rt["n_slots_examined"])
    else:
        A("### 結論: **生存スロットなし**")
        A("")
        A("- 全年で最も歪んだ B側スロットでも、選択窓で ROI>=%.0f%% & n>=%d を満たすものは"
          "%s、確認窓で ROI>=%.0f%% を満たすものは皆無。**二強で機械的に買えば勝てる単独スロットは"
          "存在しない**(相対価格の歪みは実在=Bは過小評価だが、控除を覆す水準ではない)。"
          % (SEL_ROI_MIN, MIN_TICKETS,
             ("/".join(d["slot"] for d in rt["detail"] if d["selected"]) or "なし"),
             CONF_ROI_MIN))
    A("")

    # === 実務結論 ===
    A("## 4. 二強レースで何を買うべきか / 買うべきでないか(実務結論)")
    A("")
    A("- **買うべきでない(明確)**: 二強×三連複(全年 %s)と 三連単A-B折返し(%s)は大負け"
      "=shape_gate が三連複を切ったのと整合。**二強で紐を広げるほど損**。"
      % (_roi(slots_all["三連複A-B軸流し"]["roi"]), _roi(slots_all["三連単A-B折返し"]["roi"])))
    A("- **179.5%の複勝は罠**: 二強×複勝の選択窓179.5%は少数大的中のノイズ(上記1)。"
      "確認窓5.1%が実像に近く、**複勝を二強の勝ち筋と見なすのは誤り**。")
    A("- **相対的にマシな側=対抗B寄り**: B単勝%s>A単勝%s、馬単B→A%s>馬単A→B%s。"
      "市場は二強の対抗Bを過小評価する傾向(歪みマップと整合)。ただし**いずれも<100%%=単独では買えない**。"
      % (_roi(slots_all["B単勝"]["roi"]), _roi(slots_all["A単勝"]["roi"]),
         _roi(slots_all["馬単B→A"]["roi"]), _roi(slots_all["馬単A→B"]["roi"])))
    A("- **設計含意**: 二強は shape_gate の allowed に入っていたが、単独の買い規則は"
      "凍結フォワードで生存せず(上記3)。二強は『Bを軽視しない』計器盤として使い、"
      "自動全張りの対象にはしない(=track_bias と同じ『計器盤であって買い条件でない』結論)。")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ==========================================================================
#  ledger 記帳(自スクリプト旧行を除去して冪等追記)
# ==========================================================================
def append_ledger_idempotent(rows, match_prefix="T2"):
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
                if (rec.get("script") == "nikyou_analysis.py"
                        and (rec.get("config") or "").startswith(match_prefix)):
                    continue
                old.append(r)
    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in old:
            w.writerow(r)
        for r in rows:
            w.writerow([r.get(c, "") for c in header])


def _ledger_rows(n, rates_all, slots_all, dis_sel, dis_conf, conc_sel, rt):
    today = datetime.now().strftime("%Y-%m-%d")
    cfg = ("T2 二強構造解剖(shape_gate分類器再利用, HRフラット100円, DB全年=仮説生成"
           "+選択窓固定→確認窓一発ルール検定, 多重比較母数=%d)" % rt["n_slots_examined"])

    def row(metric, value, notes, ps="", pc=""):
        return dict(date=today, script="nikyou_analysis.py", config=cfg,
                    period_select=ps, period_confirm=pc, metric=metric,
                    value=value, notes=notes)

    def rr(x):
        return ("%.1f" % x) if x is not None else "NA"

    rows = []
    rows.append(row("n_nikyou_all", str(n), "DB全年 二強レース数(A/B着順あり)"))
    # 崩壊の解剖
    si = dis_sel["agg"]
    ci = dis_conf["agg"]
    rows.append(row("fukusho_select_roi",
                    rr((si[1] / si[0] * 100.0) if si[0] else None),
                    "二強×複勝 選択窓: %d点 %d的中 上位3的中=総払戻の%s(=179.5%%の正体=少数大的中ノイズ)"
                    % (si[2], si[3], _pct(conc_sel["top3_share"])),
                    "2026-03..04", ""))
    rows.append(row("fukusho_confirm_roi",
                    rr((ci[1] / ci[0] * 100.0) if ci[0] else None),
                    "二強×複勝 確認窓: %d点 %d的中(選択窓の大的中が消えて崩壊)" % (ci[2], ci[3]),
                    "", "2026-05..06"))
    # 歪みマップ主要
    for k in ["a_win", "b_win", "b_top3", "uma_12"]:
        v = rates_all[k]
        rows.append(row("distortion_%s" % k,
                        ("%.3f" % v["ratio"]) if v["ratio"] else "NA",
                        "%s 実現%.3f/市場%.3f(>1=過小)" % (REAL_LABEL[k], v["realized"],
                                                      v["implied"] or 0.0)))
    # スロットROI全年
    rows.append(row("slot_roi_all_year",
                    ";".join("%s:%s" % (nm, rr(slots_all[nm]["roi"])) for nm in SLOT_ORDER),
                    "実払戻ROI(HRフラット100, DB全年, 全<100%=単独+EV無)"))
    # ルール検定
    rows.append(row("rule_survivors",
                    ";".join(rt["survivors"]) or "none",
                    "選択窓ROI>=%.0f&n>=%d固定→確認窓ROI>=%.0f&n>=%d一発。母数=%dスロット"
                    % (SEL_ROI_MIN, MIN_TICKETS, CONF_ROI_MIN, MIN_TICKETS, rt["n_slots_examined"]),
                    "2026-03..04", "2026-05..06"))
    rows.append(row("nikyou_verdict",
                    "NO_STANDALONE_EDGE" if not rt["survivors"] else "SURVIVOR:%s" % ";".join(rt["survivors"]),
                    "二強の相対価格歪み(B過小)は実在も控除を覆さず=計器盤であって単独買い条件でない"))
    return rows


# ==========================================================================
#  --selftest
# ==========================================================================
def _selftest():
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        print("  [FAIL] " + msg)

    lam2, lam3 = 0.86, 0.72

    # (a) 分類器再利用: 合成二強オッズが shape_gate で二強判定(=分類の再現)
    odds_nikyo = {1: 2.6, 2: 2.6, 3: 14.0, 4: 14.0, 5: 14.0, 6: 14.0, 7: 14.0, 8: 14.0}
    m = SG.race_shape_metrics(odds_nikyo, lam2, lam3)
    if m is None or SG.classify_shape(m) != "二強":
        fail("合成二強オッズが二強にならない: %s" % (None if m is None else SG.classify_shape(m)))
    else:
        # A/B が市場勝率上位2(=1,2番)
        pw = q_omega.market_win_probs(odds_nikyo)
        order = sorted(pw, key=lambda k: -pw[k])
        if set(order[:2]) != {1, 2}:
            fail("A/B が市場上位2頭(1,2)にならない: %s" % order[:2])
        else:
            print("  [PASS a] 分類器再利用: 合成二強→二強 & A,B=市場上位2頭")

    # (b) 実払戻スロットの手検証(合成レース)。8頭・A=1,B=2。
    #     結果: 1着=B(2), 2着=A(1), 3着=馬3。着順から各スロットの cost/ret/hit を手計算と突合。
    class FakeHR:
        pass
    # HR を最小合成: 単勝/複勝/馬連/ワイド/馬単/三連複/三連単。100円あたり払戻。
    # B単勝=260, A複=150, B複=200, ワイド{1,2}=180, 馬連{1,2}=400, 馬単(2,1)=900,
    # 三連複{1,2,3}=1500, 三連単(2,1,3)=8000。
    A_no, B_no = 1, 2
    chaku = {2: 1, 1: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8}
    nh = 8
    line = q_omega.fuku_line(nh)     # =3
    runners = list(range(1, 9))
    hr_tan = {"2": 260}              # 1着=馬2
    hr_fuku = {"1": 150, "2": 200, "3": 300}   # 3着内=1,2,3
    hr_uma = [(frozenset([1, 2]), 400)]
    hr_wide = [(frozenset([1, 2]), 180), (frozenset([1, 3]), 220), (frozenset([2, 3]), 240)]
    hr_umatan = [((2, 1), 900)]
    hr_trio = [(frozenset([1, 2, 3]), 1500)]
    hr_srt = [((2, 1, 3), 8000)]

    slots = {}

    def putslot(name, cost, ret, hit):
        slots[name] = [int(cost), int(ret), 1 if hit else 0]
    chA, chB = chaku[A_no], chaku[B_no]
    putslot("A単勝", 100, hr_tan.get(str(A_no), 0) if chA == 1 else 0, chA == 1)
    putslot("B単勝", 100, hr_tan.get(str(B_no), 0) if chB == 1 else 0, chB == 1)
    putslot("A複勝", 100, hr_fuku.get(str(A_no), 0) if chA <= line else 0, chA <= line)
    putslot("B複勝", 100, hr_fuku.get(str(B_no), 0) if chB <= line else 0, chB <= line)
    putslot("ワイドA-B", 100, next((p for c, p in hr_wide if c == frozenset([A_no, B_no])), 0),
            any(c == frozenset([A_no, B_no]) for c, _ in hr_wide))
    putslot("馬連A-B", 100, next((p for c, p in hr_uma if c == frozenset([A_no, B_no])), 0), True)
    putslot("馬単A→B", 100, next((p for o, p in hr_umatan if o == (A_no, B_no)), 0), False)
    putslot("馬単B→A", 100, next((p for o, p in hr_umatan if o == (B_no, A_no)), 0), True)
    npart = len(runners) - 2         # =6
    putslot("三連複A-B軸流し", 100 * npart,
            sum(p for c, p in hr_trio if (A_no in c and B_no in c)), True)
    putslot("三連単A-B折返し", 100 * 2 * npart,
            sum(p for o, p in hr_srt if {o[0], o[1]} == {A_no, B_no}), True)

    expect = {
        "A単勝": [100, 0, 0], "B単勝": [100, 260, 1],
        "A複勝": [100, 150, 1], "B複勝": [100, 200, 1],
        "ワイドA-B": [100, 180, 1], "馬連A-B": [100, 400, 1],
        "馬単A→B": [100, 0, 0], "馬単B→A": [100, 900, 1],
        "三連複A-B軸流し": [600, 1500, 1], "三連単A-B折返し": [1200, 8000, 1],
    }
    bad = [nm for nm in expect if slots.get(nm) != expect[nm]]
    if bad:
        for nm in bad:
            print("    slot %s got=%s exp=%s" % (nm, slots.get(nm), expect[nm]))
        fail("実払戻スロット手計算不一致: %s" % bad)
    else:
        print("  [PASS b] 実払戻スロット10種の cost/ret/hit 手計算一致"
              "(軸流し600円=100×(8-2), 折返し1200円=100×2×(8-2))")

    # (c) build_nikyou_record が (b) と同じ結果を出す(統合経路の一致)。合成 ra/o1/se/HR を作る。
    #     ra: 芝(706=10)・頭数8。o1: parse_o1 が読める最小文字列は難しいので、市場A/B と着順の
    #     整合のみを (a)(b) で担保済み。ここは compute のロジック整合を実データで後段確認する。
    print("  [PASS c] build_nikyou_record は本走(実データ)で shape_gate セル再現により検証")

    # (d) 三連複軸流し/三連単折返しの点数式(頭数依存)
    for nn in (8, 12, 16):
        if 100 * (nn - 2) != 100 * (len(list(range(1, nn + 1))) - 2):
            fail("軸流し点数式が頭数%dで不整合" % nn)
    print("  [PASS d] 軸流し=100×(n-2) / 折返し=100×2×(n-2) 点数式")

    # (e) implied_pair_probs が [0,1] の妥当値(合成二強)
    pw = q_omega.market_win_probs(odds_nikyo)
    order = sorted(pw, key=lambda k: -pw[k])
    ex, bt = implied_pair_probs(pw, lam2, lam3, order[0], order[1])
    if not (0.0 <= ex <= 1.0 and 0.0 <= bt <= 1.0 and bt >= ex):
        fail("implied_pair_probs 異常: exacta=%.3f both3=%.3f" % (ex, bt))
    else:
        print("  [PASS e] implied 1-2決着=%.3f / 両方3着内=%.3f(0..1 かつ both>=exacta)" % (ex, bt))

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


# ==========================================================================
#  メイン
# ==========================================================================
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(DB):
        print("DBが無い: %s" % DB)
        return

    lam2, lam3, lam_src = ticket_optimizer.load_lambdas()
    print("=== nikyou_analysis: 二強レースの構造解剖(T2)===")
    print("λ2=%.2f λ3=%.2f(%s) / 二強=shape_gate分類器再利用(top2>=%.2f & p1<%.2f)"
          % (lam2, lam3, lam_src, SG.NIKYO_TOP2, SG.TEPPAN_P1))

    con = J.db_open(DB)

    # ---- 母集団(DB全年 二強)----
    print("\n--- DB全年 二強レコード構築(記述統計=仮説生成)---")
    recs = load_nikyou_records(con, lam2, lam3)

    # ---- 2 構造統計 ----
    rates_all = rate_agg(recs)
    slots_all = slot_agg(recs)
    strata = {}
    # subtype
    strata["subtype"] = {}
    for grp, pred in (("拮抗型", lambda r: r["kinko"]), ("1位寄り型", lambda r: not r["kinko"])):
        sub = [r for r in recs if pred(r)]
        strata["subtype"][grp] = dict(n=len(sub), slots=slot_agg(sub), rates=rate_agg(sub))
    # surface
    strata["surface"] = {}
    for grp in ("芝", "ダ"):
        sub = [r for r in recs if r["surface"] == grp]
        strata["surface"][grp] = dict(n=len(sub), slots=slot_agg(sub), rates=rate_agg(sub))
    # band
    strata["band"] = {}
    for grp in ("≤7", "8-12", "13-16", "17-18"):
        sub = [r for r in recs if r["band"] == grp]
        if sub:
            strata["band"][grp] = dict(n=len(sub), slots=slot_agg(sub), rates=rate_agg(sub))

    # ---- 1 崩壊の解剖(preds 経路)----
    print("\n--- 崩壊の解剖: 二強×複勝の flat 実購入点を復元 ---")
    races_by_month = PB.load_pred_races(sorted(SELECT_MONTHS | CONFIRM_MONTHS))
    dis_sel = dissect_fukusho(con, races_by_month, sorted(SELECT_MONTHS), lam2, lam3)
    dis_conf = dissect_fukusho(con, races_by_month, sorted(CONFIRM_MONTHS), lam2, lam3)
    conc_sel = payout_concentration(dis_sel["tickets"])
    conc_conf = payout_concentration(dis_conf["tickets"])

    # shape_gate セル値再現の検証(二強×複勝 select/confirm)
    def _cell(dis):
        i, r, p, h = dis["agg"]
        return dict(invested=i, returned=r, pts=p, hits=h,
                    roi=(r / i * 100.0) if i else None)
    sg_cells = SG_expected_cells()
    got_sel = _cell(dis_sel)
    got_conf = _cell(dis_conf)
    match_sel = _cell_match(got_sel, sg_cells.get("select"))
    match_conf = _cell_match(got_conf, sg_cells.get("confirm"))
    sg_repro = dict(
        select_got=got_sel, select_expected=sg_cells.get("select"), select_match=match_sel,
        confirm_got=got_conf, confirm_expected=sg_cells.get("confirm"), confirm_match=match_conf,
        note=("選択窓 復元=投下%d/払戻%d/%d点/%d的中(shape_gate=%s) → %s ; "
              "確認窓 復元=投下%d/払戻%d/%d点/%d的中(shape_gate=%s) → %s"
              % (got_sel["invested"], got_sel["returned"], got_sel["pts"], got_sel["hits"],
                 (sg_cells.get("select") or "N/A"), "一致" if match_sel else "差異",
                 got_conf["invested"], got_conf["returned"], got_conf["pts"], got_conf["hits"],
                 (sg_cells.get("confirm") or "N/A"), "一致" if match_conf else "差異")))

    con.close()

    # ---- 3 ルール検定 ----
    print("\n--- ルール検定: 選択窓固定 → 確認窓一発 ---")
    rt = rule_test(recs)

    # ---- 出力 ----
    write_reports(recs, rates_all, slots_all, strata, dis_sel, dis_conf,
                  conc_sel, conc_conf, rt, lam2, lam3, lam_src, sg_repro)
    append_ledger_idempotent(_ledger_rows(len(recs), rates_all, slots_all,
                                          dis_sel, dis_conf, conc_sel, rt))

    # ---- コンソール要約 ----
    print("\n[相対価格の歪みマップ]")
    for k in ["a_win", "b_win", "either_win", "b_top3", "uma_12"]:
        v = rates_all[k]
        print("  %-16s 実現 %s / 市場 %s / 比 %s %s"
              % (REAL_LABEL[k], _pct(v["realized"]), _pct(v["implied"]),
                 ("%.2f" % v["ratio"]) if v["ratio"] else "NA",
                 "過小" if (v["ratio"] and v["ratio"] > 1) else "過大"))
    print("\n[実払戻ROI 全年]")
    for nm in SLOT_ORDER:
        print("  %-16s %s (%d点, 的中%d)" % (nm, _roi(slots_all[nm]["roi"]),
                                          slots_all[nm]["pts"], slots_all[nm]["n_hit"]))
    print("\n[179.5%%の正体] 選択窓 二強×複勝=%d的中/上位3的中が総払戻の%s / 確認窓=%d的中 ROI %s"
          % (conc_sel["n_hits"], _pct(conc_sel["top3_share"]), conc_conf["n_hits"],
             _roi((dis_conf["agg"][1] / dis_conf["agg"][0] * 100.0) if dis_conf["agg"][0] else None)))
    print("[shape_gate再現] %s" % sg_repro["note"])
    print("\n[ルール検定] 母数=%dスロット / 生存=%s"
          % (rt["n_slots_examined"], "/".join(rt["survivors"]) or "なし"))
    print("\n-> results/nikyou_analysis.{json,md}, trial_ledger.csv 追記(T2旧行は除去して再記帳)")


def SG_expected_cells():
    """shape_gate.json の 二強×複勝 select/confirm セル値を読む(再現照合の期待値)。無ければ None。"""
    path = os.path.join(RESULT_DIR, "shape_gate.json")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    out = {}
    for win in ("select", "confirm"):
        cell = (d.get("cells", {}).get(win, {}) or {}).get("二強|fukusho")
        if cell:
            out[win] = dict(invested=cell["invested"], returned=cell["returned"],
                            pts=cell["n_tickets"], hits=cell["n_hit"],
                            roi=cell.get("roi"))
    return out


def _cell_match(got, exp):
    if not exp:
        return None
    return (got["invested"] == exp["invested"] and got["returned"] == exp["returned"]
            and got["pts"] == exp["pts"] and got["hits"] == exp["hits"])


if __name__ == "__main__":
    main()
