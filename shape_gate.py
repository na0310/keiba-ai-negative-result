# -*- coding: utf-8 -*-
"""shape_gate.py — レース分布形状 → メタ選択(買うレース・買う券種)の検証(Task A)

背景(本ラウンドのユーザーフィードバック):
  (1) 「確率分布ごとに最適な券種・買い方があるはず」= 分布形状の層が未検証。
  (2) 「確率の数値を人間が宣言するのは難しい」= 実戦的でない。
  (3) 「まだ実戦的ではない」。
  → そこで本モジュールは、レース前に市場オッズだけから観測できる「分布の形状」
    (一強/二強/堅め/混戦/中間)でレースを層別し、フラット型BT(既存 optimize_race)の
    実払戻を 形状×券種 で層別する。さらに「形状ごとに ROI の立つ券種だけ買う」メタ選択
    ゲートを ★選択窓だけで固定 → 確認窓に一発適用し、無ゲート比で効くかを事前固定基準で検定する。

  ★なぜ「形状」か(実戦性):
    形状は q_ω(市場strength=単勝オッズのインプライド)から機械的に決まる=人間が確率値を
    宣言する必要がない(フィードバック(2)への回答)。人は「これは一強レース」程度の粗い認知で
    足り、買うレース/券種の選択は形状ラベルに委ねられる(フィードバック(1)(3)への設計)。

★レース分布形状の分類器(事前固定定義・実装前に明文化。境界値は後から動かさない):
  入力 = そのレースの単勝オッズ全体 → q_omega.market_win_probs で市場勝率 p_win(Σ=1)を作り、
         それを強さ s とみなして q_omega.top3_prob_from_strengths で市場3着内率 p_top3(Σ=3)を得る。
         n = 単勝オッズが有効な出走頭数。以下の指標をこの p_win / p_top3 から算出する:
           p1        = max(p_win)                       … 1番人気の市場勝率
           top2_win  = 上位2頭の p_win の和
           top3_place= 上位3頭の p_top3 の和            … 上位3頭が3着内を占める度合(最大3)
           norm_ent  = ( -Σ p_win·ln(p_win) ) / ln(n)  … p_win の正規化エントロピー(0..1)
  分類カスケード(この優先順で最初に真になったラベルを採る):
     一強 : p1 >= 0.40
     二強 : top2_win >= 0.55  かつ  p1 < 0.40
     堅め : top3_place >= 1.9
     混戦 : norm_ent >= 0.92
     中間 : 上記いずれにも該当しない(その他)
  ※ 境界は含む(>=)。優先順のため、一強は堅め条件も満たしうるが「一強」に確定する(カスケード)。
     全ての閾値は事前固定=選択窓/確認窓を見て変更しない(凍結規律)。

★計測1(記述): 選択窓+確認窓の全レースを分類し、フラット型BT(optimize_race)の実払戻を
  形状×券種 で層別(参加点数・投下・払戻・ROI)。「どの形状のどの券種が最も負けにくい/勝ち筋が
  あるか」のマップを作る。

★計測2(検定=メタ選択ゲート): ★選択窓のみで「ROI>=90% かつ n>=30点 の 形状×券種セル」を
  選択規則(allowed)として固定 → 確認窓に一発適用。ゲート適用後(=allowed セルの券種だけ買う)の
  ROI・参加率・ブートCI を 無ゲート(フラット全券種)と比較する。
  判定基準(事前固定): 確認窓でゲート後 ROI が無ゲート比 +5pt 以上改善 かつ 参加率>=10%
    → 「形状ゲートは有効」。それ未満 → 「無効(層別は計器盤=買い条件でなく地図)」。

★この窓のオッズ制約(md にも明記):
  DB 確定オッズは 単勝/複勝(O1)+三連複(O5)のみ。よって券種は tansho/fukusho/sanrenpuku の
  3種に縮退(馬単/三連単/ワイド/馬連はオッズ欠損で自動スキップ)。形状×券種セルは最大
  5形状×3券種=15セル(多重比較の母数として明記)。

★規律(portfolio_backtest / role_formation_bt と同一):
  - 購入オッズ=DB O1/O5「確定」オッズ(F-05: 締切直前ではない=楽観側)。主眼は無ゲート比の相対差。
  - cfg=ticket_optimizer.DEFAULT_CFG のみ(★スイープ禁止)。形状閾値・ゲート基準も事前固定。
  - 凍結規律: 規則導出=選択窓 2026-03..04 のみ / 確認=2026-05..06 一発。確認窓を見て規則変更禁止。
  - 賭け行動・清算・投票安全装置は不変(本スクリプトは発注しない=記録・分類・検定のみ)。
  - ゲート後 ROI が大幅改善したら ★選択バイアス/多重比較/標本効果を第一に疑う。

依存: 標準ライブラリ + numpy + q_omega + ticket_optimizer
      + portfolio_backtest(ローダ/DB/清算/ブートCI を import 再利用)+ jv_card(db_open のみ)。COM は呼ばない。

CLI(python 直接起動 + PYTHONUTF8=1, conda run 禁止):
  python shape_gate.py                 選択窓/確認窓 で 記述マップ + ゲート検定 を実行し出力
  python shape_gate.py --months 202605,202606   対象月を限定(デバッグ用)
  python shape_gate.py --selftest      分類器の境界値・合成レースの形状判定を assert
"""
import os
import sys
import argparse
import time
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega                    # noqa: E402
import ticket_optimizer          # noqa: E402
import portfolio_backtest as PB  # noqa: E402  (ローダ/DB/清算/ブートCI を再利用)
import jv_card as J              # noqa: E402  (db_open のみ)

DB = PB.DB
RESULT_DIR = PB.RESULT_DIR
BANKROLL = PB.BANKROLL

SELECT_MONTHS = ["202603", "202604"]     # 選択窓(規則導出=ここだけ)
CONFIRM_MONTHS = ["202605", "202606"]    # 確認窓(一発適用)
ALL_MONTHS = SELECT_MONTHS + CONFIRM_MONTHS

OUT_JSON = os.path.join(RESULT_DIR, "shape_gate.json")
OUT_MD = os.path.join(RESULT_DIR, "shape_gate.md")

# ---- 形状分類の閾値(事前固定・変更禁止)----
SHAPES = ("一強", "二強", "堅め", "混戦", "中間")
TEPPAN_P1 = 0.40        # 一強: max(p_win) 下限
NIKYO_TOP2 = 0.55       # 二強: 上位2頭 p_win 和 下限(かつ p1<0.40)
KATAME_TOP3 = 1.9       # 堅め: 上位3頭 p_top3 和 下限
KONSEN_ENT = 0.92       # 混戦: 正規化エントロピー 下限

# ---- ゲート選択基準 / 採否判定基準(事前固定・後から動かさない)----
GATE_ROI = 90.0                  # 選択窓で allowed とするセルの ROI 下限(%)
GATE_MIN_N = 30                  # 選択窓で allowed とするセルの点数下限(n>=30点)
VERDICT_ROI_GAIN_PT = 5.0        # 確認窓: ゲート後 ROI が無ゲート比 これ以上改善で有効
VERDICT_MIN_PART = 0.10          # 確認窓: ゲート後 参加率 これ以上(10%)

# この窓で活性化する券種(オッズ制約: 単複+三連複)。マップの列順。
KIND_ORDER = ("tansho", "fukusho", "sanrenpuku")
_KIND_JP = {"tansho": "単勝", "fukusho": "複勝", "sanrenpuku": "三連複"}


# ==========================================================================
#  分布形状の分類器
# ==========================================================================
def race_shape_metrics(tansho, lam2, lam3):
    """単勝オッズ dict → 形状指標 dict(市場 q_ω 由来)。頭数<3 は None。

    引数:
      tansho : dict[int,float]  馬番→単勝オッズ(倍)。市場strength の元。
      lam2, lam3 : float        q_ω 温度指数(市場3着内率の算出に使用)。
    返り値: dict(n_horses, p1, top2_win, top3_place, norm_ent) or None
    """
    p_win = q_omega.market_win_probs(tansho or {})   # Σ=1, 取消/欠損は除外
    n = len(p_win)
    if n < 3:
        return None
    wins = sorted(p_win.values(), reverse=True)
    p1 = float(wins[0])
    top2_win = float(sum(wins[:2]))
    # 市場3着内率(強さ=市場勝率 → Harville-Stern top3 周辺, Σ=3)
    p_top3 = q_omega.top3_prob_from_strengths(p_win, lam2, lam3)
    places = sorted(p_top3.values(), reverse=True)
    top3_place = float(sum(places[:3]))
    # p_win の正規化エントロピー(0..1)。BLAS 非経由の素朴計算。
    parr = np.array([v for v in p_win.values() if v > 0.0], dtype=float)
    H = float(-(parr * np.log(parr)).sum())
    norm_ent = H / float(np.log(n)) if n > 1 else 0.0
    return dict(n_horses=int(n), p1=p1, top2_win=top2_win,
                top3_place=top3_place, norm_ent=float(norm_ent))


def classify_shape(metrics):
    """形状指標 dict → 形状ラベル(事前固定カスケード)。metrics=None は '中間' 扱いにしない=呼側で除外。"""
    p1 = metrics["p1"]
    top2 = metrics["top2_win"]
    top3p = metrics["top3_place"]
    ent = metrics["norm_ent"]
    if p1 >= TEPPAN_P1:
        return "一強"
    if top2 >= NIKYO_TOP2 and p1 < TEPPAN_P1:
        return "二強"
    if top3p >= KATAME_TOP3:
        return "堅め"
    if ent >= KONSEN_ENT:
        return "混戦"
    return "中間"


# ==========================================================================
#  窓の走査(形状分類 + フラット型BT の実払戻を1レースずつ収集)
# ==========================================================================
def run_window(con, races_by_month, months, lam2, lam3, verbose=True):
    """対象月の全レースを形状分類し、フラット型 optimize_race を適用して実払戻を収集。

    返り値: dict(
      records = [ dict(date,loc,R,shape,n_horses,metrics,invested,payout,
                       perkind={type:[inv,ret,nbet,nhit]}) ...],   # 形状分類できた全レース(母数)
      n_eligible = int,   # 形状分類でき preds>=3 の候補レース数(=records 長)
      n_total    = int,   # 予測CSVに載ったレース総数
      shape_counts = {shape:int})
    """
    records = []
    n_eligible = 0
    n_total = 0
    shape_counts = {sh: 0 for sh in SHAPES}

    for month in months:
        rmap = races_by_month.get(month, {})
        t0 = time.time()
        m_elig = m_bet = 0
        for (date, loc, R), rows in rmap.items():
            n_total += 1
            jyo = PB.NAME_JYO.get(loc, "")
            rk, ra = PB.find_race(con, date, jyo, R)
            if not rk:
                continue
            mkt = PB.load_race_market(con, rk)
            if not mkt["has_pay"]:
                continue                       # 清算不能(HR無)→ 除外
            odds_full = PB.build_odds_for_optimizer(mkt["o1"], mkt["o5"])
            runners = set(odds_full["tansho"].keys())

            # preds(出走馬かつ予測有)。温度校正は掛けない=生 p_himo(flat 経路と同一)。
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

            # --- 形状分類(市場オッズ全体=出走馬全体から)---
            metrics = race_shape_metrics(odds_full["tansho"], lam2, lam3)
            if metrics is None:
                continue
            shape = classify_shape(metrics)
            n_eligible += 1
            m_elig += 1
            shape_counts[shape] += 1

            # --- フラット型BT(従来 optimize_race・cfg 既定=事前固定)---
            tk, dg = ticket_optimizer.optimize_race(preds, odds_full, BANKROLL, None)
            perkind = {}
            invested = payout = 0
            if dg["decision"] == "bet" and tk:
                payout, perkind = PB.settle_tickets(tk, mkt)
                invested = int(sum(t["stake"] for t in tk))
                m_bet += 1
            records.append(dict(
                date=date, loc=loc, R=int(R), shape=shape,
                n_horses=metrics["n_horses"],
                metrics={k: round(float(v), 6) for k, v in metrics.items()},
                invested=int(invested), payout=int(payout),
                perkind={k: [int(x) for x in v] for k, v in perkind.items()}))
        if verbose:
            print("  [%s] 候補%d / フラット参加%d  (%.1fs)"
                  % (month, m_elig, m_bet, time.time() - t0))

    return dict(records=records, n_eligible=n_eligible, n_total=n_total,
                shape_counts=shape_counts)


# ==========================================================================
#  形状×券種セルの集計(計測1 の地図)
# ==========================================================================
def build_cells(records):
    """records → cells[(shape,type)] = [invested, returned, n_tickets, n_hit]。"""
    cells = {}
    for rec in records:
        sh = rec["shape"]
        for typ, v in rec["perkind"].items():
            acc = cells.setdefault((sh, typ), [0, 0, 0, 0])
            for j in range(4):
                acc[j] += v[j]
    return cells


def cell_roi(v):
    inv, ret = v[0], v[1]
    return (ret / inv * 100.0) if inv > 0 else None


def best_worst_cells(cells, min_n=GATE_MIN_N):
    """n>=min_n のセルの中で ROI 最良/最悪を返す((key,v,roi) or None)。"""
    elig = [((sh, typ), v, cell_roi(v)) for (sh, typ), v in cells.items()
            if v[2] >= min_n and cell_roi(v) is not None]
    if not elig:
        return None, None
    best = max(elig, key=lambda x: x[2])
    worst = min(elig, key=lambda x: x[2])
    return best, worst


# ==========================================================================
#  メタ選択ゲート(計測2 の検定)
# ==========================================================================
def select_gate(cells_select):
    """選択窓 cells → allowed セル集合 + 全セル判定明細。

    allowed ⟺ ROI>=GATE_ROI かつ n_tickets>=GATE_MIN_N。
    返り値: (allowed:set[(shape,type)], detail:list[dict])
    """
    allowed = set()
    detail = []
    for (sh, typ), v in cells_select.items():
        roi = cell_roi(v)
        ntk = v[2]
        ok = (ntk >= GATE_MIN_N) and (roi is not None) and (roi >= GATE_ROI)
        detail.append(dict(shape=sh, type=typ, n_tickets=ntk,
                           invested=v[0], returned=v[1], roi=roi, allowed=ok))
        if ok:
            allowed.add((sh, typ))
    detail.sort(key=lambda d: (-(d["roi"] or -1), d["shape"], d["type"]))
    return allowed, detail


def eval_confirm(records_confirm, allowed, n_eligible):
    """確認窓 records に allowed を一発適用し、無ゲート vs ゲート後を集計。

    - 無ゲート: 各レースのフラット全券種(invested/payout)。
    - ゲート後: 各レースで (このレースの形状, 券種)∈allowed の券種だけを買う。
      ★形状はレース内で一定なので、(shape,type) ゲートは「そのレースで allowed な券種だけ残す」
        ことと同値。perkind(レース内・券種別集計)から直接切り出せる。
    """
    nogate_pairs, gated_pairs = [], []
    ng_inv = ng_ret = g_inv = g_ret = 0
    n_flat_bet = n_gated_bet = 0
    for rec in records_confirm:
        inv, ret = rec["invested"], rec["payout"]
        if inv > 0:
            nogate_pairs.append((inv, ret))
            ng_inv += inv
            ng_ret += ret
            n_flat_bet += 1
        gi = gr = 0
        for typ, v in rec["perkind"].items():
            if (rec["shape"], typ) in allowed:
                gi += v[0]
                gr += v[1]
        if gi > 0:
            gated_pairs.append((gi, gr))
            g_inv += gi
            g_ret += gr
            n_gated_bet += 1

    ng_roi = (ng_ret / ng_inv * 100.0) if ng_inv > 0 else None
    g_roi = (g_ret / g_inv * 100.0) if g_inv > 0 else None
    delta = (g_roi - ng_roi) if (g_roi is not None and ng_roi is not None) else None
    g_part = (n_gated_bet / n_eligible) if n_eligible else 0.0
    ng_part = (n_flat_bet / n_eligible) if n_eligible else 0.0
    effective = (delta is not None and delta >= VERDICT_ROI_GAIN_PT
                 and g_part >= VERDICT_MIN_PART)
    return dict(
        n_eligible=n_eligible,
        nogate=dict(n_bet=n_flat_bet, participation=ng_part, invested=ng_inv,
                    returned=ng_ret, roi=ng_roi,
                    bootstrap_ci=PB.bootstrap_roi(nogate_pairs)),
        gated=dict(n_bet=n_gated_bet, participation=g_part, invested=g_inv,
                   returned=g_ret, roi=g_roi,
                   bootstrap_ci=PB.bootstrap_roi(gated_pairs)),
        roi_delta_pt=delta, effective=bool(effective))


# ==========================================================================
#  レポート出力
# ==========================================================================
def _fmt_roi(x):
    return "%.1f%%" % x if x is not None else "N/A"


def _fmt_ci(ci):
    if not ci:
        return "N/A"
    return "[%.1f%%, %.1f%%]" % (ci["lo"], ci["hi"])


def _shape_dist_line(shape_counts, n):
    parts = []
    for sh in SHAPES:
        c = shape_counts.get(sh, 0)
        parts.append("%s %d(%.1f%%)" % (sh, c, (c / n * 100.0) if n else 0.0))
    return " / ".join(parts)


def _cell_matrix_table(cells, shape_counts):
    """形状×券種 の ROI(点数)マトリクス表(行=形状, 列=券種)。"""
    L = ["| 形状(レース数) | %s |" % " | ".join(_KIND_JP[k] for k in KIND_ORDER),
         "|---|%s" % ("---|" * len(KIND_ORDER))]
    for sh in SHAPES:
        cols = []
        for typ in KIND_ORDER:
            v = cells.get((sh, typ))
            if v and v[0] > 0:
                cols.append("%s (%d点)" % (_fmt_roi(cell_roi(v)), v[2]))
            else:
                cols.append("-")
        L.append("| %s(%d) | %s |" % (sh, shape_counts.get(sh, 0), " | ".join(cols)))
    return L


def _cell_detail_table(cells):
    """形状×券種 の明細表(点数・投下・払戻・ROI)。ROI 降順。"""
    rows = []
    for (sh, typ), v in cells.items():
        rows.append((sh, typ, v, cell_roi(v)))
    rows.sort(key=lambda r: (-(r[3] if r[3] is not None else -1), r[0], r[1]))
    L = ["| 形状 | 券種 | 点数 | 投下 | 払戻 | ROI |", "|---|---|---|---|---|---|"]
    for sh, typ, v, roi in rows:
        L.append("| %s | %s | %d | %d | %d | %s |"
                 % (sh, _KIND_JP[typ], v[2], v[0], v[1], _fmt_roi(roi)))
    if not rows:
        L.append("| (発注なし) | - | - | - | - | - |")
    return L


def write_reports(sel_w, conf_w, comb_records, cells_sel, cells_conf, cells_comb,
                  allowed, gate_detail, gate_eval, lam2, lam3, lam_src, months_used):
    os.makedirs(RESULT_DIR, exist_ok=True)
    n_sel = sel_w["n_eligible"]
    n_conf = conf_w["n_eligible"]
    n_comb = n_sel + n_conf
    comb_counts = {sh: sel_w["shape_counts"].get(sh, 0) + conf_w["shape_counts"].get(sh, 0)
                   for sh in SHAPES}
    best, worst = best_worst_cells(cells_comb)
    n_cells_tested = len(gate_detail)   # 選択窓で判定にかけたセル数(多重比較の母数)

    # ---- JSON ----
    import json

    def _cells_json(cells):
        return {"%s|%s" % (sh, typ): dict(
            n_tickets=v[2], n_hit=v[3], invested=v[0], returned=v[1],
            roi=cell_roi(v)) for (sh, typ), v in cells.items()}

    js = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        task="Task A 分布形状→メタ選択(買うレース・買う券種)の検証",
        bankroll=BANKROLL,
        cfg="ticket_optimizer.DEFAULT_CFG(事前固定・スイープ禁止)",
        lambdas=dict(lam2=lam2, lam3=lam3, source=lam_src),
        shape_definitions=dict(
            source="q_ω(市場strength=単勝オッズのインプライド)。p_win(Σ=1)/p_top3(Σ=3)/正規化エントロピー",
            cascade_order=list(SHAPES),
            teppan_p1=TEPPAN_P1, nikyo_top2=NIKYO_TOP2,
            katame_top3=KATAME_TOP3, konsen_norm_entropy=KONSEN_ENT,
            note=("一強:p1>=0.40 / 二強:top2_win>=0.55かつp1<0.40 / 堅め:top3_place>=1.9 / "
                  "混戦:norm_ent>=0.92 / 中間:その他。優先順カスケード=最初に真のラベル。")),
        odds_constraint=("DB確定オッズ=単勝/複勝(O1)+三連複(O5)のみ。券種は tansho/fukusho/"
                         "sanrenpuku に縮退。形状×券種セル=最大5×3=15(多重比較の母数)。"),
        odds_source="DB O1/O5 確定オッズ(F-05: 締切直前ではない=楽観側)",
        gate_criteria=dict(
            cell_roi_min=GATE_ROI, cell_min_tickets=GATE_MIN_N,
            binding_window="select(2026-03..04)のみ",
            verdict_roi_gain_pt=VERDICT_ROI_GAIN_PT,
            verdict_min_participation=VERDICT_MIN_PART,
            rule=("選択窓で ROI>=%.0f%% かつ n>=%d点 のセルを allowed 固定 → 確認窓一発適用。"
                  "確認窓でゲート後ROIが無ゲート比+%.0fpt以上 かつ 参加率>=%.0f%% → 有効。"
                  % (GATE_ROI, GATE_MIN_N, VERDICT_ROI_GAIN_PT, VERDICT_MIN_PART * 100))),
        n_cells_tested_in_select=n_cells_tested,
        shape_distribution=dict(
            select=dict(n=n_sel, counts=sel_w["shape_counts"]),
            confirm=dict(n=n_conf, counts=conf_w["shape_counts"]),
            combined=dict(n=n_comb, counts=comb_counts)),
        cells=dict(select=_cells_json(cells_sel), confirm=_cells_json(cells_conf),
                   combined=_cells_json(cells_comb)),
        best_cell=(dict(shape=best[0][0], type=best[0][1], roi=best[2],
                        n_tickets=best[1][2]) if best else None),
        worst_cell=(dict(shape=worst[0][0], type=worst[0][1], roi=worst[2],
                         n_tickets=worst[1][2]) if worst else None),
        gate=dict(allowed=["%s|%s" % (sh, typ) for (sh, typ) in sorted(allowed)],
                  detail_select=gate_detail, confirm_eval=gate_eval),
        verdict=("形状ゲートは有効" if gate_eval["effective"] else "無効(層別は計器盤)"),
        months_used=list(months_used))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=1)

    # ---- MD ----
    L = []
    L.append("# Task A: 分布形状 → メタ選択(買うレース・買う券種)の検証")
    L.append("")
    L.append("- 生成: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    L.append("- 資金: 1レース固定 %d円(非複利) / cfg=ticket_optimizer 事前固定既定(★スイープ禁止)"
             % BANKROLL)
    L.append("- λ2=%.2f λ3=%.2f(%s) / 温度校正なし(フラット経路と同一の生 p_himo)"
             % (lam2, lam3, lam_src))
    L.append("- フラット型BT = ticket_optimizer.optimize_race(=role_formation_bt の flat 経路)。"
             "実払戻=DB確定HR で清算。")
    L.append("")
    L.append("## 分布形状の定義(事前固定・q_ω=市場strength 由来)")
    L.append("")
    L.append("市場勝率 p_win(単勝オッズ 1/o 正規化, Σ=1)と 市場3着内率 p_top3(Harville-Stern, Σ=3)"
             "から下記を算出し、**優先順カスケード**で分類する(境界は含む・後から動かさない):")
    L.append("")
    L.append("| 形状 | 条件 |")
    L.append("|---|---|")
    L.append("| 一強 | max(p_win) >= %.2f |" % TEPPAN_P1)
    L.append("| 二強 | 上位2頭 p_win 和 >= %.2f かつ max(p_win) < %.2f |" % (NIKYO_TOP2, TEPPAN_P1))
    L.append("| 堅め | 上位3頭 p_top3 和 >= %.1f |" % KATAME_TOP3)
    L.append("| 混戦 | 正規化エントロピー(-Σp·ln p / ln n) >= %.2f |" % KONSEN_ENT)
    L.append("| 中間 | 上記いずれにも該当しない(その他) |")
    L.append("")
    L.append("> ★実戦性: 形状は市場オッズだけから機械決定=人間が確率値を宣言しなくてよい"
             "(フィードバック(2)への回答)。人は『一強/混戦』程度の粗い認知で足り、"
             "買うレース/券種の選択を形状ラベルに委ねられる。")
    L.append("")
    L.append("## ★対戦条件と限界(正直な明記)")
    L.append("- **券種制約**: この窓の確定オッズは**単勝/複勝(O1)+三連複(O5)のみ**。券種は"
             "tansho/fukusho/sanrenpuku に縮退し、**形状×券種セル=最大5×3=15**。"
             "馬単/三連単/ワイド/馬連はオッズ欠損で不参加。")
    L.append("- **確定オッズ楽観(F-05)**: 購入オッズは締切直前ではなく確定値=ROI は楽観側。"
             "主眼は**無ゲート比の相対差**であり絶対 ROI で実運用可否は判断しない。")
    L.append("- **多重比較**: ゲートは選択窓で **%d セル**を ROI>=%.0f%% & n>=%d点 で選抜する。"
             "セルを増やすほど偶然 ROI>=90%% のセルが混じる(多重比較)。確認窓一発適用は"
             "その過学習を検出するための設計。" % (n_cells_tested, GATE_ROI, GATE_MIN_N))
    L.append("")
    L.append("## 形状分布")
    L.append("")
    L.append("- **選択窓 2026-03..04**(n=%d): %s" % (n_sel, _shape_dist_line(sel_w["shape_counts"], n_sel)))
    L.append("- **確認窓 2026-05..06**(n=%d): %s" % (n_conf, _shape_dist_line(conf_w["shape_counts"], n_conf)))
    L.append("- **全期間 2026-03..06**(n=%d): %s" % (n_comb, _shape_dist_line(comb_counts, n_comb)))
    L.append("")
    L.append("## 計測1: 形状×券種 実払戻マップ(全期間 2026-03..06)")
    L.append("")
    L.append("### ROI(点数)マトリクス")
    L.append("")
    L += _cell_matrix_table(cells_comb, comb_counts)
    L.append("")
    L.append("### 明細(ROI 降順)")
    L.append("")
    L += _cell_detail_table(cells_comb)
    L.append("")
    if best and worst:
        L.append("- **最良セル**: %s×%s ROI %s(%d点) / **最悪セル**: %s×%s ROI %s(%d点)"
                 "(いずれも n>=%d点)。"
                 % (best[0][0], _KIND_JP[best[0][1]], _fmt_roi(best[2]), best[1][2],
                    worst[0][0], _KIND_JP[worst[0][1]], _fmt_roi(worst[2]), worst[1][2],
                    GATE_MIN_N))
    L.append("- ★このマップは「地図」であり、セル ROI が高くても確定オッズ楽観・多重比較・"
             "標本効果を含む。買い条件として使えるかは下の計測2(確認窓一発)で検定する。")
    L.append("")
    L.append("### 参考: 選択窓のみ 形状×券種(=ゲート選択の材料)")
    L.append("")
    L += _cell_detail_table(cells_sel)
    L.append("")
    L.append("## 計測2: メタ選択ゲート検定(選択窓で固定 → 確認窓一発)")
    L.append("")
    L.append("判定式(事前固定): **選択窓で ROI>=%.0f%% かつ n>=%d点 のセルを allowed 固定 → "
             "確認窓で ゲート後ROIが無ゲート比+%.0fpt以上 かつ 参加率>=%.0f%% → 有効**。"
             % (GATE_ROI, GATE_MIN_N, VERDICT_ROI_GAIN_PT, VERDICT_MIN_PART * 100))
    L.append("")
    L.append("### 選択窓でのセル判定(ROI 降順)")
    L.append("")
    L.append("| 形状 | 券種 | 点数 | 投下 | 払戻 | ROI | allowed |")
    L.append("|---|---|---|---|---|---|---|")
    for d in gate_detail:
        L.append("| %s | %s | %d | %d | %d | %s | %s |"
                 % (d["shape"], _KIND_JP[d["type"]], d["n_tickets"], d["invested"],
                    d["returned"], _fmt_roi(d["roi"]),
                    "○" if d["allowed"] else "×"))
    if not gate_detail:
        L.append("| (該当なし) | - | - | - | - | - | - |")
    L.append("")
    if allowed:
        L.append("→ **allowed セル**: %s"
                 % " / ".join("%s×%s" % (sh, _KIND_JP[typ]) for (sh, typ) in sorted(allowed)))
    else:
        L.append("→ **allowed セル: なし**(選択窓に ROI>=%.0f%% & n>=%d点 のセルが存在しない)。"
                 "ゲートは全レース見送りとなり、以下の確認窓評価は自動的に参加0=無効。"
                 % (GATE_ROI, GATE_MIN_N))
    L.append("")
    L.append("### 確認窓での 無ゲート vs ゲート後(2026-05..06 一発)")
    L.append("")
    ng, g = gate_eval["nogate"], gate_eval["gated"]
    L.append("| 指標 | 無ゲート(フラット全券種) | ゲート後(allowed セルのみ) | 差 |")
    L.append("|---|---|---|---|")
    L.append("| 候補レース(母数) | %d | %d | - |" % (n_conf, n_conf))
    L.append("| 参加レース | %d | %d | %+d |" % (ng["n_bet"], g["n_bet"], g["n_bet"] - ng["n_bet"]))
    L.append("| 参加率 | %.1f%% | %.1f%% | %+.1fpt |"
             % (ng["participation"] * 100, g["participation"] * 100,
                (g["participation"] - ng["participation"]) * 100))
    L.append("| 投下(円) | %d | %d | %+d |" % (ng["invested"], g["invested"], g["invested"] - ng["invested"]))
    L.append("| 払戻(円) | %d | %d | %+d |" % (ng["returned"], g["returned"], g["returned"] - ng["returned"]))
    L.append("| **ROI** | **%s** | **%s** | **%s** |"
             % (_fmt_roi(ng["roi"]), _fmt_roi(g["roi"]),
                ("%+.1fpt" % gate_eval["roi_delta_pt"]) if gate_eval["roi_delta_pt"] is not None else "N/A"))
    L.append("| ブートCI(1000) | %s | %s | - |"
             % (_fmt_ci(ng["bootstrap_ci"]), _fmt_ci(g["bootstrap_ci"])))
    L.append("")
    L.append("### 判定")
    L.append("")
    chk_roi = (gate_eval["roi_delta_pt"] is not None
               and gate_eval["roi_delta_pt"] >= VERDICT_ROI_GAIN_PT)
    chk_part = g["participation"] >= VERDICT_MIN_PART
    L.append("| 基準(確認窓・事前固定) | 判定 | 実測 |")
    L.append("|---|---|---|")
    L.append("| ゲート後ROIが無ゲート比 +%.0fpt 以上 | %s | %s |"
             % (VERDICT_ROI_GAIN_PT, "OK" if chk_roi else "NG",
                ("%+.1fpt" % gate_eval["roi_delta_pt"]) if gate_eval["roi_delta_pt"] is not None else "N/A"))
    L.append("| ゲート後 参加率 >= %.0f%% | %s | %.1f%% |"
             % (VERDICT_MIN_PART * 100, "OK" if chk_part else "NG", g["participation"] * 100))
    L.append("")
    g_ci = g.get("bootstrap_ci") or {}
    g_ci_lo = g_ci.get("lo")
    if gate_eval["effective"]:
        L.append("### 結論: **形状ゲートは有効**(ただし下記★警戒つき)")
        L.append("")
        L.append("- 確認窓で両基準を充足(事前固定の機械判定)。形状で買う券種を絞る(allowed"
                 "セルのみ)ことが無ゲートを ROI で上回り、実用的な参加率を保った。")
        L.append("- ★**警戒1(CIの脆さ)**: ゲート後ブートCI下端=%s。点推定 %s は100%%超だが"
                 "**CI下端は100%%を%s**=絶対的な勝ち(ROI>100%%)は**統計的に確立していない**。"
                 "参加が%d→%dレースへ縮み分散が拡大した(favorite単勝は稀な高配当で跳ねる)。"
                 "ここで言えるのは**相対改善(無ゲート比+%.1fpt)**までで、絶対水準ではない。"
                 % (("%.1f%%" % g_ci_lo) if g_ci_lo is not None else "N/A",
                    _fmt_roi(g["roi"]),
                    ("下回る" if (g_ci_lo is not None and g_ci_lo < 100) else "含む/上回る"),
                    ng["n_bet"], g["n_bet"], gate_eval["roi_delta_pt"] or 0.0))
        L.append("- ★**警戒2(=穴拾いではない)**: allowed は %s=**全て人気側(一強/二強の単勝/複勝)**。"
                 "これは『機械の穴拾い=偽EV(v2 REJECT)』とは逆で、**モデルが偽EVを盛る三連複/穴を"
                 "切り、本命の単複だけ残す**選択に相当(乖離マップの『モデルは人気薄・高配当を過大』と整合)。"
                 "つまり効いているのは主に『三連複を買わない』+『本命単勝は一強で相対的に負けにくい』。"
                 % " / ".join("%s×%s" % (sh, _KIND_JP[typ]) for (sh, typ) in sorted(allowed)))
        L.append("- ★**警戒3(F-05楽観+多重比較)**: 購入=確定オッズ(締切直前でない)で本命ほど楽観差が"
                 "出やすい。かつ %d セルからの選抜(多重比較)。**2026-07以降の凍結フォワード一発で"
                 "再現するまで実運用に断定しない**。" % n_cells_tested)
    else:
        L.append("### 結論: **形状ゲートは無効(層別は計器盤)**")
        L.append("")
        reasons = []
        if not chk_roi:
            reasons.append("ROI 改善が +%.0fpt 未満" % VERDICT_ROI_GAIN_PT)
        if not chk_part:
            reasons.append("参加率 %.0f%% 未満" % (VERDICT_MIN_PART * 100))
        L.append("- 確認窓で未充足: **%s**。事前固定基準に従い **無効**=形状の層別は"
                 "「どこで負けにくいか」を見る**計器盤(地図)**であって、それ単独で買う券種を"
                 "決める**選択規則にはならない**。" % " / ".join(reasons) if reasons
                 else "- 判定基準未充足。")
        L.append("- これは既確定事実(フラット型=Kelly全券種横断が『与えられた確率下の分布適応"
                 "最適』, combined 72.3%)と整合的: 形状で機械的に穴を拾おうとしても偽EVになりやすく"
                 "(v2 REJECT と同型)、穴の門は人間の宣言に委ねるのが筋。")
    L.append("")
    L.append("## 正直な解釈")
    # 単勝が形状で層化される実証(=形状が券種選択の上に効く根拠)を数値で提示
    tan_roi = {sh: cell_roi(cells_comb.get((sh, "tansho")) or [0, 0, 0, 0]) for sh in SHAPES}
    san_roi = {sh: cell_roi(cells_comb.get((sh, "sanrenpuku")) or [0, 0, 0, 0]) for sh in SHAPES}
    L.append("- **形状は券種選択の上に効く(地図の核心)**: 単勝ROI は形状で明確に層化する — "
             "一強 %s / 二強 %s / 中間 %s(全期間)。三連複はどの形状でも総じて不振 "
             "(一強 %s / 二強 %s / 中間 %s)。つまり『三連複を買わない』の券種効果に加え、"
             "『本命単勝は"
             % (_fmt_roi(tan_roi.get("一強")), _fmt_roi(tan_roi.get("二強")),
                _fmt_roi(tan_roi.get("中間")), _fmt_roi(san_roi.get("一強")),
                _fmt_roi(san_roi.get("二強")), _fmt_roi(san_roi.get("中間"))))
    L[-1] += "一強でこそ相対的に負けにくい(二強・中間では単勝も苦しい)』という形状効果が上乗せされる。"
    L.append("- **地図としての価値**: このマップは「一強では単勝、混戦はどの券種も苦しい」等の"
             "**負けにくさの地図**を与える(=フィードバック(3)の実戦性: 人は形状ラベルを見るだけで"
             "『このレースは本命単勝、この三連複はやめる』と判断できる)。ただし各セル ROI は"
             "確定オッズ楽観(F-05)を含むため絶対水準は割り引く。")
    if gate_eval["effective"]:
        L.append("- **選択規則としての含意**: 確認窓一発でゲートが無ゲートを上回った(有効判定)が、"
                 "上の★警戒どおり **CI下端は100%割れ=絶対的な勝ちは未確立**。したがって『この形状の"
                 "この券種を機械的に買えば勝てる』とまでは言えず、**『地図(負けにくさ)+人間の宣言』の"
                 "併用**が筋(自動全張りより、形状で候補を絞り人が最終判断)。")
    else:
        L.append("- **選択規則としての限界**: セル ROI が選択窓で高くても買い条件に固定して確認窓へ"
                 "持ち込むと崩れた(無効判定)。層別は『買う/買わない』の自動ゲートではなく、"
                 "人間が形状を見て意見(宣言)を差し込む入口=計器盤として使うのが設計思想。")
    L.append("- **オッズ制約の限界**: 馬単/三連単/ワイドはこの窓で検証不能。形状×これら券種の"
             "適合(例: 一強→馬単1着固定, 混戦→ワイド)は該当オッズを含む窓での追試が必要。")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ==========================================================================
#  ledger 記帳(自スクリプト旧行を除去して冪等追記)
# ==========================================================================
def append_ledger_idempotent(rows, match_prefix):
    """script=='shape_gate.py' かつ config が match_prefix で始まる旧行を除去して追記。"""
    import csv as _csv
    ledger = PB.LEDGER
    os.makedirs(RESULT_DIR, exist_ok=True)
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    old = []
    if os.path.exists(ledger):
        with open(ledger, encoding="utf-8-sig", newline="") as f:
            allrows = list(_csv.reader(f))
        if allrows:
            hdr = allrows[0]
            for r in allrows[1:]:
                if not r:
                    continue
                rec = dict(zip(hdr, r))
                if (rec.get("script") == "shape_gate.py"
                        and (rec.get("config") or "").startswith(match_prefix)):
                    continue
                old.append(r)
    with open(ledger, "w", encoding="utf-8-sig", newline="") as f:
        w = _csv.writer(f)
        w.writerow(header)
        for r in old:
            w.writerow(r)
        for r in rows:
            w.writerow([r.get(c, "") for c in header])


def _ledger_rows(sel_w, conf_w, cells_comb, gate_detail, gate_eval, allowed):
    today = datetime.now().strftime("%Y-%m-%d")
    cfgb = "TaskA 形状ゲート(shape分類+flat BT層別+選択窓ゲート→確認窓一発, cfg=DEFAULT_CFG, スイープ禁止)"
    selp, confp = "2026-03..04", "2026-05..06"

    def _v(x, fmt="%.1f"):
        return (fmt % x) if x is not None else "NA"

    def _row(metric, value, notes, ps=selp, pc=confp):
        return dict(date=today, script="shape_gate.py", config=cfgb,
                    period_select=ps, period_confirm=pc,
                    metric=metric, value=value, notes=notes)

    n_comb = sel_w["n_eligible"] + conf_w["n_eligible"]
    comb_counts = {sh: sel_w["shape_counts"].get(sh, 0) + conf_w["shape_counts"].get(sh, 0)
                   for sh in SHAPES}
    best, worst = best_worst_cells(cells_comb)
    ng, g = gate_eval["nogate"], gate_eval["gated"]
    rows = []
    rows.append(_row("shape_dist_combined",
                     "/".join("%s:%d" % (sh, comb_counts[sh]) for sh in SHAPES),
                     "全期間 形状分布(n=%d)" % n_comb))
    if best:
        rows.append(_row("best_cell_roi_combined", _v(best[2]),
                         "最良セル %s×%s(n=%d点, n>=%d)" % (best[0][0], best[0][1], best[1][2], GATE_MIN_N)))
    if worst:
        rows.append(_row("worst_cell_roi_combined", _v(worst[2]),
                         "最悪セル %s×%s(n=%d点)" % (worst[0][0], worst[0][1], worst[1][2])))
    rows.append(_row("n_cells_tested_select", str(len(gate_detail)),
                     "選択窓で ROI>=%.0f&n>=%d 判定にかけたセル数(多重比較の母数, 上限5形状×3券種=15)"
                     % (GATE_ROI, GATE_MIN_N)))
    rows.append(_row("gate_allowed_cells",
                     ";".join("%s|%s" % (sh, typ) for (sh, typ) in sorted(allowed)) or "none",
                     "選択窓 allowed セル(ROI>=%.0f%% & n>=%d点)" % (GATE_ROI, GATE_MIN_N)))
    rows.append(_row("confirm_roi_nogate", _v(ng["roi"]),
                     "確認窓 無ゲート(フラット全券種) 参加%d(%.1f%%) CI %s"
                     % (ng["n_bet"], ng["participation"] * 100, _fmt_ci(ng["bootstrap_ci"]))))
    rows.append(_row("confirm_roi_gated", _v(g["roi"]),
                     "確認窓 ゲート後 参加%d(%.1f%%) CI %s"
                     % (g["n_bet"], g["participation"] * 100, _fmt_ci(g["bootstrap_ci"]))))
    rows.append(_row("confirm_roi_delta_gated_minus_nogate", _v(gate_eval["roi_delta_pt"], "%+.1f"),
                     "確認窓 ROI差(ゲート後−無ゲート)。基準=+%.0fpt以上 かつ 参加率>=%.0f%%"
                     % (VERDICT_ROI_GAIN_PT, VERDICT_MIN_PART * 100)))
    rows.append(_row("shape_gate_verdict",
                     "EFFECTIVE" if gate_eval["effective"] else "INEFFECTIVE",
                     "事前固定基準(確認窓: +%.0fpt & 参加率>=%.0f%%) → %s"
                     % (VERDICT_ROI_GAIN_PT, VERDICT_MIN_PART * 100,
                        "有効=形状ゲート" if gate_eval["effective"] else "無効=層別は計器盤")))
    return rows


# ==========================================================================
#  --selftest
# ==========================================================================
def _selftest():
    ok = True

    def _fail(msg):
        nonlocal ok
        ok = False
        print("  [FAIL] " + msg)

    lam2, lam3 = 0.86, 0.72

    # (a) classify_shape の境界値(指標を直接与える)
    cases = [
        (dict(p1=0.40, top2_win=0.60, top3_place=2.5, norm_ent=0.5), "一強", "p1=0.40 境界"),
        (dict(p1=0.399, top2_win=0.55, top3_place=1.0, norm_ent=0.5), "二強", "top2=0.55 境界 & p1<0.40"),
        (dict(p1=0.399, top2_win=0.549, top3_place=1.9, norm_ent=0.5), "堅め", "top3=1.9 境界"),
        (dict(p1=0.30, top2_win=0.50, top3_place=1.89, norm_ent=0.92), "混戦", "ent=0.92 境界"),
        (dict(p1=0.30, top2_win=0.50, top3_place=1.89, norm_ent=0.919), "中間", "全条件未満"),
    ]
    for m, exp, tag in cases:
        got = classify_shape(m)
        if got != exp:
            _fail("境界(%s): got=%s exp=%s" % (tag, got, exp))
    if ok:
        print("  [PASS a] classify_shape 境界値5形状一致")

    # (b) カスケード優先: 一強かつ堅め条件 → 一強 / 二強かつ堅め → 二強
    if classify_shape(dict(p1=0.55, top2_win=0.70, top3_place=2.8, norm_ent=0.4)) != "一強":
        _fail("カスケード: 一強+堅め条件で一強にならない")
    elif classify_shape(dict(p1=0.30, top2_win=0.60, top3_place=2.5, norm_ent=0.4)) != "二強":
        _fail("カスケード: 二強+堅め条件で二強にならない")
    else:
        print("  [PASS b] カスケード優先(一強>二強>堅め)")

    # (c) 合成オッズ end-to-end: 一強(1頭だけ低オッズ)
    odds_teppan = {1: 1.5, 2: 8.0, 3: 8.0, 4: 8.0, 5: 8.0, 6: 8.0, 7: 8.0, 8: 8.0}
    m = race_shape_metrics(odds_teppan, lam2, lam3)
    if m is None or classify_shape(m) != "一強":
        _fail("合成一強オッズ→%s (p1=%.3f)" % (None if m is None else classify_shape(m),
                                            m["p1"] if m else -1))
    else:
        print("  [PASS c] 合成一強オッズ→一強(p1=%.3f)" % m["p1"])

    # (d) 合成オッズ: 完全均等(混戦)。p1=1/n, エントロピー最大=1.0
    odds_konsen = {i: 5.0 for i in range(1, 13)}   # 12頭均等
    m2 = race_shape_metrics(odds_konsen, lam2, lam3)
    if m2 is None or classify_shape(m2) != "混戦":
        _fail("合成均等オッズ→%s (ent=%.3f top3p=%.3f)"
              % (None if m2 is None else classify_shape(m2),
                 m2["norm_ent"] if m2 else -1, m2["top3_place"] if m2 else -1))
    else:
        print("  [PASS d] 合成均等オッズ→混戦(norm_ent=%.3f, top3_place=%.3f)"
              % (m2["norm_ent"], m2["top3_place"]))

    # (e) 合成オッズ: 二強(2頭低オッズ・いずれも p_win<0.40)
    odds_nikyo = {1: 2.6, 2: 2.6, 3: 14.0, 4: 14.0, 5: 14.0, 6: 14.0, 7: 14.0, 8: 14.0}
    m3 = race_shape_metrics(odds_nikyo, lam2, lam3)
    if m3 is None or classify_shape(m3) != "二強":
        _fail("合成二強オッズ→%s (p1=%.3f top2=%.3f)"
              % (None if m3 is None else classify_shape(m3),
                 m3["p1"] if m3 else -1, m3["top2_win"] if m3 else -1))
    else:
        print("  [PASS e] 合成二強オッズ→二強(p1=%.3f<0.40, top2_win=%.3f)"
              % (m3["p1"], m3["top2_win"]))

    # (f) 頭数<3 は None
    if race_shape_metrics({1: 2.0, 2: 3.0}, lam2, lam3) is not None:
        _fail("2頭でも None にならない")
    else:
        print("  [PASS f] 出走<3頭 → None(分類対象外)")

    # (g) ゲート機構: 合成 cells で allowed 選抜と確認窓評価が事前固定基準で動く
    #   select cells: (一強,tansho) ROI=95% n=40 → allowed / (混戦,sanrenpuku) ROI=50% n=100 → 不可
    cells_sel = {("一強", "tansho"): [100000, 95000, 40, 20],
                 ("混戦", "sanrenpuku"): [100000, 50000, 100, 5],
                 ("一強", "fukusho"): [10000, 20000, 10, 5]}   # ROI200%だが n=10<30 → 不可
    allowed, detail = select_gate(cells_sel)
    if allowed != {("一強", "tansho")}:
        _fail("select_gate allowed=%s (期待{(一強,tansho)})" % allowed)
    else:
        print("  [PASS g] select_gate: ROI>=90 & n>=30 のみ allowed(n<30 の高ROIは除外)")

    # (h) eval_confirm: 一強レース(tansho allowed / sanrenpuku 不可)で券種が正しく切り出される
    recs = [
        dict(shape="一強", invested=3000, payout=4500,
             perkind={"tansho": [1000, 4500, 1, 1], "sanrenpuku": [2000, 0, 5, 0]}),
        dict(shape="混戦", invested=2000, payout=0,
             perkind={"sanrenpuku": [2000, 0, 6, 0]}),
    ]
    ev = eval_confirm(recs, {("一強", "tansho")}, n_eligible=2)
    # 無ゲート: inv=5000 ret=4500 → ROI 90% / ゲート後: 一強×tansho のみ inv=1000 ret=4500 → 450%
    ng_ok = abs(ev["nogate"]["roi"] - 90.0) < 1e-6
    g_ok = abs(ev["gated"]["roi"] - 450.0) < 1e-6 and ev["gated"]["n_bet"] == 1
    part_ok = abs(ev["gated"]["participation"] - 0.5) < 1e-9
    if not (ng_ok and g_ok and part_ok):
        _fail("eval_confirm: nogate ROI=%s gated ROI=%s(n_bet=%d) part=%.3f"
              % (ev["nogate"]["roi"], ev["gated"]["roi"], ev["gated"]["n_bet"],
                 ev["gated"]["participation"]))
    else:
        print("  [PASS h] eval_confirm: 無ゲートROI90%% / ゲート後(一強×単勝のみ)ROI450%% 参加率50%%")

    # (i) 判定ロジック: +5pt & 参加率>=10% の閾値
    #   delta = 450-90 = +360pt(>=5) かつ 参加率50%(>=10%) → effective
    if not ev["effective"]:
        _fail("判定: 明確改善なのに effective でない(delta=%s part=%.3f)"
              % (ev["roi_delta_pt"], ev["gated"]["participation"]))
    else:
        print("  [PASS i] 判定: ROI+%.0fpt & 参加率%.0f%% → 有効" %
              (ev["roi_delta_pt"], ev["gated"]["participation"] * 100))
    # 参加率不足の反例(allowed 空 → 参加0 → 無効)
    ev0 = eval_confirm(recs, set(), n_eligible=2)
    if ev0["effective"] or ev0["gated"]["n_bet"] != 0:
        _fail("allowed 空でも有効/参加>0 になる")
    else:
        print("  [PASS i-2] allowed 空 → 参加0 → 無効(=形状ゲート不成立)")

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


# ==========================================================================
#  メイン
# ==========================================================================
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", default="",
                    help="対象月を限定(例 202605,202606)。既定は選択03-04+確認05-06。")
    args = ap.parse_args()

    if not os.path.exists(DB):
        print("DBが無い: %s" % DB)
        return

    lam2, lam3, lam_src = ticket_optimizer.load_lambdas()
    print("=== shape_gate: 分布形状→メタ選択(買うレース・買う券種)の検証 ===")
    print("λ2=%.2f λ3=%.2f(%s) / 資金%d円 / cfg=DEFAULT_CFG(スイープ禁止)"
          % (lam2, lam3, lam_src, BANKROLL))
    print("★形状閾値(事前固定): 一強p1>=%.2f / 二強top2>=%.2f&p1<%.2f / 堅めtop3>=%.1f / 混戦ent>=%.2f"
          % (TEPPAN_P1, NIKYO_TOP2, TEPPAN_P1, KATAME_TOP3, KONSEN_ENT))
    print("★ゲート(選択窓固定→確認窓一発): allowed=ROI>=%.0f%%&n>=%d点 / 有効判定=+%.0fpt&参加率>=%.0f%%"
          % (GATE_ROI, GATE_MIN_N, VERDICT_ROI_GAIN_PT, VERDICT_MIN_PART * 100))
    print("★券種制約: 単複+三連複のみ(馬単/三連単/ワイド/馬連=不参加)")

    if args.months:
        months = [m.strip() for m in args.months.split(",") if m.strip()]
        sel_m = [m for m in months if m in SELECT_MONTHS] or SELECT_MONTHS
        conf_m = [m for m in months if m in CONFIRM_MONTHS] or CONFIRM_MONTHS
    else:
        months = ALL_MONTHS
        sel_m, conf_m = SELECT_MONTHS, CONFIRM_MONTHS

    races_by_month = PB.load_pred_races(months)
    con = J.db_open(DB)
    print("\n--- 選択窓 2026-03..04(規則導出)---")
    sel_w = run_window(con, races_by_month, sel_m, lam2, lam3)
    print("--- 確認窓 2026-05..06(一発適用)---")
    conf_w = run_window(con, races_by_month, conf_m, lam2, lam3)
    con.close()

    cells_sel = build_cells(sel_w["records"])
    cells_conf = build_cells(conf_w["records"])
    comb_records = sel_w["records"] + conf_w["records"]
    cells_comb = build_cells(comb_records)

    # ★ゲート: 選択窓のみで allowed 固定 → 確認窓に一発適用(確認窓を見て規則変更しない)
    allowed, gate_detail = select_gate(cells_sel)
    gate_eval = eval_confirm(conf_w["records"], allowed, conf_w["n_eligible"])

    write_reports(sel_w, conf_w, comb_records, cells_sel, cells_conf, cells_comb,
                  allowed, gate_detail, gate_eval, lam2, lam3, lam_src, months)
    append_ledger_idempotent(
        _ledger_rows(sel_w, conf_w, cells_comb, gate_detail, gate_eval, allowed),
        "TaskA")

    # ---- コンソール要約 ----
    n_sel, n_conf = sel_w["n_eligible"], conf_w["n_eligible"]
    n_comb = n_sel + n_conf
    comb_counts = {sh: sel_w["shape_counts"].get(sh, 0) + conf_w["shape_counts"].get(sh, 0)
                   for sh in SHAPES}
    print("\n[形状分布 全期間 n=%d] %s" % (n_comb, _shape_dist_line(comb_counts, n_comb)))
    best, worst = best_worst_cells(cells_comb)
    if best:
        print("[最良セル] %s×%s ROI %s (%d点)" % (best[0][0], _KIND_JP[best[0][1]], _fmt_roi(best[2]), best[1][2]))
    if worst:
        print("[最悪セル] %s×%s ROI %s (%d点)" % (worst[0][0], _KIND_JP[worst[0][1]], _fmt_roi(worst[2]), worst[1][2]))
    print("[ゲート allowed] %s"
          % (" / ".join("%s×%s" % (sh, _KIND_JP[typ]) for (sh, typ) in sorted(allowed)) or "なし"))
    ng, g = gate_eval["nogate"], gate_eval["gated"]
    print("[確認窓] 無ゲート ROI %s(参加%.1f%%) / ゲート後 ROI %s(参加%.1f%%) / 差 %s"
          % (_fmt_roi(ng["roi"]), ng["participation"] * 100,
             _fmt_roi(g["roi"]), g["participation"] * 100,
             ("%+.1fpt" % gate_eval["roi_delta_pt"]) if gate_eval["roi_delta_pt"] is not None else "N/A"))
    print("[判定] 形状ゲートは %s"
          % ("有効(EFFECTIVE)" if gate_eval["effective"] else "無効=層別は計器盤(INEFFECTIVE)"))
    print("[多重比較] 選択窓で判定にかけたセル数=%d(上限5形状×3券種=15)" % len(gate_detail))
    print("\n-> results/shape_gate.{json,md}, trial_ledger.csv 追記(TaskA 旧行は除去して再記帳)")


if __name__ == "__main__":
    main()
