# -*- coding: utf-8 -*-
"""fukusho_casesplit.py — 複勝の体系的「場合分け」探索(多重比較=生存数の帰無検定で補正)

ユーザー要望:「確率分布から券種を場合分けしたように、もっと場合分けすれば機械的に
勝てるかも。複勝主体で検証」。

★核心の方法論(監査 F-03 = White's Reality Check / deflated が要求):
  場合分け(セル)を増やすほど、選択窓でたまたま高ROIになるセルが増える(多重比較)。
  よって判定は「生存セルが在るか否か」ではなく「生存セルの数が“偶然の期待値”を超えるか」で行う。
  → 確認窓で「レース→複勝払戻の対応」を人気k内でランダムにシャッフル(レース単位permutation)し、
    同じ選択候補が確認基準を通過する数を1000回反復して「偶然の生存数分布(平均/95%ile)」を作る。
    実際の生存数がこの95%ileを超えて初めて“本物のシグナル”と見なす。

★賭け方アトム(事前固定): 各レースで「人気k番の複勝を1点(100円)買い」(k=1..8)。
  セル = (人気k) × (単一条件 or 2条件の組)。条件で絞ったレース集合で複勝実払戻ROIを集計。

★事前登録グリッド(この次元・binで固定=agentは後から追加/削除しない。多重比較の母数を確定させる):
  (a)形状{一強/二強/堅め/混戦/中間} (shape_gate.classify_shape, 市場q_ω由来)
  (b)頭数{5-7/8-11/12-15/16-18}
  (c)芝ダ{芝/ダ}
  (d)距離{~1400/1401-1800/1801~}
  (e)単勝オッズ帯{~1.5/1.5-3/3-7/7-15/15~}   … 賭ける人気k馬の単勝オッズ
  (f)ローテ{中1週/使い詰め/休養明け/その他}   … 賭ける馬(rotation_analysis 間隔/連投, 事前固定カスケード)
  (g)当日バイアス整合{順/中立/逆}             … track_bias 当日バイアス×馬の脚質/枠(算出可能なレースのみ)
  総セル = 人気8 × (単一26 + 2条件286) = 2496。これを多重比較の母数として明記する。

★規律(厳守):
  - 全期間=記述統計/仮説生成。選択窓=2026-03..04 固定 → 確認窓=2026-05..06 一発。
  - 判定: 選択ROI>=100% & n_bets>=30 で候補固定 → 確認ROI>=105% & n_bets>=30 で生存。
  - 2026-07以降(FROZEN)は一切使わない(凍結ホールドアウト温存)。
  - 購入オッズ=DB確定オッズ(se pos360, F-05楽観側)。複勝払戻=HR確定 pos142(jv_card.parse_hr_fukusho)。
  - ROI大幅改善は ★選択バイアス/多重比較/標本効果を第一に疑う → だから帰無検定で母集団補正する。

依存: 標準ライブラリ + numpy + q_omega + jv_card + rotation_analysis + track_bias + shape_gate。COM禁止。
CLI(python 直接起動 + PYTHONUTF8=1, conda run 禁止):
  python fukusho_casesplit.py             選択窓/確認窓の集計 + 生存判定 + 帰無検定 を実行し出力
  python fukusho_casesplit.py --nperm 200 permutation 回数を変更(デバッグ用)
  python fukusho_casesplit.py --selftest  セル列挙数・ROI手検証・permutation不変量を assert
"""
import os
import sys
import json
import csv
import argparse
import time
from collections import defaultdict
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega                    # noqa: E402  fuku_line / market_win_probs
import jv_card as J               # noqa: E402  parse_hr_fukusho(pos142) / fnum
import rotation_analysis as RA    # noqa: E402  interval_bin / renban_bin / build_history_info
import track_bias as TB           # noqa: E402  当日バイアス(load_day/measure_bias/adequacy/load_baseline)
import shape_gate as SG           # noqa: E402  race_shape_metrics / classify_shape

DB = r".\jv_race.db"
RESULTS = r".\results"
LEDGER = os.path.join(RESULTS, "trial_ledger.csv")
OUT_JSON = os.path.join(RESULTS, "fukusho_casesplit.json")
OUT_MD = os.path.join(RESULTS, "fukusho_casesplit.md")
SCRIPT = "fukusho_casesplit.py"

LAM2, LAM3 = 0.86, 0.72                      # results/q_omega_fit.json(市場3着内率の温度)
SELECT_MONTHS = {"202603", "202604"}         # 選択窓(規則導出=ここだけ)
CONFIRM_MONTHS = {"202605", "202606"}        # 確認窓(一発適用)
FROZEN_FROM = "20260701"                     # これ以降は凍結ホールドアウト=一切使わない
KMAX = 8                                     # 人気1..8
SEL_ROI_MIN = 100.0                          # 選択窓: 候補固定の下限ROI(%)
CONF_ROI_MIN = 105.0                         # 確認窓: 生存の下限ROI(%)
MIN_BETS = 30                                # n_bets 下限(選択/確認 共通)
N_PERM = 1000                                # 帰無検定 permutation 回数
N_BOOT = 1000                                # レース単位ブートCI 回数
SEED = 20260705

# ---- 事前固定グリッド(この定義から追加/削除しない)----
DIMS = ("a", "b", "c", "d", "e", "f", "g")
DIM_JP = {"a": "形状", "b": "頭数", "c": "芝ダ", "d": "距離",
          "e": "単勝オッズ帯", "f": "ローテ", "g": "当日バイアス整合"}
DIM_BINS = {
    "a": ("一強", "二強", "堅め", "混戦", "中間"),
    "b": ("5-7", "8-11", "12-15", "16-18"),
    "c": ("芝", "ダ"),
    "d": ("~1400", "1401-1800", "1801~"),
    "e": ("~1.5", "1.5-3", "3-7", "7-15", "15~"),
    "f": ("中1週", "使い詰め", "休養明け", "その他"),
    "g": ("順", "中立", "逆"),
}


# ==========================================================================
#  binning(すべて純関数=selftest対象。境界は事前固定・後から動かさない)
# ==========================================================================
def head_bin(n):
    if n is None:
        return None
    if 5 <= n <= 7:
        return "5-7"
    if 8 <= n <= 11:
        return "8-11"
    if 12 <= n <= 15:
        return "12-15"
    if 16 <= n <= 18:
        return "16-18"
    return None                            # <5(複勝なし)/ >18(異常)


def dist_bin(dist):
    if not dist:
        return None
    if dist <= 1400:
        return "~1400"
    if dist <= 1800:
        return "1401-1800"
    return "1801~"


def surf_bin(surf):
    return surf if surf in ("芝", "ダ") else None   # 障は None(次元外)


def odds_bin(o):
    if o is None or o <= 0:
        return None
    if o < 1.5:
        return "~1.5"
    if o < 3:
        return "1.5-3"
    if o < 7:
        return "3-7"
    if o < 15:
        return "7-15"
    return "15~"


def rota_bin(interval, renban):
    """間隔(前走からの日数)/連投度(直近84日の先行出走数) → ローテbin。
    事前固定カスケード(優先順): 休養明け(>=91日) > 使い詰め(直近84日3走+=renban>=2) >
      中1週(11-17日) > その他。前走がDB内に無い(interval None)は None=次元外。"""
    if interval is None:
        return None
    if interval >= 91:
        return "休養明け"
    if renban >= 2:                        # 当該走+直近84日に2走以上=計3走+
        return "使い詰め"
    if 11 <= interval <= 17:
        return "中1週"
    return "その他"


def bias_bin(tag):
    """track_bias.adequacy のタグ → 順/中立/逆。データ不足('-')は None=次元外。"""
    if tag in ("◎", "○"):
        return "順"
    if tag == "✕":
        return "逆"
    if tag in ("△", "—"):
        return "中立"
    return None


def shape_bin(tansho):
    m = SG.race_shape_metrics(tansho, LAM2, LAM3)
    if m is None:
        return None
    return SG.classify_shape(m)


# ==========================================================================
#  グリッド母数(事前登録=多重比較の母数)
# ==========================================================================
def grid_size():
    sizes = {d: len(DIM_BINS[d]) for d in DIMS}
    singles = sum(sizes.values())
    pairs = 0
    for i in range(len(DIMS)):
        for j in range(i + 1, len(DIMS)):
            pairs += sizes[DIMS[i]] * sizes[DIMS[j]]
    per_k = singles + pairs
    return dict(sizes=sizes, singles=singles, pairs=pairs,
                per_k=per_k, total=per_k * KMAX)


# ==========================================================================
#  DB ロード → 賭けアトム(人気k×レース)の生成
# ==========================================================================
def fnum(b, pos, ln):
    return b[pos - 1:pos - 1 + ln].decode("cp932", "replace").strip()


def _int_or_none(s):
    return int(s) if s.isdigit() else None


def load_bets(con, verbose=True):
    """DB全走を走査し、選択窓/確認窓の「人気k×レース」賭けアトムを attrs 付きで生成。

    返り値: dict(select=[bet...], confirm=[bet...], stats=...)
      bet = dict(rk, k, out=複勝払戻(円/100), hit=0/1, attrs={a..g: bin or None})
    """
    t0 = time.time()
    base = TB.load_baseline(con)

    # ---- ra: rk -> レース属性(頭数 n は SE から別途決定=下記 head_n)----
    ra_info = {}
    for (rk, dte, raw) in con.execute("SELECT racekey, date, raw FROM ra"):
        b = bytes(raw)
        jyo = fnum(b, 20, 2)
        t = fnum(b, 706, 2)
        surf = ("ダ" if (t.isdigit() and 23 <= int(t) <= 29)
                else ("障" if (t.isdigit() and int(t) >= 50) else "芝"))
        dist = _int_or_none(fnum(b, 698, 4))
        raceno = _int_or_none(fnum(b, 26, 2))
        ra_info[rk] = dict(date=dte, jyo=jyo, surf=surf,
                           dist=dist, raceno=raceno)

    # ---- 出走頭数: SE 有効人気数(ninki>0 の頭数)= wide_casesplit と同一方式。
    #   ra pos884 は一部レース('00' 未設定)で欠落し、確認窓(2026-06)の約12%が
    #   頭数0→複勝ライン0で非対称に脱落する実測のため不採用。se の 人気(pos364)と
    #   馬番(pos29)のバイトのみ substr で軽量スキャンし、正の人気を持つ頭数を数える。
    head_rank = defaultdict(set)
    for (rk, bnb, nkb) in con.execute(
            "SELECT racekey, substr(raw,29,2), substr(raw,364,2) FROM se"):
        bn = (bytes(bnb).decode("cp932", "replace").strip()
              if bnb is not None else "")
        nk = (bytes(nkb).decode("cp932", "replace").strip()
              if nkb is not None else "")
        if bn.isdigit() and nk.isdigit() and int(nk) > 0:
            head_rank[rk].add(int(nk))
    head_n = {rk: len(v) for rk, v in head_rank.items()}
    for rk, ri in ra_info.items():
        ri["n"] = head_n.get(rk, 0)

    # ---- se: 全履歴(ローテ/脚質の元)+ 窓レースの明細 ----
    hist = defaultdict(list)       # ketto -> [(date, rk, ban, chaku)]  (ローテ)
    style_hist = defaultdict(list)  # ketto -> [(date, normpos4)]        (脚質)
    se_win = defaultdict(list)     # rk -> [(ban, ketto, chaku, ninki, odds)]  窓のみ
    for (rk, ketto, dte, raw) in con.execute(
            "SELECT racekey, ketto, date, raw FROM se"):
        b = bytes(raw)
        ban = _int_or_none(fnum(b, 29, 2))
        if ban is None:
            continue
        cs = fnum(b, 335, 2)
        chaku = int(cs) if (cs.isdigit() and int(cs) > 0) else None
        hist[ketto].append((dte, rk, ban, chaku))
        nf = head_n.get(rk, 0)             # 出走頭数=SE有効人気数(ra pos884非依存)
        k4 = _int_or_none(fnum(b, 358, 2))
        if k4 and nf > 1:
            style_hist[ketto].append((dte, (k4 - 1) / (nf - 1)))
        ri = ra_info.get(rk)
        if ri is None:
            continue
        m = dte[:6]
        if (m in SELECT_MONTHS or m in CONFIRM_MONTHS) and dte < FROZEN_FROM:
            ninki = _int_or_none(fnum(b, 364, 2))
            od = fnum(b, 360, 4)
            odds = (int(od) / 10.0) if (od.isdigit() and int(od) > 0) else None
            se_win[rk].append((ban, ketto, chaku, ninki, odds))

    # ---- ローテ: 各馬の前走・間隔・連投度 ----
    info = {}
    for ketto, entries in hist.items():
        for key, d in RA.build_history_info(entries).items():
            info[(key, ketto)] = d
    for ketto in style_hist:
        style_hist[ketto].sort()

    def style_before(ketto, dte):
        vals = [v for (d, v) in style_hist.get(ketto, []) if d < dte]
        return (sum(vals) / len(vals)) if len(vals) >= 3 else None

    # ---- pay: 窓レースの HR ----
    pay_by = {rk: bytes(raw) for (rk, raw) in con.execute(
        "SELECT racekey, raw FROM pay")}

    # ---- 当日バイアス: (date,jyo) の load_day を lazy cache ----
    day_cache = {}

    def day_races(dte, jyo):
        key = (dte, jyo)
        if key not in day_cache:
            day_cache[key] = TB.load_day(con, dte, jyo)
        return day_cache[key]

    def day_bias(ri):
        """対象レースより前の同場・同サーフェスの確定Rから当日バイアス(平常比dict)。
        先行Rが無ければ None(=算出不能)。"""
        surf = ri["surf"]
        if surf not in ("芝", "ダ"):
            return None
        rno = ri["raceno"] or 99
        prior = [r for r in day_races(ri["date"], ri["jyo"])
                 if r["course"] == surf and (r["race"] or 99) < rno]
        if not prior:
            return None
        return TB.measure_bias(prior, base)

    # ---- 賭けアトム生成 ----
    bets = {"select": [], "confirm": []}
    stats = dict(races_seen=0, races_used=0, bets=0, g_ok=0)
    for rk in sorted(se_win, key=lambda k: ra_info[k]["date"]):
        ri = ra_info[rk]
        stats["races_seen"] += 1
        line = q_omega.fuku_line(ri["n"])
        if line == 0:
            continue                       # 複勝発売なし(<5頭)
        hr = pay_by.get(rk)
        if not hr:
            continue
        hr_fuku = J.parse_hr_fukusho(hr)
        ses = se_win[rk]
        tansho = {ban: odds for (ban, ketto, chaku, ninki, odds) in ses
                  if odds and odds > 0}
        # レース水準 attrs
        ra_attrs = {"a": shape_bin(tansho), "b": head_bin(ri["n"]),
                    "c": surf_bin(ri["surf"]), "d": dist_bin(ri["dist"])}
        dbias = day_bias(ri)               # None or dict(平常比)
        win = "select" if ri["date"][:6] in SELECT_MONTHS else "confirm"
        seen_k = set()
        used = False
        for (ban, ketto, chaku, ninki, odds) in ses:
            if ninki is None or not (1 <= ninki <= KMAX) or ninki in seen_k:
                continue
            if chaku is None:
                continue                   # 着順欠=清算不能
            seen_k.add(ninki)
            hit = 1 if chaku <= line else 0
            out = int(hr_fuku.get(str(ban), 0)) if hit else 0
            hi = info.get((rk, ketto))
            interval = hi["interval"] if hi else None
            renban = hi["renban"] if hi else 0
            style = style_before(ketto, ri["date"])
            tag, _why = TB.adequacy(style, ban, ri["n"], dbias)
            gb = bias_bin(tag)
            if gb is not None:
                stats["g_ok"] += 1
            attrs = dict(ra_attrs)
            attrs["e"] = odds_bin(odds)
            attrs["f"] = rota_bin(interval, renban)
            attrs["g"] = gb
            bets[win].append(dict(rk=rk, k=ninki, out=out, hit=hit, attrs=attrs))
            stats["bets"] += 1
            used = True
        if used:
            stats["races_used"] += 1

    if verbose:
        print("  DBロード %.1fs: 窓レース seen=%d used=%d / 賭け=%d (g算出可=%d)"
              % (time.time() - t0, stats["races_seen"], stats["races_used"],
                 stats["bets"], stats["g_ok"]))
    return dict(select=bets["select"], confirm=bets["confirm"], stats=stats)


# ==========================================================================
#  セル集計
# ==========================================================================
def build_cells(bets):
    """bets → cells[key] = [sum_out, n, n_hit]。key=(k, dimtuple, valtuple)。
    dimtuple は DIMS 順の正準タプル。単一(1次元)+2次元(pair)を機械的に全列挙。"""
    cells = defaultdict(lambda: [0.0, 0, 0])
    for b in bets:
        k = b["k"]
        a = b["attrs"]
        present = [(d, a[d]) for d in DIMS if a[d] is not None]
        for d, v in present:               # 単一条件
            c = cells[(k, (d,), (v,))]
            c[0] += b["out"]; c[1] += 1; c[2] += b["hit"]
        for i in range(len(present)):      # 2条件の組(DIMS順=正準)
            for j in range(i + 1, len(present)):
                d1, v1 = present[i]
                d2, v2 = present[j]
                c = cells[(k, (d1, d2), (v1, v2))]
                c[0] += b["out"]; c[1] += 1; c[2] += b["hit"]
    return cells


def cell_roi(v):
    return (v[0] / v[1]) if v[1] > 0 else None   # ROI%=Σ払戻/n(1点=100円, 払戻は/100円)


def cell_hitrate(v):
    return (100.0 * v[2] / v[1]) if v[1] > 0 else None


def key_label(key):
    k, dims, vals = key
    cond = " × ".join("%s=%s" % (DIM_JP[d], v) for d, v in zip(dims, vals))
    return "人気%d / %s" % (k, cond)


# ==========================================================================
#  レース単位ブートストラップCI
# ==========================================================================
def cell_outcomes(by_k, key):
    """窓内でそのセルに属する賭けの払戻配列(np)。by_k[k]=[bet...]。"""
    k, dims, vals = key
    lst = by_k.get(k, [])
    return np.array([b["out"] for b in lst
                     if all(b["attrs"][d] == v for d, v in zip(dims, vals))],
                    dtype=float)


def boot_ci(arr, rng, nboot=N_BOOT):
    if arr.size == 0:
        return (None, None)
    idx = rng.integers(0, arr.size, size=(nboot, arr.size))
    means = arr[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def group_by_k(bets):
    d = defaultdict(list)
    for b in bets:
        d[b["k"]].append(b)
    return d


# ==========================================================================
#  帰無検定(確認窓 permutation): 偶然の生存セル数分布
# ==========================================================================
def null_test(candidates, conf_by_k, nperm, seed):
    """candidates=[(key, k, midx)](確認窓 n>=MIN_BETS のみ)。
    人気k内で払戻をシャッフル→各候補の確認ROIを再計算→CONF_ROI_MIN 通過数をカウント。
    返り値: dict(actual, null_mean, null_p95, pval, counts)。"""
    outs_by_k = {k: np.array([b["out"] for b in lst], dtype=float)
                 for k, lst in conf_by_k.items()}
    # 実際の生存数(identity=無シャッフル)
    actual = 0
    for (key, k, midx) in candidates:
        if outs_by_k[k][midx].mean() >= CONF_ROI_MIN:
            actual += 1
    rng = np.random.default_rng(seed)
    counts = np.empty(nperm, dtype=int)
    klist = list(outs_by_k)
    for p in range(nperm):
        perm = {k: outs_by_k[k][rng.permutation(outs_by_k[k].size)]
                for k in klist}
        c = 0
        for (key, k, midx) in candidates:
            if perm[k][midx].mean() >= CONF_ROI_MIN:
                c += 1
        counts[p] = c
    return dict(actual=int(actual),
                null_mean=float(counts.mean()),
                null_p95=float(np.percentile(counts, 95)),
                null_max=int(counts.max()),
                pval=float((counts >= actual).mean()),
                counts=counts)


# ==========================================================================
#  ドライバ
# ==========================================================================
def run(nperm=N_PERM, verbose=True):
    con = J.db_open(DB)
    data = load_bets(con, verbose=verbose)
    con.close()
    sel_cells = build_cells(data["select"])
    conf_cells = build_cells(data["confirm"])
    conf_by_k = group_by_k(data["confirm"])
    sel_by_k = group_by_k(data["select"])

    gs = grid_size()
    n_nonempty_sel = sum(1 for v in sel_cells.values() if v[1] > 0)
    n_elig_sel = sum(1 for v in sel_cells.values() if v[1] >= MIN_BETS)

    # ---- 選択: 選択窓 ROI>=100 & n>=30 ----
    cand_keys = [key for key, v in sel_cells.items()
                 if v[1] >= MIN_BETS and cell_roi(v) is not None
                 and cell_roi(v) >= SEL_ROI_MIN]
    cand_keys.sort(key=lambda key: cell_roi(sel_cells[key]), reverse=True)

    # ---- 確認窓 n>=30 の候補のみ帰無検定/生存に載せる ----
    cand_for_null = []
    for key in cand_keys:
        midx = np.array(
            [i for i, b in enumerate(conf_by_k.get(key[0], []))
             if all(b["attrs"][d] == v for d, v in zip(key[1], key[2]))],
            dtype=int)
        if midx.size >= MIN_BETS:
            cand_for_null.append((key, key[0], midx))

    nt = null_test(cand_for_null, conf_by_k, nperm, SEED)

    # ---- 生存セル詳細(選択ROI/確認ROI/CI)----
    rng = np.random.default_rng(SEED + 1)
    survivors = []
    for (key, k, midx) in cand_for_null:
        cv = conf_cells[key]
        croi = cell_roi(cv)
        if croi is None or croi < CONF_ROI_MIN:
            continue
        sv = sel_cells[key]
        s_out = cell_outcomes(sel_by_k, key)
        c_out = cell_outcomes(conf_by_k, key)
        survivors.append(dict(
            label=key_label(key),
            key=[k, list(key[1]), list(key[2])],
            sel_roi=round(cell_roi(sv), 1), sel_n=sv[1],
            sel_hit=round(cell_hitrate(sv), 1),
            conf_roi=round(croi, 1), conf_n=cv[1],
            conf_hit=round(cell_hitrate(cv), 1),
            sel_ci=[round(x, 1) if x is not None else None
                    for x in boot_ci(s_out, rng)],
            conf_ci=[round(x, 1) if x is not None else None
                     for x in boot_ci(c_out, rng)]))
    survivors.sort(key=lambda s: s["conf_roi"], reverse=True)

    # ---- 選択窓 上位候補(参考・確認窓の追随を並記)----
    top_cand = []
    for key in cand_keys[:20]:
        sv = sel_cells[key]
        cv = conf_cells.get(key, [0.0, 0, 0])
        top_cand.append(dict(
            label=key_label(key),
            sel_roi=round(cell_roi(sv), 1), sel_n=sv[1],
            conf_roi=(round(cell_roi(cv), 1) if cv[1] > 0 else None),
            conf_n=cv[1]))

    verdict = "SIGNAL_BEYOND_CHANCE" if nt["actual"] > nt["null_p95"] \
        else "NO_EDGE_MULTIPLICITY"

    summary = dict(
        grid=gs,
        n_select_bets=len(data["select"]),
        n_confirm_bets=len(data["confirm"]),
        n_nonempty_select=n_nonempty_sel,
        n_eligible_select=n_elig_sel,
        n_candidates=len(cand_keys),
        n_candidates_conf30=len(cand_for_null),
        null=dict(actual=nt["actual"], null_mean=round(nt["null_mean"], 2),
                  null_p95=nt["null_p95"], null_max=nt["null_max"],
                  pval=round(nt["pval"], 4), nperm=nperm),
        survivors=survivors,
        top_candidates=top_cand,
        verdict=verdict,
        stats=data["stats"],
    )
    return summary


# ==========================================================================
#  出力(json / md / ledger)
# ==========================================================================
def _fmt_ci(ci):
    if not ci or ci[0] is None:
        return "n/a"
    return "[%.0f, %.0f]" % (ci[0], ci[1])


def write_outputs(summary):
    os.makedirs(RESULTS, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    gs = summary["grid"]
    nl = summary["null"]
    A = []
    A.append("# 複勝の体系的場合分け探索 — 多重比較を生存数の帰無検定で補正\n")
    A.append("賭けアトム=「各レースで人気k番(k=1..8)の複勝を1点(100円)買い」。"
             "セル=(人気k)×(単一条件 or 2条件の組)を機械的に全列挙。"
             "複勝払戻=HR確定(jv_card.parse_hr_fukusho pos142)。購入オッズ=DB確定(se pos360)。\n")
    A.append("## 事前登録グリッド(多重比較の母数=固定)")
    A.append("- 次元: %s" % " / ".join(
        "(%s)%s{%d}" % (d, DIM_JP[d], gs["sizes"][d]) for d in DIMS))
    A.append("- 総セル = 人気%d × (単一%d + 2条件%d) = **%d セル**"
             % (KMAX, gs["singles"], gs["pairs"], gs["total"]))
    A.append("- 選択窓 2026-03..04 / 確認窓 2026-05..06 / 2026-07以降は凍結(不使用)")
    A.append("- 判定: 選択ROI>=%.0f%% & n>=%d → 候補 / 確認ROI>=%.0f%% & n>=%d → 生存\n"
             % (SEL_ROI_MIN, MIN_BETS, CONF_ROI_MIN, MIN_BETS))

    A.append("## 母数と候補")
    A.append("| 指標 | 値 |")
    A.append("|---|---|")
    A.append("| 選択窓 賭け数 | %d |" % summary["n_select_bets"])
    A.append("| 確認窓 賭け数 | %d |" % summary["n_confirm_bets"])
    A.append("| 非空セル(選択窓) | %d |" % summary["n_nonempty_select"])
    A.append("| n>=%d の被検定セル(選択窓) | %d |" % (MIN_BETS, summary["n_eligible_select"]))
    A.append("| 選択通過候補(選択ROI>=%.0f&n>=%d) | %d |"
             % (SEL_ROI_MIN, MIN_BETS, summary["n_candidates"]))
    A.append("| ↑うち確認窓 n>=%d(被生存) | %d |\n"
             % (MIN_BETS, summary["n_candidates_conf30"]))

    A.append("## ★帰無検定(確認窓 permutation, %d回)" % nl["nperm"])
    A.append("人気k内で「レース→複勝払戻」をシャッフルし、選択候補が確認基準を通過する数を数える"
             "=偶然の生存数分布。")
    A.append("| | 値 |")
    A.append("|---|---|")
    A.append("| 実際の生存セル数 | **%d** |" % nl["actual"])
    A.append("| 偶然の生存数 平均 | %.2f |" % nl["null_mean"])
    A.append("| 偶然の生存数 95%%ile | %.1f |" % nl["null_p95"])
    A.append("| 偶然の生存数 最大 | %d |" % nl["null_max"])
    A.append("| p値 P(偶然>=実際) | %.4f |" % nl["pval"])
    A.append("| 判定 | **%s** |\n" % summary["verdict"])
    if summary["verdict"] == "SIGNAL_BEYOND_CHANCE":
        A.append("→ 実際の生存数が偶然の95%ileを**超える**=場合分けに偶然を超えるシグナル。\n")
    else:
        A.append("→ 実際の生存数は偶然の95%ile以下=生存セルが在っても**多重比較の産物**"
                 "(場合分けを増やした分だけ偶然勝つセルが出ているだけ)。\n")

    A.append("## 生存セル(選択→確認 両基準を通過)")
    if summary["survivors"]:
        A.append("| セル | 選択ROI(n) | 確認ROI(n) | 確認的中 | 確認CI |")
        A.append("|---|---|---|---|---|")
        for s in summary["survivors"]:
            A.append("| %s | %.0f%%(%d) | %.0f%%(%d) | %.0f%% | %s |"
                     % (s["label"], s["sel_roi"], s["sel_n"], s["conf_roi"],
                        s["conf_n"], s["conf_hit"], _fmt_ci(s["conf_ci"])))
        A.append("")
    else:
        A.append("**生存セルなし(0)**。\n")

    A.append("## 選択窓 上位候補(参考: 確認窓での追随)")
    A.append("| セル | 選択ROI(n) | 確認ROI(n) |")
    A.append("|---|---|---|")
    for c in summary["top_candidates"]:
        cr = ("%.0f%%(%d)" % (c["conf_roi"], c["conf_n"])) if c["conf_roi"] is not None else "—"
        A.append("| %s | %.0f%%(%d) | %s |" % (c["label"], c["sel_roi"], c["sel_n"], cr))
    A.append("")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(A))


def append_ledger(summary):
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    kept, hdr = [], header
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if rows:
            hdr = rows[0]
            for r in rows[1:]:
                if r and dict(zip(hdr, r)).get("script") != SCRIPT:
                    kept.append(r)
    today = datetime.now().strftime("%Y-%m-%d")
    gs = summary["grid"]
    nl = summary["null"]
    cfg = ("複勝の体系的場合分け(人気k×単一/2条件, HR確定複勝100円ROI, "
           "DB選択窓固定→確認窓一発, 母数=%dセル, 多重比較=確認窓permutation%d回で生存数を帰無検定)"
           % (gs["total"], nl["nperm"]))

    def row(metric, value, notes, ps="2026-03..04", pc="2026-05..06"):
        return [today, SCRIPT, cfg, ps, pc, metric, value, notes]

    new = []
    new.append(row("grid_cells", str(gs["total"]),
                   "人気8×(単一%d+2条件%d)。7次元{形状/頭数/芝ダ/距離/オッズ帯/ローテ/当日バイアス}"
                   % (gs["singles"], gs["pairs"])))
    new.append(row("n_candidates", str(summary["n_candidates"]),
                   "選択窓ROI>=%.0f&n>=%d(被生存=確認窓n>=%d は %d)"
                   % (SEL_ROI_MIN, MIN_BETS, MIN_BETS, summary["n_candidates_conf30"])))
    new.append(row("survivors_actual", str(nl["actual"]),
                   "選択→確認 両基準(確認ROI>=%.0f&n>=%d)を通過した実生存セル数"
                   % (CONF_ROI_MIN, MIN_BETS)))
    new.append(row("null_survivors_mean", "%.2f" % nl["null_mean"],
                   "確認窓permutation(人気k内シャッフル)%d回の偶然生存数 平均。95%%ile=%.1f"
                   % (nl["nperm"], nl["null_p95"])))
    new.append(row("null_pvalue", "%.4f" % nl["pval"],
                   "P(偶然の生存数>=実生存数)。<0.05=偶然を超える"))
    surv_lbl = ";".join(s["label"] for s in summary["survivors"]) or "none"
    new.append(row("survivor_cells", surv_lbl[:300],
                   "生存セル(確認ROI/CIはjson参照)。0=生存なし"))
    new.append(row("fukusho_casesplit_verdict", summary["verdict"],
                   "SIGNAL_BEYOND_CHANCE=実生存>偶然95%ile / NO_EDGE_MULTIPLICITY=生存は多重比較の産物",
                   "2026-03..04", "2026-05..06"))
    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(kept)
        w.writerows(new)
    return len(new)


# ==========================================================================
#  selftest(セル列挙数・ROI手検証・permutation不変量)
# ==========================================================================
def _selftest():
    fails = []

    def ck(cond, msg):
        if not cond:
            fails.append(msg)

    # (1) グリッド母数の手計算一致
    gs = grid_size()
    ck(gs["singles"] == 26, "singles=26 期待 got %d" % gs["singles"])
    ck(gs["pairs"] == 286, "pairs=286 期待 got %d" % gs["pairs"])
    ck(gs["per_k"] == 312, "per_k=312 期待 got %d" % gs["per_k"])
    ck(gs["total"] == 2496, "total=2496 期待 got %d" % gs["total"])

    # (2) binning 境界(事前固定)
    ck(head_bin(7) == "5-7" and head_bin(8) == "8-11" and head_bin(4) is None
       and head_bin(18) == "16-18", "head_bin 境界")
    ck(dist_bin(1400) == "~1400" and dist_bin(1401) == "1401-1800"
       and dist_bin(1800) == "1401-1800" and dist_bin(1801) == "1801~", "dist_bin 境界")
    ck(odds_bin(1.4) == "~1.5" and odds_bin(1.5) == "1.5-3" and odds_bin(3) == "3-7"
       and odds_bin(7) == "7-15" and odds_bin(15) == "15~", "odds_bin 境界")
    ck(rota_bin(95, 0) == "休養明け" and rota_bin(14, 2) == "使い詰め"
       and rota_bin(14, 1) == "中1週" and rota_bin(30, 0) == "その他"
       and rota_bin(None, 0) is None, "rota_bin カスケード")
    ck(bias_bin("◎") == "順" and bias_bin("✕") == "逆" and bias_bin("△") == "中立"
       and bias_bin("-") is None, "bias_bin マップ")

    # (3) build_cells / ROI 手検証
    def mkbet(k, a, out, hit):
        attrs = {d: None for d in DIMS}
        attrs.update(a)
        return dict(rk="x", k=k, out=out, hit=hit, attrs=attrs)
    bets = [
        mkbet(1, {"a": "一強", "b": "8-11"}, 200, 1),
        mkbet(1, {"a": "一強", "b": "8-11"}, 0, 0),
        mkbet(1, {"a": "一強", "b": "12-15"}, 400, 1),
    ]
    cells = build_cells(bets)
    # (人気1, 形状=一強) は3件, Σ払戻=600 → ROI=200%
    v = cells[(1, ("a",), ("一強",))]
    ck(v[1] == 3 and abs(cell_roi(v) - 200.0) < 1e-9, "cell ROI 手検証(single)")
    ck(cell_hitrate(v) - (200.0 / 3) < 1e-6, "cell hitrate")
    # (人気1, 形状=一強, 頭数=8-11) は2件, Σ=200 → ROI=100%
    v2 = cells[(1, ("a", "b"), ("一強", "8-11"))]
    ck(v2[1] == 2 and abs(cell_roi(v2) - 100.0) < 1e-9, "cell ROI 手検証(pair)")
    # 列挙数: 3件の bet が生む distinct cell 数(single 3種 + pair: 各betに1組)
    #   b1: a=一強,b=8-11 → single{(a,一強),(b,8-11)} + pair{(a,b,一強,8-11)}
    #   b2: 同上 (同cellに合流)
    #   b3: a=一強,b=12-15 → single{(a,一強)合流,(b,12-15)新} + pair{(a,b,一強,12-15)新}
    #   distinct: (a,一強),(b,8-11),(b,12-15),(ab,一強8-11),(ab,一強12-15) = 5
    ck(len(cells) == 5, "distinct cell 列挙数=5 期待 got %d" % len(cells))

    # (4) permutation 不変量: identity で actual 一致 / 生存数∈[0,C] / k内平均不変
    conf = [
        mkbet(1, {"a": "一強"}, 300, 1),   # cellA: 人気1×一強 (n=3, mean=100)
        mkbet(1, {"a": "一強"}, 0, 0),
        mkbet(1, {"a": "一強"}, 0, 0),
        mkbet(1, {"a": "混戦"}, 900, 1),   # cellB: 人気1×混戦 (n=3, mean=300)
        mkbet(1, {"a": "混戦"}, 0, 0),
        mkbet(1, {"a": "混戦"}, 0, 0),
    ]
    cbk = group_by_k(conf)
    # 2候補: A(mean100<105→不生存) / B(mean300>=105→生存)
    keyA = (1, ("a",), ("一強",))
    keyB = (1, ("a",), ("混戦",))
    idxA = np.array([0, 1, 2]); idxB = np.array([3, 4, 5])
    cands = [(keyA, 1, idxA), (keyB, 1, idxB)]
    nt = null_test(cands, cbk, nperm=200, seed=1)
    ck(nt["actual"] == 1, "identity生存数=1 期待 got %d" % nt["actual"])
    ck(0 <= nt["null_mean"] <= 2, "null_mean∈[0,C]")
    ck(nt["null_max"] <= 2, "null_max<=候補数")
    # k内 全払戻の総和はシャッフル不変 → 全6件を1候補で見れば mean 一定
    keyAll = (1, ("a",), ("__all__",))  # ダミー(全indexで平均)
    allidx = np.array([0, 1, 2, 3, 4, 5])
    outs = np.array([b["out"] for b in cbk[1]], float)
    rng = np.random.default_rng(7)
    m0 = outs.mean()
    ok = all(abs(outs[rng.permutation(6)].mean() - m0) < 1e-9 for _ in range(50))
    ck(ok, "k内 全体平均のpermutation不変(単調性)")

    # (5) boot_ci が実平均を囲む(サニティ)
    arr = np.array([0, 0, 300, 0, 0, 900], float)
    lo, hi = boot_ci(arr, np.random.default_rng(3), nboot=500)
    ck(lo <= arr.mean() <= hi, "boot_ci が実平均を囲む")

    if fails:
        print("SELFTEST FAIL:")
        for m in fails:
            print("  -", m)
        return 1
    print("SELFTEST OK (grid=%d cells, %d checks)" % (gs["total"], 20))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=N_PERM)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(_selftest())
    t0 = time.time()
    summary = run(nperm=a.nperm, verbose=True)
    n = append_ledger(summary)
    write_outputs(summary)
    nl = summary["null"]
    print("\n=== 複勝 場合分け探索 完了 (%.1fs) ===" % (time.time() - t0))
    print("母数=%dセル / 選択候補=%d(確認n>=30: %d)"
          % (summary["grid"]["total"], summary["n_candidates"],
             summary["n_candidates_conf30"]))
    print("実生存=%d / 偶然の生存 平均=%.2f 95%%ile=%.1f / p=%.4f → %s"
          % (nl["actual"], nl["null_mean"], nl["null_p95"], nl["pval"],
             summary["verdict"]))
    print("生存セル: %s"
          % (";".join(s["label"] for s in summary["survivors"]) or "なし(0)"))
    print("出力: %s / %s / ledger(+%d行)" % (OUT_JSON, OUT_MD, n))


if __name__ == "__main__":
    main()
