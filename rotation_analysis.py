# -*- coding: utf-8 -*-
"""rotation_analysis.py — レース間隔・連投(中1週/連闘/使い詰め)の市場較正分析

ユーザー要望: 「中一週、連投の馬について分析」。
分析の核心 = 市場の値付けが正しいか(実現率 vs 市場インプライド)であって、生の好走率ではない
(生の傾向は織込済み=α=0の法則が既定)。=> 各ローテ区間で「実現3着内率 / 市場インプライド3着内率」の
比(>1=市場が嫌いすぎ / <1=市場が好きすぎ / ≒1=正しく織込)を測り、実払戻ROI(単勝/複勝)を併記する。

手本: results/nikyou_analysis.md と同じ型。市場インプライドは market_softness と同一手法
  (単勝オッズ→q_omega.market_win_probs=控除除去→top3_prob_from_strengths(λ2,λ3)で各馬の3着内確率)。

やること:
  1. 各馬(ketto)の出走をDB内で日付順に連結し、レース間隔(前走からの日数)と直近連投度(直近84日の出走回数)を算出。
     間隔bins(事前固定): 連闘(4-10日)/中1週(11-17日)/中2週(18-24日)/中3-5週(25-45日)/
       中6-12週(46-90日)/休養明け(91日+)。DB内に前走が無い走は「窓外・除外」とし件数報告。
     連投度: 直近84日の出走回数(当該走を含まず) 0/1/2/3+。
  2. 区間別の市場較正(全年=記述統計=仮説生成): n / 3着内実現率 vs インプライド / 比 / 平均人気。
  3. 区間別の実払戻フラットROI(HR確定・100円): 単勝・複勝。
  4. 交互作用(事前固定・これのみ): (a)間隔×前走着順 (b)間隔×連投度 (c)間隔×芝ダ (d)中1週以下×クラス替わり。
  5. ルール検定(★凍結規律): 全年で目立つセルでなく、選択窓2026-03..04で候補固定→確認窓2026-05..06一発。
     基準事前固定: 選択窓ROI>=100% & n>=30点 → 確認窓ROI>=105% & n>=30。候補プールの母数を明記。

規律:
  - DB全年=記述統計(仮説生成)。ルール検定のみ選択窓固定→確認窓一発。
  - 記述統計の母集団は DB収録の 2026-06-30 まで(2026-07-01以降=凍結ホールドアウトは選択にも記述にも使わない)。
    ただし前走リンクの履歴照合には全se(将来日含む)を使う(=間隔計算は正しく、対象走のみ期間で絞る)。
  - 実払戻ROIは確定HRのフラット100円(券種オッズ非依存)。発注しない(記録・分類・検定のみ)。COM非依存。
  - ★1年DBの制約: DB開始(2025-06-28)以前に前走がある馬は「窓外」に落ちる=休養明け(91日+)は
    右側打切りで過少計上・DB後半に偏る。連投度も同様に序盤で過少。=解釈上の注意として明記。

依存: 標準ライブラリ + numpy + q_omega + jv_odds(parse_o1) + jv_card(HR parser)。新規ファイル(既存py非編集)。

実行(PYTHONUTF8=1・conda run 禁止):
  python rotation_analysis.py            全年較正+区間ROI+交互作用+ルール検定 を出力
  python rotation_analysis.py --selftest 間隔bin境界・連投カウント・ROI手検証を assert
"""
import os
import sys
import csv
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, date

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega          # noqa: E402
import jv_odds          # noqa: E402  (parse_o1)
import jv_card as J     # noqa: E402  (HR parser / fnum)

DB = r".\jv_race.db"
RESULTS = r".\results"
LEDGER = os.path.join(RESULTS, "trial_ledger.csv")
OUT_JSON = os.path.join(RESULTS, "rotation_analysis.json")
OUT_MD = os.path.join(RESULTS, "rotation_analysis.md")
FIT_JSON = os.path.join(RESULTS, "q_omega_fit.json")

MIN_HORSES = 6                 # 3着内(top3)が意味を持つ最小頭数(q_omega の既定に合わせる)
RECENT_DAYS = 84              # 連投度の窓(直近84日)
UNIVERSE_END = "20260630"    # 記述統計の対象走はこの日まで(2026-07-01以降は凍結ホールドアウト)
FROZEN_FROM = "20260701"

SELECT_MONTHS = {"202603", "202604"}
CONFIRM_MONTHS = {"202605", "202606"}
SEL_ROI_MIN = 100.0
CONF_ROI_MIN = 105.0
MIN_PTS = 30

# 間隔bin(事前固定・後から動かさない)
INTERVAL_ORDER = ["連闘", "中1週", "中2週", "中3-5週", "中6-12週", "休養明け"]
RENBAN_ORDER = ["0", "1", "2", "3+"]
PREVCHAKU_ORDER = ["3着内", "4-9着", "10着-"]
CLASS_ORDER = ["昇級", "同級", "降級"]

# クラス(最若年条件コード RA pos635, 3byte)→ 勝ち class level(勝数ベース序列)
CLASS_LEVEL = {
    "701": 0, "702": 0, "703": 0,   # 新馬/未出走/未勝利 = 未勝利級
    "005": 1,                        # 1勝クラス(旧500万下)
    "010": 2,                        # 2勝クラス(旧1000万下)
    "016": 3,                        # 3勝クラス(旧1600万下)
    "999": 4,                        # オープン(OP/L/重賞)
}


# ==========================================================================
#  区間・連投・前走着順・クラスの分類(すべて純関数=selftest対象)
# ==========================================================================
def interval_bin(d):
    """前走からの日数 d → 間隔bin。範囲外(None/1-3日)は None(=6binに入れない)。"""
    if d is None:
        return None
    if 4 <= d <= 10:
        return "連闘"
    if 11 <= d <= 17:
        return "中1週"
    if 18 <= d <= 24:
        return "中2週"
    if 25 <= d <= 45:
        return "中3-5週"
    if 46 <= d <= 90:
        return "中6-12週"
    if d >= 91:
        return "休養明け"
    return None                       # d in 1..3(JRAでは実質発生しない異常/同日)


def renban_bin(k):
    """直近84日の出走回数(当該走を含まず) → '0'/'1'/'2'/'3+'。"""
    if k <= 0:
        return "0"
    if k == 1:
        return "1"
    if k == 2:
        return "2"
    return "3+"


def prev_chaku_bin(c):
    """前走着順 c → '3着内'/'4-9着'/'10着-'。欠損は None。"""
    if c is None or c <= 0:
        return None
    if c <= 3:
        return "3着内"
    if c <= 9:
        return "4-9着"
    return "10着-"


def class_level(code):
    """最若年条件コード(str) → 勝ち class level(int) or None。"""
    return CLASS_LEVEL.get((code or "").strip())


def class_change(prev_lvl, cur_lvl):
    """前走 class level と当該走 class level → '昇級'/'同級'/'降級' or None(判別不能)。"""
    if prev_lvl is None or cur_lvl is None:
        return None
    if cur_lvl > prev_lvl:
        return "昇級"
    if cur_lvl < prev_lvl:
        return "降級"
    return "同級"


def course_of(ra):
    """RA生バイト → '芝'/'ダ'/'障'(TrackCD pos706, 他スクリプトと同一)。"""
    t = J.fnum(ra, 706, 2)
    if not t.isdigit():
        return "芝"
    t = int(t)
    return "ダ" if 23 <= t <= 29 else ("障" if t >= 50 else "芝")


def _d(s):
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def daydiff(a, b):
    """YYYYMMDD 文字列 a,b → (a - b) の日数。"""
    return (_d(a) - _d(b)).days


# ==========================================================================
#  馬ごとの出走履歴から 前走・間隔・連投度 を算出(selftest対象)
# ==========================================================================
def build_history_info(entries, recent_days=RECENT_DAYS):
    """1頭の出走履歴 entries=[(date, key, ban, chaku), ...](日付昇順)から、
       各出走 key → dict(prev_date, prev_key, prev_chaku, interval, renban) を返す。
       先頭出走(前走なし)は prev_date=None・interval=None。renban=直近recent_days日の先行出走数。"""
    out = {}
    lst = sorted(entries, key=lambda x: x[0])
    for i, (dt, key, ban, chaku) in enumerate(lst):
        prev = lst[i - 1] if i >= 1 else None
        interval = daydiff(dt, prev[0]) if prev else None
        # 連投度: j<i かつ (dt - lst[j].date) <= recent_days の件数(昇順なので後方から数え、超えたら打切り)
        cnt = 0
        for j in range(i - 1, -1, -1):
            if lst[j][0] >= dt:
                continue
            if daydiff(dt, lst[j][0]) <= recent_days:
                cnt += 1
            else:
                break
        out[key] = dict(
            prev_date=(prev[0] if prev else None),
            prev_key=(prev[1] if prev else None),
            prev_chaku=(prev[3] if prev else None),
            interval=interval, renban=cnt)
    return out


# ==========================================================================
#  DB ロード → 馬単位(出走単位)レコード
# ==========================================================================
def fnum(b, pos, ln):
    return b[pos - 1:pos - 1 + ln].decode("cp932", "replace").strip()


def load_records(con, lam2, lam3, verbose=True):
    """DB全走を走査し、前走リンク済みの出走単位レコードのリストを返す。

    レコード dict:
      ketto, key, date, month, surface, cur_lvl,
      interval, ibin, renban, rbin, prev_chaku, pcbin, cchange,
      won(0/1), top3(0/1), imp_win, imp_top3, ninki,
      tan_ret, has_fuku, fuku_placed, fuku_ret
    返り値: (records, stats)
    """
    import time
    t0 = time.time()
    # ---- ra: date / raw / class / course ----
    ra_by = {}
    class_by = {}
    course_by = {}
    for (rk, dte, raw) in con.execute("SELECT racekey, date, raw FROM ra"):
        b = bytes(raw)
        ra_by[rk] = dte
        class_by[rk] = class_level(fnum(b, 635, 3))
        course_by[rk] = course_of(b)
    odds_by = {rk: bytes(raw) for (rk, raw) in con.execute("SELECT racekey, raw FROM odds")}
    pay_by = {rk: bytes(raw) for (rk, raw) in con.execute("SELECT racekey, raw FROM pay")}

    # ---- se: 全履歴(将来日含む)→ 馬ごと履歴 & レースごと ----
    hist = defaultdict(list)          # ketto -> [(date, key, ban, chaku)]
    se_by_rk = defaultdict(list)      # key -> [(ban, ketto, chaku)]
    for (rk, ketto, dte, raw) in con.execute("SELECT racekey, ketto, date, raw FROM se"):
        b = bytes(raw)
        bs = fnum(b, 29, 2)
        cs = fnum(b, 335, 2)
        if not bs.isdigit():
            continue
        ban = int(bs)
        chaku = int(cs) if (cs.isdigit() and int(cs) > 0) else None
        hist[ketto].append((dte, rk, ban, chaku))
        se_by_rk[rk].append((ban, ketto, chaku))

    # ---- 各馬の前走・間隔・連投度 ----
    info = {}                          # (key, ketto) -> history info dict
    for ketto, entries in hist.items():
        hi = build_history_info(entries)
        for key, d in hi.items():
            info[(key, ketto)] = d

    # ---- レース単位で市場・HR を計算し、出走単位レコードを emit ----
    records = []
    stats = dict(races_total=len(ra_by), races_used=0, starts_seen=0,
                 skip_no_odds=0, skip_small=0, skip_frozen=0, skip_no_chaku=0,
                 excl_no_prev=0, excl_short=0, used=0)
    for rk in sorted(ra_by, key=lambda k: ra_by[k]):
        dte = ra_by[rk]
        if dte >= FROZEN_FROM:          # 凍結ホールドアウトは記述統計から除外
            stats["skip_frozen"] += 1
            continue
        if dte > UNIVERSE_END:
            stats["skip_frozen"] += 1
            continue
        o1_raw = odds_by.get(rk)
        if not o1_raw:
            stats["skip_no_odds"] += 1
            continue
        o1 = jv_odds.parse_o1(o1_raw.decode("cp932", "replace"))
        tan = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
        if len(tan) < MIN_HORSES:
            stats["skip_small"] += 1
            continue
        wp = q_omega.market_win_probs(tan)
        if len(wp) < MIN_HORSES:
            stats["skip_small"] += 1
            continue
        n = len(wp)
        ptop3 = q_omega.top3_prob_from_strengths(wp, lam2, lam3)   # Σ=3
        # 人気(単勝オッズ昇順の順位, 1=1番人気)
        rank = {ban: i + 1 for i, ban in enumerate(sorted(tan, key=lambda b: tan[b]))}
        line = q_omega.fuku_line(n)
        hr = pay_by.get(rk)
        hr_tan = J.parse_hr_tansho(hr) if hr else {}
        hr_fuku = J.parse_hr_fukusho(hr) if hr else {}
        surface = course_by[rk]
        cur_lvl = class_by.get(rk)
        month = dte[:6]
        stats["races_used"] += 1

        for (ban, ketto, chaku) in se_by_rk.get(rk, []):
            stats["starts_seen"] += 1
            if ban not in wp:
                continue                # 単勝オッズ無し(取消等)
            if chaku is None:
                stats["skip_no_chaku"] += 1
                continue                # 着順欠=実現不能
            hi = info.get((rk, ketto))
            if hi is None or hi["prev_date"] is None:
                stats["excl_no_prev"] += 1
                continue                # DB内に前走なし=窓外・除外
            ib = interval_bin(hi["interval"])
            if ib is None:
                stats["excl_short"] += 1
                continue                # 1-3日=異常/同日
            rbin = renban_bin(hi["renban"])
            pcbin = prev_chaku_bin(hi["prev_chaku"])
            prev_lvl = class_by.get(hi["prev_key"])
            cchange = class_change(prev_lvl, cur_lvl)

            won = 1 if chaku == 1 else 0
            top3 = 1 if chaku <= 3 else 0
            tan_ret = int(hr_tan.get(str(ban), 0)) if won else 0
            has_fuku = 1 if line > 0 else 0
            fuku_placed = 1 if (line > 0 and chaku <= line) else 0
            fuku_ret = int(hr_fuku.get(str(ban), 0)) if fuku_placed else 0

            records.append(dict(
                ketto=ketto, key=rk, date=dte, month=month, surface=surface,
                cur_lvl=cur_lvl, interval=hi["interval"], ibin=ib,
                renban=hi["renban"], rbin=rbin,
                prev_chaku=hi["prev_chaku"], pcbin=pcbin, cchange=cchange,
                won=won, top3=top3,
                imp_win=float(wp[ban]), imp_top3=float(ptop3.get(ban, 0.0)),
                ninki=rank[ban],
                tan_ret=tan_ret, has_fuku=has_fuku,
                fuku_placed=fuku_placed, fuku_ret=fuku_ret))
            stats["used"] += 1

    if verbose:
        print("  DB走査 %.1fs: レース%d(使用%d) 出走%d → 有効レコード%d"
              % (__import__("time").time() - t0, stats["races_total"],
                 stats["races_used"], stats["starts_seen"], stats["used"]))
        print("    除外: 前走なし(窓外)%d / <4日 %d / 着順欠 %d / 小頭数 %d / 凍結+期間外 %d"
              % (stats["excl_no_prev"], stats["excl_short"], stats["skip_no_chaku"],
                 stats["skip_small"], stats["skip_frozen"]))
    return records, stats


# ==========================================================================
#  セル集計: 実現/インプライド較正 + 実払戻ROI
# ==========================================================================
def cell_metrics(recs):
    """レコード部分集合 → 3着内実現/インプライド較正・単複ROI・平均人気。"""
    n = len(recs)
    if n == 0:
        return dict(n=0)
    top3_real = sum(r["top3"] for r in recs) / n
    top3_imp = sum(r["imp_top3"] for r in recs) / n
    win_real = sum(r["won"] for r in recs) / n
    win_imp = sum(r["imp_win"] for r in recs) / n
    ninki = sum(r["ninki"] for r in recs) / n
    # 単勝 flat ROI(全レコードが1点)
    tan_pts = n
    tan_ret = sum(r["tan_ret"] for r in recs)
    tan_roi = (tan_ret / (100.0 * tan_pts) * 100.0) if tan_pts else None
    # 複勝 flat ROI(複勝発売=has_fuku のみ)
    fs = [r for r in recs if r["has_fuku"]]
    fuku_pts = len(fs)
    fuku_ret = sum(r["fuku_ret"] for r in fs)
    fuku_hit = sum(r["fuku_placed"] for r in fs)
    fuku_roi = (fuku_ret / (100.0 * fuku_pts) * 100.0) if fuku_pts else None
    return dict(
        n=n,
        top3_real=top3_real, top3_imp=top3_imp,
        top3_ratio=(top3_real / top3_imp if top3_imp > 0 else None),
        win_real=win_real, win_imp=win_imp,
        win_ratio=(win_real / win_imp if win_imp > 0 else None),
        ninki_mean=ninki,
        tan_pts=tan_pts, tan_ret=tan_ret, tan_roi=tan_roi,
        tan_hit=sum(r["won"] for r in recs),
        fuku_pts=fuku_pts, fuku_ret=fuku_ret, fuku_roi=fuku_roi, fuku_hit=fuku_hit)


def roi_only(recs, ticket):
    """部分集合 → (roi, pts, hit)。ticket in {'単勝','複勝'}。ルール検定の点数=pts。"""
    if ticket == "単勝":
        pts = len(recs)
        ret = sum(r["tan_ret"] for r in recs)
        hit = sum(r["won"] for r in recs)
    else:
        fs = [r for r in recs if r["has_fuku"]]
        pts = len(fs)
        ret = sum(r["fuku_ret"] for r in fs)
        hit = sum(r["fuku_placed"] for r in fs)
    roi = (ret / (100.0 * pts) * 100.0) if pts else None
    return roi, pts, hit


# ==========================================================================
#  ルール検定(選択窓固定 → 確認窓一発)。候補プール=6区間×{単勝,複勝}=12
# ==========================================================================
def rule_test(records):
    sel = [r for r in records if r["month"] in SELECT_MONTHS]
    conf = [r for r in records if r["month"] in CONFIRM_MONTHS]
    candidates = []
    for ib in INTERVAL_ORDER:
        for tk in ("単勝", "複勝"):
            candidates.append(("%s×%s" % (ib, tk), ib, tk))
    detail = []
    survivors = []
    for name, ib, tk in candidates:
        s = [r for r in sel if r["ibin"] == ib]
        c = [r for r in conf if r["ibin"] == ib]
        sr, sp, sh = roi_only(s, tk)
        cr, cp, ch = roi_only(c, tk)
        selected = (sr is not None and sr >= SEL_ROI_MIN and sp >= MIN_PTS)
        survive = bool(selected and cr is not None and cr >= CONF_ROI_MIN and cp >= MIN_PTS)
        detail.append(dict(slot=name, ibin=ib, ticket=tk,
                           sel_roi=sr, sel_pts=sp, sel_hit=sh,
                           conf_roi=cr, conf_pts=cp, conf_hit=ch,
                           selected=selected, survive=survive))
        if survive:
            survivors.append(name)
    return dict(n_candidates=len(candidates), detail=detail, survivors=survivors,
                n_sel=len(sel), n_conf=len(conf))


# ==========================================================================
#  出力ヘルパ
# ==========================================================================
def _pct(x):
    return "%.1f%%" % (x * 100.0) if isinstance(x, (int, float)) else "N/A"


def _roi(x):
    return "%.1f%%" % x if isinstance(x, (int, float)) else "N/A"


def _r3(x):
    return "%.3f" % x if isinstance(x, (int, float)) else "N/A"


def verdict_of(ratio):
    if not isinstance(ratio, (int, float)):
        return "N/A"
    if ratio >= 1.05:
        return "市場が嫌いすぎ(過小)"
    if ratio <= 0.95:
        return "市場が好きすぎ(過大)"
    return "正しく織込(≒公正)"


# ==========================================================================
#  レポート生成
# ==========================================================================
def build_outputs(records, stats, lam2, lam3, lam_src):
    os.makedirs(RESULTS, exist_ok=True)
    dates = sorted(r["date"] for r in records)
    span = "%s..%s" % (dates[0], dates[-1]) if dates else "N/A"

    # --- 主表: 6区間 marginal ---
    by_bin = {ib: cell_metrics([r for r in records if r["ibin"] == ib]) for ib in INTERVAL_ORDER}
    all_cell = cell_metrics(records)
    # --- 連投度 marginal ---
    by_renban = {rb: cell_metrics([r for r in records if r["rbin"] == rb]) for rb in RENBAN_ORDER}

    # --- 交互作用 ---
    inter_a = {}   # 間隔×前走着順
    for ib in INTERVAL_ORDER:
        inter_a[ib] = {pc: cell_metrics([r for r in records if r["ibin"] == ib and r["pcbin"] == pc])
                       for pc in PREVCHAKU_ORDER}
    inter_b = {}   # 間隔×連投度
    for ib in INTERVAL_ORDER:
        inter_b[ib] = {rb: cell_metrics([r for r in records if r["ibin"] == ib and r["rbin"] == rb])
                       for rb in RENBAN_ORDER}
    inter_c = {}   # 間隔×芝ダ
    for ib in INTERVAL_ORDER:
        inter_c[ib] = {sf: cell_metrics([r for r in records if r["ibin"] == ib and r["surface"] == sf])
                       for sf in ("芝", "ダ")}
    # (d) 中1週以下(連闘+中1週)×クラス替わり
    short_ibins = ("連闘", "中1週")
    inter_d = {}
    class_dist = defaultdict(int)
    for r in records:
        if r["ibin"] in short_ibins:
            class_dist[r["cchange"]] += 1
    for ib in short_ibins:
        inter_d[ib] = {cc: cell_metrics([r for r in records
                                         if r["ibin"] == ib and r["cchange"] == cc])
                       for cc in CLASS_ORDER}

    rt = rule_test(records)

    # ---------------- JSON ----------------
    def cj(c):
        if c.get("n", 0) == 0:
            return dict(n=0)
        return dict(n=c["n"], top3_real=c["top3_real"], top3_imp=c["top3_imp"],
                    top3_ratio=c["top3_ratio"], win_real=c["win_real"], win_imp=c["win_imp"],
                    win_ratio=c["win_ratio"], ninki_mean=c["ninki_mean"],
                    tan_roi=c["tan_roi"], tan_pts=c["tan_pts"], tan_hit=c["tan_hit"],
                    fuku_roi=c["fuku_roi"], fuku_pts=c["fuku_pts"], fuku_hit=c["fuku_hit"])

    js = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        task="レース間隔・連投(中1週/連闘/使い詰め)の市場較正分析",
        db_span=span, universe_end=UNIVERSE_END, frozen_from=FROZEN_FROM,
        lambdas=dict(lam2=lam2, lam3=lam3, source=lam_src),
        min_horses=MIN_HORSES, recent_days=RECENT_DAYS,
        method_note=("市場インプライド3着内率=単勝オッズ→market_win_probs(控除除去)→"
                     "top3_prob_from_strengths(λ2,λ3)(Σ=3, market_softness同一手法)。"
                     "実現3着内=着順<=3。比>1=市場が嫌いすぎ(過小)。ROIは確定HRのフラット100円。"
                     "★1年DB制約: DB開始以前に前走がある馬は窓外→休養明けは右打切りで過少計上。"),
        load_stats=stats,
        n_records=len(records),
        all=cj(all_cell),
        by_interval={ib: cj(by_bin[ib]) for ib in INTERVAL_ORDER},
        by_renban={rb: cj(by_renban[rb]) for rb in RENBAN_ORDER},
        interactions=dict(
            interval_x_prevchaku={ib: {pc: cj(inter_a[ib][pc]) for pc in PREVCHAKU_ORDER}
                                  for ib in INTERVAL_ORDER},
            interval_x_renban={ib: {rb: cj(inter_b[ib][rb]) for rb in RENBAN_ORDER}
                               for ib in INTERVAL_ORDER},
            interval_x_surface={ib: {sf: cj(inter_c[ib][sf]) for sf in ("芝", "ダ")}
                                for ib in INTERVAL_ORDER},
            short_x_classchange={ib: {cc: cj(inter_d[ib][cc]) for cc in CLASS_ORDER}
                                 for ib in short_ibins},
            classchange_dist={(k if k else "不明"): v for k, v in class_dist.items()},
        ),
        rule_test=dict(
            candidate_pool="6区間 × {単勝,複勝} = %d" % rt["n_candidates"],
            n_candidates=rt["n_candidates"],
            selection_bar=dict(sel_roi_min=SEL_ROI_MIN, min_pts=MIN_PTS),
            confirm_bar=dict(conf_roi_min=CONF_ROI_MIN, min_pts=MIN_PTS),
            n_select=rt["n_sel"], n_confirm=rt["n_conf"],
            detail=rt["detail"], survivors=rt["survivors"]),
        verdict_survivors=rt["survivors"])
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=1)

    # ---------------- MD ----------------
    L = []
    A = L.append
    A("# レース間隔・連投の市場較正分析(中1週/連闘/使い詰め)")
    A("")
    A("- 生成: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    A("- 母集団: **DB %s の出走単位 %d レコード**(前走リンクあり)。記述統計=**仮説生成**。"
      % (span, len(records)))
    A("- λ2=%.2f λ3=%.2f(%s)。市場インプライド3着内率=単勝→`market_win_probs`(控除除去)→"
      "`top3_prob_from_strengths`(Σ=3, **market_softnessと同一手法**)。実現3着内=着順≦3。" % (lam2, lam3, lam_src))
    A("- **比 = 実現3着内 / インプライド3着内**。>1=市場が嫌いすぎ(過小評価)・<1=好きすぎ(過大)・≒1=正しく織込。"
      "ROIは**確定HRのフラット100円**(券種オッズ非依存)。")
    A("- ★**核心**: 見るのは生の好走率ではなく『市場の値付けが正しいか』。生の傾向は既に人気に織込済み(α=0の法則)が既定。")
    A("")
    A("> ★**1年DBの制約(必読)**: DB開始(2025-06-28)以前に前走がある馬は前走を辿れず「窓外・除外」"
      "(=%d走を除外)。このため**休養明け(91日+)は右側打切りで過少計上・DB後半に偏る**"
      "(長期休養明けの多くは窓外に落ちる)。連投度も序盤で過少。区間内較正(比)はこの打切りの影響を受けにくいが、"
      "休養明けbinの絶対数と代表性は限定的。" % stats["excl_no_prev"])
    A("")

    # === 1. 区間別の市場較正 ===
    A("## 1. 区間別の市場較正(全年=記述統計): 実現3着内 vs インプライド")
    A("")
    A("| 間隔bin | n | 実現3着内 | インプライド | 比(実/イ) | 判定 | 平均人気 |")
    A("|---|---|---|---|---|---|---|")
    for ib in INTERVAL_ORDER:
        c = by_bin[ib]
        if c.get("n", 0) == 0:
            A("| %s | 0 | - | - | - | - | - |" % ib)
            continue
        A("| %s | %d | %s | %s | %s | %s | %.2f |"
          % (ib, c["n"], _pct(c["top3_real"]), _pct(c["top3_imp"]),
             _r3(c["top3_ratio"]), verdict_of(c["top3_ratio"]), c["ninki_mean"]))
    c = all_cell
    A("| **全体** | %d | %s | %s | %s | %s | %.2f |"
      % (c["n"], _pct(c["top3_real"]), _pct(c["top3_imp"]),
         _r3(c["top3_ratio"]), verdict_of(c["top3_ratio"]), c["ninki_mean"]))
    A("")
    A("> 較正の基準線: 全区間を通じ比が **≒1.00** なら『市場は間隔差を正しく織込済み』=間隔で↑↓を付ける余地なし。"
      "1.00から系統的に外れるbinだけが人間判断(↑/↓)の候補。")
    A("")

    # === 2. 区間別 実払戻ROI ===
    A("## 2. 区間別の実払戻フラットROI(HR確定・100円): 単勝 / 複勝")
    A("")
    A("| 間隔bin | 単勝ROI | 単勝点(的中) | 複勝ROI | 複勝点(的中) |")
    A("|---|---|---|---|---|")
    for ib in INTERVAL_ORDER:
        c = by_bin[ib]
        if c.get("n", 0) == 0:
            A("| %s | - | - | - | - |" % ib)
            continue
        A("| %s | %s | %d(%d) | %s | %d(%d) |"
          % (ib, _roi(c["tan_roi"]), c["tan_pts"], c["tan_hit"],
             _roi(c["fuku_roi"]), c["fuku_pts"], c["fuku_hit"]))
    c = all_cell
    A("| **全体** | %s | %d(%d) | %s | %d(%d) |"
      % (_roi(c["tan_roi"]), c["tan_pts"], c["tan_hit"],
         _roi(c["fuku_roi"]), c["fuku_pts"], c["fuku_hit"]))
    A("")
    A("> 理論の目安: JRA控除後のフラットROIは単勝≒75-80%・複勝≒80-85%。"
      "これを**上回るbinがあれば較正の歪み(過小)がROIにも現れている**兆候。")
    A("")

    # === 3. 連投度 marginal ===
    A("## 3. 連投度(直近84日の出走回数)別の較正")
    A("")
    A("| 連投度 | n | 実現3着内 | インプライド | 比 | 判定 | 単勝ROI | 複勝ROI | 平均人気 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for rb in RENBAN_ORDER:
        c = by_renban[rb]
        if c.get("n", 0) == 0:
            A("| %s | 0 | - | - | - | - | - | - | - |" % rb)
            continue
        A("| %s | %d | %s | %s | %s | %s | %s | %s | %.2f |"
          % (rb, c["n"], _pct(c["top3_real"]), _pct(c["top3_imp"]), _r3(c["top3_ratio"]),
             verdict_of(c["top3_ratio"]), _roi(c["tan_roi"]), _roi(c["fuku_roi"]), c["ninki_mean"]))
    A("")

    # === 4. 交互作用 ===
    A("## 4. 交互作用(事前固定・これのみ)")
    A("")

    def inter_table(title, mp, col_order, cols_present=None):
        A("### %s" % title)
        A("")
        cols = cols_present or col_order
        A("| 間隔 | %s |" % " | ".join(cols))
        A("|---|%s" % ("---|" * len(cols)))
        for ib in mp:
            cells = []
            for co in cols:
                c = mp[ib].get(co, {})
                if c.get("n", 0) == 0:
                    cells.append("-")
                else:
                    cells.append("比%s / 複%s (n%d)"
                                 % (_r3(c["top3_ratio"]), _roi(c["fuku_roi"]), c["n"]))
            A("| %s | %s |" % (ib, " | ".join(cells)))
        A("")

    inter_table("(a) 間隔 × 前走着順  [各セル: 3着内実現/インプライド比 / 複勝ROI (n)]",
                inter_a, PREVCHAKU_ORDER)
    inter_table("(b) 間隔 × 連投度", inter_b, RENBAN_ORDER)
    inter_table("(c) 間隔 × 芝ダ", inter_c, ("芝", "ダ"))
    A("### (d) 中1週以下(連闘+中1週) × クラス替わり")
    A("")
    A("- クラス判定: RA 最若年条件コード(701新馬/703未勝利=未勝利級, 005/010/016=1-3勝クラス, 999=OP)を"
      "level 0-4 に序列化し前走と比較。**分布**: %s。"
      % (" / ".join("%s%d走" % ((k if k else "不明"), v)
                    for k, v in sorted(class_dist.items(), key=lambda x: -x[1]))))
    A("")
    A("| 間隔 | %s |" % " | ".join(CLASS_ORDER))
    A("|---|%s" % ("---|" * len(CLASS_ORDER)))
    for ib in short_ibins:
        cells = []
        for cc in CLASS_ORDER:
            c = inter_d[ib].get(cc, {})
            if c.get("n", 0) == 0:
                cells.append("-")
            else:
                cells.append("比%s / 複%s (n%d)" % (_r3(c["top3_ratio"]), _roi(c["fuku_roi"]), c["n"]))
        A("| %s | %s |" % (ib, " | ".join(cells)))
    A("")
    A("> 各セル: 3着内実現/インプライド比 / 複勝ROI (n)。降級は現行JRA(年齢降級廃止後)では稀=小標本注意。")
    A("")

    # === 5. ルール検定 ===
    A("## 5. ルール検定(★選択窓固定 → 確認窓一発)")
    A("")
    A("候補プール=**6区間 × {単勝,複勝} = %d スロット(多重比較の母数=%d)**。"
      "事前固定判定: **選択窓(2026-03..04)で ROI>=%.0f%% & 点数>=%d の候補を固定 → "
      "確認窓(2026-05..06)一発で ROI>=%.0f%% & 点数>=%d なら生存**。"
      % (rt["n_candidates"], rt["n_candidates"], SEL_ROI_MIN, MIN_PTS, CONF_ROI_MIN, MIN_PTS))
    A("")
    A("- 選択窓 レコード=%d / 確認窓 レコード=%d。交互作用セルは仮説生成のみで本検定の母数に**含めない**"
      "(含めれば母数が膨れ多重比較が悪化する。下表の通り選択窓通過自体が限定的)。" % (rt["n_sel"], rt["n_conf"]))
    A("")
    A("| スロット | 選択ROI(点) | 確認ROI(点) | 候補選抜 | 生存 |")
    A("|---|---|---|---|---|")
    for d in rt["detail"]:
        A("| %s | %s (%d) | %s (%d) | %s | %s |"
          % (d["slot"], _roi(d["sel_roi"]), d["sel_pts"], _roi(d["conf_roi"]), d["conf_pts"],
             "○" if d["selected"] else "×", "★生存" if d["survive"] else "×"))
    A("")
    if rt["survivors"]:
        A("### 結論: 選択窓通過→確認窓生存 = **%s**" % " / ".join(rt["survivors"]))
        A("")
        A("- ★ただし母数%dスロット・F-05確定オッズ楽観・DB全年での事後観察を含む。"
          "**2026-07以降の凍結フォワード一発で再現するまで実運用に断定しない**。" % rt["n_candidates"])
    else:
        A("### 結論: **生存スロットなし**(生き残るローテ単独買いルールは存在しない)")
        A("")
        passed = [d["slot"] for d in rt["detail"] if d["selected"]]
        A("- 選択窓で ROI>=%.0f%% & n>=%d を満たしたのは **%s**、確認窓で ROI>=%.0f%% を満たすものは皆無。"
          "**間隔・連投で機械的に買えば勝てる単独スロットは無い**=市場はローテを概ね正しく織込んでいる。"
          % (SEL_ROI_MIN, MIN_PTS, ("/".join(passed) if passed else "なし"), CONF_ROI_MIN))
    A("")

    # === 6. 実務結論 ===
    A("## 6. 実務結論: 中1週・連闘・使い詰めの馬を、市場は嫌いすぎか / 正しく織込むか / 好きすぎか")
    A("")
    r_rento = by_bin["連闘"]
    r_naka1 = by_bin["中1週"]
    A("- **連闘(4-10日)**: 実現/インプライド比 **%s**(%s)、複勝ROI **%s**、平均人気 %.2f。"
      % (_r3(r_rento.get("top3_ratio")), verdict_of(r_rento.get("top3_ratio")),
         _roi(r_rento.get("fuku_roi")), r_rento.get("ninki_mean", 0.0)))
    A("- **中1週(11-17日)**: 実現/インプライド比 **%s**(%s)、複勝ROI **%s**、平均人気 %.2f。"
      % (_r3(r_naka1.get("top3_ratio")), verdict_of(r_naka1.get("top3_ratio")),
         _roi(r_naka1.get("fuku_roi")), r_naka1.get("ninki_mean", 0.0)))
    # 連投度3+(使い詰め)
    r_kari = by_renban["3+"]
    if r_kari.get("n", 0) > 0:
        A("- **使い詰め(直近84日に3走+)**: 比 **%s**(%s)、複勝ROI **%s**、平均人気 %.2f、n=%d。"
          % (_r3(r_kari["top3_ratio"]), verdict_of(r_kari["top3_ratio"]),
             _roi(r_kari["fuku_roi"]), r_kari["ninki_mean"], r_kari["n"]))
    A("")
    # 一貫した歪みの有無
    ratios = {ib: by_bin[ib].get("top3_ratio") for ib in INTERVAL_ORDER
              if by_bin[ib].get("n", 0) > 0 and by_bin[ib].get("top3_ratio") is not None}
    within = [ib for ib, rt2 in ratios.items() if 0.95 <= rt2 <= 1.05]
    A("- **あなたが↑/↓を付けてよい状況**: %s"
      % ("★確認窓生存スロット(%s)に該当する時のみ。" % " / ".join(rt["survivors"]) if rt["survivors"]
         else "**基本的に無い**。全区間で比が概ね0.95-1.05に収まり(≒公正: %s)、"
              "選択窓→確認窓で生き残る単独買いルールも無い=市場はローテを正しく織込んでいる。"
              % "/".join(within) if within else "各区間の較正参照"))
    A("- **結論(計器盤)**: ローテ(中1週/連闘/使い詰め)は**単独の買い条件にはならない**"
      "(生の好走率差は人気に織込済み)。track_bias と同様、"
      "『市場がこのローテを過小/過大に見ていないかの計器盤』として使い、自動全張りの対象にはしない。")
    A("- 例外的に人間判断を上乗せする価値があるのは、上表で比が1.00から明確に外れ、"
      "かつ複勝ROIが理論控除線(≒80-85%)を超えるbin/交互作用セルに限る(それでも確認窓での再現が前提)。")
    A("")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    return dict(all=all_cell, by_bin=by_bin, by_renban=by_renban, rt=rt, span=span,
                inter_d_dist=class_dist)


# ==========================================================================
#  ledger(自スクリプト行を除去して追記=非冪等)
# ==========================================================================
def append_ledger(summary):
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    kept = []
    hdr_out = header
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8-sig", newline="") as f:
            allrows = list(csv.reader(f))
        if allrows:
            hdr_out = allrows[0]
            for row in allrows[1:]:
                if not row:
                    continue
                d = dict(zip(hdr_out, row))
                if d.get("script") != "rotation_analysis.py":
                    kept.append(row)
    today = datetime.now().strftime("%Y-%m-%d")
    cfg = ("レース間隔/連投の市場較正(実現3着内/インプライドtop3, HRフラット100円ROI, "
           "DB全年=仮説生成 + 選択窓固定→確認窓一発, 母数=%dスロット)"
           % summary["rt"]["n_candidates"])

    def row(metric, value, notes, ps="", pc=""):
        return [today, "rotation_analysis.py", cfg, ps, pc, metric, value, notes]

    def rr(x):
        return ("%.1f" % x) if isinstance(x, (int, float)) else "NA"

    rento = summary["by_bin"]["連闘"]
    naka1 = summary["by_bin"]["中1週"]
    kari = summary["by_renban"]["3+"]
    new = []
    new.append(row("rento_top3_ratio", _r3(rento.get("top3_ratio")),
                   "連闘(4-10日) 実現3着内/インプライド比(>1=市場が嫌いすぎ) n=%d 複ROI=%s"
                   % (rento.get("n", 0), rr(rento.get("fuku_roi"))),
                   "2025-06..2026-06(全年=仮説生成)", ""))
    new.append(row("naka1_top3_ratio", _r3(naka1.get("top3_ratio")),
                   "中1週(11-17日) 実現/インプライド比 n=%d 複ROI=%s 単ROI=%s"
                   % (naka1.get("n", 0), rr(naka1.get("fuku_roi")), rr(naka1.get("tan_roi"))),
                   "2025-06..2026-06(全年=仮説生成)", ""))
    new.append(row("rento_fuku_roi", rr(rento.get("fuku_roi")),
                   "連闘 複勝フラットROI(HR確定100円) 点数=%d" % rento.get("fuku_pts", 0),
                   "2025-06..2026-06(全年=仮説生成)", ""))
    new.append(row("naka1_fuku_roi", rr(naka1.get("fuku_roi")),
                   "中1週 複勝フラットROI(HR確定100円) 点数=%d" % naka1.get("fuku_pts", 0),
                   "2025-06..2026-06(全年=仮説生成)", ""))
    new.append(row("tsukazume_top3_ratio", _r3(kari.get("top3_ratio")) if kari.get("n") else "NA",
                   "使い詰め(直近84日3走+) 実現/インプライド比 n=%d 複ROI=%s"
                   % (kari.get("n", 0), rr(kari.get("fuku_roi"))),
                   "2025-06..2026-06(全年=仮説生成)", ""))
    new.append(row("rule_survivors", ";".join(summary["rt"]["survivors"]) or "none",
                   "選択窓ROI>=%.0f&n>=%d固定→確認窓ROI>=%.0f&n>=%d一発。母数=%dスロット(6区間×単複)"
                   % (SEL_ROI_MIN, MIN_PTS, CONF_ROI_MIN, MIN_PTS, summary["rt"]["n_candidates"]),
                   "2026-03..04", "2026-05..06"))
    new.append(row("rotation_verdict",
                   "NO_STANDALONE_EDGE" if not summary["rt"]["survivors"]
                   else "SURVIVOR:%s" % ";".join(summary["rt"]["survivors"]),
                   "中1週/連闘/使い詰めは単独の買い条件にならず=市場はローテを概ね正しく織込む(計器盤)"))
    os.makedirs(RESULTS, exist_ok=True)
    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr_out)
        for r in kept:
            w.writerow(r)
        for r in new:
            w.writerow(r)


# ==========================================================================
#  λ ロード
# ==========================================================================
def load_lambdas():
    try:
        with open(FIT_JSON, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["lam2"]), float(d["lam3"]), "q_omega_fit.json"
    except Exception:
        return 0.86, 0.72, "fallback(0.86/0.72)"


# ==========================================================================
#  --selftest
# ==========================================================================
def _selftest():
    ok = True

    def fail(m):
        nonlocal ok
        ok = False
        print("  [FAIL] " + m)

    # (a) 間隔bin境界
    cases = [(3, None), (4, "連闘"), (10, "連闘"), (11, "中1週"), (17, "中1週"),
             (18, "中2週"), (24, "中2週"), (25, "中3-5週"), (45, "中3-5週"),
             (46, "中6-12週"), (90, "中6-12週"), (91, "休養明け"), (365, "休養明け"),
             (None, None), (1, None)]
    for d, exp in cases:
        got = interval_bin(d)
        if got != exp:
            fail("interval_bin(%s)=%s exp=%s" % (d, got, exp))
    print("  [chk a] interval_bin 境界 4-10連闘/11-17中1週/18-24中2週/25-45/46-90/91+ = OK"
          if ok else "  interval_bin 境界に不一致")

    # (b) renban_bin / prev_chaku_bin / class
    for k, e in ((0, "0"), (1, "1"), (2, "2"), (3, "3+"), (5, "3+")):
        if renban_bin(k) != e:
            fail("renban_bin(%d)=%s exp=%s" % (k, renban_bin(k), e))
    for c, e in ((1, "3着内"), (3, "3着内"), (4, "4-9着"), (9, "4-9着"), (10, "10着-"),
                 (18, "10着-"), (0, None), (None, None)):
        if prev_chaku_bin(c) != e:
            fail("prev_chaku_bin(%s)=%s exp=%s" % (c, prev_chaku_bin(c), e))
    if class_level("703") != 0 or class_level("005") != 1 or class_level("999") != 4 or class_level("zzz") is not None:
        fail("class_level マップ不一致")
    if class_change(0, 1) != "昇級" or class_change(2, 1) != "降級" or class_change(1, 1) != "同級" \
            or class_change(None, 1) is not None:
        fail("class_change 不一致")
    print("  [chk b] renban/prev_chaku/class の分類 = OK")

    # (c) daydiff
    if daydiff("20260108", "20260101") != 7 or daydiff("20260301", "20260201") != 28:
        fail("daydiff 不一致")

    # (d) build_history_info: 前走リンク・間隔・連投カウントの手検証
    entries = [("20250101", "k0", 1, 5), ("20250108", "k1", 2, 1),
               ("20250115", "k2", 3, 8), ("20250501", "k3", 4, 2)]
    hi = build_history_info(entries, recent_days=84)
    # k0: 前走なし
    if hi["k0"]["prev_date"] is not None or hi["k0"]["interval"] is not None or hi["k0"]["renban"] != 0:
        fail("hist k0: %s" % hi["k0"])
    # k1: 前走k0(7日=連闘), 直近84日に1走(k0)
    if hi["k1"]["interval"] != 7 or hi["k1"]["renban"] != 1 or hi["k1"]["prev_chaku"] != 5:
        fail("hist k1: %s" % hi["k1"])
    # k2: 前走k1(7日), 直近84日に2走(k1=7d, k0=14d)
    if hi["k2"]["interval"] != 7 or hi["k2"]["renban"] != 2 or hi["k2"]["prev_chaku"] != 1:
        fail("hist k2: %s" % hi["k2"])
    # k3: 前走k2(106日=休養明け), 直近84日=0(k2は106日前で窓外)
    if hi["k3"]["interval"] != 106 or hi["k3"]["renban"] != 0 or interval_bin(hi["k3"]["interval"]) != "休養明け":
        fail("hist k3: %s (bin=%s)" % (hi["k3"], interval_bin(hi["k3"]["interval"])))
    # 連投度 bin 対応
    if renban_bin(hi["k2"]["renban"]) != "2":
        fail("k2 renban_bin != 2")
    print("  [chk d] build_history_info 前走/間隔/連投カウント(境界84日=打切り) = OK")

    # (e) ROI 手検証: 合成レコードで cell_metrics の単複ROIを手計算と突合
    def rec(top3, won, imp_t3, imp_w, ninki, tan_ret, has_fuku, placed, fuku_ret):
        return dict(top3=top3, won=won, imp_top3=imp_t3, imp_win=imp_w, ninki=ninki,
                    tan_ret=tan_ret, has_fuku=has_fuku, fuku_placed=placed, fuku_ret=fuku_ret)
    recs = [
        rec(1, 1, 0.5, 0.2, 1, 300, 1, 1, 150),   # 単勝的中(3.0倍)/複勝的中(1.5倍)
        rec(1, 0, 0.4, 0.1, 2, 0, 1, 1, 130),     # 3着内だが2着=単勝外/複勝的中(1.3倍)
        rec(0, 0, 0.3, 0.1, 5, 0, 1, 0, 0),       # 着外
        rec(0, 0, 0.2, 0.05, 8, 0, 0, 0, 0),      # 複勝非発売(has_fuku=0)
    ]
    m = cell_metrics(recs)
    # 単勝: 4点, 払戻300, ROI=300/400*100=75.0 ; 的中1
    if m["tan_pts"] != 4 or abs(m["tan_roi"] - 75.0) > 1e-9 or m["tan_hit"] != 1:
        fail("単勝ROI手検証: %s" % dict(pts=m["tan_pts"], roi=m["tan_roi"], hit=m["tan_hit"]))
    # 複勝: has_fuku=1 は3点, 払戻150+130=280, ROI=280/300*100=93.33 ; 的中2
    if m["fuku_pts"] != 3 or abs(m["fuku_roi"] - (280.0 / 300.0 * 100.0)) > 1e-9 or m["fuku_hit"] != 2:
        fail("複勝ROI手検証: %s" % dict(pts=m["fuku_pts"], roi=m["fuku_roi"], hit=m["fuku_hit"]))
    # 較正比: 実現top3=2/4=0.5, インプライドtop3=(0.5+0.4+0.3+0.2)/4=0.35, 比=0.5/0.35
    if abs(m["top3_real"] - 0.5) > 1e-9 or abs(m["top3_imp"] - 0.35) > 1e-9 \
            or abs(m["top3_ratio"] - (0.5 / 0.35)) > 1e-9:
        fail("較正比手検証: %s" % dict(real=m["top3_real"], imp=m["top3_imp"], ratio=m["top3_ratio"]))
    # 平均人気=(1+2+5+8)/4=4.0
    if abs(m["ninki_mean"] - 4.0) > 1e-9:
        fail("平均人気手検証: %s" % m["ninki_mean"])
    # roi_only 一致
    tr, tp, th = roi_only(recs, "単勝")
    fr, fp, fh = roi_only(recs, "複勝")
    if abs(tr - 75.0) > 1e-9 or tp != 4 or th != 1 or fp != 3 or fh != 2 \
            or abs(fr - (280.0 / 300.0 * 100.0)) > 1e-9:
        fail("roi_only 不一致: 単=%s 複=%s" % ((tr, tp, th), (fr, fp, fh)))
    print("  [chk e] cell_metrics/roi_only の単複ROI・較正比・平均人気 手計算一致 = OK")

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


# ==========================================================================
#  main
# ==========================================================================
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    if not os.path.exists(DB):
        print("DBが無い: %s" % DB)
        return
    lam2, lam3, lam_src = load_lambdas()
    print("=== rotation_analysis: レース間隔・連投の市場較正 ===")
    print("λ2=%.2f λ3=%.2f(%s) / MIN_HORSES=%d / 連投窓=%d日 / 対象<=%s(凍結%s以降除外)"
          % (lam2, lam3, lam_src, MIN_HORSES, RECENT_DAYS, UNIVERSE_END, FROZEN_FROM))
    con = sqlite3.connect(DB)
    records, stats = load_records(con, lam2, lam3)
    con.close()
    if not records:
        print("有効レコード0件")
        return
    summary = build_outputs(records, stats, lam2, lam3, lam_src)
    append_ledger(summary)

    # コンソール要約
    print("\n[区間別 実現3着内/インプライド比 と 複勝ROI]")
    for ib in INTERVAL_ORDER:
        c = summary["by_bin"][ib]
        if c.get("n", 0) == 0:
            print("  %-8s n=0" % ib)
            continue
        print("  %-8s n=%5d 比=%s(%s) 単ROI=%s 複ROI=%s 平均人気=%.2f"
              % (ib, c["n"], _r3(c["top3_ratio"]), verdict_of(c["top3_ratio"]),
                 _roi(c["tan_roi"]), _roi(c["fuku_roi"]), c["ninki_mean"]))
    print("\n[連投度別]")
    for rb in RENBAN_ORDER:
        c = summary["by_renban"][rb]
        if c.get("n", 0) == 0:
            continue
        print("  直近84日%s走: n=%5d 比=%s 複ROI=%s 平均人気=%.2f"
              % (rb, c["n"], _r3(c["top3_ratio"]), _roi(c["fuku_roi"]), c["ninki_mean"]))
    print("\n[ルール検定] 母数=%dスロット / 選択窓%dR 確認窓%dR / 生存=%s"
          % (summary["rt"]["n_candidates"], summary["rt"]["n_sel"], summary["rt"]["n_conf"],
             "/".join(summary["rt"]["survivors"]) or "なし"))
    print("\n-> results/rotation_analysis.{json,md}, trial_ledger.csv 追記(自行除去→再記帳)")


if __name__ == "__main__":
    main()
