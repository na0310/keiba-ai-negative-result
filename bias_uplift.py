# -*- coding: utf-8 -*-
"""bias_uplift.py — 当日トラックバイアスの strength 上乗せ検定(実験B / OPT-01 後継)

背景(なぜこの検定か):
  α=0(純市場)採用の結論は「静的な公開データ(朝の出馬表・確定オッズ)は市場に織込済」を
  意味する。だが**当日トラックバイアス**(その日その場の先行レース結果から算出、発走前にしか
  存在しない情報)はその対象外。3着内率では実証済(脚質+5.1pt/枠+2.8pt, リーク無, track_bias)
  だが「確率として換金可能か」は未検定。これを q_ω の strength 補正として初めて直接検定する。

設計(★α=0採用に整合。モデル p_himo は一切使わない=最もクリーンな「純市場+当日情報」検定):
  ・市場強さ s_i = 単勝オッズの控除補正インプライド勝率(q_omega.market_win_probs)。
  ・当日バイアス: 対象レースより前(同日・同場・同馬場)の確定レースから run(脚質)/waku(枠)の
    平常比 deviation を算出(track_bias.measure_bias, 平常基準=track_baseline.json)。★リーク無:
    対象レース発走前に確定している同日レースのみ使用。当日先行レースが3R未満なら u=0(補正なし)。
  ・馬ごとの向き:
      run_orient_i  = 2·(0.5 - style_i)     style=前日までの過去走4角位置平均(0=逃げ先行,1=追込)
                       ∈[-1,1](style 未知=過去3走未満は 0)
      waku_orient_i = 2·(0.5 - (馬番-1)/(n-1)) ∈[-1,1](内=正 / 外=負)
  ・orientation_score u_i = 0.5·run_orient·b_run + 0.5·waku_orient·b_waku ∈ [-1,1]
      b_run  = sign(run_dev)  if |run_dev| >= THR else 0      (THR=0.04=track_bias 既定の有意閾値)
      b_waku = sign(waku_dev) if |waku_dev|>= THR else 0
    → 「順方向(align)」の馬は u>0、「逆方向」は u<0(track_bias 検証 +5.1pt と同じ向き分類)。
  ・uplift: s_i' = s_i · exp(β·u_i) を正規化(Σ=1)。β=0 で純市場に一致。

適合と確認(★凍結規律 F-03):
  ・fit_beta: 選択窓 2026-03..04 の確定1-2-3着 MLE(q_ω λ2=0.86/λ3=0.72 固定)で
    β∈[-0.5,1.0] を粗格子0.05→近傍0.01 で確定。合成重み50:50・THR は事前固定=スイープ禁止。
  ・確認窓 2026-05..06 は一発: β_fit を固定して (a)尤度改善が同符号で再現するか
    (b)portfolio_backtest 相当の全券種BT(市場strength×uplift, EVフィルタ+分数Kelly既定cfg)の
    実払戻ROI を1回計測。→ results/bias_uplift.{json,md} + trial_ledger.csv 記帳。

判定基準(事前固定):
  選択窓で β>0 が内点解 かつ +0.01 nats/レース以上、かつ確認窓で尤度改善が同符号で再現
    → 「バイアスの道は継続(次は凍結フォワード)」。
  β≈0 or 確認窓で消失 → 「確率換金は不可、計器盤用途に限定」を確定。

依存: 標準ライブラリ + numpy + track_bias + q_omega + ticket_optimizer + portfolio_backtest
      (parse/BT ヘルパの再利用)+ jv_odds。JV-Link COM は呼ばない。確定オッズ×確定着順のみ。
CLI:
  python bias_uplift.py --run       選択窓βフィット→確認窓一発(尤度+BT)→ 出力/記帳
  python bias_uplift.py --selftest  合成データで u∈[-1,1]・端点(β=0=純市場)整合を検証
"""
import os
import sys
import csv
import json
import math
import time
import sqlite3
from collections import defaultdict
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import track_bias as TB              # noqa: E402  当日バイアス算出(平常比)
import q_omega                      # noqa: E402  market_win_probs / λ / q_ω
import jv_odds                      # noqa: E402  parse_o1
import ticket_optimizer            # noqa: E402  optimize_race(分数Kelly)
import portfolio_backtest as PB     # noqa: E402  BT ヘルパ(load_race_market/settle 等)

DB = TB.DB
RESULT_DIR = r".\results"
OUT_JSON = os.path.join(RESULT_DIR, "bias_uplift.json")
OUT_MD = os.path.join(RESULT_DIR, "bias_uplift.md")
LEDGER = os.path.join(RESULT_DIR, "trial_ledger.csv")

# 凍結規律: 選択窓 2026-03..04 / 確認窓 2026-05..06 一発。2026-07-01 以降は不使用。
SEL_FROM, SEL_TO = "20260301", "20260430"
CONF_FROM, CONF_TO = "20260501", "20260630"
SEL_LABEL = "2026-03..04"
CONF_LABEL = "2026-05..06"

# ★事前固定パラメータ(スイープ禁止)
THR = 0.04                 # バイアス有意とみなす平常比の閾値(track_bias 既定)
W_RUN, W_WAKU = 0.5, 0.5   # 脚質:枠 の合成重み 50:50
MIN_PRIOR = 3              # 当日バイアス算出に要する同馬場先行R数(未満は u=0)
MIN_STYLE = 3              # 脚質判定に要する過去走数(未満は run_orient=0)
MIN_HORSES = 6             # 使用レースの最小頭数(q_omega/prob_blend と同一)

# β グリッド(0.05刻み)→ 近傍0.01精査
BETA_GRID = [round(-0.5 + 0.05 * k, 2) for k in range(0, int((1.0 - (-0.5)) / 0.05) + 1)]

LAM2, LAM3 = 0.86, 0.72    # q_omega_fit.json 確定値(無ければこの既定)
BANKROLL = PB.BANKROLL     # 150000(portfolio_backtest と同一)

BAND_NAMES = ["1-3人気", "4-6人気", "7-9人気", "10人気-", "unknown"]
_BAND_IDX = {b: i for i, b in enumerate(BAND_NAMES)}


def load_lambdas():
    try:
        with open(q_omega.FIT_JSON, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["lam2"]), float(d["lam3"])
    except (OSError, KeyError, ValueError):
        return LAM2, LAM3


def _ninki_band_idx(nk):
    if nk is None:
        return _BAND_IDX["unknown"]
    try:
        nk = int(nk)
    except (TypeError, ValueError):
        return _BAND_IDX["unknown"]
    if nk <= 3:
        return _BAND_IDX["1-3人気"]
    if nk <= 6:
        return _BAND_IDX["4-6人気"]
    if nk <= 9:
        return _BAND_IDX["7-9人気"]
    return _BAND_IDX["10人気-"]


# ==========================================================================
#  日単位の効率読み込み(se は date 列で一括取得。ra は date 一括)
# ==========================================================================
def load_day_races(con, day):
    """その日の全レースを解析して race dict のリストを返す(全場・全馬場)。

    race = dict(rk, jyo, course, race, dist, n, horses, runners):
      horses  : chaku>0 の確定着順馬(track_bias.race_bias 用 = 先行Rバイアス測定に使う)
      runners : 全出走馬(取消含む。対象Rの向き算出=馬番→血統番号→脚質 に使う)
    """
    ra_rows = con.execute("SELECT racekey, raw FROM ra WHERE date=?", (day,)).fetchall()
    se_by_rk = defaultdict(list)
    for rk, sraw in con.execute("SELECT racekey, raw FROM se WHERE date=?", (day,)):
        se_by_rk[rk].append(bytes(sraw))
    out = []
    for rk, raw in ra_rows:
        rb = bytes(raw)
        jyo = TB.f(rb, 20, 2)
        course = TB.course_of(rb)
        raceno = TB.race_no(rb)
        dist = TB.i(rb, 698, 4)
        fld = TB.i(rb, 884, 2) or 0
        runners, horses = [], []
        for s in se_by_rk.get(rk, []):
            rec = {"umaban": TB.i(s, 29, 2), "chaku": TB.i(s, 335, 2),
                   "ketto": TB.f(s, 31, 10), "kado4": TB.i(s, 358, 2),
                   "ninki": TB.i(s, 364, 2)}
            runners.append(rec)
            if rec["chaku"] and rec["chaku"] > 0:
                horses.append(rec)
        n = max(fld, len(horses), len(runners))
        out.append(dict(rk=rk, jyo=jyo, course=course, race=raceno, dist=dist,
                        n=n, horses=horses, runners=runners))
    return out


# ==========================================================================
#  向き算出 u_i(orientation_score)
# ==========================================================================
def _b_dir(dev):
    """バイアス方向 b∈{-1,0,+1}: |dev|>=THR で sign、未満は 0。"""
    if dev is None:
        return 0.0
    if dev >= THR:
        return 1.0
    if dev <= -THR:
        return -1.0
    return 0.0


def orientation_u(umaban, n, style, bias):
    """1頭の当日バイアス向きスコア u∈[-1,1]。

    u = W_RUN·run_orient·b_run + W_WAKU·waku_orient·b_waku
      run_orient  = 2·(0.5-style)   (style未知=Noneなら 0)
      waku_orient = 2·(0.5-(umaban-1)/(n-1))
      b_run/b_waku= sign(bias) gated at THR
    """
    if not umaban or not n or n < 2:
        return 0.0
    b_run = _b_dir(bias.get("run"))
    b_waku = _b_dir(bias.get("waku"))
    run_orient = (2.0 * (0.5 - style)) if style is not None else 0.0
    wpos = (umaban - 1) / (n - 1)
    waku_orient = 2.0 * (0.5 - wpos)
    u = W_RUN * run_orient * b_run + W_WAKU * waku_orient * b_waku
    return float(max(-1.0, min(1.0, u)))


# ==========================================================================
#  レコード収集(1回の時系列パス。hist を日末更新=リーク無)
# ==========================================================================
def _in_window(day, lo, hi):
    return lo <= day <= hi


def collect_records(con, base, want_market=True):
    """DB 全期間を時系列に1パスし、選択窓/確認窓の per-race レコードを返す。

    hist[ketto]=[Σ正規化4角位置, n](前日まで)を日末に更新=脚質はリーク無。
    各レコード dict:
      sk     : 市場強さ配列(bans順, Σ=1)
      u      : 向きスコア配列(bans順)
      iw,ip,is3 : 1-2-3着の bans index
      band   : 人気帯index配列
      placed : 3着内(line着内)bool配列
      n_prior: 当日同馬場の先行R数
      corrected: bool(n_prior>=MIN_PRIOR かつ u に非零がある)
      rk, date, jyo, race : 参照用(BTでも使う)
    返り値: (sel_records, conf_records, stats)
    """
    dates = [r[0] for r in con.execute(
        "SELECT DISTINCT date FROM ra ORDER BY date").fetchall()]
    hist = defaultdict(lambda: [0.0, 0])
    sel, conf = [], []
    stats = dict(days=0, sel_used=0, conf_used=0,
                 skip_small=0, skip_finish=0, skip_odds=0, skip_course=0)
    for day in dates:
        in_sel = _in_window(day, SEL_FROM, SEL_TO)
        in_conf = _in_window(day, CONF_FROM, CONF_TO)
        after_conf = day > CONF_TO
        races = load_day_races(con, day)
        if in_sel or in_conf:
            stats["days"] += 1
            # (jyo,course) ごとに race 昇順で先行Rバイアスを積む
            by_key = defaultdict(list)
            for r in races:
                if r["course"] in ("芝", "ダ"):
                    by_key[(r["jyo"], r["course"])].append(r)
            for key, rs in by_key.items():
                rs.sort(key=lambda r: r["race"] or 0)
                for k, target in enumerate(rs):
                    rec = _score_target(con, target, rs[:k], hist, base,
                                        stats, want_market)
                    if rec is None:
                        continue
                    (conf if in_conf else sel).append(rec)
                    stats["conf_used" if in_conf else "sel_used"] += 1
        # 日末に脚質履歴を更新(当日レースには未使用=リーク無)。確認窓終端以降は不要。
        if not after_conf:
            for r in races:
                if r["n"] < 2:
                    continue
                for h in r["horses"]:
                    if h["kado4"]:
                        hist[h["ketto"]][0] += (h["kado4"] - 1) / (r["n"] - 1)
                        hist[h["ketto"]][1] += 1
    return sel, conf, stats


def _score_target(con, target, prior, hist, base, stats, want_market):
    """対象レース1件を per-race レコードへ。市場強さ・向き・確定着順を確定。"""
    if target["course"] not in ("芝", "ダ"):
        stats["skip_course"] += 1
        return None
    # --- 当日バイアス(平常比, 同馬場先行Rのみ)---
    n_prior = len(prior)
    if n_prior >= MIN_PRIOR:
        b = TB.measure_bias(prior, base)
        bias = {"run": b["run"], "waku": b["waku"]}
    else:
        bias = {"run": None, "waku": None}
    # --- 市場強さ(単勝オッズ)---
    orow = con.execute("SELECT raw FROM odds WHERE racekey=?",
                       (target["rk"],)).fetchone()
    if not orow:
        stats["skip_odds"] += 1
        return None
    o1 = jv_odds.parse_o1(bytes(orow[0]).decode("cp932", "replace"))
    tan = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
    ninki = {int(k): v.get("ninki") for k, v in o1.items()}
    if len(tan) < MIN_HORSES:
        stats["skip_small"] += 1
        return None
    # --- 確定1-2-3着(全て tan 集合内)---
    fin = {}
    for h in target["runners"]:
        if h["chaku"] in (1, 2, 3) and h["umaban"] in tan:
            fin[h["chaku"]] = h["umaban"]
    if set(fin) != {1, 2, 3}:
        stats["skip_finish"] += 1
        return None
    # --- 馬番→血統番号(脚質参照用)---
    ket = {h["umaban"]: h["ketto"] for h in target["runners"] if h["umaban"]}
    bans = sorted(tan)
    sk = q_omega.market_win_probs(tan)
    if not all(b in sk for b in bans):
        sk = {b: sk.get(b, 0.0) for b in bans}
    s_arr = np.array([sk[b] for b in bans], dtype=float)
    if s_arr.sum() <= 0:
        stats["skip_small"] += 1
        return None
    n = target["n"]
    u_arr = np.zeros(len(bans), dtype=float)
    for i, ban in enumerate(bans):
        kt = ket.get(ban)
        style = None
        if kt is not None:
            hh = hist.get(kt)
            if hh and hh[1] >= MIN_STYLE:
                style = hh[0] / hh[1]
        u_arr[i] = orientation_u(ban, n, style, bias)
    line = TB.fukuline(n)
    chaku_of = {h["umaban"]: h["chaku"] for h in target["runners"]
                if h["chaku"] and h["chaku"] > 0}
    placed = np.array([1 if (chaku_of.get(b) and line and chaku_of[b] <= line)
                       else 0 for b in bans], dtype=int)
    band = np.array([_ninki_band_idx(ninki.get(b)) for b in bans], dtype=int)
    pos = {b: i for i, b in enumerate(bans)}
    corrected = bool(n_prior >= MIN_PRIOR and np.any(np.abs(u_arr) > 1e-9))
    return dict(sk=s_arr, u=u_arr, iw=pos[fin[1]], ip=pos[fin[2]], is3=pos[fin[3]],
                band=band, placed=placed, n_prior=n_prior, corrected=corrected,
                bans=bans, rk=target["rk"], date=None,
                jyo=target["jyo"], race=target["race"], line=line)


# ==========================================================================
#  対数尤度(q_ω(s=sk·exp(β·u), λ固定)下の 1-2-3着 同時尤度)
# ==========================================================================
def _race_loglik(sk, u, beta, iw, ip, is3, lam2, lam3):
    s = sk * np.exp(beta * u)
    S = s.sum()
    a2 = s ** lam2
    A2 = a2.sum()
    a3 = s ** lam3
    A3 = a3.sum()
    d2 = A2 - a2[iw]
    d3 = A3 - a3[iw] - a3[ip]
    if S <= 0 or d2 <= 0 or d3 <= 0 or s[iw] <= 0:
        return -1e6
    return (math.log(s[iw] / S) + math.log(a2[ip] / d2) + math.log(a3[is3] / d3))


def total_loglik(records, beta, lam2, lam3):
    return float(sum(_race_loglik(r["sk"], r["u"], beta, r["iw"], r["ip"], r["is3"],
                                  lam2, lam3) for r in records))


def fit_beta(records, lam2, lam3, grid=None):
    """β をグリッド最大化(→最良近傍0.01精査)。返り値 (beta, loglik, curve)。"""
    if grid is None:
        grid = BETA_GRID
    curve = {}
    best_b, best_ll = None, -np.inf
    for g in grid:
        ll = total_loglik(records, g, lam2, lam3)
        curve[round(g, 4)] = ll
        if ll > best_ll:
            best_ll, best_b = ll, g
    cand = sorted({round(min(max(best_b + 0.01 * d, -0.5), 1.0), 2)
                   for d in range(-5, 6)})
    for g in cand:
        if g in curve:
            continue
        ll = total_loglik(records, g, lam2, lam3)
        curve[round(g, 4)] = ll
        if ll > best_ll:
            best_ll, best_b = ll, g
    return float(best_b), float(best_ll), curve


# ==========================================================================
#  u_i × 3着内(placed)の帯別表(mechanism 診断)
# ==========================================================================
U_BINS = [(-1.01, -0.5, "u<=-0.5(強・逆)"), (-0.5, -0.1, "-0.5< u<=-0.1(逆)"),
          (-0.1, 0.1, "|u|<0.1(中立)"), (0.1, 0.5, "0.1<=u<0.5(順)"),
          (0.5, 1.01, "u>=0.5(強・順)")]


def u_placed_table(records):
    """corrected レースの全出走馬について u 帯別の 3着内率を集計。"""
    acc = {lab: [0, 0] for _, _, lab in U_BINS}   # lab -> [n, placed]
    for r in records:
        if not r["corrected"]:
            continue
        for i in range(len(r["u"])):
            uu = r["u"][i]
            for lo, hi, lab in U_BINS:
                if lo <= uu < hi:
                    acc[lab][0] += 1
                    acc[lab][1] += int(r["placed"][i])
                    break
    tbl = []
    for _, _, lab in U_BINS:
        n, pl = acc[lab]
        tbl.append(dict(bin=lab, n=n, placed=pl,
                        rate=(pl / n if n else None)))
    return tbl


# ==========================================================================
#  確認窓 実払戻BT(市場strength×uplift → q_ω → 分数Kelly → HR清算)
# ==========================================================================
def run_bt(con, base, beta, lam2, lam3, months_from, months_to, label):
    """確認窓を時系列1パスで BT。β=0(純市場)と β=beta(uplift)を isolate 比較。

    候補選択も p_himo でなく uplift 後の市場強さで行う(=完全にモデル非依存)。
    返り値: dict(agg) — participation/roi/bootstrap/per_kind。
    """
    dates = [r[0] for r in con.execute(
        "SELECT DISTINCT date FROM ra ORDER BY date").fetchall()]
    hist = defaultdict(lambda: [0.0, 0])
    cfg = {"lam2": lam2, "lam3": lam3}
    records = []
    n_bet = n_skip = n_no_pay = 0
    perkind = {}
    for day in dates:
        after = day > months_to
        in_win = _in_window(day, months_from, months_to)
        races = load_day_races(con, day)
        if in_win:
            by_key = defaultdict(list)
            for r in races:
                if r["course"] in ("芝", "ダ"):
                    by_key[(r["jyo"], r["course"])].append(r)
            for key, rs in by_key.items():
                rs.sort(key=lambda r: r["race"] or 0)
                for k, target in enumerate(rs):
                    res = _bt_one(con, target, rs[:k], hist, base, beta,
                                  cfg, lam2, lam3)
                    if res is None:
                        continue
                    if res == "no_pay":
                        n_no_pay += 1
                        continue
                    if res["bet"]:
                        n_bet += 1
                        records.append((res["invested"], res["payout"], res["net"],
                                        res["date"], res["jyo"], res["race"]))
                        for kk, vv in res["perkind"].items():
                            acc = perkind.setdefault(kk, [0, 0, 0, 0])
                            for j in range(4):
                                acc[j] += vv[j]
                    else:
                        n_skip += 1
        if not after:
            for r in races:
                if r["n"] < 2:
                    continue
                for h in r["horses"]:
                    if h["kado4"]:
                        hist[h["ketto"]][0] += (h["kado4"] - 1) / (r["n"] - 1)
                        hist[h["ketto"]][1] += 1
    inv = sum(r[0] for r in records)
    ret = sum(r[1] for r in records)
    pairs = [(r[0], r[1]) for r in records]
    net_series = [r[2] for r in sorted(records, key=lambda x: (x[3], x[4], x[5]))]
    per_out = {}
    for kk, v in perkind.items():
        per_out[kk] = dict(n_tickets=v[2], n_hit=v[3], invested=v[0], returned=v[1],
                           roi=(v[1] / v[0] * 100.0 if v[0] else None),
                           hit_rate=(v[3] / v[2] if v[2] else None))
    return dict(
        label=label, beta=beta, n_bet=n_bet, n_skip=n_skip, n_no_pay=n_no_pay,
        participation_rate=(n_bet / (n_bet + n_skip) if (n_bet + n_skip) else 0.0),
        invested=inv, returned=ret,
        roi=(ret / inv * 100.0 if inv else None),
        bootstrap_ci=PB.bootstrap_roi(pairs),
        drawdown=PB.max_drawdown(net_series),
        per_kind=per_out)


def _bt_one(con, target, prior, hist, base, beta, cfg, lam2, lam3):
    """BT 1レース: uplift強さ→optimize_race→HR清算。skip は dict(bet=False) を返す。"""
    if target["course"] not in ("芝", "ダ"):
        return None
    mkt = PB.load_race_market(con, target["rk"])
    if not mkt["has_pay"]:
        return "no_pay"
    o1 = mkt["o1"]
    tan = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
    if len(tan) < 3:
        return dict(bet=False)
    # 当日バイアス
    if len(prior) >= MIN_PRIOR:
        b = TB.measure_bias(prior, base)
        bias = {"run": b["run"], "waku": b["waku"]}
    else:
        bias = {"run": None, "waku": None}
    ket = {h["umaban"]: h["ketto"] for h in target["runners"] if h["umaban"]}
    bans = sorted(tan)
    sk = q_omega.market_win_probs(tan)
    n = target["n"]
    s_uplift = {}
    for ban in bans:
        kt = ket.get(ban)
        style = None
        if kt is not None:
            hh = hist.get(kt)
            if hh and hh[1] >= MIN_STYLE:
                style = hh[0] / hh[1]
        u = orientation_u(ban, n, style, bias)
        s_uplift[ban] = sk.get(ban, 0.0) * math.exp(beta * u)
    z = sum(s_uplift.values()) or 1.0
    s_uplift = {b: v / z for b, v in s_uplift.items()}
    # 候補選択も uplift 強さで(p_himo 非依存)。preds は strength を p_himo 欄に入れる。
    preds = {b: {"p_himo": s_uplift[b], "p_axis": s_uplift[b]} for b in bans}
    odds = PB.build_odds_for_optimizer(o1, mkt["o5"])
    tickets, diag = ticket_optimizer.optimize_race(
        preds, odds, BANKROLL, cfg, s_override=s_uplift)
    if diag["decision"] != "bet" or not tickets:
        return dict(bet=False)
    invested = int(sum(t["stake"] for t in tickets))
    payout, perkind = PB.settle_tickets(tickets, mkt)
    return dict(bet=True, invested=invested, payout=payout, net=payout - invested,
                perkind=perkind, date=target["rk"][:8] if False else _day_of(con, target),
                jyo=target["jyo"], race=target["race"] or 0)


def _day_of(con, target):
    # racekey の先頭がしばしば日付。安全のため ra.date を引く。
    row = con.execute("SELECT date FROM ra WHERE racekey=?", (target["rk"],)).fetchone()
    return row[0] if row else "99999999"


# ==========================================================================
#  ledger(★非冪等対策: 自スクリプト旧行を除去してから追記)
# ==========================================================================
def _rewrite_ledger(new_rows, script_tag="bias_uplift.py"):
    os.makedirs(RESULT_DIR, exist_ok=True)
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    old = []
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if rows:
            hdr = rows[0]
            for r in rows[1:]:
                if not r:
                    continue
                rec = dict(zip(hdr, r))
                if rec.get("script") != script_tag:
                    old.append(r)
    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in old:
            w.writerow(r)
        for r in new_rows:
            w.writerow([r.get(c, "") for c in header])


# ==========================================================================
#  --run
# ==========================================================================
def cmd_run(db_path=DB):
    t0 = time.time()
    lam2, lam3 = load_lambdas()
    print("=== bias_uplift --run : 当日トラックバイアス strength 上乗せ検定(実験B) ===")
    print("λ2=%.2f λ3=%.2f 固定 / THR=%.3f / 合成 %.0f:%.0f / MIN_PRIOR=%d MIN_STYLE=%d"
          % (lam2, lam3, THR, W_RUN * 100, W_WAKU * 100, MIN_PRIOR, MIN_STYLE))
    con = sqlite3.connect(db_path)
    base = TB.load_baseline(con)

    print("-- レコード収集(時系列1パス, hist日末更新=リーク無)--")
    sel, conf, stats = collect_records(con, base)
    print("   選択窓 used=%d / 確認窓 used=%d  %s  (%.1fs)"
          % (stats["sel_used"], stats["conf_used"], stats, time.time() - t0))
    n_sel, n_conf = len(sel), len(conf)
    sel_corr = sum(1 for r in sel if r["corrected"])
    conf_corr = sum(1 for r in conf if r["corrected"])

    # --- 選択窓 β フィット ---
    beta, ll_star, curve = fit_beta(sel, lam2, lam3)
    ll0_sel = total_loglik(sel, 0.0, lam2, lam3)
    gain_sel_all = (ll_star - ll0_sel) / n_sel if n_sel else 0.0
    gain_sel_corr = (ll_star - ll0_sel) / sel_corr if sel_corr else 0.0
    interior = (-0.5 < beta < 1.0)
    print("-- 選択窓 βフィット --")
    print("   β*=%.2f  内点解=%s  (grid [-0.5,1.0])" % (beta, interior))
    print("   Σloglik: β=0 %.3f → β* %.3f  改善 %+.3f" % (ll0_sel, ll_star, ll_star - ll0_sel))
    print("   改善/全レース=%+.5f nats  改善/補正レース=%+.5f nats (補正 %d/%d)"
          % (gain_sel_all, gain_sel_corr, sel_corr, n_sel))

    # --- 確認窓 一発: 尤度改善が同符号で再現するか(β_fit 固定)---
    ll_star_conf = total_loglik(conf, beta, lam2, lam3)
    ll0_conf = total_loglik(conf, 0.0, lam2, lam3)
    gain_conf_all = (ll_star_conf - ll0_conf) / n_conf if n_conf else 0.0
    gain_conf_corr = (ll_star_conf - ll0_conf) / conf_corr if conf_corr else 0.0
    print("-- 確認窓 尤度(β_fit=%.2f 固定, 一発)--" % beta)
    print("   Σloglik: β=0 %.3f → β_fit %.3f  改善 %+.3f" %
          (ll0_conf, ll_star_conf, ll_star_conf - ll0_conf))
    print("   改善/全レース=%+.5f nats  改善/補正レース=%+.5f nats (補正 %d/%d)"
          % (gain_conf_all, gain_conf_corr, conf_corr, n_conf))

    tbl_sel = u_placed_table(sel)
    tbl_conf = u_placed_table(conf)

    # --- 確認窓 実払戻BT(β_fit uplift vs β=0 純市場)---
    print("-- 確認窓 BT: β=0(純市場, 対照)--")
    bt0 = run_bt(con, base, 0.0, lam2, lam3, CONF_FROM, CONF_TO, "confirm_beta0")
    print("   参加 %d / 参加率 %.1f%% / ROI %s / CI %s"
          % (bt0["n_bet"], bt0["participation_rate"] * 100,
             _f_roi(bt0["roi"]), _f_ci(bt0["bootstrap_ci"])))
    print("-- 確認窓 BT: β_fit=%.2f(uplift, 本命)--" % beta)
    btb = run_bt(con, base, beta, lam2, lam3, CONF_FROM, CONF_TO, "confirm_uplift")
    print("   参加 %d / 参加率 %.1f%% / ROI %s / CI %s"
          % (btb["n_bet"], btb["participation_rate"] * 100,
             _f_roi(btb["roi"]), _f_ci(btb["bootstrap_ci"])))
    con.close()

    # --- 判定 ---
    cond_beta = interior and beta > 0
    cond_gain = gain_sel_all >= 0.01
    cond_conf = (gain_conf_all > 0) if beta > 0 else (gain_conf_all < 0)
    cond_conf_same_sign = (np.sign(gain_conf_all) == np.sign(gain_sel_all)) and abs(gain_sel_all) > 0
    passed = bool(cond_beta and cond_gain and cond_conf_same_sign and gain_conf_all > 0)
    if passed:
        verdict = "継続: バイアスの道は開いた(選択窓β>0内点+>=0.01nats & 確認窓で同符号再現)。次は凍結フォワード一発。"
    else:
        reasons = []
        if not cond_beta:
            reasons.append("β*=%.2f が>0内点でない" % beta)
        if not cond_gain:
            reasons.append("選択窓改善 %+.5f<0.01nats/レース" % gain_sel_all)
        if not (cond_conf_same_sign and gain_conf_all > 0):
            reasons.append("確認窓改善 %+.5f が同符号再現せず" % gain_conf_all)
        verdict = "閉: 確率換金は不可(計器盤用途に限定)。理由=" + " / ".join(reasons)
    print("== 判定 ==")
    print("   " + verdict)

    _write_outputs(dict(
        lam2=lam2, lam3=lam3, beta=beta, interior=interior,
        n_sel=n_sel, n_conf=n_conf, sel_corr=sel_corr, conf_corr=conf_corr,
        ll0_sel=ll0_sel, ll_star_sel=ll_star, gain_sel_all=gain_sel_all,
        gain_sel_corr=gain_sel_corr,
        ll0_conf=ll0_conf, ll_star_conf=ll_star_conf, gain_conf_all=gain_conf_all,
        gain_conf_corr=gain_conf_corr, curve=curve,
        tbl_sel=tbl_sel, tbl_conf=tbl_conf, bt0=bt0, btb=btb,
        stats=stats, verdict=verdict, passed=passed))
    _ledger(beta, interior, gain_sel_all, gain_conf_all, btb, bt0, verdict)
    print("-> %s / %s / trial_ledger.csv" % (OUT_JSON, OUT_MD))
    print("完了 (%.1fs)" % (time.time() - t0))


def _f_roi(x):
    return "%.1f%%" % x if x is not None else "N/A"


def _f_ci(ci):
    return "[%.1f%%, %.1f%%]" % (ci["lo"], ci["hi"]) if ci else "N/A"


def _write_outputs(d):
    os.makedirs(RESULT_DIR, exist_ok=True)
    js = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        task="実験B: 当日トラックバイアスの strength 上乗せ検定(市場strength×exp(β·u))",
        design=dict(
            strength="単勝オッズ控除補正インプライド(market_win_probs, α=0整合)",
            uplift="s'=s·exp(β·u), u=0.5·run_orient·b_run+0.5·waku_orient·b_waku ∈[-1,1]",
            THR=THR, weights=[W_RUN, W_WAKU], MIN_PRIOR=MIN_PRIOR, MIN_STYLE=MIN_STYLE,
            lam2=d["lam2"], lam3=d["lam3"], beta_grid=[BETA_GRID[0], BETA_GRID[-1], 0.05],
            leak_free="対象R発走前に確定の同日先行Rのみで当日バイアス。脚質は前日まで(hist日末更新)。",
            note="モデルp_himoは一切不使用=純市場+当日情報のクリーン検定。"),
        select_window=SEL_LABEL, confirm_window=CONF_LABEL,
        n_races=dict(select=d["n_sel"], confirm=d["n_conf"],
                     select_corrected=d["sel_corr"], confirm_corrected=d["conf_corr"]),
        beta_fit=d["beta"], beta_interior=d["interior"],
        loglik=dict(
            select=dict(beta0=d["ll0_sel"], beta_fit=d["ll_star_sel"],
                        gain_total=d["ll_star_sel"] - d["ll0_sel"],
                        gain_per_race=d["gain_sel_all"],
                        gain_per_corrected=d["gain_sel_corr"]),
            confirm=dict(beta0=d["ll0_conf"], beta_fit=d["ll_star_conf"],
                         gain_total=d["ll_star_conf"] - d["ll0_conf"],
                         gain_per_race=d["gain_conf_all"],
                         gain_per_corrected=d["gain_conf_corr"])),
        beta_curve_select={str(k): v for k, v in sorted(d["curve"].items())},
        u_placed_table=dict(select=d["tbl_sel"], confirm=d["tbl_conf"]),
        bt_confirm=dict(beta0=d["bt0"], uplift=d["btb"]),
        load_stats=d["stats"],
        verdict=d["verdict"], passed=d["passed"])
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=1)

    L = []
    A = L.append
    A("# 実験B: 当日トラックバイアスの strength 上乗せ検定")
    A("")
    A("- 生成: %s" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    A("- 設計: **市場strength × exp(β·u)**。u=向きスコア∈[-1,1](脚質向き×脚質bias + 枠向き×枠bias, 50:50)。")
    A("  - s=単勝オッズ控除補正インプライド(**α=0採用に整合, モデルp_himo不使用**)。")
    A("  - 当日バイアス=対象R発走前に確定の**同日・同場・同馬場の先行R**の平常比deviation(リーク無)。")
    A("  - 脚質=前日までの過去走4角位置平均(hist日末更新=リーク無)。THR=%.3f / 合成50:50 は事前固定(スイープ禁止)。" % THR)
    A("  - λ2=%.2f λ3=%.2f 固定。β∈[-0.5,1.0] 粗格子0.05→近傍0.01 の確定1-2-3着MLE。" % (d["lam2"], d["lam3"]))
    A("- 選択窓=**%s**(%d レース, うち補正 %d) / 確認窓=**%s 一発**(%d レース, うち補正 %d)。"
      % (SEL_LABEL, d["n_sel"], d["sel_corr"], CONF_LABEL, d["n_conf"], d["conf_corr"]))
    A("")
    A("## 判定")
    A("")
    A("**%s**" % d["verdict"])
    A("")
    A("| 指標 | 選択窓(%s) | 確認窓(%s 一発) |" % (SEL_LABEL, CONF_LABEL))
    A("|---|---|---|")
    A("| β_fit | %.2f(内点解=%s) | (固定) |" % (d["beta"], d["interior"]))
    A("| Σloglik β=0 | %.3f | %.3f |" % (d["ll0_sel"], d["ll0_conf"]))
    A("| Σloglik β_fit | %.3f | %.3f |" % (d["ll_star_sel"], d["ll_star_conf"]))
    A("| 改善/全レース(nats) | %+.5f | %+.5f |" % (d["gain_sel_all"], d["gain_conf_all"]))
    A("| 改善/補正レース(nats) | %+.5f | %+.5f |" % (d["gain_sel_corr"], d["gain_conf_corr"]))
    A("")
    A("> 判定閾値(事前固定): 選択窓 β>0 内点 かつ +0.01 nats/レース以上、"
      "かつ確認窓で改善が同符号再現 → 「継続」。それ以外 → 「計器盤限定」。")
    A("")
    A("## β 尤度曲線(選択窓)")
    A("")
    A("| β | Σloglik |")
    A("|---|---|")
    for k in sorted(d["curve"], key=float):
        if abs((k * 100) % 5) < 1e-6 or abs(k - d["beta"]) < 1e-9:
            A("| %.2f | %.3f |" % (k, d["curve"][k]))
    A("")
    A("## u × 3着内率(mechanism 診断, 補正レースの全出走馬)")
    A("")
    for win, tbl in (("選択窓", d["tbl_sel"]), ("確認窓", d["tbl_conf"])):
        A("### %s" % win)
        A("")
        A("| u 帯 | 頭数 | 3着内 | 3着内率 |")
        A("|---|---|---|---|")
        for row in tbl:
            A("| %s | %d | %d | %s |" %
              (row["bin"], row["n"], row["placed"],
               ("%.1f%%" % (row["rate"] * 100)) if row["rate"] is not None else "-"))
        A("")
    A("## 確認窓 実払戻BT(β_fit uplift vs β=0 純市場, 一発)")
    A("")
    A("- 市場strength×uplift → q_ω → EVフィルタ+分数Kelly(既定cfg)→ 確定HR清算。"
      "候補選択も uplift 強さ(p_himo非依存)。両ランの差は uplift のみ。")
    A("")
    A("| 設定 | 参加 | 参加率 | 投下 | 払戻 | ROI | ブートCI |")
    A("|---|---|---|---|---|---|---|")
    for tag, bt in (("β_fit=%.2f(uplift, 本命)" % d["beta"], d["btb"]),
                    ("β=0(純市場, 対照)", d["bt0"])):
        A("| %s | %d | %.1f%% | %d | %d | %s | %s |"
          % (tag, bt["n_bet"], bt["participation_rate"] * 100, bt["invested"],
             bt["returned"], _f_roi(bt["roi"]), _f_ci(bt["bootstrap_ci"])))
    A("")
    A("### 券種別内訳(β_fit uplift)")
    A("")
    A("| 券種 | 点数 | 的中 | 投下 | 払戻 | ROI |")
    A("|---|---|---|---|---|---|")
    for kk, v in sorted(d["btb"]["per_kind"].items()):
        A("| %s | %d | %d | %d | %d | %s |"
          % (kk, v["n_tickets"], v["n_hit"], v["invested"], v["returned"], _f_roi(v["roi"])))
    if not d["btb"]["per_kind"]:
        A("| (発注なし) | - | - | - | - | - |")
    A("")
    A("## ★限界と規律(正直な明記)")
    A("- 購入オッズ=DB O1/O5『確定』オッズ(締切直前ではない=F-05 楽観側)。ヘアカットは保守的事前定数。")
    A("- 確認窓(2026-05..06)は凍結ホールドアウト(2026-07以降)**ではない**。ここで良くても"
      "実運用可否は2026-07以降の凍結フォワード一発まで判断しない。")
    A("- 当日バイアスは3着内率で+5.1pt/+2.8pt(track_bias)実証済だが約2/3は人気に内包。"
      "本検定は『市場strengthの上乗せとして確率換金できるか』を尤度とROIで直接問う。")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def _ledger(beta, interior, gain_sel, gain_conf, btb, bt0, verdict):
    today = datetime.now().strftime("%Y-%m-%d")
    cfg = "実験B 当日バイアス strength上乗せ(市場×exp(β·u), THR0.04/50:50固定)"
    rows = [
        dict(date=today, script="bias_uplift.py", config=cfg,
             period_select=SEL_LABEL, period_confirm="",
             metric="beta_fit", value="%.2f" % beta,
             notes="選択窓 確定1-2-3着MLE(λ0.86/0.72固定, β∈[-0.5,1.0], 内点=%s)" % interior),
        dict(date=today, script="bias_uplift.py", config=cfg,
             period_select=SEL_LABEL, period_confirm="",
             metric="avg_loglik_gain_select", value="%.5f" % gain_sel,
             notes="選択窓 β_fit vs β=0 の平均対数尤度改善/全レース(判定閾値0.01)"),
        dict(date=today, script="bias_uplift.py", config=cfg,
             period_select="", period_confirm=CONF_LABEL,
             metric="avg_loglik_gain_confirm", value="%.5f" % gain_conf,
             notes="確認窓一発 β_fit vs β=0 の平均対数尤度改善/全レース(同符号再現の判定)"),
        dict(date=today, script="bias_uplift.py", config=cfg,
             period_select="", period_confirm=CONF_LABEL,
             metric="roi_confirm_uplift",
             value=("%.1f" % btb["roi"] if btb["roi"] is not None else "NA"),
             notes="確認窓一発 全券種BT ROI%%(市場×uplift, 参加%d/参加率%.1f%%)"
                   % (btb["n_bet"], btb["participation_rate"] * 100)),
        dict(date=today, script="bias_uplift.py", config=cfg,
             period_select="", period_confirm=CONF_LABEL,
             metric="roi_confirm_beta0",
             value=("%.1f" % bt0["roi"] if bt0["roi"] is not None else "NA"),
             notes="確認窓一発 全券種BT ROI%%(β=0純市場 対照, 参加%d)" % bt0["n_bet"]),
        dict(date=today, script="bias_uplift.py", config=cfg,
             period_select=SEL_LABEL, period_confirm=CONF_LABEL,
             metric="verdict", value=("PASS" if verdict.startswith("継続") else "FAIL"),
             notes=verdict),
    ]
    _rewrite_ledger(rows)


# ==========================================================================
#  --selftest
# ==========================================================================
def _selftest():
    ok = True
    # u∈[-1,1] 端点
    # 強い前残り日(run>THR) / 強い先行馬(style=0) / 内枠(umaban=1,n=10) → u=+1
    u = orientation_u(1, 10, 0.0, {"run": 0.1, "waku": 0.1})
    if abs(u - 1.0) > 1e-9:
        ok = False
        print("  u(+1) 期待1.0 実際 %.4f" % u)
    # 逆: 追込馬(style=1)外枠(umaban=10) 前残り内有利日 → u=-1
    u2 = orientation_u(10, 10, 1.0, {"run": 0.1, "waku": 0.1})
    if abs(u2 + 1.0) > 1e-9:
        ok = False
        print("  u(-1) 期待-1.0 実際 %.4f" % u2)
    # バイアス弱(|dev|<THR) → u=0
    u3 = orientation_u(1, 10, 0.0, {"run": 0.01, "waku": 0.02})
    if abs(u3) > 1e-9:
        ok = False
        print("  u(0 弱バイアス) 実際 %.4f" % u3)
    # style 未知 → run 成分0, waku のみ
    u4 = orientation_u(1, 10, None, {"run": 0.1, "waku": 0.1})
    if abs(u4 - 0.5) > 1e-9:
        ok = False
        print("  u(style未知) 期待0.5 実際 %.4f" % u4)
    # β=0 で尤度=純市場(uplift無効)
    sk = np.array([0.4, 0.3, 0.2, 0.1])
    uu = np.array([1.0, -1.0, 0.5, -0.5])
    l0 = _race_loglik(sk, uu, 0.0, 0, 1, 2, 0.86, 0.72)
    lm = _race_loglik(sk, np.zeros(4), 0.7, 0, 1, 2, 0.86, 0.72)  # u=0 も純市場
    if abs(l0 - lm) > 1e-9:
        ok = False
        print("  β=0/u=0 で純市場一致せず: %.6f vs %.6f" % (l0, lm))
    # β>0 で align 勝者(u>0)の尤度が上がる(1着 index0 は u=+1)
    lp = _race_loglik(sk, uu, 0.5, 0, 1, 2, 0.86, 0.72)
    if not (lp > l0):
        ok = False
        print("  β>0 で align勝者尤度が上がらない: %.6f <= %.6f" % (lp, l0))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    if args[0] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    if args[0] == "--run":
        cmd_run()
        return
    print(__doc__)


if __name__ == "__main__":
    main()
