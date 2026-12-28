# -*- coding: utf-8 -*-
"""prob_blend.py — 市場ブレンド校正(Benter型 幾何ブレンド)+ α フィット(T1)

背景(監査 AUDIT_FINDINGS/乖離マップ):
  乖離マップ deviation_map_2026.json は、モデル確率(p_himo→q_ω)が市場より「平坦」で
  人気薄を乗法的に過大評価(単勝10人気- モデル/市場=2.29、複勝1.76)することを示した。
  この過大評価が人気薄・高配当券種に見かけ上の正EVを生み、ポートフォリオBTの参加率99.7%・
  ROI74.1% の主因になっている。処方箋は Benter(1994)型の「モデル確率と市場確率の幾何
  ブレンド」を strength(=Harville-Stern の強さ)空間で行うこと:

      s_i = s_model_i^α · s_market_i^(1-α)        (正規化して Σ=1)

  α=1 で純モデル、α=0 で純市場。α を「選択窓=2026-03..04」の確定1-2-3着の対数尤度
  (q_ω(s_blend, λ固定)下)で最大化する。λ2,λ3 は q_omega_fit.json の確定値(0.86/0.72)で固定。

  代替案として「人気帯別ブレンド(α_band)」も用意し、選択窓内の 5-fold CV 対数尤度で単一α
  と比較して採否を決める(★確認窓 2026-05..06 は一切見ない=凍結規律 / F-03)。

公開API:
  blend_strengths(s_model, s_market, alpha)                      -> dict[int,float]
  blend_strengths_banded(s_model, s_market, alpha_by_band, band) -> dict[int,float]
  strengths_model(raw_himo, n_horses, lam2, lam3, T)             -> dict[int,float]
  blend_for_race(raw_himo, tan, ninki, lam2, lam3, cfg)          -> dict[int,float]
  load_blend_config(path)                                        -> dict
  ninki_band(nk)                                                 -> str

CLI:
  python prob_blend.py --fit       選択窓 2026-03..04 で α をフィット→ results/prob_blend.json
  python prob_blend.py --selftest  合成データで API 整合(Σ=1, 端点一致 等)を検証

依存: 標準ライブラリ + numpy + q_omega + jv_card(parse のみ)+ jv_odds(parse_o1 のみ)。
      JV-Link COM は呼ばない。確定オッズ×確定着順のみ使用(F-05 の楽観リスクは fit には無関係
      = 尤度は着順のみで定まる。ブレンド後BTの ROI は portfolio_backtest 側で別途記録)。
"""
import os
import sys
import csv
import json
import math
import time
import sqlite3
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega                      # noqa: E402  (COM 非依存)
import jv_card as J                 # noqa: E402  (parse 関数のみ)
import jv_odds                      # noqa: E402  (parse_o1 のみ)

DB = r".\jv_race.db"
RESULT_DIR = r".\results"
ASSEMBLED = r".\assembled"
CALIB_JSON = os.path.join(RESULT_DIR, "calibration_2026.json")
FIT_JSON = os.path.join(RESULT_DIR, "q_omega_fit.json")
BLEND_JSON = os.path.join(RESULT_DIR, "prob_blend.json")
LEDGER = os.path.join(RESULT_DIR, "trial_ledger.csv")

# 選択窓(パラメータ選択に使ってよい期間)。確認窓 2026-05..06 は fit では絶対に触れない。
SELECT_MONTHS = ["202603", "202604"]
SELECT_LABEL = "2026-03..04"

BAND_NAMES = ["1-3人気", "4-6人気", "7-9人気", "10人気-", "unknown"]
_BAND_IDX = {b: i for i, b in enumerate(BAND_NAMES)}
_TINY = 1e-12
NAME_JYO = {v: k for k, v in J.JYO_NAME.items()}   # 場名 -> 場コード

# α グリッド(0.05刻み)。0=純市場, 1=純モデル。
GRID = [round(0.05 * i, 2) for i in range(0, 21)]


# ==========================================================================
#  人気帯・温度(既存実装と同一式)
# ==========================================================================
def ninki_band(nk):
    """単勝人気 → 人気帯ラベル(deviation_map と同一境界)。"""
    if nk is None:
        return "unknown"
    try:
        nk = int(nk)
    except (TypeError, ValueError):
        return "unknown"
    if nk <= 3:
        return "1-3人気"
    if nk <= 6:
        return "4-6人気"
    if nk <= 9:
        return "7-9人気"
    return "10人気-"


def apply_temperature(p, T):
    """logit(p)/T にシグモイド。T=1 は恒等。calibration_check.apply_temperature と同一。"""
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    z = math.log(p / (1 - p))
    return float(1.0 / (1.0 + math.exp(-z / T)))


def load_himo_temperature():
    """calibration_2026.json から p_himo 用温度 T。無ければ 1.0(校正なし)。"""
    try:
        with open(CALIB_JSON, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["temperature_scaling"]["p_himo"]["T"])
    except (OSError, KeyError, ValueError, TypeError):
        sys.stderr.write("[prob_blend] p_himo温度Tを読めず 1.0 に退避\n")
        return 1.0


def load_lambdas():
    """q_omega_fit.json から (lam2, lam3)。無ければ素Harville(1,1)。"""
    try:
        with open(FIT_JSON, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["lam2"]), float(d["lam3"])
    except (OSError, KeyError, ValueError):
        sys.stderr.write("[prob_blend] λを読めず (1,1) に退避\n")
        return 1.0, 1.0


# ==========================================================================
#  強さブレンド(公開API)
# ==========================================================================
def blend_strengths(s_model, s_market, alpha):
    """幾何ブレンド s_i = s_model_i^α · s_market_i^(1-α) を Σ=1 に正規化。

    s_model / s_market の共通馬番のみ対象(通常は完全一致で渡す)。α∈[0,1]。
    α=1 → s_model, α=0 → s_market(いずれも正規化後)。
    """
    a = float(alpha)
    keys = [k for k in s_model if k in s_market]
    out = {}
    for k in keys:
        sm = max(float(s_model[k]), _TINY)
        sk = max(float(s_market[k]), _TINY)
        out[k] = (sm ** a) * (sk ** (1.0 - a))
    z = sum(out.values()) or 1.0
    return {k: v / z for k, v in out.items()}


def blend_strengths_banded(s_model, s_market, alpha_by_band, band_of):
    """人気帯別 α でブレンド。band_of[馬番]→帯ラベル、alpha_by_band[帯]→α。

    帯が未登録なら alpha_by_band['_default'](無ければ 0.5)を使用。
    """
    default = float(alpha_by_band.get("_default", 0.5))
    keys = [k for k in s_model if k in s_market]
    out = {}
    for k in keys:
        a = float(alpha_by_band.get(band_of.get(k, "unknown"), default))
        sm = max(float(s_model[k]), _TINY)
        sk = max(float(s_market[k]), _TINY)
        out[k] = (sm ** a) * (sk ** (1.0 - a))
    z = sum(out.values()) or 1.0
    return {k: v / z for k, v in out.items()}


def strengths_model(raw_himo, n_horses, lam2, lam3, T):
    """生 p_himo → 温度校正 → normalize_top3 → fit_strengths(ticket_optimizer と同一経路)。"""
    cal = {int(i): apply_temperature(v, T) for i, v in raw_himo.items()}
    p_top3 = q_omega.normalize_top3(cal, n_horses)
    return q_omega.fit_strengths(p_top3, lam2, lam3)


def blend_for_race(raw_himo, tan, ninki, lam2, lam3, cfg):
    """1レース分の市場ブレンド強さ s_blend を返す(portfolio_backtest から利用)。

    raw_himo / tan / ninki は同一の馬番集合(出走 かつ p_himo 有)で渡す。
      raw_himo : {馬番: 生p_himo}
      tan      : {馬番: 単勝オッズ}
      ninki    : {馬番: 単勝人気}
      cfg      : load_blend_config の返り値
    """
    n = len(raw_himo)
    s_model = strengths_model(raw_himo, n, lam2, lam3, cfg["T"])
    s_market = q_omega.market_win_probs(tan)
    if cfg["method"] == "banded":
        band_of = {int(i): ninki_band(ninki.get(int(i))) for i in raw_himo}
        return blend_strengths_banded(s_model, s_market, cfg["alpha_by_band"], band_of)
    return blend_strengths(s_model, s_market, cfg["alpha"])


def load_blend_config(path=BLEND_JSON):
    """prob_blend.json を読み、blend_for_race が使える正規化 cfg を返す。

    返り値: {method:'global'|'banded', alpha:float, alpha_by_band:dict, T:float,
             lam2:float, lam3:float}。ファイル欠損時は method='off' 相当で alpha=1(純モデル)。
    """
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        sys.stderr.write("[prob_blend] %s を読めず 純モデル(α=1)に退避\n" % path)
        l2, l3 = load_lambdas()
        return dict(method="global", alpha=1.0, alpha_by_band={}, T=1.0,
                    lam2=l2, lam3=l3)
    method = d.get("adopted", d.get("method", "global"))
    cfg = dict(method=method,
               alpha=float(d.get("alpha", 1.0)),
               alpha_by_band=dict(d.get("alpha_by_band", {})),
               T=float(d.get("temperature_T", 1.0)),
               lam2=float(d.get("lam2", 0.86)),
               lam3=float(d.get("lam3", 0.72)))
    return cfg


# ==========================================================================
#  DB / CSV アクセス(fit 用: 確定オッズ×確定着順×p_himo予測 の結合)
# ==========================================================================
def _fnum(b, pos, ln):
    """1始まりバイト位置スライス→cp932デコード→strip(q_omega._fnum と同一)。"""
    return b[pos - 1:pos - 1 + ln].decode("cp932", "replace").strip()


def find_race(con, date, jyo, R):
    """(日付, 場コード, R) → racekey。無ければ None。"""
    rr = str(R).zfill(2)
    for (k, raw) in con.execute("SELECT racekey, raw FROM ra WHERE date=?", (date,)):
        b = bytes(raw)
        if J.fnum(b, 20, 2) == jyo and J.fnum(b, 26, 2) == rr:
            return k
    return None


def _load_finish(con, rk):
    """se から確定着順 {着順: 馬番}(1,2,3 のみ)を返す。"""
    top = {}
    for (sraw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
        sb = bytes(sraw)
        ban = _fnum(sb, 29, 2)
        ch = _fnum(sb, 335, 2)
        if ban.isdigit() and ch.isdigit() and int(ch) in (1, 2, 3):
            top[int(ch)] = int(ban)
    return top


def load_pred_races(months):
    """assembled/_ov_pred_YYYYMM.csv → {(date,loc,R): [row,...]}(複数月をマージ)。"""
    rmap = {}
    for m in months:
        path = os.path.join(ASSEMBLED, "_ov_pred_%s.csv" % m)
        if not os.path.exists(path):
            sys.stderr.write("[prob_blend] 予測CSV無し: %s\n" % path)
            continue
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            key = ((r.get("日付") or "").strip(),
                   (r.get("場所") or "").strip(),
                   (r.get("R") or "").strip())
            rmap.setdefault(key, []).append(r)
    return rmap


def build_fit_races(con, months, lam2, lam3, T, min_horses=6, verbose=True):
    """選択窓のレースを {sm, sk, band, iw, ip, is3} の precomputed リストに変換する。

    各レース:
      - O1 単勝オッズ→市場強さ s_market(出走かつp_himo有 の集合で Σ=1)
      - 温度校正 p_himo→normalize_top3→fit_strengths→モデル強さ s_model(同集合)
      - 確定1-2-3着(全て集合内に在ること)
      - 各馬の人気帯 band index
    fit_strengths を1レース1回だけ計算(以降の α スイープは配列演算のみ=高速)。
    """
    rmap = load_pred_races(months)
    stats = dict(total=0, no_race=0, no_odds=0, small=0, no_finish=0, used=0)
    races = []
    t0 = time.time()
    for (date, loc, R), rows in rmap.items():
        stats["total"] += 1
        jyo = NAME_JYO.get(loc, "")
        rk = find_race(con, date, jyo, R)
        if not rk:
            stats["no_race"] += 1
            continue
        orow = con.execute("SELECT raw FROM odds WHERE racekey=?", (rk,)).fetchone()
        if not orow:
            stats["no_odds"] += 1
            continue
        o1 = jv_odds.parse_o1(bytes(orow[0]).decode("cp932", "replace"))
        tan = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
        ninki = {int(k): v.get("ninki") for k, v in o1.items()}
        # p_himo(出走=単勝オッズ有 の馬のみ)
        raw_himo = {}
        for r in rows:
            try:
                ban = int(r["馬番"]); ph = float(r["p_himo"])
            except (TypeError, ValueError, KeyError):
                continue
            if ban in tan:
                raw_himo[ban] = ph
        horses = sorted(raw_himo)
        n = len(horses)
        if n < min_horses:
            stats["small"] += 1
            continue
        fin = _load_finish(con, rk)
        if set(fin) != {1, 2, 3}:
            stats["no_finish"] += 1
            continue
        w, p, s3 = fin[1], fin[2], fin[3]
        if not (w in raw_himo and p in raw_himo and s3 in raw_himo):
            stats["no_finish"] += 1        # 着内馬に予測が無い→除外
            continue
        # 集合をこの馬に固定して各強さを計算
        tan_set = {b: tan[b] for b in horses}
        s_market = q_omega.market_win_probs(tan_set)
        s_model = strengths_model(raw_himo, n, lam2, lam3, T)
        # 共通集合(通常は horses と一致)
        bans = [b for b in horses if b in s_market and b in s_model]
        if not (w in bans and p in bans and s3 in bans) or len(bans) < min_horses:
            stats["no_finish"] += 1
            continue
        sm = np.array([s_model[b] for b in bans], dtype=float)
        sk = np.array([s_market[b] for b in bans], dtype=float)
        band = np.array([_BAND_IDX[ninki_band(ninki.get(b))] for b in bans], dtype=int)
        pos = {b: i for i, b in enumerate(bans)}
        races.append(dict(sm=sm, sk=sk, band=band,
                          iw=pos[w], ip=pos[p], is3=pos[s3]))
        stats["used"] += 1
    if verbose:
        print("  build_fit_races: used=%d / total=%d  (%.1fs)  %s"
              % (stats["used"], stats["total"], time.time() - t0, stats))
    return races, stats


# ==========================================================================
#  対数尤度(q_ω(s_blend, λ固定)下の 1-2-3着 同時尤度)
# ==========================================================================
def _race_loglik(sm, sk, alpha_arr, iw, ip, is3, lam2, lam3):
    """1レースの log P(観測1-2-3着)。alpha_arr は各馬の α(shape=(n,))。

    s = sm^α · sk^(1-α)(正規化はスケール不変なので不要)。
    logP = log(s_w/S) + log(s_p^λ2/(A2-s_w^λ2)) + log(s_s3^λ3/(A3-s_w^λ3-s_p^λ3))。
    """
    s = (sm ** alpha_arr) * (sk ** (1.0 - alpha_arr))
    S = s.sum()
    a2 = s ** lam2
    A2 = a2.sum()
    a3 = s ** lam3
    A3 = a3.sum()
    d2 = A2 - a2[iw]
    d3 = A3 - a3[iw] - a3[ip]
    if S <= 0 or d2 <= 0 or d3 <= 0:
        return -1e6
    return (math.log(s[iw] / S) + math.log(a2[ip] / d2) + math.log(a3[is3] / d3))


def total_loglik(races, alpha_of_band, lam2, lam3):
    """alpha_of_band(帯index→α の np配列)で全レースの合計対数尤度。"""
    tot = 0.0
    for rc in races:
        aa = alpha_of_band[rc["band"]]
        tot += _race_loglik(rc["sm"], rc["sk"], aa,
                            rc["iw"], rc["ip"], rc["is3"], lam2, lam3)
    return tot


def _global_vec(alpha):
    return np.full(len(BAND_NAMES), float(alpha))


# ==========================================================================
#  α フィット(単一 α / 帯別 α)
# ==========================================================================
def fit_global(races, lam2, lam3, grid=None, refine=True):
    """単一 α をグリッド最大化(→最良近傍 0.01 精査)。返り値 (alpha, loglik, curve)。"""
    if grid is None:
        grid = GRID
    curve = {}
    best_a, best_ll = None, -np.inf
    for g in grid:
        ll = total_loglik(races, _global_vec(g), lam2, lam3)
        curve[round(g, 4)] = ll
        if ll > best_ll:
            best_ll, best_a = ll, g
    if refine:
        cand = sorted({round(min(max(best_a + 0.01 * d, 0.0), 1.0), 2)
                       for d in range(-5, 6)})
        for g in cand:
            if g in curve:
                continue
            ll = total_loglik(races, _global_vec(g), lam2, lam3)
            curve[round(g, 4)] = ll
            if ll > best_ll:
                best_ll, best_a = ll, g
    return float(best_a), float(best_ll), curve


def fit_banded(races, lam2, lam3, grid=None, init=0.5, rounds=6):
    """帯別 α を座標上昇でグリッド最大化(帯間は正規化で結合するため逐次最適化)。

    返り値 (alpha_by_band:dict[帯名->α], loglik)。
    """
    if grid is None:
        grid = GRID
    nb = len(BAND_NAMES)
    if np.isscalar(init):
        alpha = np.full(nb, float(init))
    else:
        alpha = np.array(init, dtype=float)
    for _ in range(rounds):
        changed = False
        for b in range(nb):
            best_g, best_ll = alpha[b], total_loglik(races, alpha, lam2, lam3)
            for g in grid:
                trial = alpha.copy()
                trial[b] = g
                ll = total_loglik(races, trial, lam2, lam3)
                if ll > best_ll + 1e-9:
                    best_ll, best_g = ll, g
            if abs(best_g - alpha[b]) > 1e-9:
                alpha[b] = best_g
                changed = True
        if not changed:
            break
    ll = total_loglik(races, alpha, lam2, lam3)
    return {BAND_NAMES[i]: float(alpha[i]) for i in range(nb)}, float(ll)


def cv_compare(races, lam2, lam3, k=5, seed=20260702):
    """選択窓内 k-fold CV で 単一α vs 帯別α の held-out 対数尤度を比較(★確認窓不使用)。

    返り値: dict(cv_global, cv_banded, per_fold, n_folds)。
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(races))
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    cv_g = cv_b = 0.0
    per_fold = []
    for f in range(k):
        test_i = folds[f]
        train_i = np.concatenate([folds[j] for j in range(k) if j != f])
        train = [races[i] for i in train_i]
        test = [races[i] for i in test_i]
        ag, _, _ = fit_global(train, lam2, lam3, refine=False)
        llg = total_loglik(test, _global_vec(ag), lam2, lam3)
        abd, _ = fit_banded(train, lam2, lam3, init=ag)
        avec = np.array([abd[b] for b in BAND_NAMES])
        llb = total_loglik(test, avec, lam2, lam3)
        cv_g += llg
        cv_b += llb
        per_fold.append(dict(fold=f, n_test=len(test),
                             alpha_global=ag, ll_global=llg,
                             alpha_banded={b: round(abd[b], 3) for b in BAND_NAMES},
                             ll_banded=llb))
    return dict(cv_global=cv_g, cv_banded=cv_b, per_fold=per_fold, n_folds=k)


# ==========================================================================
#  ledger(★非冪等対策: 自分の旧行を除去してから追記)
# ==========================================================================
def _rewrite_ledger(new_rows, script_tag):
    """trial_ledger.csv から script==script_tag の旧行を除去→ new_rows を追記。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    old = []
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8-sig", newline="") as f:
            rd = csv.reader(f)
            rows = list(rd)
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
#  --fit
# ==========================================================================
def cmd_fit(db_path=DB):
    print("=== prob_blend --fit : 市場ブレンド α フィット(選択窓 %s) ===" % SELECT_LABEL)
    lam2, lam3 = load_lambdas()
    T = load_himo_temperature()
    print("固定 λ2=%.2f λ3=%.2f / p_himo温度T=%.4f / α格子 0.00..1.00 step0.05" %
          (lam2, lam3, T))
    con = J.db_open(db_path)
    races, stats = build_fit_races(con, SELECT_MONTHS, lam2, lam3, T)
    con.close()
    if len(races) < 30:
        print("使用レースが少なすぎる(%d)。中止。" % len(races))
        return None

    # 端点参照(α=1純モデル / α=0純市場)
    ll_model = total_loglik(races, _global_vec(1.0), lam2, lam3)
    ll_market = total_loglik(races, _global_vec(0.0), lam2, lam3)

    # 単一 α
    a_star, ll_star, curve = fit_global(races, lam2, lam3)
    # 帯別 α
    band_alpha, ll_band = fit_banded(races, lam2, lam3, init=a_star)
    # 5-fold CV で採否決定(★選択窓のみ)
    cv = cv_compare(races, lam2, lam3)
    adopted = "banded" if cv["cv_banded"] > cv["cv_global"] + 1e-6 else "global"

    n = len(races)
    print("-- 選択窓 全体対数尤度(合計 / n=%d) --" % n)
    print("  α=1(純モデル) : %.3f  (%.5f/レース)" % (ll_model, ll_model / n))
    print("  α=0(純市場)   : %.3f  (%.5f/レース)" % (ll_market, ll_market / n))
    print("  単一α*=%.2f    : %.3f  (%.5f/レース, 純モデル比 %+.5f/レース)"
          % (a_star, ll_star, ll_star / n, (ll_star - ll_model) / n))
    print("  帯別α         : %.3f  (%.5f/レース)  %s"
          % (ll_band, ll_band / n, {b: round(band_alpha[b], 2) for b in BAND_NAMES}))
    print("-- 5-fold CV(held-out 合計対数尤度; ★確認窓は不使用) --")
    print("  単一α : %.3f   帯別α : %.3f   → 採用: %s"
          % (cv["cv_global"], cv["cv_banded"], adopted))

    out = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        purpose="Benter型 市場ブレンド校正(strength空間 幾何ブレンド)",
        period_select=SELECT_LABEL, select_months=SELECT_MONTHS,
        n_races=n, load_stats=stats,
        lam2=lam2, lam3=lam3, temperature_T=T,
        grid=GRID,
        adopted=adopted,
        alpha=a_star,
        alpha_by_band=band_alpha,
        band_names=BAND_NAMES,
        loglik=dict(
            pure_model_alpha1=ll_model, pure_market_alpha0=ll_market,
            best_global=ll_star, banded=ll_band,
            avg_pure_model=ll_model / n, avg_pure_market=ll_market / n,
            avg_best_global=ll_star / n, avg_banded=ll_band / n,
            avg_gain_global_vs_model=(ll_star - ll_model) / n),
        cv=cv,
        global_curve={str(k): v for k, v in sorted(curve.items())},
        note=("α=1純モデル,α=0純市場。単一α*と帯別αを選択窓5-fold CVで比較し held-out 尤度で採用。"
              "確認窓2026-05..06 は一切参照していない(凍結規律 F-03)。"
              "λ2,λ3 は q_omega_fit.json 固定, p_himo は温度T校正済。"))
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(BLEND_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("-> %s" % BLEND_JSON)

    # ledger(自分の旧行を除去してから追記=非冪等対策)
    today = datetime.now().strftime("%Y-%m-%d")
    cfgtag = "T1 市場ブレンド校正 α fit(strength幾何ブレンド)"
    rows = [
        dict(date=today, script="prob_blend.py", config=cfgtag,
             period_select=SELECT_LABEL, period_confirm="",
             metric="alpha_global", value="%.2f" % a_star,
             notes="単一α*(選択窓 確定1-2-3着MLE, n=%d; α=1純モデル,0純市場)" % n),
        dict(date=today, script="prob_blend.py", config=cfgtag,
             period_select=SELECT_LABEL, period_confirm="",
             metric="avg_loglik_gain_global_vs_model",
             value="%.5f" % ((ll_star - ll_model) / n),
             notes="単一αの平均対数尤度 改善/レース(純モデルα=1比)"),
        dict(date=today, script="prob_blend.py", config=cfgtag,
             period_select=SELECT_LABEL, period_confirm="",
             metric="adopted_method", value=adopted,
             notes="5-fold CV held-out尤度で採用(単一α %.3f vs 帯別α %.3f)。帯別α=%s"
                   % (cv["cv_global"], cv["cv_banded"],
                      {b: round(band_alpha[b], 2) for b in BAND_NAMES})),
    ]
    _rewrite_ledger(rows, "prob_blend.py")
    print("-> trial_ledger.csv 追記(prob_blend.py 旧行は除去して再記帳)")
    return out


# ==========================================================================
#  --selftest
# ==========================================================================
def _selftest():
    ok = True
    sm = {1: 0.5, 2: 0.3, 3: 0.2}
    sk = {1: 0.2, 2: 0.3, 3: 0.5}
    b1 = blend_strengths(sm, sk, 1.0)
    b0 = blend_strengths(sm, sk, 0.0)
    if abs(sum(b1.values()) - 1) > 1e-9 or abs(sum(b0.values()) - 1) > 1e-9:
        ok = False; print("  Σ≠1")
    # α=1 → s_model(正規化済), α=0 → s_market
    if max(abs(b1[k] - sm[k]) for k in sm) > 1e-9:
        ok = False; print("  α=1 が純モデルに一致しない")
    if max(abs(b0[k] - sk[k]) for k in sk) > 1e-9:
        ok = False; print("  α=0 が純市場に一致しない")
    # α=0.5 は幾何平均 √(sm·sk) を正規化
    bh = blend_strengths(sm, sk, 0.5)
    man = {k: math.sqrt(sm[k] * sk[k]) for k in sm}
    z = sum(man.values())
    man = {k: v / z for k, v in man.items()}
    if max(abs(bh[k] - man[k]) for k in sm) > 1e-9:
        ok = False; print("  α=0.5 が幾何平均に一致しない")
    # 帯別: 全帯同一αなら単一αに一致
    band_of = {1: "1-3人気", 2: "4-6人気", 3: "10人気-"}
    abd = {b: 0.3 for b in BAND_NAMES}
    bb = blend_strengths_banded(sm, sk, abd, band_of)
    bg = blend_strengths(sm, sk, 0.3)
    if max(abs(bb[k] - bg[k]) for k in sm) > 1e-9:
        ok = False; print("  帯別(全帯同一)が単一αに一致しない")
    # loglik: 端点で市場が着順をより良く説明(sk が w=index0 を高く置く例)
    smA = np.array([0.5, 0.3, 0.2]); skA = np.array([0.2, 0.3, 0.5])
    ll_m = _race_loglik(smA, skA, np.zeros(3), 0, 1, 2, 0.86, 0.72)  # 純市場
    if not np.isfinite(ll_m):
        ok = False; print("  loglik 非有限")
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__); return
    if args[0] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    if args[0] == "--fit":
        cmd_fit(); return
    print(__doc__)


if __name__ == "__main__":
    main()
