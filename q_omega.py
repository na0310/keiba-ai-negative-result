# -*- coding: utf-8 -*-
"""q_omega.py — 着順同時分布 q_ω モジュール(OPT-01 step4)

理論(監査 AUDIT_FINDINGS_20260702.md §5.2 OPT-01):
  全券種は ω=(1着,2着,3着) の同時分布 q_ω の関数。単一の q_ω から全チケットを
  一貫価格付けできる。q_ω は Harville-Stern 型で構成する:

    P(i,j,k) = s_i/S · s_j^λ2/Σ_{m≠i} s_m^λ2 · s_k^λ3/Σ_{m≠i,j} s_m^λ3

  s_i は各馬の強さ(市場勝率=単勝オッズのインプライド確率を使う)、S=Σ_m s_m。
  λ2,λ3∈(0,1] は 2着・3着抽選の温度補正(Henery/Stern 型)。素の Harville(λ=1)は
  2-3着確率を系統的に誤り、本プロジェクトの実証(ワイド推定232-283%→実払戻85%)が
  その証拠。よって λ2,λ3 を確定着順の対数尤度でフィットして校正する。

公開API(シグネチャは api_doc 参照):
  normalize_top3(p, n_horses)                      -> dict[int,float]
  top3_prob_from_strengths(s, lam2, lam3)          -> dict[int,float]
  fit_strengths(p_top3, lam2, lam3, iters, tol)    -> dict[int,float]
  joint_top3(s, lam2, lam3)                        -> dict[(i,j,k),float]
  ticket_probs(s, lam2, lam3, n_horses)            -> dict
  market_win_probs(o1_odds)                        -> dict[int,float]
  fit_lambdas(db_path, date_from, date_to, grid)   -> (lam2, lam3, loglik, n_races)

CLI:
  python q_omega.py --fit        選択期間 20250701-20251231 で λ をフィット
                                 → results/q_omega_fit.json(+ trial_ledger.csv 追記)
  python q_omega.py --validate   検証期間 20260101-20260621 で券種別較正表
                                 → results/q_omega_calibration.json
  python q_omega.py --selftest   合成データで内部整合(同時分布の総和=1 等)を検証

依存: 標準ライブラリ + numpy のみ。単勝オッズの解析にのみ jv_odds.parse_o1 を利用
      (COM は呼ばない)。DB の raw は cp932 生バイト。--fit/--validate は COM 不要=実行可。
"""
import os
import sys
import csv
import json
import time
import sqlite3
import itertools
from datetime import datetime

import numpy as np

DEFAULT_DB = r".\jv_race.db"
RESULT_DIR = r".\results"
FIT_JSON = os.path.join(RESULT_DIR, "q_omega_fit.json")
CALIB_JSON = os.path.join(RESULT_DIR, "q_omega_calibration.json")
LEDGER = os.path.join(RESULT_DIR, "trial_ledger.csv")

# 選択期間 / 検証期間(凍結規律: いずれも 2026-06-21 以前=選択・確認に使用可)
FIT_FROM, FIT_TO = "20250701", "20251231"
VAL_FROM, VAL_TO = "20260101", "20260621"

CLIP_LO = 1e-6
CLIP_HI = 0.999
_EPS = 1e-300  # log の下駄(数値安定用。正の強さでは実際にはほぼ不要)

# q_ω から派生する券種(--validate の較正対象)
TICKET_TYPES = ("fukusho", "umaren", "wide", "sanrenpuku", "umatan", "sanrentan")


# ---- 複勝成立ルール(jv_card._fukuline と同一) ----
def fuku_line(n_horses):
    """出走頭数 n → 複勝対象の最大着順(≥8頭=3着 / 5-7頭=2着 / ≤4頭=複勝なし0)。"""
    return 3 if n_horses >= 8 else (2 if n_horses >= 5 else 0)


# ==========================================================================
#  低レベル: numpy 配列ベースの Harville-Stern 同時分布
# ==========================================================================
def _joint_array(s_arr, lam2, lam3):
    """強さベクトル s_arr(shape (n,), 全て>0)から順序付き同時分布 P[i,j,k] を返す。

    P[i,j,k] = (s_i/S)·(s_j^λ2/(A2-s_i^λ2))·(s_k^λ3/(A3-s_i^λ3-s_j^λ3))
    非相異(i==j / i==k / j==k)の要素は 0 に落とす。相異要素の総和は解析的に 1。
    n<=18 で最大 18·17·16=4896 の有効順列。全て numpy ブロードキャストで一括計算。
    """
    n = len(s_arr)
    if n < 3:
        return np.zeros((n, n, n), dtype=float)
    s = np.asarray(s_arr, dtype=float)
    S = s.sum()
    a2 = s ** lam2
    a3 = s ** lam3
    A2 = a2.sum()
    A3 = a3.sum()
    t1 = s / S                                   # (n,)  1着 = s_i/S
    den2 = A2 - a2                               # (n,)  2着抽選の分母(1着 i を除外)
    den3 = A3 - a3[:, None] - a3[None, :]        # (n,n) [i,j] = A3-s_i^λ3-s_j^λ3
    # i==j 等の非相異(無効)要素では分母0で inf/nan が生じるが、直後に 0 でマスクするため無害。
    # 相異要素(i≠j)の den3 は正の強さの和で常に>0。benign な RuntimeWarning のみ抑止(数値結果は不変)。
    with np.errstate(divide='ignore', invalid='ignore'):
        t2 = a2[None, :] / den2[:, None]         # (n,n) [i,j] = s_j^λ2/(A2-s_i^λ2)
        base = (t1[:, None] * t2) / den3         # (n,n) [i,j] = t1_i·t2_ij/den3_ij
        P = base[:, :, None] * a3[None, None, :] # (n,n,n) ×s_k^λ3
    idx = np.arange(n)
    P[idx, idx, :] = 0.0                         # i==j
    P[idx, :, idx] = 0.0                         # i==k
    P[:, idx, idx] = 0.0                         # j==k
    return P


def _top3_from_array(P):
    """同時分布配列 P から各馬の P(3着内) ベクトル(shape (n,))を返す。"""
    pos1 = P.sum(axis=(1, 2))    # i が1着
    pos2 = P.sum(axis=(0, 2))    # j が2着
    pos3 = P.sum(axis=(0, 1))    # k が3着
    return pos1 + pos2 + pos3


def _topline_from_array(P, line):
    """同時分布配列 P から各馬の P(line 着内) ベクトルを返す(line=2 or 3)。"""
    pos1 = P.sum(axis=(1, 2))
    pos2 = P.sum(axis=(0, 2))
    if line >= 3:
        pos3 = P.sum(axis=(0, 1))
        return pos1 + pos2 + pos3
    return pos1 + pos2


# ==========================================================================
#  公開API
# ==========================================================================
def normalize_top3(p, n_horses):
    """複勝的中率ベクトル p={馬番:確率} を複勝成立頭数ルールに整合させて正規化する。

    Σp を成立頭数に合わせる: ≥8頭 → Σ=3 / 5-7頭 → Σ=2 / ≤4頭 → そのまま(複勝なし)。
    各値は (1e-6, 0.999) にクリップ。F-15(補集合・正規化の整合)対応。

    注意: これは「複勝的中率(=line 着内に入る確率)」の正規化であり、Σ=line になる。
    3着内(podium)周辺確率(常に Σ=3)を扱う fit_strengths とは正規化基準が異なる。

    引数:
      p        : dict[int,float]  馬番→確率
      n_horses : int             出走頭数
    返り値:
      dict[int,float]  クリップ+スケール済みの確率
    """
    line = fuku_line(int(n_horses))
    out = {int(k): float(min(max(v, CLIP_LO), CLIP_HI)) for k, v in p.items()}
    if line == 0 or not out:
        return out                       # ≤4頭: 複勝なし → クリップのみ
    tot = sum(out.values())
    if tot > 0:
        scale = line / tot
        out = {k: min(max(v * scale, CLIP_LO), CLIP_HI) for k, v in out.items()}
    return out


def market_win_probs(o1_odds):
    """単勝オッズ dict → 控除補正インプライド勝率 dict(Σ=1)。

    各馬 1/odds を計算し総和で正規化(オッズに含まれる控除・過剰ラウンドを除去)。
    取消・無効(odds<=0 / None / 非数)は除外。市場ベースの「強さ」s として用いる。

    引数:
      o1_odds : dict[int,float]  馬番→単勝オッズ(倍)
    返り値:
      dict[int,float]  馬番→インプライド勝率(Σ=1)
    """
    inv = {}
    for k, o in o1_odds.items():
        try:
            o = float(o)
        except (TypeError, ValueError):
            continue
        if o is None or o <= 0:
            continue
        inv[int(k)] = 1.0 / o
    z = sum(inv.values())
    if z <= 0:
        return {}
    return {k: v / z for k, v in inv.items()}


def joint_top3(s, lam2, lam3):
    """強さ dict s={馬番:strength} → 順序付き(1着,2着,3着)同時分布 dict[(i,j,k),float]。

    キーは馬番の順序タプル(i=1着, j=2着, k=3着)。相異な全順列を返す(値の総和=1)。

    引数:
      s          : dict[int,float]  馬番→強さ(>0。スケール不変)
      lam2, lam3 : float            2着・3着の温度指数(0,1]
    返り値:
      dict[(int,int,int), float]
    """
    bans = sorted(s)
    arr = np.array([s[b] for b in bans], dtype=float)
    P = _joint_array(arr, lam2, lam3)
    n = len(bans)
    out = {}
    if n < 3:
        return out
    ii, jj, kk = np.nonzero(P > 0.0)
    for i, j, k in zip(ii.tolist(), jj.tolist(), kk.tolist()):
        out[(bans[i], bans[j], bans[k])] = float(P[i, j, k])
    return out


def top3_prob_from_strengths(s, lam2, lam3):
    """強さ dict s → 各馬の P(3着内) dict[馬番,float]。

    全順列(n<=18 で最大4896)を numpy ベクトル化で走査し、各馬が 1/2/3 着の
    いずれかに入る周辺確率を集計する。返り値の総和は 3(podium が3つ)。

    引数:
      s          : dict[int,float]
      lam2, lam3 : float
    返り値:
      dict[int,float]  馬番→3着内確率
    """
    bans = sorted(s)
    arr = np.array([s[b] for b in bans], dtype=float)
    if len(bans) < 3:
        return {b: 1.0 for b in bans}    # 3頭未満は自明に全馬3着内
    P = _joint_array(arr, lam2, lam3)
    t3 = _top3_from_array(P)
    return {b: float(t3[i]) for i, b in enumerate(bans)}


def fit_strengths(p_top3, lam2, lam3, iters=100, tol=1e-6, eta=1.0):
    """3着内周辺確率 p_top3 に一致する強さ s を反復比例調整(IPF)で解く。

    更新則: s_i ← s_i · (p_target_i / p_model_i)^η。毎反復で s を Σ=1 に再正規化
    (モデルはスケール不変)。top3 周辺確率のモデル値が p_top3 に一致する s を返す。

    注意: モデルの top3 周辺確率は常に Σ=3(podium が3つ)。よって p_top3 も Σ≈3
    (=3着内確率)を仮定する。複勝的中率(Σ=line=normalize_top3 の出力)ではない点に注意。
    収束しない場合(残差>tol)は stderr に警告を出すが、その時点の最良 s を返す。

    引数:
      p_top3     : dict[int,float]  馬番→目標3着内確率
      lam2, lam3 : float
      iters      : int    最大反復数
      tol        : float  収束判定(周辺確率の最大絶対誤差)
      eta        : float  IPF ステップ(1.0=標準, <1.0=減衰で安定化)
    返り値:
      dict[int,float]  馬番→強さ(Σ=1)
    """
    bans = sorted(p_top3)
    n = len(bans)
    target = np.array([p_top3[b] for b in bans], dtype=float)
    target = np.clip(target, CLIP_LO, None)
    if n < 3:
        z = target.sum() or 1.0
        return {b: float(target[i] / z) for i, b in enumerate(bans)}
    s = target / target.sum()
    err = np.inf
    converged = False
    for _ in range(int(iters)):
        P = _joint_array(s, lam2, lam3)
        model = _top3_from_array(P)
        err = float(np.max(np.abs(model - target)))
        if err < tol:
            converged = True
            break
        ratio = target / np.clip(model, CLIP_LO, None)
        s = s * (ratio ** eta)
        s = s / s.sum()
    if not converged:
        sys.stderr.write(
            "[q_omega.fit_strengths] 未収束: 最大残差=%.3e (Σtarget=%.3f, "
            "3着内周辺は Σ=3 を要求)\n" % (err, float(target.sum())))
    return {b: float(s[i]) for i, b in enumerate(bans)}


def ticket_probs(s, lam2, lam3, n_horses):
    """強さ dict s → 全券種の的中確率 dict。q_ω(joint_top3)からの集計。

    キー:
      'tansho'     {i}          単勝  P(i が1着)
      'fukusho'    {i}          複勝  P(i が line 着内)。頭数ルール(≤4頭は空)を適用
      'umaren'     {(i,j)}      馬連  P({i,j} が1-2着, 順不同)。キーはソート済タプル
      'wide'       {(i,j)}      ワイド P({i,j} が共に3着内)。ソート済タプル
      'umatan'     {(i,j)}      馬単  P(i=1着, j=2着)。順序タプル
      'sanrenpuku' {(i,j,k)}    三連複 P({i,j,k}=top3, 順不同)。ソート済タプル
      'sanrentan'  {(i,j,k)}    三連単 P(i,j,k=1-2-3着)。順序タプル

    引数:
      s          : dict[int,float]
      lam2, lam3 : float
      n_horses   : int   複勝成立頭数ルールの判定に使用
    返り値:
      dict[str, dict]
    """
    bans = sorted(s)
    n = len(bans)
    arr = np.array([s[b] for b in bans], dtype=float)
    out = {t: {} for t in
           ("tansho", "fukusho", "umaren", "wide", "umatan", "sanrenpuku", "sanrentan")}
    if n < 3:
        return out
    P = _joint_array(arr, lam2, lam3)
    A = P.sum(axis=2)            # [i,j] = P(i1着, j2着)  = 馬単
    B = P.sum(axis=1)            # [i,k] = P(i1着, k3着)
    C = P.sum(axis=0)            # [j,k] = P(j2着, k3着)
    pos1 = A.sum(axis=1)         # 各馬の1着確率
    line = fuku_line(int(n_horses))
    fmarg = _topline_from_array(P, line) if line else None
    wide = A + A.T + B + B.T + C + C.T   # [a,b] = P(a,b が共に3着内)

    for i, bi in enumerate(bans):
        out["tansho"][bi] = float(pos1[i])
        if fmarg is not None:
            out["fukusho"][bi] = float(fmarg[i])
    for a in range(n):
        for b in range(a + 1, n):
            key = (bans[a], bans[b])
            out["umaren"][key] = float(A[a, b] + A[b, a])
            out["wide"][key] = float(wide[a, b])
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            out["umatan"][(bans[i], bans[j])] = float(A[i, j])
    # 三連複 / 三連単
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                pk = (P[a, b, c] + P[a, c, b] + P[b, a, c] +
                      P[b, c, a] + P[c, a, b] + P[c, b, a])
                out["sanrenpuku"][(bans[a], bans[b], bans[c])] = float(pk)
    ii, jj, kk = np.nonzero(P > 0.0)
    for i, j, k in zip(ii.tolist(), jj.tolist(), kk.tolist()):
        out["sanrentan"][(bans[i], bans[j], bans[k])] = float(P[i, j, k])
    return out


# ==========================================================================
#  DB アクセス(cp932 生バイトの読み出し)
# ==========================================================================
def _fnum(b, pos, ln):
    """1始まりバイト位置でスライスして cp932 デコード→strip(数字フィールド)。"""
    return b[pos - 1:pos - 1 + ln].decode("cp932", "replace").strip()


def _load_races(con, date_from, date_to, min_horses=6):
    """期間内の使用可能レースを読み込む。

    各レースにつき単勝オッズ→市場勝率(=強さ)・確定1-2-3着を取り出す。
    スキップ: オッズ欠損 / 出走(単勝掲載)<min_horses頭 / 着順1-3の欠損・重複。
    返り値: (races, stats)。races は dict(rk, bans, s, n, iw, jp, ks, line) のリスト。
    """
    import jv_odds
    races = []
    stats = dict(total=0, skip_odds=0, skip_small=0, skip_chaku=0, used=0)
    rows = con.execute(
        "SELECT racekey FROM ra WHERE date>=? AND date<=?", (date_from, date_to)
    ).fetchall()
    for (rk,) in rows:
        stats["total"] += 1
        orow = con.execute("SELECT raw FROM odds WHERE racekey=?", (rk,)).fetchone()
        if not orow:
            stats["skip_odds"] += 1
            continue
        o1 = jv_odds.parse_o1(bytes(orow[0]).decode("cp932", "replace"))
        tan = {int(k): v["tan"] for k, v in o1.items() if v.get("tan")}
        if len(tan) < min_horses:
            stats["skip_small"] += 1
            continue
        chaku = {}
        for (sraw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
            sb = bytes(sraw)
            ban = _fnum(sb, 29, 2)
            ch = _fnum(sb, 335, 2)
            if ban.isdigit():
                chaku[int(ban)] = int(ch) if (ch.isdigit() and int(ch) > 0) else None
        top = {c: b for b, c in chaku.items() if c in (1, 2, 3)}
        if set(top.keys()) != {1, 2, 3}:
            stats["skip_chaku"] += 1
            continue
        w, p, s3 = top[1], top[2], top[3]
        if w not in tan or p not in tan or s3 not in tan:
            stats["skip_chaku"] += 1
            continue
        wp = market_win_probs(tan)
        bans = sorted(wp)
        if len(bans) < min_horses or w not in wp or p not in wp or s3 not in wp:
            stats["skip_small"] += 1
            continue
        idx = {b: i for i, b in enumerate(bans)}
        s_arr = np.array([wp[b] for b in bans], dtype=float)
        n = len(bans)
        races.append(dict(rk=rk, bans=bans, s=s_arr, n=n,
                          iw=idx[w], jp=idx[p], ks=idx[s3], line=fuku_line(n)))
        stats["used"] += 1
    return races, stats


# ==========================================================================
#  λ フィット(確定着順の対数尤度最大化)
# ==========================================================================
def _f1_total(races):
    """Σ_races log(s_iw/S)。1着項(λ非依存の定数)。"""
    tot = 0.0
    for r in races:
        s = r["s"]
        tot += float(np.log(s[r["iw"]] / s.sum() + _EPS))
    return tot


def _f2_total(races, lam):
    """Σ_races log(s_jp^λ / (A2 - s_iw^λ))。2着項(λ2 のみに依存)。"""
    tot = 0.0
    for r in races:
        a = r["s"] ** lam
        A2 = a.sum()
        tot += float(np.log(a[r["jp"]] / (A2 - a[r["iw"]]) + _EPS))
    return tot


def _f3_total(races, lam):
    """Σ_races log(s_ks^λ / (A3 - s_iw^λ - s_jp^λ))。3着項(λ3 のみに依存)。"""
    tot = 0.0
    for r in races:
        a = r["s"] ** lam
        A3 = a.sum()
        tot += float(np.log(a[r["ks"]] / (A3 - a[r["iw"]] - a[r["jp"]]) + _EPS))
    return tot


def _grid_default():
    return [round(0.40 + 0.05 * i, 2) for i in range(int((1.00 - 0.40) / 0.05) + 1)]


def _fit_lambdas_full(db_path, date_from, date_to, grid=None):
    """fit_lambdas の詳細版。JSON 保存用に内訳 dict を返す。

    尤度は logP(観測) = log(s_iw/S) + f2(λ2) + f3(λ3) と λ2/λ3 で分離するため、
    2着項・3着項を独立に最大化して 2次元格子の最良点を厳密に求める。
    """
    if grid is None:
        grid = _grid_default()
    con = sqlite3.connect(db_path)
    races, stats = _load_races(con, date_from, date_to)
    con.close()
    if not races:
        raise RuntimeError("使用可能レースが 0 件(期間=%s..%s)" % (date_from, date_to))

    f1 = _f1_total(races)

    # --- 粗格子(2着・3着それぞれ独立) ---
    f2_coarse = {lam: _f2_total(races, lam) for lam in grid}
    f3_coarse = {lam: _f3_total(races, lam) for lam in grid}
    best2 = max(f2_coarse, key=f2_coarse.get)
    best3 = max(f3_coarse, key=f3_coarse.get)

    # --- 近傍精査(step 0.01, (0,1] にクリップ) ---
    def _refine(coarse_dict, center, ftot):
        cands = sorted({round(min(max(center + 0.01 * d, 0.05), 1.0), 2)
                        for d in range(-5, 6)})
        vals = dict(coarse_dict)
        for lam in cands:
            if lam not in vals:
                vals[lam] = ftot(races, lam)
        b = max(cands, key=lambda x: vals[x])
        return b, vals

    lam2, f2_all = _refine(f2_coarse, best2, _f2_total)
    lam3, f3_all = _refine(f3_coarse, best3, _f3_total)

    loglik = f1 + f2_all[lam2] + f3_all[lam3]
    # 素 Harville(λ=1)比較
    f2_h = _f2_total(races, 1.0)
    f3_h = _f3_total(races, 1.0)
    loglik_harville = f1 + f2_h + f3_h
    n = len(races)

    return dict(
        lam2=lam2, lam3=lam3, loglik=loglik, n_races=n,
        avg_loglik=loglik / n,
        loglik_harville=loglik_harville,
        avg_loglik_harville=loglik_harville / n,
        avg_loglik_gain=(loglik - loglik_harville) / n,
        best_coarse=(best2, best3),
        f1_total=f1,
        grid=list(grid),
        f2_curve={str(k): v for k, v in sorted(f2_all.items())},
        f3_curve={str(k): v for k, v in sorted(f3_all.items())},
        period=[date_from, date_to],
        load_stats=stats,
    )


def fit_lambdas(db_path, date_from, date_to, grid=None):
    """DB の確定オッズ×確定着順から温度指数 λ2,λ3 をフィットする。

    市場勝率(単勝オッズのインプライド)を強さ s とし、Harville-Stern モデルで観測
    1-2-3着の対数尤度が最大となる (λ2,λ3) を粗格子(既定 0.40..1.00 step0.05)→最良
    近傍(step0.01)で求める。オッズ欠損・出走<6頭・着順欠損レースはスキップ(件数報告)。

    引数:
      db_path            : str  SQLite DB パス
      date_from, date_to : str  'YYYYMMDD'
      grid               : list[float] or None  粗格子(None で既定)
    返り値:
      (lam2, lam3, loglik, n_races)
    """
    d = _fit_lambdas_full(db_path, date_from, date_to, grid)
    return d["lam2"], d["lam3"], d["loglik"], d["n_races"]


# ==========================================================================
#  券種別較正(--validate)
# ==========================================================================
_TEMPLATES = {}


def _templates(n):
    """頭数 n の券種インデックス雛形(レース間で使い回すためキャッシュ)。"""
    if n not in _TEMPLATES:
        idx = np.arange(n)
        oi, oj = np.meshgrid(idx, idx, indexing="ij")
        m = oi != oj
        ui, uj = np.triu_indices(n, 1)
        tri = (np.array(list(itertools.combinations(range(n), 3)), dtype=int)
               if n >= 3 else np.zeros((0, 3), dtype=int))
        I, J, K = np.meshgrid(idx, idx, idx, indexing="ij")
        mm = (I != J) & (I != K) & (J != K)
        _TEMPLATES[n] = dict(
            pair_oi=oi[m], pair_oj=oj[m], ui=ui, uj=uj,
            tri=tri, ti=I[mm], tj=J[mm], tk=K[mm])
    return _TEMPLATES[n]


def _race_ticket_samples(P, r):
    """1レースの同時分布 P と着順情報 r から券種別 (p, hit) 配列を作る。

    返り値: dict[type] -> (p_array float, hit_array bool)。着順のみで実現(hit)が定まる。
    """
    n = r["n"]
    iw, jp, ks, line = r["iw"], r["jp"], r["ks"], r["line"]
    T = _templates(n)
    A = P.sum(axis=2)
    B = P.sum(axis=1)
    C = P.sum(axis=0)
    pos1 = A.sum(axis=1)
    pos2 = A.sum(axis=0)
    pos3 = C.sum(axis=0)
    wide = A + A.T + B + B.T + C + C.T
    top3set = {iw, jp, ks}
    tri_sorted = tuple(sorted((iw, jp, ks)))
    out = {}

    # 複勝(line 着内)
    if line >= 3:
        fm = pos1 + pos2 + pos3
        placed = np.zeros(n, dtype=bool)
        placed[[iw, jp, ks]] = True
    elif line == 2:
        fm = pos1 + pos2
        placed = np.zeros(n, dtype=bool)
        placed[[iw, jp]] = True
    else:
        fm = None
    if fm is not None:
        out["fukusho"] = (fm.astype(np.float64), placed)

    # 馬単(順序ペア)
    oi, oj = T["pair_oi"], T["pair_oj"]
    p_ut = A[oi, oj]
    hit_ut = (oi == iw) & (oj == jp)
    out["umatan"] = (p_ut, hit_ut)

    # 馬連(順不同ペア)
    ui, uj = T["ui"], T["uj"]
    p_ur = A[ui, uj] + A[uj, ui]
    hit_ur = ((ui == iw) & (uj == jp)) | ((ui == jp) & (uj == iw))
    out["umaren"] = (p_ur, hit_ur)

    # ワイド(順不同ペア, 共に3着内)
    p_wi = wide[ui, uj]
    inw = np.isin(ui, list(top3set))
    inw2 = np.isin(uj, list(top3set))
    hit_wi = inw & inw2
    out["wide"] = (p_wi, hit_wi)

    # 三連複(順不同3頭)
    tri = T["tri"]
    if len(tri):
        ta, tb, tc = tri[:, 0], tri[:, 1], tri[:, 2]
        p_sp = (P[ta, tb, tc] + P[ta, tc, tb] + P[tb, ta, tc] +
                P[tb, tc, ta] + P[tc, ta, tb] + P[tc, tb, ta])
        hit_sp = (ta == tri_sorted[0]) & (tb == tri_sorted[1]) & (tc == tri_sorted[2])
        out["sanrenpuku"] = (p_sp, hit_sp)

    # 三連単(順序3頭)
    ti, tj, tk = T["ti"], T["tj"], T["tk"]
    p_st = P[ti, tj, tk]
    hit_st = (ti == iw) & (tj == jp) & (tk == ks)
    out["sanrentan"] = (p_st, hit_st)
    return out


def _decile_calibration(p, hit, n_bins=10):
    """(p, hit) から等件数10分位の較正表を作る。

    返り値 dict: deciles(各ビンの count/mean_pred/mean_real/ratio), overall(全体),
    slope・intercept(ビン平均の hit~pred 回帰), mae(件数加重の|real-pred|平均)。
    """
    p = np.asarray(p, dtype=np.float64)
    hit = np.asarray(hit, dtype=np.float64)
    N = len(p)
    if N == 0:
        return dict(n=0, deciles=[], overall=None, slope=None, intercept=None, mae=None)
    order = np.argsort(p, kind="mergesort")
    p, hit = p[order], hit[order]
    bounds = [int(round(i * N / n_bins)) for i in range(n_bins + 1)]
    deciles = []
    for b in range(n_bins):
        lo, hiie = bounds[b], bounds[b + 1]
        if hiie <= lo:
            continue
        seg_p = p[lo:hiie]
        seg_h = hit[lo:hiie]
        mp = float(seg_p.mean())
        mr = float(seg_h.mean())
        deciles.append(dict(
            bin=b + 1, count=int(hiie - lo),
            mean_pred=mp, mean_real=mr,
            ratio=(mr / mp if mp > 0 else None)))
    overall = dict(count=N, mean_pred=float(p.mean()), mean_real=float(hit.mean()))
    # ビン平均の回帰(理想: slope=1, intercept=0)。閉形式の最小二乗
    # (numpy 2.5.0/Windows で np.polyfit が LAPACK 経由でクラッシュするため自前実装)
    mps = np.array([d["mean_pred"] for d in deciles], dtype=np.float64)
    mrs = np.array([d["mean_real"] for d in deciles], dtype=np.float64)
    if len(mps) >= 2 and mps.std() > 0:
        xm, ym = mps.mean(), mrs.mean()
        vx = float(((mps - xm) ** 2).sum())
        slope = float(((mps - xm) * (mrs - ym)).sum() / vx) if vx > 0 else None
        intercept = float(ym - slope * xm) if slope is not None else None
    else:
        slope, intercept = None, None
    cnts = np.array([d["count"] for d in deciles], dtype=np.float64)
    errs = np.array([abs(d["mean_real"] - d["mean_pred"]) for d in deciles], dtype=np.float64)
    mae = float((errs * cnts).sum() / cnts.sum()) if cnts.sum() > 0 else None
    return dict(n=N, deciles=deciles, overall=overall,
                slope=(float(slope) if slope is not None else None),
                intercept=(float(intercept) if intercept is not None else None),
                mae=mae)


def validate_calibration(db_path, date_from, date_to, lam2, lam3):
    """検証期間で券種別「予測確率 vs 実現率」10分位較正表を作る(λ 対 素Harville)。

    市場強さ + フィット済 λ で各券種の予測確率を、確定着順で実現(0/1)を求め、等件数
    10分位で較正を測る。λ=1(素Harville)との比較も併記。
    返り値: 保存用 dict。
    """
    con = sqlite3.connect(db_path)
    races, stats = _load_races(con, date_from, date_to)
    con.close()
    if not races:
        raise RuntimeError("使用可能レースが 0 件(期間=%s..%s)" % (date_from, date_to))

    # 券種×モデル(fitted/harville)ごとに (p, hit) を蓄積
    acc = {t: {"fitted": ([], []), "harville": ([], [])} for t in TICKET_TYPES}
    t0 = time.time()
    for r in races:
        Pf = _joint_array(r["s"], lam2, lam3)
        Ph = _joint_array(r["s"], 1.0, 1.0)
        sf = _race_ticket_samples(Pf, r)
        sh = _race_ticket_samples(Ph, r)
        for t in TICKET_TYPES:
            if t in sf:
                acc[t]["fitted"][0].append(sf[t][0].astype(np.float32))
                acc[t]["fitted"][1].append(sf[t][1])
                acc[t]["harville"][0].append(sh[t][0].astype(np.float32))
                acc[t]["harville"][1].append(sh[t][1])
    elapsed = time.time() - t0

    result = dict(
        period=[date_from, date_to], lam2=lam2, lam3=lam3,
        n_races=len(races), load_stats=stats,
        ms_per_race=1000.0 * elapsed / max(len(races), 1),
        tickets={})
    for t in TICKET_TYPES:
        pf = np.concatenate(acc[t]["fitted"][0]) if acc[t]["fitted"][0] else np.array([])
        hf = np.concatenate(acc[t]["fitted"][1]) if acc[t]["fitted"][1] else np.array([])
        ph = np.concatenate(acc[t]["harville"][0]) if acc[t]["harville"][0] else np.array([])
        hh = np.concatenate(acc[t]["harville"][1]) if acc[t]["harville"][1] else np.array([])
        cal_f = _decile_calibration(pf, hf)
        cal_h = _decile_calibration(ph, hh)
        result["tickets"][t] = dict(fitted=cal_f, harville=cal_h)
    return result


# ==========================================================================
#  ledger / 出力
# ==========================================================================
def _append_ledger(rows):
    """trial_ledger.csv に追記(ヘッダは既存に合わせる。無ければ作成)。"""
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
#  CLI
# ==========================================================================
def cmd_fit(db_path=DEFAULT_DB):
    print("=== q_omega --fit : λ フィット(選択期間 %s-%s) ===" % (FIT_FROM, FIT_TO))
    d = _fit_lambdas_full(db_path, FIT_FROM, FIT_TO)
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(FIT_JSON, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("使用レース: %d 件  (%s)" % (d["n_races"], d["load_stats"]))
    print("λ2=%.2f  λ3=%.2f  (粗格子最良 %s)" % (d["lam2"], d["lam3"], d["best_coarse"]))
    print("平均対数尤度: fit=%.5f  素Harville(λ=1)=%.5f  改善=%+.5f/レース" %
          (d["avg_loglik"], d["avg_loglik_harville"], d["avg_loglik_gain"]))
    print("-> %s" % FIT_JSON)
    today = datetime.now().strftime("%Y-%m-%d")
    sel = "%s-%s..%s-%s" % (FIT_FROM[:4], FIT_FROM[4:6], FIT_TO[:4], FIT_TO[4:6])
    _append_ledger([
        dict(date=today, script="q_omega.py", config="OPT-01 step4 q_ω Harville-Stern",
             period_select=sel, period_confirm="",
             metric="lam2", value="%.2f" % d["lam2"],
             notes="2着温度指数(市場勝率strength, 確定着順MLE, n=%d)" % d["n_races"]),
        dict(date=today, script="q_omega.py", config="OPT-01 step4 q_ω Harville-Stern",
             period_select=sel, period_confirm="",
             metric="lam3", value="%.2f" % d["lam3"],
             notes="3着温度指数"),
        dict(date=today, script="q_omega.py", config="OPT-01 step4 q_ω Harville-Stern",
             period_select=sel, period_confirm="",
             metric="avg_loglik_gain_vs_harville", value="%.5f" % d["avg_loglik_gain"],
             notes="平均対数尤度の素Harville(λ=1)比の改善/レース"),
    ])
    return d


def cmd_validate(db_path=DEFAULT_DB):
    print("=== q_omega --validate : 券種別較正(検証期間 %s-%s) ===" % (VAL_FROM, VAL_TO))
    if not os.path.exists(FIT_JSON):
        print("先に --fit を実行してください(%s が無い)" % FIT_JSON)
        return None
    with open(FIT_JSON, encoding="utf-8") as f:
        fit = json.load(f)
    lam2, lam3 = fit["lam2"], fit["lam3"]
    print("フィット済 λ2=%.2f λ3=%.2f を使用" % (lam2, lam3))
    d = validate_calibration(db_path, VAL_FROM, VAL_TO, lam2, lam3)
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(CALIB_JSON, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("使用レース: %d 件  (%.1f ms/レース)" % (d["n_races"], d["ms_per_race"]))
    print("%-11s %8s %9s %9s %9s %9s" %
          ("券種", "samples", "MAE_fit", "MAE_H", "slope_fit", "slope_H"))
    ledrows = []
    today = datetime.now().strftime("%Y-%m-%d")
    conf = "%s-%s..%s-%s-%s" % (VAL_FROM[:4], VAL_FROM[4:6], VAL_TO[:4], VAL_TO[4:6], VAL_TO[6:8])
    for t in TICKET_TYPES:
        cf = d["tickets"][t]["fitted"]
        ch = d["tickets"][t]["harville"]
        print("%-11s %8d %9.5f %9.5f %9s %9s" %
              (t, cf["n"], cf["mae"], ch["mae"],
               ("%.3f" % cf["slope"] if cf["slope"] is not None else "-"),
               ("%.3f" % ch["slope"] if ch["slope"] is not None else "-")))
        ledrows.append(dict(
            date=today, script="q_omega.py", config="OPT-01 step4 q_ω 較正検証",
            period_select="", period_confirm=conf,
            metric="calibMAE_%s" % t, value="%.5f" % cf["mae"],
            notes="fit(λ2=%.2f,λ3=%.2f) vs 素Harville MAE=%.5f, n=%d" %
                  (lam2, lam3, ch["mae"], cf["n"])))
    _append_ledger(ledrows)
    print("-> %s" % CALIB_JSON)
    return d


# ==========================================================================
#  自己テスト(COM 不要・どの環境でも可)
# ==========================================================================
def _selftest():
    ok = True
    rng = np.random.default_rng(0)
    for n in (5, 8, 12, 16):
        s = {i + 1: float(rng.uniform(0.3, 3.0)) for i in range(n)}
        for (l2, l3) in ((1.0, 1.0), (0.8, 0.6), (0.5, 0.4)):
            P = _joint_array(np.array([s[b] for b in sorted(s)]), l2, l3)
            tot = float(P.sum())
            if abs(tot - 1.0) > 1e-9:
                ok = False
                print("  同時分布総和≠1: n=%d λ=%.1f/%.1f 総和=%.10f" % (n, l2, l3, tot))
            tp = ticket_probs(s, l2, l3, n)
            st = sum(tp["tansho"].values())
            sr = sum(tp["umaren"].values())
            stt = sum(tp["sanrentan"].values())
            for nm, val in (("Σtansho", st), ("Σumaren", sr), ("Σsanrentan", stt)):
                if abs(val - 1.0) > 1e-8:
                    ok = False
                    print("  %s≠1: n=%d λ=%.1f/%.1f =%.10f" % (nm, n, l2, l3, val))
            # top3 周辺の総和=3 / ticket 経由と一致
            t3 = top3_prob_from_strengths(s, l2, l3)
            if abs(sum(t3.values()) - 3.0) > 1e-8:
                ok = False
                print("  Σtop3≠3: n=%d =%.10f" % (n, sum(t3.values())))
            # wide[a,b] <= min(top3[a],top3[b]) の整合(確率の単調性)
    # fit_strengths 復元テスト(Σ=3 の目標)
    s0 = {i + 1: float(rng.uniform(0.3, 3.0)) for i in range(10)}
    tgt = top3_prob_from_strengths(s0, 0.7, 0.5)
    sfit = fit_strengths(tgt, 0.7, 0.5, iters=300, tol=1e-9)
    rec = top3_prob_from_strengths(sfit, 0.7, 0.5)
    err = max(abs(rec[b] - tgt[b]) for b in tgt)
    if err > 1e-4:
        ok = False
        print("  fit_strengths 復元誤差=%.3e" % err)
    # normalize_top3 の頭数ルール
    p = {1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5, 5: 0.4}
    assert abs(sum(normalize_top3(p, 16).values()) - 3.0) < 1e-9
    assert abs(sum(normalize_top3(p, 6).values()) - 2.0) < 1e-9
    assert abs(sum(normalize_top3(p, 4).values()) - sum(min(max(v, CLIP_LO), CLIP_HI) for v in p.values())) < 1e-9
    # market_win_probs(Σ=1, 取消除外)
    mw = market_win_probs({1: 2.0, 2: 4.0, 3: 0, 4: None})
    assert abs(sum(mw.values()) - 1.0) < 1e-12 and 3 not in mw and 4 not in mw
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    if args[0] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    if args[0] == "--fit":
        cmd_fit()
        return
    if args[0] == "--validate":
        cmd_validate()
        return
    print(__doc__)


if __name__ == "__main__":
    main()
