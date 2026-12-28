# -*- coding: utf-8 -*-
"""ticket_optimizer.py — 券種横断ポートフォリオ最適化器(OPT-01 step6)

理論(監査 AUDIT_FINDINGS_20260702.md §5.2 OPT-01 unified_framework / practical):
  全券種は ω=(1着,2着,3着) の同時分布 q_ω の関数。単一の q_ω から全チケットを一貫
  価格付けし、1つの凹計画

      max_x  Σ_ω q_ω · log( 1 − Σ_t x_t + Σ_t x_t·R(t,ω) )

  を解く。x_t は資金比(bankroll に対する割合)、R(t,ω) はチケット t が状態 ω で
  的中したときの実効オッズ(ヘアカット後)、外れなら 0。同一レース内のチケット間相関
  (複勝+三連複の同時的中など)は q_ω 経由で自動的に正しく扱われる。

  q_ω の構成は q_omega.py(Harville-Stern 型、温度指数 λ2,λ3<1 で 2-3着を校正)に委譲。
  本モジュールは step6「統一分数Kelly(1/4・キャップ・購入時オッズ+ヘアカット・
  100円整数・プールインパクト)」の実装であり、賭け行動(gate・銘柄選択・配分ロジック)の
  既定値は事前固定・スイープ禁止(trial_ledger に記帳される前提)。

パイプライン(optimize_race):
  1. normalize_top3(p_himo)              紐AIの3着内率を頭数ルールで正規化
  2. fit_strengths(λはq_omega_fit.json)  Harville-Stern 強さ s に逆算
  3. ticket_probs / joint_top3           全券種の的中確率と ω 同時分布
  4. 候補列挙(top_k頭の単勝/複勝 + ペア(馬連/ワイド/馬単) + 3頭(三連複/三連単);
     ★オッズが渡された券種のみ=全券種ライブEVの受け口。単複だけでも動く)
  5. EV = p × ヘアカット後オッズ を計算し EV<ev_min を除外
  6. 分数Kelly最適化(R行列を numpy 構築 → 射影勾配で連続解)→ kelly_frac 倍
  7. race_budget_cap / cap_per_ticket でクリップ → 100円単位へ貪欲丸め
  8. max_tickets 超過なら期待log寄与の小さい順に削除

見送り(skip)を正常系として返す: 全馬オッズ欠損 / 候補ゼロ / EV>=1 が1点も無い場合。
効率市場ではこれが多数派になるのが正しい挙動。

依存: 標準ライブラリ + numpy + q_omega(import 時に COM は呼ばれない)。
CLI: python ticket_optimizer.py --demo  合成9頭レースのセルフテスト(PASS/FAIL)。
"""
import os
import sys
import json
import itertools

import numpy as np

# 同一ディレクトリの q_omega を確実に import できるよう自身のパスを通す
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import q_omega  # noqa: E402  (COM 非依存: jv_odds は _load_races 内でのみ import される)


# ==========================================================================
#  既定 cfg(★事前固定・スイープ禁止。監査 §5.2 practical / step6 に準拠)
# ==========================================================================
DEFAULT_CFG = {
    "kelly_frac": 0.25,          # 分数Kelly(1/4)で推定誤差に頑健化
    "ev_min": 1.0,               # EV<1 は自動的に張らない
    "top_k": 7,                  # 候補馬 = p_himo 上位 top_k 頭
    "max_tickets": 12,           # IPAT の1レース点数上限
    # ★購入提案から除外する券種(可逆・設定による除外)。三連単(sanrentan)は使わないため既定除外。
    #   候補列挙(_enumerate_candidates)で excluded_kinds の券種はスキップされ、買い目・R行列に
    #   一切載らない。研究/清算側(jv_card.parse_hr_sanrentan・jv_odds_exotic.parse_o6 等)は不変。
    #   再有効化: cfg={'excluded_kinds': set()} を渡すか、この既定を set() に戻す(1行)。
    "excluded_kinds": {"sanrentan"},
    "cap_per_ticket": 10000,     # 1点あたり上限(円)
    "race_budget_frac": 0.05,    # 1レース総賭け金上限 = bankroll × これ
    "unit": 100,                 # 100円単位
    # ヘアカット(プールインパクト・購入時→確定オッズ乖離の保守的事前設定)
    #   単一馬券は倍率(fukusho のみ 'lo'=(lo,hi) の下限を使用)。組合せ券種は takeout が高く
    #   プールインパクトも大きいので保守寄り(三連単は最保守)。既存3券種の値は不変(挙動維持)。
    "haircut": {"tansho": 0.95, "fukusho": "lo", "sanrenpuku": 0.90,
                "umaren": 0.90, "wide": 0.90, "umatan": 0.90, "sanrentan": 0.85},
    "fit_json": q_omega.FIT_JSON,  # λ2,λ3 の読み出し元
    # 最適化ソルバのハイパラ(数値安定用。賭け行動には無関係)
    "opt_max_iter": 400,
    "opt_tol": 1e-10,
}

_WMIN = 1e-9   # 資産 W(ω) の下限(log の暴走防止)


# ==========================================================================
#  λ の読み出し
# ==========================================================================
def load_lambdas(fit_json=None):
    """results/q_omega_fit.json から (lam2, lam3) を読む。無ければ素Harville(1,1)。

    引数:
      fit_json : str or None  JSON パス(None で DEFAULT_CFG の既定)
    返り値:
      (lam2:float, lam3:float, source:str)  source は 'fit_json' か 'harville_fallback'
    """
    path = fit_json or DEFAULT_CFG["fit_json"]
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["lam2"]), float(d["lam3"]), "fit_json"
    except (OSError, KeyError, ValueError):
        sys.stderr.write(
            "[ticket_optimizer] λフィット %s を読めず 素Harville(1,1) に退避\n" % path)
        return 1.0, 1.0, "harville_fallback"


# ==========================================================================
#  単体最適化のための数値ユーティリティ
#  ★行列/ベクトル積は BLAS の .dot を使わず ufunc reduce で計算する。
#    numpy 2.5 / Windows では大きな状態数 S(18頭で S=4896)に対する BLAS の
#    dot/gemv がネイティブ例外(0xc06d007f, プロセス exit127)で落ちる実測がある
#    (18頭レースで確認)。結果は .dot と数値同一で、賭け行動は不変。
# ==========================================================================
def _mv(M, x):
    """行列ベクトル積 M(S,T)·x(T) → (S,)。BLAS 非経由(ufunc reduce)。"""
    return np.multiply(M, x).sum(axis=1)


def _mtv(M, u):
    """転置積 M^T(T,S)·u(S) → (T,)。BLAS 非経由。"""
    return np.multiply(M, u[:, None]).sum(axis=0)


def _vdot(a, b):
    """内積 Σ a·b。BLAS 非経由。"""
    return float(np.multiply(a, b).sum())


def _project_simplex(v, z=1.0):
    """v を単体 {x>=0, Σx=z} に射影(Duchi et al. 2008)。np.sort のみ使用。"""
    n = len(v)
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = (u - css / ind) > 0
    if not np.any(cond):
        return np.maximum(v, 0.0)
    rho = ind[cond][-1]
    theta = css[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def _project_capped_simplex(v):
    """v を {x>=0, Σx<=1} に射影(未投資=キャッシュを許す資金制約)。"""
    w = np.maximum(v, 0.0)
    if w.sum() <= 1.0:
        return w
    return _project_simplex(v, 1.0)


def _expected_log(M, q, x):
    """期待log成長率 Σ_ω q_ω·log(1 + (M x)_ω)。W<=0 なら -inf。"""
    w = 1.0 + _mv(M, x)
    if np.any(w <= _WMIN):
        return -np.inf
    return _vdot(q, np.log(w))


def _kelly_fractions(R, q, max_iter=400, tol=1e-10):
    """フルKelly連続解を射影勾配上昇で解く。

    max_x Σ_ω q_ω·log(1 + Σ_t (R[ω,t]-1)·x_t),  x>=0, Σx<=1(凹計画)。
    LAPACK を使わず matmul と単体射影のみで解く(numpy2.5/Win の np.polyfit 障害回避)。

    引数:
      R : ndarray (n_states, n_tickets)  的中時=ヘアカット後オッズ / 外れ=0
      q : ndarray (n_states,)            状態確率(Σ=1)
    返り値:
      (x:ndarray (n_tickets,), f:float)  資金比の連続解と到達期待log
    """
    M = R - 1.0
    T = R.shape[1]
    x = np.zeros(T, dtype=float)
    fx = 0.0                      # f(0)=log(1)=0
    step = 1.0
    for _ in range(int(max_iter)):
        w = np.maximum(1.0 + _mv(M, x), _WMIN)
        g = _mtv(M, q / w)        # 勾配
        # 射影付きバックトラッキング直線探索
        s = max(step, 1e-8)
        accepted = None
        for _bt in range(60):
            xt = _project_capped_simplex(x + s * g)
            ft = _expected_log(M, q, xt)
            if ft > fx + 1e-14:
                accepted = (xt, ft, s)
                break
            s *= 0.5
        if accepted is None:
            break                 # これ以上改善できない(停留点)
        xt, ft, s = accepted
        gain = ft - fx
        x, fx = xt, ft
        step = min(s * 2.0, 1e8)
        if gain < tol:
            break
    return x, fx


# ==========================================================================
#  100円単位・上限・点数制約(貪欲丸め)
# ==========================================================================
def _greedy_round(cont_stakes, R, q, bankroll, unit, cap_per_ticket,
                  race_budget_cap, allowed=None):
    """連続の賭け金(円)を、期待logを最大化する 100円単位の整数配分に丸める。

    floor から出発し、勾配で最有望なチケットへ +unit を試し、実際に期待logが増える
    向き(F-20: 丸めで傾斜が消えない)にのみ加算。cap_per_ticket / race_budget_cap /
    allowed(点数制約で生き残った列)を厳守。concave のため加算は自然に停止する。

    返り値: 丸め済み賭け金 ndarray(円)。
    """
    M = R - 1.0
    T = len(cont_stakes)
    eff_cap = (int(cap_per_ticket) // unit) * unit
    if allowed is None:
        allowed = np.ones(T, dtype=bool)
    else:
        allowed = np.asarray(allowed, dtype=bool)

    stk = (np.floor(cont_stakes / unit) * unit).astype(float)
    stk = np.minimum(stk, eff_cap)
    stk[~allowed] = 0.0

    while True:
        x = stk / bankroll
        w = np.maximum(1.0 + _mv(M, x), _WMIN)
        g = _mtv(M, q / w)               # ∂f/∂x_t(丸め方向の一次評価に使う)
        base = _expected_log(M, q, x)
        total = stk.sum()
        order = np.argsort(-g)
        added = False
        for t in order:
            if not allowed[t] or g[t] <= 0:
                continue
            if stk[t] + unit > eff_cap + 1e-6:
                continue
            if total + unit > race_budget_cap + 1e-6:
                continue
            stk[t] += unit
            gain = _expected_log(M, q, stk / bankroll) - base
            if gain > 1e-15:
                added = True
                break               # この +unit を採用して再評価へ
            stk[t] -= unit          # 期待log が増えないので巻き戻し
        if not added:
            break
    stk[~allowed] = 0.0
    return stk


# ==========================================================================
#  候補列挙
# ==========================================================================
def _pos_float(o):
    """正の float に変換(不可/非正は None)。組合せ券種オッズの検証に使う。"""
    try:
        o = float(o)
    except (TypeError, ValueError):
        return None
    return o if o > 0 else None


def _fukusho_odds(val, haircut):
    """複勝オッズ (lo,hi) からヘアカット後の実効オッズを返す(既定は下限 lo)。"""
    if isinstance(val, (tuple, list)):
        lo = val[0]
    else:
        lo = val
    try:
        lo = float(lo)
    except (TypeError, ValueError):
        return None
    if lo <= 0:
        return None
    if haircut == "lo":
        return lo
    try:
        return lo * float(haircut)     # 数値なら下限×倍率(より保守)
    except (TypeError, ValueError):
        return lo


def _enumerate_candidates(cand_horses, tp, odds, n_horses, cfg):
    """候補チケットを列挙し (type, buy, p, odds_raw, odds_hc, ev) の dict リストを返す。

    オッズが渡された券種のみ。単勝/複勝は cand_horses、三連複は cand_horses から3頭組。
    """
    hc = cfg["haircut"]
    ev_min = cfg["ev_min"]
    # 設定による券種除外(可逆)。excluded の券種はどの経路でも候補にしない(既定=三連単)。
    #   各券種オッズ dict を空に潰すことで、以降の列挙ループが自然に1点も生成しない
    #   (=候補・EV・R行列に一切載らない)。研究/清算側は odds を触らないので不変。
    excluded = set(cfg.get("excluded_kinds") or ())
    if excluded:
        odds = {k: v for k, v in (odds or {}).items() if k not in excluded}
    cands = []

    # --- 単勝 ---
    o_tan = odds.get("tansho") or {}
    for i in cand_horses:
        o = o_tan.get(i)
        try:
            o = float(o)
        except (TypeError, ValueError):
            continue
        if o <= 0:
            continue
        ohc = o * float(hc.get("tansho", 1.0))
        p = float(tp.get("tansho", {}).get(i, 0.0))
        cands.append(dict(type="tansho", buy=(i,), p=p,
                          odds_raw=o, odds_hc=ohc, ev=p * ohc))

    # --- 複勝(頭数ルールで対象外(≤4頭)なら tp['fukusho'] は空)---
    o_fuku = odds.get("fukusho") or {}
    fmap = tp.get("fukusho", {})
    for i in cand_horses:
        if i not in o_fuku or i not in fmap:
            continue
        ohc = _fukusho_odds(o_fuku[i], hc.get("fukusho", "lo"))
        if ohc is None:
            continue
        p = float(fmap[i])
        cands.append(dict(type="fukusho", buy=(i,), p=p,
                          odds_raw=(o_fuku[i]), odds_hc=ohc, ev=p * ohc))

    # --- 三連複(top_k から3頭組)---
    o_san = odds.get("sanrenpuku") or {}
    smap = tp.get("sanrenpuku", {})
    if o_san:
        for combo in itertools.combinations(sorted(cand_horses), 3):
            key = tuple(sorted(combo))
            if key not in o_san:
                continue
            o = _pos_float(o_san[key])
            if o is None:
                continue
            ohc = o * float(hc.get("sanrenpuku", 1.0))
            p = float(smap.get(key, 0.0))
            cands.append(dict(type="sanrenpuku", buy=key, p=p,
                              odds_raw=o, odds_hc=ohc, ev=p * ohc))

    # --- 馬連 / ワイド(順不同ペア)---  ※オッズが渡された券種のみ(全券種ライブEVの受け口)
    for typ in ("umaren", "wide"):
        o_pair = odds.get(typ) or {}
        pmap = tp.get(typ, {})
        if not o_pair:
            continue
        for combo in itertools.combinations(sorted(cand_horses), 2):
            key = tuple(sorted(combo))
            if key not in o_pair:
                continue
            o = _pos_float(o_pair[key])
            if o is None:
                continue
            ohc = o * float(hc.get(typ, 1.0))
            p = float(pmap.get(key, 0.0))
            cands.append(dict(type=typ, buy=key, p=p,
                              odds_raw=o, odds_hc=ohc, ev=p * ohc))

    # --- 馬単(順序ペア)---
    o_ut = odds.get("umatan") or {}
    utmap = tp.get("umatan", {})
    if o_ut:
        for key in itertools.permutations(sorted(cand_horses), 2):
            if key not in o_ut:
                continue
            o = _pos_float(o_ut[key])
            if o is None:
                continue
            ohc = o * float(hc.get("umatan", 1.0))
            p = float(utmap.get(key, 0.0))
            cands.append(dict(type="umatan", buy=key, p=p,
                              odds_raw=o, odds_hc=ohc, ev=p * ohc))

    # --- 三連単(順序3頭)---
    o_st = odds.get("sanrentan") or {}
    stmap = tp.get("sanrentan", {})
    if o_st:
        for key in itertools.permutations(sorted(cand_horses), 3):
            if key not in o_st:
                continue
            o = _pos_float(o_st[key])
            if o is None:
                continue
            ohc = o * float(hc.get("sanrentan", 1.0))
            p = float(stmap.get(key, 0.0))
            cands.append(dict(type="sanrentan", buy=key, p=p,
                              odds_raw=o, odds_hc=ohc, ev=p * ohc))

    n_pre = len(cands)
    kept = [c for c in cands if c["ev"] >= ev_min]
    return cands, kept, n_pre, len(kept)


# ==========================================================================
#  R 行列(候補 × ω)の構築
# ==========================================================================
def _build_R(kept, joint, n_horses):
    """的中利得行列 R[ω,t] を作る。的中時=ヘアカット後オッズ / 外れ=0。

    引数:
      kept  : list[dict]  EV通過後の候補(odds_hc を持つ)
      joint : dict[(a,b,c), q]  q_omega.joint_top3 の出力(ω=着順)
    返り値:
      (R:ndarray(S,T), q:ndarray(S,))
    """
    states = list(joint.keys())
    S = len(states)
    T = len(kept)
    q = np.array([joint[s] for s in states], dtype=float)
    A = np.array([s[0] for s in states])
    B = np.array([s[1] for s in states])
    C = np.array([s[2] for s in states])
    tri_sorted = np.sort(np.stack([A, B, C], axis=1), axis=1)  # (S,3)
    line = q_omega.fuku_line(int(n_horses))
    R = np.zeros((S, T), dtype=float)
    for t, c in enumerate(kept):
        typ = c["type"]
        if typ == "tansho":
            i = c["buy"][0]
            mask = (A == i)
        elif typ == "fukusho":
            i = c["buy"][0]
            if line >= 3:
                mask = (A == i) | (B == i) | (C == i)
            else:                     # line==2(5-7頭)
                mask = (A == i) | (B == i)
        elif typ == "umaren":         # {i,j} が1-2着(順不同)
            i, j = c["buy"]
            mask = ((A == i) & (B == j)) | ((A == j) & (B == i))
        elif typ == "umatan":         # i=1着, j=2着(順序)
            i, j = c["buy"]
            mask = (A == i) & (B == j)
        elif typ == "wide":           # i,j が共に3着内(順不同)
            i, j = c["buy"]
            in_i = (A == i) | (B == i) | (C == i)
            in_j = (A == j) | (B == j) | (C == j)
            mask = in_i & in_j
        elif typ == "sanrentan":      # i-j-k=1-2-3着(順序)
            i, j, k = c["buy"]
            mask = (A == i) & (B == j) & (C == k)
        else:                         # sanrenpuku {i,j,k}=top3(順不同, buy はソート済)
            i, j, k = c["buy"]
            mask = ((tri_sorted[:, 0] == i) &
                    (tri_sorted[:, 1] == j) &
                    (tri_sorted[:, 2] == k))
        R[mask, t] = c["odds_hc"]
    return R, q


# ==========================================================================
#  メインAPI
# ==========================================================================
def optimize_race(preds, odds, bankroll, cfg=None, s_override=None):
    """1レースの券種横断ポートフォリオを分数Kelly+制約で最適化する(OPT-01 step6)。

    引数:
      preds : dict[int, dict]
          {馬番: {'p_himo': float(3着内率), 'p_axis': float, ...}}。強さは p_himo から逆算。
      odds : dict
          全賭式に対応:
            {'tansho': {i:o}, 'fukusho': {i:(lo,hi)},
             'umaren': {(i,j):o}, 'wide': {(i,j):o},           # 順不同ペア(ソート済キー)
             'umatan': {(i,j):o},                              # 順序ペア(i=1着,j=2着)
             'sanrenpuku': {(i,j,k):o},                        # 順不同3頭(ソート済キー)
             'sanrentan': {(i,j,k):o}}                         # 順序3頭(i-j-k=1-2-3着)
          キー規約は q_omega.ticket_probs に一致。無い券種キーは省略可(=候補にならない)。
          渡された券種のみ候補になる。オッズ0/欠損の銘柄は除外(=フォールバックは単複のみでも動く)。
      bankroll : float   総資金(円)。賭け金・上限の基準。
      cfg : dict or None  DEFAULT_CFG を上書き(既定は事前固定・スイープ禁止)。
                          'lam2','lam3' を与えれば fit_json より優先。
      s_override : dict or None  ★追加オプション(既定 None=挙動不変)。
          {馬番: 強さ} を渡すと normalize_top3→fit_strengths を省略し、この強さで
          q_ω を構成する。prob_blend.py(市場ブレンド校正)から注入する用途。
          本番賭け行動(keiba_ai.py)はこの引数を渡さないので既定挙動は完全不変。

    返り値:
      (tickets, diag)
        tickets : list[dict]  実発注する馬券。各要素:
            {'type': 'tansho'|'fukusho'|'sanrenpuku',
             'buy': tuple(馬番),  'stake': int(円, 100円単位),
             'ev': float(ヘアカット後EV),  'p': float(モデル的中確率),
             'odds_used': float(ヘアカット後オッズ)}
          stake 降順。見送り時は空リスト。
        diag : dict  診断:
            {'decision': 'bet'|'skip', 'reason': str, 'n_horses': int,
             'lam2','lam3','lam_source',
             'n_candidates_pre_ev','n_candidates_post_ev',
             'candidates'(EVフィルタ前の全候補 list[dict(type,buy,p,odds_raw,odds_hc,ev)]=
                          GUI全候補表用・表示専用), 'ev_min'(EV採用閾値),
             'ev_max', 'sum_x'(実投資の資金比), 'total_stake'(円),
             'expected_log_growth'(最終賭け金での期待log成長率),
             'race_budget_cap','cap_per_ticket','warnings': list[str]}
    """
    c = dict(DEFAULT_CFG)
    if cfg:
        # haircut は入れ子なのでマージ
        c.update({k: v for k, v in cfg.items() if k != "haircut"})
        if "haircut" in cfg:
            c["haircut"] = dict(DEFAULT_CFG["haircut"])
            c["haircut"].update(cfg["haircut"])
    odds = odds or {}
    warnings = []

    unit = int(c["unit"])
    cap_per_ticket = float(c["cap_per_ticket"])
    race_budget_cap = float(bankroll) * float(c["race_budget_frac"])

    # λ の解決
    if "lam2" in c and "lam3" in c:
        lam2, lam3, lam_src = float(c["lam2"]), float(c["lam3"]), "cfg"
    else:
        lam2, lam3, lam_src = load_lambdas(c.get("fit_json"))
        if lam_src == "harville_fallback":
            warnings.append("λフィット未取得: 素Harville(1,1)で近似(較正劣化に注意)")

    diag = dict(decision="skip", reason="", n_horses=len(preds),
                lam2=lam2, lam3=lam3, lam_source=lam_src,
                n_candidates_pre_ev=0, n_candidates_post_ev=0,
                ev_max=None, sum_x=0.0, total_stake=0,
                expected_log_growth=0.0,
                race_budget_cap=race_budget_cap,
                cap_per_ticket=cap_per_ticket, warnings=warnings,
                candidates=[], ev_min=float(c["ev_min"]))

    # --- 前提チェック ---
    n_horses = len(preds)
    if n_horses < 3:
        diag["reason"] = "few_horses(<3)"
        return [], diag
    if not any(odds.get(k) for k in ("tansho", "fukusho", "sanrenpuku")):
        diag["reason"] = "no_odds"      # 全馬オッズ欠損(効率市場の正常系)
        return [], diag
    if float(bankroll) <= 0:
        diag["reason"] = "no_bankroll"
        return [], diag

    # --- 1-3: 強さ→券種確率→同時分布 ---
    p_himo = {int(i): float(v.get("p_himo", 0.0)) for i, v in preds.items()}
    if n_horses < 8:
        warnings.append(
            "n_horses=%d<8: 複勝ラインが3着内でない(正規化基準差はスケール不変で"
            "s に影響しないが、複勝候補は line 着内で評価)" % n_horses)
    if s_override is not None:
        # 市場ブレンド済み強さの外部注入。normalize_top3→fit_strengths を省略。
        s = {int(k): float(v) for k, v in s_override.items()
             if int(k) in p_himo and float(v) > 0}
        if len(s) < 3:
            diag["reason"] = "s_override_too_small(<3)"
            return [], diag
        diag["strength_source"] = "override(blend)"
    else:
        p_top3 = q_omega.normalize_top3(p_himo, n_horses)
        s = q_omega.fit_strengths(p_top3, lam2, lam3)
        diag["strength_source"] = "fit_strengths(p_himo)"
    tp = q_omega.ticket_probs(s, lam2, lam3, n_horses)
    joint = q_omega.joint_top3(s, lam2, lam3)
    if not joint:
        diag["reason"] = "no_joint_states"
        return [], diag

    # --- 4-5: 候補列挙 + EV フィルタ ---
    top_k = int(c["top_k"])
    cand_horses = [i for i, _ in sorted(
        p_himo.items(), key=lambda kv: kv[1], reverse=True)][:top_k]
    _all, kept, n_pre, n_post = _enumerate_candidates(
        cand_horses, tp, odds, n_horses, c)
    diag["n_candidates_pre_ev"] = n_pre
    diag["n_candidates_post_ev"] = n_post
    diag["ev_max"] = max((cc["ev"] for cc in _all), default=None)
    # 全候補(EVフィルタ前)を診断に載せる=GUIの「全候補チケット表」用(買わない候補も可視化)。
    #   賭け行動には無関与(表示専用)。stake は後段で購入分に注入される。
    diag["candidates"] = [dict(type=cc["type"], buy=tuple(int(b) for b in cc["buy"]),
                               p=float(cc["p"]), odds_raw=cc.get("odds_raw"),
                               odds_hc=float(cc["odds_hc"]), ev=float(cc["ev"]))
                          for cc in _all]
    if n_pre == 0:
        diag["reason"] = "no_candidates(オッズ提供券種に候補なし)"
        return [], diag
    if n_post == 0:
        diag["reason"] = "no_positive_ev(EV>=%.2f が1点も無い)" % c["ev_min"]
        return [], diag
    if n_post > 50:                     # 設計上限(候補<=50, ω<=4896)
        kept = sorted(kept, key=lambda x: x["ev"], reverse=True)[:50]
        n_post = 50
        warnings.append("候補>50 を EV 上位50点に丸め込み")

    # --- 6: R 行列構築 → 分数Kelly連続解 ---
    R, q = _build_R(kept, joint, n_horses)
    x_full, f_full = _kelly_fractions(
        R, q, max_iter=c["opt_max_iter"], tol=c["opt_tol"])
    x_frac = x_full * float(c["kelly_frac"])       # 分数Kelly(1/4)

    # --- 7: 連続賭け金 → キャップ → 予算 → 100円丸め ---
    cont = x_frac * float(bankroll)
    cont = np.minimum(cont, cap_per_ticket)         # 1点キャップ
    tot = cont.sum()
    if tot > race_budget_cap and tot > 0:
        cont = cont * (race_budget_cap / tot)       # レース予算に比例縮小
    stakes = _greedy_round(cont, R, q, float(bankroll), unit,
                           cap_per_ticket, race_budget_cap)

    # --- 8: max_tickets 超過なら期待log寄与の小さい順に削除して再配分 ---
    max_tickets = int(c["max_tickets"])
    allowed = stakes > 0
    if int(allowed.sum()) > max_tickets:
        warnings.append("点数 %d > max_tickets=%d を期待log寄与で削減" %
                        (int(allowed.sum()), max_tickets))
        M = R - 1.0
        while int(allowed.sum()) > max_tickets:
            base = _expected_log(M, q, stakes / bankroll)
            worst_t, worst_contrib = -1, np.inf
            for t in np.where(allowed)[0]:
                tmp = stakes.copy()
                tmp[t] = 0.0
                contrib = base - _expected_log(M, q, tmp / bankroll)
                if contrib < worst_contrib:
                    worst_contrib, worst_t = contrib, t
            allowed[worst_t] = False
            stakes[worst_t] = 0.0
        # 解放された予算を生き残りへ再配分
        stakes = _greedy_round(cont, R, q, float(bankroll), unit,
                               cap_per_ticket, race_budget_cap, allowed=allowed)

    # --- 出力整形 ---
    tickets = []
    for t, cc in enumerate(kept):
        st = int(round(stakes[t] / unit) * unit)
        if st <= 0:
            continue
        tickets.append(dict(type=cc["type"], buy=cc["buy"], stake=st,
                            ev=round(cc["ev"], 6), p=round(cc["p"], 6),
                            odds_used=round(cc["odds_hc"], 4)))
    tickets.sort(key=lambda d: d["stake"], reverse=True)

    total_stake = int(sum(t["stake"] for t in tickets))
    x_final = stakes / float(bankroll)
    diag["sum_x"] = float(x_final.sum())
    diag["total_stake"] = total_stake
    diag["expected_log_growth"] = _expected_log(R - 1.0, q, x_final)
    if tickets:
        diag["decision"] = "bet"
        diag["reason"] = "ok(%d点)" % len(tickets)
    else:
        diag["decision"] = "skip"
        diag["reason"] = "kelly_zero(連続解が全て丸めで0)"
    return tickets, diag


# ==========================================================================
#  意見モード(設計書§3: 人間の宣言3着内率 → 最適買い目)
# ==========================================================================
def _blend_place_probs(base_podium, opinions, warnings):
    """市場(or モデル)の3着内率ベースラインに人間の宣言を上書きする。

    宣言馬(opinions[馬番])は宣言値に固定し、非宣言馬を比例調整して元のΣ(=頭数枠。
    3着内周辺は Σ=3)を保存する。これにより「あなたが動かした馬だけ」が信念に反映され、
    残りは市場の相対序列を保ったまま辻褄合わせされる(設計書§3の"不一致だけ入力")。

    引数:
      base_podium : dict[int,float]  各馬の3着内率(Σ≈3。市場 or モデル由来)
      opinions    : dict[int,float]  馬番→宣言3着内率(0..1)。消し=0.0
      warnings    : list             追記用の警告リスト
    返り値:
      dict[int,float]  宣言反映後の3着内率(各値 (CLIP_LO,CLIP_HI) にクリップ)
    """
    horses = list(base_podium.keys())
    target = float(sum(base_podium.values()))            # 保存すべき頭数枠(≈3)
    declared = {}
    for b, v in (opinions or {}).items():
        bi = int(b)
        if bi not in base_podium:
            warnings.append("意見の馬番 %s は出走/オッズに無く無視" % b)
            continue
        declared[bi] = float(min(max(float(v), 0.0), q_omega.CLIP_HI))
    non_decl = [b for b in horses if b not in declared]
    sum_decl = sum(declared.values())
    remaining = target - sum_decl
    base_non = sum(base_podium[b] for b in non_decl)
    if sum_decl >= target and non_decl:
        warnings.append("宣言3着内率の合計 %.2f が頭数枠 %.2f 以上 → 非宣言馬は最小化" %
                        (sum_decl, target))
    out = {}
    for b in horses:
        if b in declared:
            out[b] = declared[b]
        elif base_non > 1e-12 and remaining > 0:
            out[b] = base_podium[b] * (remaining / base_non)   # 比例調整でΣ保存
        else:
            out[b] = q_omega.CLIP_LO
    return {b: float(min(max(v, q_omega.CLIP_LO), q_omega.CLIP_HI)) for b, v in out.items()}


def _prob_reference(s, lam2, lam3, n_horses, top=8):
    """強さ s → wide/umaren/sanrenpuku の的中確率 上位(参考表示用)。

    ライブでは三連複等のオッズが無く EV 計算できないため、確率のみを diag に載せる。
    返り値: dict[str, list[(buy_tuple, prob)]](各券種 上位 top 件)。
    """
    try:
        tp = q_omega.ticket_probs(s, lam2, lam3, int(n_horses))
    except Exception as e:            # 数値/入力エラーでもボードを落とさない
        return {"error": str(e)}
    ref = {}
    for t in ("wide", "umaren", "sanrenpuku"):
        items = sorted(tp.get(t, {}).items(), key=lambda kv: kv[1], reverse=True)[:int(top)]
        ref[t] = [(k, round(float(v), 6)) for k, v in items]
    return ref


def opinion_optimize(preds, odds, opinions, bankroll, cfg=None):
    """人間の宣言3着内率を市場に上書きし、その信念下の最適買い目を返す(設計書§3 意見モード)。

    手順(設計書§3「不一致の定量化」):
      1. 市場strength = q_omega.market_win_probs(単勝オッズ) → q_ω → 各馬の市場3着内率
         market_p_map(記録用=意見のベースライン)。
      2. opinions(馬番→宣言3着内率, 消し=0.0)で該当馬を置換し、非宣言馬を比例調整して
         頭数枠(ΣP(3着内)=3)を保存(_blend_place_probs)。
      3. fit_strengths で強さに逆算 → optimize_race(s_override=)へ渡し、既存の EV フィルタ+
         分数Kelly+資金制約(cfg は事前固定・不変)で券種横断最適化。
      意見が空(None/{})なら optimize_race(preds,odds,...) にそのまま委譲=通常予想と完全同一。

    ★安全性: cfg(kelly_frac/ev_min/cap 等)は一切変えない。意見は「確率(強さ)」だけに
      入り、賭け行動の規律(1点1万/1R予算/12点上限)は optimize_race がそのまま適用する。

    引数:
      preds    : dict[int,dict]  {馬番:{'p_himo','p_axis',...}}(optimize_race と同一契約)
      odds     : dict            {'tansho':{i:o}, 'fukusho':{i:(lo,hi)}}。三連複オッズは
                                 ライブでは通常無い(EVは提供券種のみ、確率は diag['prob_ref'])。
      opinions : dict[int,float] {馬番: 宣言3着内率(0..1)}。消し=0.0。空/None=意見なし。
      bankroll : float           総資金(円)。
      cfg      : dict or None     DEFAULT_CFG を上書き(既定は事前固定)。
    返り値:
      (tickets, diag, market_p_map)
        tickets      : list[dict]  optimize_race と同形式(見送りは空)。
        diag         : dict        optimize_race の diag に意見情報を付加
                       (mode, declared, blended_p, prob_ref, market_p_map)。
        market_p_map : dict[int,float]  全馬の市場3着内率(opinions.csv の market_p 記録用)。
    """
    # --- cfg / λ を optimize_race と同じ規約で解決(市場確率算出に λ が要る)---
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update({k: v for k, v in cfg.items() if k != "haircut"})
        if "haircut" in cfg:
            c["haircut"] = dict(DEFAULT_CFG["haircut"])
            c["haircut"].update(cfg["haircut"])
    odds = odds or {}
    if "lam2" in c and "lam3" in c:
        lam2, lam3 = float(c["lam2"]), float(c["lam3"])
    else:
        lam2, lam3, _src = load_lambdas(c.get("fit_json"))

    # --- 1: 市場strength → 市場3着内率(記録用 & 意見のベースライン)---
    tansho = odds.get("tansho") or {}
    s_mkt = q_omega.market_win_probs(tansho)
    market_p_map = {}
    if len(s_mkt) >= 3:
        mkt_t3 = q_omega.top3_prob_from_strengths(s_mkt, lam2, lam3)
        market_p_map = {int(b): float(min(max(v, 0.0), 1.0)) for b, v in mkt_t3.items()}

    opinions = {int(k): float(v) for k, v in (opinions or {}).items()}

    # --- 意見なし → 通常 optimize_race に委譲(=完全同一の買い目)---
    if not opinions:
        tickets, diag = optimize_race(preds, odds, bankroll, cfg)
        diag["mode"] = "no_opinion(=optimize_race)"
        diag["declared"] = {}
        try:
            p_himo = {int(i): float(v.get("p_himo", 0.0)) for i, v in preds.items()}
            n = len(p_himo)
            if n >= 3 and str(diag.get("strength_source", "")).startswith("fit"):
                s_model = q_omega.fit_strengths(
                    q_omega.normalize_top3(p_himo, n), lam2, lam3)
                diag["prob_ref"] = _prob_reference(s_model, lam2, lam3, n)
        except Exception:
            pass
        diag["market_p_map"] = market_p_map
        return tickets, diag, market_p_map

    # --- 2: ベースライン(市場優先。単勝オッズ不足時のみモデル p_himo)に意見を上書き ---
    warnings = []
    base_podium = dict(market_p_map)
    if len(base_podium) < 3:
        p_himo = {int(i): float(v.get("p_himo", 0.0)) for i, v in preds.items()}
        if len(p_himo) >= 3:
            base_podium = {int(k): float(v)
                           for k, v in q_omega.normalize_top3(p_himo, len(p_himo)).items()}
        warnings.append("市場単勝オッズ不足: モデル p_himo をベースラインに使用")
    if len(base_podium) < 3:
        tickets, diag = optimize_race(preds, odds, bankroll, cfg)
        diag["mode"] = "opinion_no_baseline"
        diag["declared"] = opinions
        diag["market_p_map"] = market_p_map
        diag["warnings"] = list(diag.get("warnings", [])) + warnings
        return tickets, diag, market_p_map

    blended = _blend_place_probs(base_podium, opinions, warnings)

    # --- 3: 強さに逆算 → optimize_race に注入(候補選択も意見反映するよう p_himo を差替)---
    s_blend = q_omega.fit_strengths(blended, lam2, lam3)
    preds_for_opt = {}
    for b, d in preds.items():
        nd = dict(d)
        bi = int(b)
        if bi in blended:
            nd["p_himo"] = blended[bi]
        preds_for_opt[bi] = nd
    for b in blended:                       # preds に無いが単勝オッズはある馬を補完
        if b not in preds_for_opt:
            preds_for_opt[b] = {"p_himo": blended[b], "p_axis": blended[b]}

    tickets, diag = optimize_race(preds_for_opt, odds, bankroll, cfg, s_override=s_blend)
    diag["mode"] = "opinion"
    diag["declared"] = {int(k): float(v) for k, v in opinions.items()}
    diag["blended_p"] = {int(k): round(float(v), 6) for k, v in blended.items()}
    diag["prob_ref"] = _prob_reference(s_blend, lam2, lam3, len(preds_for_opt))
    diag["market_p_map"] = market_p_map
    diag["warnings"] = list(diag.get("warnings", [])) + warnings
    return tickets, diag, market_p_map


# ==========================================================================
#  --demo セルフテスト(合成9頭・既知確率)
# ==========================================================================
def _demo():
    print("=== ticket_optimizer --demo : 合成9頭レースのセルフテスト ===")
    bankroll = 1_000_000
    cfg = dict(DEFAULT_CFG)
    # λ は fit_json が無くても再現するよう固定(挙動確認用)
    cfg["lam2"], cfg["lam3"] = 0.86, 0.72
    race_budget_cap = bankroll * cfg["race_budget_frac"]

    # p_himo: 馬1 を人工的に持ち上げ(Σ=3.0=9頭複勝ライン)
    p_himo_vals = {1: 0.85, 2: 0.55, 3: 0.45, 4: 0.35, 5: 0.25,
                   6: 0.20, 7: 0.15, 8: 0.10, 9: 0.10}
    preds = {i: {"p_himo": v, "p_axis": v * 0.6} for i, v in p_himo_vals.items()}

    # 単勝オッズ: 馬1 を高EV(4.0倍)、末尾は低EV(<1)になるよう設定
    tansho = {1: 4.0, 2: 3.2, 3: 3.6, 4: 5.0, 5: 8.0,
              6: 12.0, 7: 18.0, 8: 25.0, 9: 30.0}
    # 複勝オッズ (lo,hi): 馬1 のみ EV>1、他は低め
    fukusho = {1: (1.8, 2.3), 2: (1.4, 1.8), 3: (1.5, 2.0), 4: (1.6, 2.2),
               5: (1.8, 2.6), 6: (2.0, 3.0), 7: (2.4, 3.6),
               8: (3.0, 5.0), 9: (3.5, 6.0)}
    # 三連複: 馬1絡みの本命筋を厚めに、穴筋は薄配当
    sanrenpuku = {(1, 2, 3): 12.0, (1, 2, 4): 15.0, (1, 3, 4): 16.0,
                  (1, 2, 5): 22.0, (1, 4, 5): 30.0, (2, 3, 4): 40.0,
                  (3, 4, 5): 120.0, (5, 6, 7): 400.0}
    # 三連単オッズも与える(既定 excluded_kinds で候補にならないことを (e) で検証)。
    sanrentan = {ijk: 200.0 for ijk in itertools.permutations([1, 2, 3, 4, 5], 3)}
    odds = {"tansho": tansho, "fukusho": fukusho, "sanrenpuku": sanrenpuku,
            "sanrentan": sanrentan}

    tickets, diag = optimize_race(preds, odds, bankroll, cfg)
    print("decision=%s reason=%s" % (diag["decision"], diag["reason"]))
    print("候補: pre_EV=%d post_EV=%d  ev_max=%.3f" %
          (diag["n_candidates_pre_ev"], diag["n_candidates_post_ev"],
           diag["ev_max"] or 0.0))
    print("Σx=%.4f  total_stake=%d円  期待log成長=%.6f  (予算上限=%d円)" %
          (diag["sum_x"], diag["total_stake"],
           diag["expected_log_growth"], int(race_budget_cap)))
    for t in tickets:
        print("  %-11s buy=%-10s stake=%6d  ev=%.3f p=%.3f odds=%.2f" %
              (t["type"], str(t["buy"]), t["stake"], t["ev"], t["p"],
               t["odds_used"]))

    ok = True

    # (a) EV<1 が全除外される
    a1 = all(t["ev"] >= cfg["ev_min"] - 1e-9 for t in tickets)
    a2 = diag["n_candidates_post_ev"] < diag["n_candidates_pre_ev"]  # 何点かは除外
    if not (a1 and a2):
        ok = False
        print("  [FAIL a] EVフィルタ: 全ticket EV>=1=%s, pre>post=%s" % (a1, a2))
    else:
        print("  [PASS a] EV<1 は候補から全除外(pre=%d>post=%d, 出力の最小EV=%.3f)" %
              (diag["n_candidates_pre_ev"], diag["n_candidates_post_ev"],
               min((t["ev"] for t in tickets), default=float("nan"))))

    # (b) 持ち上げた馬1に賭け金が集中する
    if tickets:
        top = max(tickets, key=lambda t: t["stake"])
        stake_h1 = sum(t["stake"] for t in tickets if 1 in t["buy"])
        stake_oth = sum(t["stake"] for t in tickets if 1 not in t["buy"])
        b_ok = (1 in top["buy"]) and (stake_h1 >= stake_oth)
        if not b_ok:
            ok = False
            print("  [FAIL b] 集中: top.buy=%s h1=%d 他=%d" %
                  (top["buy"], stake_h1, stake_oth))
        else:
            print("  [PASS b] 馬1に集中(最大stakeのbuy=%s, 馬1関与=%d円 >= 他=%d円)" %
                  (top["buy"], stake_h1, stake_oth))
    else:
        ok = False
        print("  [FAIL b] チケットが1点も出ず集中を検証できない")

    # (c) 100円単位/上限が守られる
    c1 = all(t["stake"] % cfg["unit"] == 0 for t in tickets)
    c2 = all(t["stake"] <= cfg["cap_per_ticket"] for t in tickets)
    c3 = sum(t["stake"] for t in tickets) <= race_budget_cap + 1e-6
    if not (c1 and c2 and c3):
        ok = False
        print("  [FAIL c] 制約: unit=%s cap=%s budget=%s" % (c1, c2, c3))
    else:
        print("  [PASS c] 100円単位=OK, 1点<=%d円=OK, 総額%d<=予算%d=OK" %
              (cfg["cap_per_ticket"], sum(t["stake"] for t in tickets),
               int(race_budget_cap)))

    # (d) 全欠損で見送り
    t_empty, d_empty = optimize_race(preds, {}, bankroll, cfg)
    d1 = (d_empty["decision"] == "skip") and (len(t_empty) == 0)
    # オッズ dict はあるが中身ゼロのケースも
    t_zero, d_zero = optimize_race(
        preds, {"tansho": {}, "fukusho": {}}, bankroll, cfg)
    d2 = (d_zero["decision"] == "skip") and (len(t_zero) == 0)
    if not (d1 and d2):
        ok = False
        print("  [FAIL d] 全欠損: empty=%s(%s) zero=%s(%s)" %
              (d1, d_empty["reason"], d2, d_zero["reason"]))
    else:
        print("  [PASS d] 全欠損 → 見送り(reason=%s)" % d_empty["reason"])

    # (e) 三連単は既定除外: オッズを与えても候補・買い目に1点も出ない(使わないため)
    e1 = not any(t["type"] == "sanrentan" for t in tickets)
    e2 = not any(c["type"] == "sanrentan" for c in diag.get("candidates", []))
    if not (e1 and e2):
        ok = False
        n_st = sum(1 for c in diag.get("candidates", []) if c["type"] == "sanrentan")
        print("  [FAIL e] 三連単が除外されていない: 買い目に三連単なし=%s 候補三連単=%d点" %
              (e1, n_st))
    else:
        print("  [PASS e] 三連単は既定除外(オッズ提供でも候補0点/買い目0点)")

    print("DEMO:", "PASS" if ok else "FAIL")
    return ok


# ==========================================================================
#  --demo-opinion セルフテスト(意見モード)
# ==========================================================================
def _demo_opinion():
    print("=== ticket_optimizer --demo-opinion : 意見モードのセルフテスト ===")
    bankroll = 1_000_000
    cfg = dict(DEFAULT_CFG)
    cfg["lam2"], cfg["lam3"] = 0.86, 0.72
    lam2, lam3 = cfg["lam2"], cfg["lam3"]

    # 合成9頭。単勝オッズから市場3着内率を作り、p_himo をそれに一致させて
    # 「市場=モデル」のベースラインにする(意見効果を純粋に見るため)。
    tansho = {1: 3.0, 2: 4.0, 3: 7.0, 4: 6.0, 5: 9.0,
              6: 13.0, 7: 20.0, 8: 30.0, 9: 45.0}
    s_mkt = q_omega.market_win_probs(tansho)
    mkt_t3 = q_omega.top3_prob_from_strengths(s_mkt, lam2, lam3)   # Σ=3
    preds = {i: {"p_himo": mkt_t3[i], "p_axis": mkt_t3[i] * 0.6} for i in tansho}
    # 複勝オッズ(lo,hi): 本命にも EV>1 が乗るよう調整(消し検証を非自明にするため)。
    fukusho = {1: (2.0, 2.6), 2: (2.2, 2.9), 3: (2.8, 3.8), 4: (2.5, 3.3),
               5: (3.2, 4.5), 6: (4.2, 6.5), 7: (6.0, 9.0),
               8: (8.0, 13.0), 9: (11.0, 18.0)}
    # 三連単オッズも与える(既定 excluded_kinds で意見モードでも候補にならないことを (4) で検証)。
    sanrentan = {ijk: 150.0 for ijk in itertools.permutations([1, 2, 3, 4, 5], 3)}
    odds = {"tansho": tansho, "fukusho": fukusho, "sanrentan": sanrentan}

    ok = True

    def _stake_on(tk, ban):
        return sum(t["stake"] for t in tk if ban in t["buy"])

    # (0) 意見なし → optimize_race と完全同一
    t0, d0, mpm = opinion_optimize(preds, odds, {}, bankroll, cfg)
    tref, _dref = optimize_race(preds, odds, bankroll, cfg)
    same = ([(t["type"], tuple(t["buy"]), t["stake"]) for t in t0] ==
            [(t["type"], tuple(t["buy"]), t["stake"]) for t in tref])
    mp_ok = (len(mpm) == len(tansho)) and abs(sum(mpm.values()) - 3.0) < 1e-6
    if same and mp_ok:
        print("  [PASS 0] 意見なし=optimize_race と同一(%d点)/ market_p_map Σ=%.3f(n=%d)" %
              (len(t0), sum(mpm.values()), len(mpm)))
    else:
        ok = False
        print("  [FAIL 0] same=%s market_p(n=%d Σ=%.4f)" %
              (same, len(mpm), sum(mpm.values())))

    # (1) 1頭を +10pt 宣言 → その馬絡みの券に stake が移る
    boost_ban = 3
    dp = min(0.99, mkt_t3[boost_ban] + 0.10)
    t1, d1, _ = opinion_optimize(preds, odds, {boost_ban: dp}, bankroll, cfg)
    s_before = _stake_on(t0, boost_ban)
    s_after = _stake_on(t1, boost_ban)
    if s_after > s_before:
        print("  [PASS 1] %d番を+10pt宣言 → 関与stake %d→%d円(増加)" %
              (boost_ban, s_before, s_after))
    else:
        ok = False
        print("  [FAIL 1] %d番宣言後 stake %d→%d(増えず)。買い目=%s" %
              (boost_ban, s_before, s_after, [(t["type"], t["buy"], t["stake"]) for t in t1]))

    # (2) 消し宣言 → その馬絡みは 0 円
    kill_ban = 1                      # 本命(通常stakeが乗る)を消す
    s_base_kill = _stake_on(t0, kill_ban)
    t2, d2, _ = opinion_optimize(preds, odds, {kill_ban: 0.0}, bankroll, cfg)
    s_kill = _stake_on(t2, kill_ban)
    if s_kill == 0:
        print("  [PASS 2] %d番を消し → 関与stake 0円(消し前=%d円)" % (kill_ban, s_base_kill))
    else:
        ok = False
        print("  [FAIL 2] %d番消し後も stake=%d円。買い目=%s" %
              (kill_ban, s_kill, [(t["type"], t["buy"], t["stake"]) for t in t2]))

    # (3) 買い目・診断の健全性(制約は cfg のまま)
    for tag, tk in (("boost", t1), ("kill", t2)):
        for t in tk:
            if t["stake"] % cfg["unit"] != 0 or t["stake"] > cfg["cap_per_ticket"]:
                ok = False
                print("  [FAIL 3] %s: 制約違反 %s" % (tag, t))
    # prob_ref が付く
    if "prob_ref" not in d1 or "sanrenpuku" not in (d1.get("prob_ref") or {}):
        ok = False
        print("  [FAIL 3] diag['prob_ref'] が不足: %s" % d1.get("prob_ref"))
    else:
        print("  [PASS 3] 制約OK / diag['prob_ref'] に wide/umaren/sanrenpuku 確率あり")

    # (4) 三連単は既定除外: 意見モードのどの結果でも三連単の買い目・候補が0点
    def _has_st(tk, dg):
        return (any(t["type"] == "sanrentan" for t in tk) or
                any(c["type"] == "sanrentan" for c in dg.get("candidates", [])))
    if _has_st(t0, d0) or _has_st(t1, d1) or _has_st(t2, d2):
        ok = False
        print("  [FAIL 4] 意見モードで三連単が除外されていない")
    else:
        print("  [PASS 4] 三連単は既定除外(意見なし/宣言/消しのいずれでも候補0点/買い目0点)")

    print("DEMO-OPINION:", "PASS" if ok else "FAIL")
    return ok


def main():
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        sys.exit(0 if _demo() else 1)
    if args and args[0] == "--demo-opinion":
        sys.exit(0 if _demo_opinion() else 1)
    print(__doc__)


if __name__ == "__main__":
    main()
