# -*- coding: utf-8 -*-
"""wide_casesplit.py — ワイドの体系的『場合分け』探索(A2 / 多重比較を帰無検定で殺す)

問い(ユーザー要望): 確率分布から券種を場合分けしたように、賭け方×条件をもっと細かく
  場合分けすれば、機械的に勝てる(複勝/ワイド主体)ワイドのセルが在るか?

★核心の方法論(監査 F-03 White's Reality Check / deflated Sharpe の要求):
  場合分け(セル)を増やすほど、選択窓で『偶然』ROI>=100% を踏むセルが増える(多重比較)。
  よって判定は「生存セルが在るか(有無)」ではなく「生存"数"が偶然の期待を超えるか」で行う。
  → 事前登録グリッド(=多重比較の母数)を固定し、確認窓シャッフルの帰無検定で
    『偶然なら何セル生存するか』の分布を作り、実生存数と比較する。

再利用(別エージェント作業中につき新規ファイルのみ・既存py編集なし):
  - jv_card.parse_hr_combo(hr,294,7)  … ワイド確定払戻HR清算(edge_scan/nikyou/combo_model_bt と同一)
  - shape_gate.race_shape_metrics / classify_shape … 市場オッズ由来の分布形状(一強/二強/堅め/混戦/中間)
  - nikyou_analysis.course_of … 芝ダ障(ra pos706)
  - ticket_optimizer.load_lambdas … q_ω 温度 λ2,λ3

★事前登録グリッド(固定・agentが後から次元を足さない):
  賭け方アトム(9): 人1-2 / 人1-3 / 人2-3 / 人1x4-6 / 人1x7+ / box上位3 / box上位4 / 軸1流2-5 / 軸1流2-8
  条件次元(0/1/2次元まで):
    a=形状(5) b=頭数{5-7/8-11/12-15/16-18}(4) c=芝ダ{芝/ダ}(2) d=消し{相手を単勝60倍超で除外=ON}(1)
    ※ d は『適用ON』を1レベルとして数える(未適用=消し無しOFFが0次元の既定)。dを含むセル=消しON版。
  条件数/アトム = 1(marginal) + (5+4+2+1) + ({a,b}20+{a,c}10+{a,d}5+{b,c}8+{b,d}4+{c,d}2=49) = 62
  総セル数 = 9アトム × 62条件 = 558(=多重比較の母数)

規律(厳守):
  選択窓=2026-03..04 で ROI>=100% & n_bets>=30点 のセルを候補固定 →
  確認窓=2026-05..06 で ROI>=105% & n_bets>=30点 を『生存』。2026-07以降(凍結)は不使用。
  ワイドは1レース複数点=n_bets は点数。ROI=総払戻/総投下。的中=ペアがHRワイド当選(=2頭とも複勝圏)。

帰無検定(確認窓シャッフル×1000):
  実選択(候補)は固定。確認窓の各(アトム×消しモード)のレース群で条件ラベル(形状/頭数/芝ダ)を
  レース単位で並べ替え、条件と結果の対応を断つ。各候補の確認ROI/n を再計算し生存数を数える。
  → 偶然の生存数分布(平均/95%ile)。実生存数がこれを超えるか=『偶然を超えるか』の判定。

CLI:
  python wide_casesplit.py            # 探索→results/wide_casesplit.{json,md}+ledger
  python wide_casesplit.py --selftest # ペア列挙/消し/清算/的中判定/permutation の自己検証
"""
import os
import sys
import json
import time
import sqlite3
import itertools
from collections import defaultdict
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import jv_card as J               # noqa: E402  parse関数のみ(COMは呼ばない)
import shape_gate as SG           # noqa: E402  race_shape_metrics / classify_shape
import nikyou_analysis as NK      # noqa: E402  course_of(芝ダ)
import ticket_optimizer           # noqa: E402  load_lambdas

DB = os.path.join(_HERE, "jv_race.db")
RESULT_DIR = os.path.join(_HERE, "results")
LEDGER = os.path.join(RESULT_DIR, "trial_ledger.csv")
OUT_JSON = os.path.join(RESULT_DIR, "wide_casesplit.json")
OUT_MD = os.path.join(RESULT_DIR, "wide_casesplit.md")
SCRIPT_NAME = "wide_casesplit.py"

SELECT_MONTHS = ["202603", "202604"]
CONFIRM_MONTHS = ["202605", "202606"]

WIDE_POS, WIDE_N = 294, 7          # HR ワイド払戻 位置294・7枠(parse_hr_combo)
STAKE = 100
SCREEN_ODDS = 60.0                 # 消し: 相手を単勝60倍"超"で除外(combo_screen 系の消しライン)

SEL_ROI, SEL_MIN_N = 100.0, 30     # 選択窓 候補基準
CONF_ROI, CONF_MIN_N = 105.0, 30   # 確認窓 生存基準
N_PERM = 1000
PERM_SEED = 20260705

SHAPES = SG.SHAPES                  # ('一強','二強','堅め','混戦','中間')
BANDS = ("5-7", "8-11", "12-15", "16-18")
SURFS = ("芝", "ダ")
ATOMS = ("人1-2", "人1-3", "人2-3", "人1x4-6", "人1x7+",
         "box上位3", "box上位4", "軸1流2-5", "軸1流2-8")


# ==========================================================================
#  条件・アトム
# ==========================================================================
def band_of(n):
    if 5 <= n <= 7:
        return "5-7"
    if 8 <= n <= 11:
        return "8-11"
    if 12 <= n <= 15:
        return "12-15"
    if 16 <= n <= 18:
        return "16-18"
    return None


def atom_pairs(name, nb, n):
    """アトム名 + 人気rank->馬番 nb + 頭数 n → ワイド購入ペア列(frozenset の list)。
    存在しない人気rankは自動スキップ(ペアを作らない)。"""
    def P(a, b):
        if a in nb and b in nb and nb[a] != nb[b]:
            return frozenset((nb[a], nb[b]))
        return None

    if name == "人1-2":
        raw = [P(1, 2)]
    elif name == "人1-3":
        raw = [P(1, 3)]
    elif name == "人2-3":
        raw = [P(2, 3)]
    elif name == "人1x4-6":
        raw = [P(1, r) for r in (4, 5, 6)]
    elif name == "人1x7+":
        raw = [P(1, r) for r in range(7, n + 1)]
    elif name == "box上位3":
        raw = [P(i, j) for i, j in itertools.combinations((1, 2, 3), 2)]
    elif name == "box上位4":
        raw = [P(i, j) for i, j in itertools.combinations((1, 2, 3, 4), 2)]
    elif name == "軸1流2-5":
        raw = [P(1, r) for r in (2, 3, 4, 5)]
    elif name == "軸1流2-8":
        raw = [P(1, r) for r in (2, 3, 4, 5, 6, 7, 8)]
    else:
        raise ValueError(name)
    # 同一ペア重複除去(順序保持)
    out, seen = [], set()
    for p in raw:
        if p is not None and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def screen_pairs(pairs, odds):
    """消しON: ペアのいずれかの馬の単勝オッズ>60 なら除外。オッズ不明は残す(発走前に消せないため)。"""
    return [p for p in pairs if not any(odds.get(b, 0.0) > SCREEN_ODDS for b in p)]


def wide_hit(pair, chaku, line=3):
    """(自己検証/文書用)ペアの2頭がともに複勝圏(<=line 着)か。実運用の的中はHR払戻>0で判定。"""
    return all(chaku.get(b, 99) <= line for b in pair)


def settle_pairs(pairs, wide_pay):
    """購入ペア列 × HRワイド確定払戻 dict{frozenset:払戻/100円} → (投下, 払戻, 点数, 的中数)。"""
    inv = ret = nhit = 0
    for p in pairs:
        inv += STAKE
        pay = wide_pay.get(p, 0)
        if pay > 0:
            ret += pay
            nhit += 1
    return inv, ret, len(pairs), nhit


# ==========================================================================
#  DB → レース記録
# ==========================================================================
def load_races(con, months, lam2, lam3):
    """対象月の全レースを走査し、レース単位でアトム×消しモードのワイド清算結果を持つ記録を返す。

    返り値: list[dict(shape,band,surf, atoms={atom:{'OFF':(inv,ret,npts,nhit),'ON':(...)}})]
    (芝ダ=障 と band外(5未満/18超)は除外。HR無・形状不能・頭数<5 も除外。)
    """
    like = " OR ".join("date LIKE '%s%%'" % m for m in months)
    ra = {k: bytes(r) for k, r in
          con.execute("SELECT racekey, raw FROM ra WHERE %s" % like)}
    se = defaultdict(list)
    for k, r in con.execute(
            "SELECT racekey, raw FROM se WHERE racekey IN "
            "(SELECT racekey FROM ra WHERE %s)" % like):
        se[k].append(bytes(r))
    pay = {k: bytes(r) for k, r in
           con.execute("SELECT racekey, raw FROM pay WHERE racekey IN "
                       "(SELECT racekey FROM ra WHERE %s)" % like)}

    races = []
    stats = dict(total=len(ra), no_pay=0, jump=0, small=0, no_shape=0, used=0)
    for rk, rab in ra.items():
        hr = pay.get(rk)
        if hr is None:
            stats["no_pay"] += 1
            continue
        surf = NK.course_of(rab)
        if surf not in SURFS:          # 障害は除外(条件次元 c={芝,ダ})
            stats["jump"] += 1
            continue
        # 頭数 n は SE の出走頭数(=有効な人気を持つ頭数)で決める。ra pos884 は
        # 一部レース('00' 未設定)で欠落し窓により脱落数が偏る実測(函館等 69R)ため不採用。
        nb, odds, chaku = {}, {}, {}
        for s in se.get(rk, []):
            bn = J.fnum(s, 29, 2); nk = J.fnum(s, 364, 2)
            ch = J.fnum(s, 335, 2); tn = J.fnum(s, 360, 4)
            if not (bn.isdigit() and nk.isdigit()):
                continue
            ban = int(bn); rank = int(nk)
            if rank > 0:
                nb.setdefault(rank, ban)   # 出走馬=人気>0。同順位が来ても先頭優先(通常一意)
                if tn.isdigit() and int(tn) > 0:
                    odds[ban] = int(tn) / 10.0
                if ch.isdigit():
                    chaku[ban] = int(ch)
        n = len(nb)                    # 出走頭数
        band = band_of(n)
        if band is None:               # 頭数 5..18 の外(=ワイド設計外)→除外
            stats["small"] += 1
            continue
        metrics = SG.race_shape_metrics(odds, lam2, lam3)
        if metrics is None:            # 頭数<3 等
            stats["no_shape"] += 1
            continue
        shape = SG.classify_shape(metrics)
        wide_pay = {c: p for c, p in J.parse_hr_combo(hr, WIDE_POS, WIDE_N)}

        arec = {}
        for atom in ATOMS:
            pairs = atom_pairs(atom, nb, n)
            off = settle_pairs(pairs, wide_pay)
            onp = screen_pairs(pairs, odds)
            on = settle_pairs(onp, wide_pay)
            arec[atom] = {"OFF": off, "ON": on}
        races.append(dict(shape=shape, band=band, surf=surf, atoms=arec))
        stats["used"] += 1
    return races, stats


# ==========================================================================
#  セル列挙・集計
# ==========================================================================
def enumerate_specs():
    """条件spec(0/1/2次元)を全列挙。spec=dict{'a'|'b'|'c'|'d': value}。d は 'ON' の1レベルのみ。"""
    levels = {"a": SHAPES, "b": BANDS, "c": SURFS, "d": ("ON",)}
    specs = [{}]                                   # 0次元 = marginal(消しOFF)
    for d in ("a", "b", "c", "d"):                 # 1次元
        for v in levels[d]:
            specs.append({d: v})
    for d1, d2 in itertools.combinations(("a", "b", "c", "d"), 2):  # 2次元
        for v1 in levels[d1]:
            for v2 in levels[d2]:
                specs.append({d1: v1, d2: v2})
    return specs


def spec_mode(spec):
    return "ON" if spec.get("d") == "ON" else "OFF"


def race_matches(spec, shape, band, surf):
    """spec の受動条件(a=形状/b=頭数/c=芝ダ)がレースに一致するか(d=消しはモードで処理)。"""
    if "a" in spec and spec["a"] != shape:
        return False
    if "b" in spec and spec["b"] != band:
        return False
    if "c" in spec and spec["c"] != surf:
        return False
    return True


def spec_label(atom, spec):
    order = [("a", ""), ("b", "頭"), ("c", ""), ("d", "消")]
    parts = []
    for k, pre in order:
        if k in spec:
            parts.append(pre + str(spec[k]) if pre else str(spec[k]))
    cond = "×".join(parts) if parts else "全体"
    return "%s | %s" % (atom, cond)


def aggregate_cell(races, atom, spec):
    """セル(atom,spec)を窓の races 上で集計 → dict(inv,ret,npts,nhit,n_races,roi,hit_rate,pairs)。
    pairs=レース単位 (inv,ret) 列(ブートCI用)。npts>0 のレースのみ計上。"""
    mode = spec_mode(spec)
    inv = ret = npts = nhit = 0
    rpairs = []
    for r in races:
        if not race_matches(spec, r["shape"], r["band"], r["surf"]):
            continue
        i, rt, np_, nh = r["atoms"][atom][mode]
        if np_ <= 0:
            continue
        inv += i; ret += rt; npts += np_; nhit += nh
        rpairs.append((i, rt))
    roi = (ret / inv * 100.0) if inv > 0 else None
    hit = (nhit / npts) if npts > 0 else None
    return dict(inv=inv, ret=ret, npts=npts, nhit=nhit, n_races=len(rpairs),
                roi=roi, hit_rate=hit, pairs=rpairs)


def bootstrap_roi(pairs, n_boot=1000, seed=12345):
    """レース単位ブートストラップ(combo_model_bt.bootstrap_roi と同一手法)。"""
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
                hi=float(np.percentile(rois, 97.5)))


# ==========================================================================
#  帰無検定(確認窓シャッフル)
# ==========================================================================
def build_conf_groups(conf_races):
    """確認窓を (atom,mode) 群ごとに numpy 化。群 = そのアトム×モードで npts>0 のレース。
    返り値: dict[(atom,mode)] = dict(sh,bd,sf: int codes / inv,ret,npts: arrays)。"""
    sh_i = {s: i for i, s in enumerate(SHAPES)}
    bd_i = {b: i for i, b in enumerate(BANDS)}
    sf_i = {s: i for i, s in enumerate(SURFS)}
    groups = {}
    for atom in ATOMS:
        for mode in ("OFF", "ON"):
            sh, bd, sf, inv, ret, npts = [], [], [], [], [], []
            for r in conf_races:
                i, rt, np_, nh = r["atoms"][atom][mode]
                if np_ <= 0:
                    continue
                sh.append(sh_i[r["shape"]]); bd.append(bd_i[r["band"]]); sf.append(sf_i[r["surf"]])
                inv.append(i); ret.append(rt); npts.append(np_)
            groups[(atom, mode)] = dict(
                sh=np.array(sh, dtype=np.int64), bd=np.array(bd, dtype=np.int64),
                sf=np.array(sf, dtype=np.int64), inv=np.array(inv, dtype=np.float64),
                ret=np.array(ret, dtype=np.float64), npts=np.array(npts, dtype=np.int64))
    return groups


def _spec_codes(spec):
    """spec の受動条件を (shape_code|-1, band_code|-1, surf_code|-1) に。"""
    sh = SHAPES.index(spec["a"]) if "a" in spec else -1
    bd = BANDS.index(spec["b"]) if "b" in spec else -1
    sf = SURFS.index(spec["c"]) if "c" in spec else -1
    return sh, bd, sf


def null_test(candidates, groups, n_perm=N_PERM, seed=PERM_SEED):
    """確認窓シャッフル: 各(atom,mode)群の条件ラベルをレース単位で並べ替え、
    候補の確認ROI/nを再計算 → 生存数分布。返り値 dict(counts, mean, p95, p_value, actual)。"""
    # 群→その群を使う候補[(sh_code,bd_code,sf_code)] を前計算
    by_group = defaultdict(list)
    for c in candidates:
        by_group[(c["atom"], c["mode"])].append(_spec_codes(c["spec"]))
    rng = np.random.default_rng(seed)
    counts = np.zeros(n_perm, dtype=np.int64)
    for t in range(n_perm):
        surv = 0
        for gkey, cand_codes in by_group.items():
            g = groups[gkey]
            m = len(g["ret"])
            if m == 0:
                continue
            perm = rng.permutation(m)
            sh = g["sh"][perm]; bd = g["bd"][perm]; sf = g["sf"][perm]
            ret = g["ret"]; inv = g["inv"]; npts = g["npts"]
            for (csh, cbd, csf) in cand_codes:
                mask = np.ones(m, dtype=bool)
                if csh >= 0:
                    mask &= (sh == csh)
                if cbd >= 0:
                    mask &= (bd == cbd)
                if csf >= 0:
                    mask &= (sf == csf)
                np_sum = int(npts[mask].sum())
                if np_sum < CONF_MIN_N:
                    continue
                iv = inv[mask].sum()
                if iv <= 0:
                    continue
                roi = ret[mask].sum() / iv * 100.0
                if roi >= CONF_ROI:
                    surv += 1
        counts[t] = surv
    actual = len(candidates and [c for c in candidates if c.get("survivor")])
    return dict(
        counts=counts.tolist(),
        mean=float(counts.mean()),
        p95=float(np.percentile(counts, 95)),
        p99=float(np.percentile(counts, 99)),
        maxc=int(counts.max()),
        n_perm=n_perm)


# ==========================================================================
#  探索本体
# ==========================================================================
def run():
    lam2, lam3, lam_src = ticket_optimizer.load_lambdas()
    con = J.db_open(DB)
    t0 = time.time()
    sel_races, sel_stats = load_races(con, SELECT_MONTHS, lam2, lam3)
    conf_races, conf_stats = load_races(con, CONFIRM_MONTHS, lam2, lam3)
    con.close()

    specs = enumerate_specs()
    n_specs = len(specs)
    total_cells = len(ATOMS) * n_specs

    # --- 全セル集計(選択/確認)---
    cells = []
    for atom in ATOMS:
        for spec in specs:
            sc = aggregate_cell(sel_races, atom, spec)
            cf = aggregate_cell(conf_races, atom, spec)
            cells.append(dict(atom=atom, spec=spec, mode=spec_mode(spec),
                              label=spec_label(atom, spec), sel=sc, conf=cf))

    # --- 選択→確認の生存判定 ---
    candidates = []
    survivors = []
    for c in cells:
        sc, cf = c["sel"], c["conf"]
        is_cand = (sc["roi"] is not None and sc["roi"] >= SEL_ROI and sc["npts"] >= SEL_MIN_N)
        c["candidate"] = is_cand
        surv = False
        if is_cand:
            surv = (cf["roi"] is not None and cf["roi"] >= CONF_ROI and cf["npts"] >= CONF_MIN_N)
            candidates.append(dict(atom=c["atom"], spec=c["spec"], mode=c["mode"],
                                   label=c["label"], survivor=surv,
                                   sel_roi=sc["roi"], sel_npts=sc["npts"],
                                   conf_roi=cf["roi"], conf_npts=cf["npts"]))
        c["survivor"] = surv
        if surv:
            c["conf_ci"] = bootstrap_roi(cf["pairs"])
            survivors.append(c)

    # --- 帰無検定(確認窓シャッフル)---
    groups = build_conf_groups(conf_races)
    nt = null_test(candidates, groups)
    actual_surv = len(survivors)
    counts = np.array(nt["counts"])
    nt["p_value"] = float((counts >= actual_surv).mean())
    nt["actual"] = actual_surv
    del nt["counts"]     # JSON肥大回避

    # --- 記述: 小頭数最軟の再確認(人1-2 消しOFF を頭数帯別・両窓合算)---
    soft = {}
    for band in BANDS:
        inv = ret = npts = 0
        for races in (sel_races, conf_races):
            agg = aggregate_cell(races, "人1-2", {"b": band})
            inv += agg["inv"]; ret += agg["ret"]; npts += agg["npts"]
        soft[band] = dict(roi=(ret / inv * 100.0 if inv > 0 else None), npts=npts)

    elapsed = time.time() - t0
    result = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        lambdas=dict(lam2=lam2, lam3=lam3, source=lam_src),
        grid=dict(atoms=list(ATOMS), n_atoms=len(ATOMS), n_specs=n_specs,
                  total_cells=total_cells,
                  dims="a=形状(5) b=頭数(4) c=芝ダ(2) d=消しON(1) / 0..2次元"),
        windows=dict(select="2026-03..04", confirm="2026-05..06",
                     sel_used=sel_stats["used"], conf_used=conf_stats["used"],
                     sel_stats=sel_stats, conf_stats=conf_stats),
        gates=dict(sel_roi=SEL_ROI, sel_min_n=SEL_MIN_N,
                   conf_roi=CONF_ROI, conf_min_n=CONF_MIN_N),
        n_candidates=len(candidates),
        n_survivors=actual_surv,
        survivors=[dict(label=c["label"], atom=c["atom"], spec=c["spec"],
                        sel_roi=round(c["sel"]["roi"], 1), sel_npts=c["sel"]["npts"],
                        sel_hit=round(c["sel"]["hit_rate"], 4),
                        conf_roi=round(c["conf"]["roi"], 1), conf_npts=c["conf"]["npts"],
                        conf_hit=round(c["conf"]["hit_rate"], 4),
                        conf_n_races=c["conf"]["n_races"], conf_ci=c.get("conf_ci"))
                   for c in survivors],
        candidates=[dict(label=c["label"], sel_roi=round(c["sel_roi"], 1),
                         sel_npts=c["sel_npts"],
                         conf_roi=(round(c["conf_roi"], 1) if c["conf_roi"] is not None else None),
                         conf_npts=c["conf_npts"], survivor=c["survivor"])
                    for c in candidates],
        null_test=nt,
        softness=soft,
        elapsed_sec=round(elapsed, 1),
    )
    return result


# ==========================================================================
#  出力(JSON/MD/ledger)
# ==========================================================================
def _roi(x):
    return "%.1f%%" % x if x is not None else "N/A"


def write_outputs(res):
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    g = res["grid"]; w = res["windows"]; nt = res["null_test"]
    L = []
    L.append("# ワイド体系的場合分け探索(A2 / 多重比較を帰無検定で殺す)")
    L.append("")
    L.append("- 生成: %s  (計算 %.1fs)" % (res["generated"], res["elapsed_sec"]))
    L.append("- q_ω: λ2=%.2f λ3=%.2f (%s)。清算=HRワイド確定払戻(pos294)。的中=ペアがワイド当選(2頭とも複勝圏)。"
             % (res["lambdas"]["lam2"], res["lambdas"]["lam3"], res["lambdas"]["source"]))
    L.append("")
    L.append("## ★事前登録グリッド(=多重比較の母数・固定)")
    L.append("- 賭け方アトム(%d): %s" % (g["n_atoms"], " / ".join(g["atoms"])))
    L.append("- 条件次元(0/1/2次元まで): %s" % g["dims"])
    L.append("- **条件数/アトム=%d、総セル数=%d(=多重比較の母数)**" % (g["n_specs"], g["total_cells"]))
    L.append("- 窓: 選択=%s(採点%d R)→ 確認=%s(採点%d R)。2026-07以降(凍結)不使用。"
             % (w["select"], w["sel_used"], w["confirm"], w["conf_used"]))
    L.append("- 選択基準: 選択ROI>=%.0f%% & n_bets>=%d点 → 候補固定 / 生存基準: 確認ROI>=%.0f%% & n_bets>=%d点"
             % (res["gates"]["sel_roi"], res["gates"]["sel_min_n"],
                res["gates"]["conf_roi"], res["gates"]["conf_min_n"]))
    L.append("")
    L.append("## 結果サマリ")
    L.append("- 候補(選択窓通過)= **%d** / 生存(確認窓通過)= **%d** / 母数=%d セル"
             % (res["n_candidates"], res["n_survivors"], g["total_cells"]))
    L.append("")
    L.append("## ★帰無検定(確認窓シャッフル×%d)= 偶然の生存数分布" % nt["n_perm"])
    L.append("- 偶然の生存数: 平均 **%.2f** / 95%%ile **%.0f** / 99%%ile **%.0f** / 最大 %d"
             % (nt["mean"], nt["p95"], nt["p99"], nt["maxc"]))
    L.append("- 実生存数 = **%d**  → p値(偶然が実生存以上になる割合)= **%.3f**"
             % (nt["actual"], nt["p_value"]))
    verdict = ("**偶然を超える**(実生存 > 95%ile かつ p<0.05)"
               if (nt["actual"] > nt["p95"] and nt["p_value"] < 0.05)
               else "**偶然の範囲(多重比較のアーティファクト)**=機械的エッジと言えない")
    L.append("- 判定: %s" % verdict)
    L.append("")
    L.append("## 生存セル")
    if res["survivors"]:
        L.append("| セル | 選ROI | 選点 | 確ROI | 確点 | 確的中 | 確R数 | 確ブートCI |")
        L.append("|---|---|---|---|---|---|---|---|")
        for s in res["survivors"]:
            ci = s["conf_ci"]
            cistr = "[%.0f, %.0f]" % (ci["lo"], ci["hi"]) if ci else "N/A"
            L.append("| %s | %.1f%% | %d | %.1f%% | %d | %.1f%% | %d | %s |"
                     % (s["label"], s["sel_roi"], s["sel_npts"], s["conf_roi"],
                        s["conf_npts"], s["conf_hit"] * 100, s["conf_n_races"], cistr))
    else:
        L.append("- **生存セル0**(選択→確認を通過したセルは無い)。")
    L.append("")
    L.append("## 候補(選択窓通過セル・確認窓の実績)")
    if res["candidates"]:
        L.append("| セル | 選ROI | 選点 | 確ROI | 確点 | 生存 |")
        L.append("|---|---|---|---|---|---|")
        for c in sorted(res["candidates"], key=lambda x: -(x["conf_roi"] or -1)):
            L.append("| %s | %.1f%% | %d | %s | %d | %s |"
                     % (c["label"], c["sel_roi"], c["sel_npts"],
                        _roi(c["conf_roi"]), c["conf_npts"], "○" if c["survivor"] else "×"))
    else:
        L.append("- 候補0(選択窓で ROI>=100% & n>=30 のセルが無い)。")
    L.append("")
    L.append("## 記述: 小頭数=市場最軟の再確認(人1-2 消しOFF・両窓合算のワイドROI)")
    L.append("| 頭数帯 | ワイドROI | 点数 |")
    L.append("|---|---|---|")
    for b in BANDS:
        s = res["softness"][b]
        L.append("| %s | %s | %d |" % (b, _roi(s["roi"]), s["npts"]))
    L.append("- market_softness.md(小頭数複勝が最軟)の再確認軸。ただしROI水準は控除の壁(75-80%)に対する相対で読む。")
    L.append("")
    L.append("## 解釈(正直な明記)")
    L.append("- 場合分けを増やすほど選択窓で偶然ROI>=100%を踏むセルが増える(多重比較)。だから"
             "『生存セルの有無』でなく『生存数 > 偶然分布』で判定する(監査F-03 Reality Check)。")
    L.append("- 帰無検定で実生存数が偶然分布(95%ile)を超えなければ、たとえ生存セルが在っても"
             "それは多重比較のアーティファクトであり、機械的エッジの証拠ではない。")
    L.append("- ワイドは控除の壁の内側で、公開データの機械的エッジ無し(プロジェクト既知結論)と整合するかを見る計測。")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def rewrite_ledger(new_rows):
    import csv
    os.makedirs(RESULT_DIR, exist_ok=True)
    header = ["date", "script", "config", "period_select",
              "period_confirm", "metric", "value", "notes"]
    kept = []
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8-sig", newline="") as f:
            allrows = list(csv.reader(f))
        if allrows:
            header = allrows[0]
            for row in allrows[1:]:
                d = dict(zip(header, row))
                if (d.get("script") or "").strip() != SCRIPT_NAME:
                    kept.append(row)
    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        for row in kept:
            wr.writerow(row)
        for r in new_rows:
            wr.writerow([r.get(c, "") for c in header])


def write_ledger(res):
    today = datetime.now().strftime("%Y-%m-%d")
    nt = res["null_test"]
    rows = [dict(
        date=today, script=SCRIPT_NAME,
        config="A2 ワイド場合分け(母数%dセル, 9アトム×62条件, 事前登録固定)" % res["grid"]["total_cells"],
        period_select="2026-03..04", period_confirm="2026-05..06",
        metric="survivors_vs_null",
        value="%d" % res["n_survivors"],
        notes="候補%d 生存%d / 偶然生存 平均%.2f 95%%ile%.0f p=%.3f → %s"
              % (res["n_candidates"], res["n_survivors"], nt["mean"], nt["p95"], nt["p_value"],
                 "偶然超え" if (nt["actual"] > nt["p95"] and nt["p_value"] < 0.05) else "偶然内(エッジ無)"))]
    for s in res["survivors"]:
        rows.append(dict(
            date=today, script=SCRIPT_NAME,
            config="A2 生存セル: %s" % s["label"],
            period_select="2026-03..04", period_confirm="2026-05..06",
            metric="ROI_confirm_wide", value="%.1f" % s["conf_roi"],
            notes="選ROI%.1f%%(点%d) 確ROI%.1f%%(点%d 的中%.1f%% R%d)"
                  % (s["sel_roi"], s["sel_npts"], s["conf_roi"], s["conf_npts"],
                     s["conf_hit"] * 100, s["conf_n_races"])))
    rewrite_ledger(rows)


# ==========================================================================
#  自己検証
# ==========================================================================
def selftest():
    ok = True

    def check(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            print("  NG:", msg)
        else:
            print("  ok:", msg)

    # ペア列挙(ban = 10+rank)
    nb = {r: 10 + r for r in range(1, 9)}
    n = 8
    check(atom_pairs("人1-2", nb, n) == [frozenset({11, 12})], "人1-2=1ペア")
    check(atom_pairs("人1-3", nb, n) == [frozenset({11, 13})], "人1-3")
    check(atom_pairs("人2-3", nb, n) == [frozenset({12, 13})], "人2-3")
    check(len(atom_pairs("人1x4-6", nb, n)) == 3, "人1x4-6=3ペア")
    check(len(atom_pairs("人1x7+", nb, n)) == 2, "人1x7+ (rank7,8)=2ペア")
    check(len(atom_pairs("box上位3", nb, n)) == 3, "box上位3=3ペア")
    check(len(atom_pairs("box上位4", nb, n)) == 6, "box上位4=6ペア")
    check(len(atom_pairs("軸1流2-5", nb, n)) == 4, "軸1流2-5=4ペア")
    check(len(atom_pairs("軸1流2-8", nb, n)) == 7, "軸1流2-8=7ペア")
    # 存在しないrankのスキップ(6頭立てで 1x7+ は空)
    nb6 = {r: 10 + r for r in range(1, 7)}
    check(atom_pairs("人1x7+", nb6, 6) == [], "6頭で人1x7+=空")

    # 消し(相手を単勝60倍超で除外): rank4(ban14) を 80倍 で消す
    odds = {10 + r: 5.0 for r in range(1, 9)}
    odds[14] = 80.0
    pairs = atom_pairs("人1x4-6", nb, n)
    on = screen_pairs(pairs, odds)
    check(len(pairs) == 3 and len(on) == 2, "消しON: rank4(80倍)除外→3→2ペア")
    check(all(14 not in p for p in on), "消しON: ban14 が相手から消える")
    # 60倍ちょうどは残す(">"厳密)
    odds2 = dict.fromkeys(nb.values(), 5.0); odds2[14] = 60.0
    check(len(screen_pairs(pairs, odds2)) == 3, "60倍ちょうどは残す(超のみ消し)")

    # 的中判定(2頭とも3着内)
    chaku = {11: 1, 12: 5, 13: 2, 14: 9}
    check(wide_hit(frozenset({11, 13}), chaku), "的中: 1着&2着=両3着内")
    check(not wide_hit(frozenset({11, 12}), chaku), "非的中: 相手5着")

    # HR清算
    wide_pay = {frozenset({11, 13}): 500, frozenset({12, 13}): 300}
    inv, ret, npts, nhit = settle_pairs(
        [frozenset({11, 13}), frozenset({11, 12})], wide_pay)
    check(inv == 200 and ret == 500 and npts == 2 and nhit == 1,
          "清算: 2点200円投下→当り1本500円払戻")

    # spec 列挙数(母数)
    specs = enumerate_specs()
    check(len(specs) == 62, "条件数/アトム=62(実=%d)" % len(specs))
    check(len(ATOMS) * len(specs) == 558, "総セル=558")

    # permutation 決定性(seed再現)
    a = np.random.default_rng(0).permutation(7)
    b = np.random.default_rng(0).permutation(7)
    check(list(a) == list(b), "permutation seed再現")

    # 帰無検定: ランダムな確認群で候補1つ→生存数分布が正常(0以上, 有限)
    conf_fake = []
    rng = np.random.default_rng(1)
    for _ in range(200):
        shape = SHAPES[rng.integers(len(SHAPES))]
        band = BANDS[rng.integers(len(BANDS))]
        surf = SURFS[rng.integers(len(SURFS))]
        # ワイド的ペイオフ: 平均<100(控除の壁)。1点。
        ret = 260.0 if rng.random() < 0.30 else 0.0
        arec = {a: {"OFF": (100, ret, 1, 1 if ret > 0 else 0),
                    "ON": (100, ret, 1, 1 if ret > 0 else 0)} for a in ATOMS}
        conf_fake.append(dict(shape=shape, band=band, surf=surf, atoms=arec))
    groups = build_conf_groups(conf_fake)
    cand = [dict(atom="人1-2", mode="OFF", spec={"a": "一強"}, survivor=False)]
    nt = null_test(cand, groups, n_perm=200, seed=3)
    check(0 <= nt["mean"] <= 1 and nt["p95"] >= 0, "帰無: 生存数分布(平均%.2f p95%.0f)正常" % (nt["mean"], nt["p95"]))
    # marginal(spec={})は d 無し→OFF, 全レース一致
    agg = aggregate_cell(conf_fake, "人1-2", {})
    check(agg["npts"] == 200, "marginal=全200レース計上")

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ==========================================================================
def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    if not os.path.exists(DB):
        print("DB無し:", DB)
        return
    res = run()
    write_outputs(res)
    write_ledger(res)
    nt = res["null_test"]
    print("=== wide_casesplit ===")
    print("母数 %d セル / 候補 %d / 生存 %d"
          % (res["grid"]["total_cells"], res["n_candidates"], res["n_survivors"]))
    print("帰無(確認窓シャッフル×%d): 偶然生存 平均%.2f 95%%ile%.0f 99%%ile%.0f p=%.3f"
          % (nt["n_perm"], nt["mean"], nt["p95"], nt["p99"], nt["p_value"]))
    print("-> results/wide_casesplit.{json,md} + trial_ledger.csv")


if __name__ == "__main__":
    main()
