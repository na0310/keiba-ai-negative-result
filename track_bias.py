# -*- coding: utf-8 -*-
"""当日トラックバイアス指標(学習でなく当日データから算出する指標)。

考え方:
  ・バイアスは「その日・その馬場で先に行われたレースの結果」にだけ表れる当日固有の条件。
    朝の出馬表・オッズには織り込めない=新鮮な情報になりうる。
  ・対象レース(例:函館11R)より前に終わったレース(R1〜R10)の確定結果から:
      - 脚質バイアス: 3着内馬は平均より「前」にいたか「後」にいたか(4角通過順位)
      - 枠バイアス  : 3着内馬は平均より「内」か「外」か(馬番)
    を測り、対象馬の脚質/枠と突き合わせて「バイアス適性」を出す。
  ・モデルには入れない。ボードに“指標”として表示し、人間の最終判断を助ける。

使い方:
  python track_bias.py --day 20260621 --jyo 02            # その日その場のバイアス読み(全R)
  python track_bias.py --day 20260621 --jyo 02 --before 11 # R11より前のRだけで測る(本番想定)
  python track_bias.py --validate                          # 枠バイアスの予測力を全DBで検証(リーク無)
"""
import sqlite3
import argparse
import json
import os
from collections import defaultdict

DB = r".\jv_race.db"
BASELINE = r".\assembled\track_baseline.json"


def bs(b, pos, ln):
    return bytes(b[pos - 1:pos - 1 + ln])


def f(b, pos, ln):
    return bs(b, pos, ln).decode("cp932", "replace").strip()


def i(b, pos, ln):
    s = f(b, pos, ln)
    return int(s) if s.isdigit() else None


def fukuline(n):
    return 3 if n >= 8 else (2 if n >= 5 else 0)


def course_of(ra):
    t = i(ra, 706, 2)
    if t is None:
        return "芝"
    return "ダ" if 23 <= t <= 29 else ("障" if t >= 50 else "芝")


def race_no(ra):
    return i(ra, 26, 2)


def load_day(con, day, jyo):
    """その日その場の確定レース → [{race,course,dist,n,horses:[{umaban,chaku,kado4,ninki}]}]"""
    out = []
    for rk, raw in con.execute("SELECT racekey,raw FROM ra WHERE date=?", (day,)):
        if f(raw, 20, 2) != jyo:
            continue
        n = i(raw, 884, 2) or 0
        horses = []
        for (s,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
            ch = i(s, 335, 2)
            if not ch or ch <= 0:
                continue  # 未確定/取消
            horses.append({"umaban": i(s, 29, 2), "chaku": ch, "ketto": f(s, 31, 10),
                           "kado4": i(s, 358, 2), "ninki": i(s, 364, 2)})
        if len(horses) < 5:
            continue
        nn = max(n, len(horses))
        out.append({"race": race_no(raw), "course": course_of(raw), "jyo": jyo,
                    "dist": i(raw, 698, 4), "n": nn, "horses": horses})
    out.sort(key=lambda r: r["race"] or 0)
    return out


def distband(dist):
    if not dist:
        return "?"
    if dist < 1400:
        return "短"
    if dist < 1800:
        return "マ"
    if dist < 2200:
        return "中"
    return "長"


def _mean(x):
    return sum(x) / len(x) if x else None


def race_bias(r):
    """1レース → (run, waku)。
    run  = 平均4角位置(全馬) - 平均4角位置(3着内馬)。 正=前残り / 負=差し有利。
    waku = 平均馬番位置(全馬) - 平均馬番位置(3着内馬)。 正=内有利 / 負=外有利。
    位置は (順位-1)/(頭数-1) で 0(最前/最内)〜1(最後/最外) に正規化。"""
    n = r["n"]
    if n < 2:
        return None, None
    line = fukuline(n)
    if not line:
        return None, None
    all4, pl4, allw, plw = [], [], [], []
    for h in r["horses"]:
        if h["kado4"]:
            p4 = (h["kado4"] - 1) / (n - 1)
            all4.append(p4)
            if h["chaku"] <= line:
                pl4.append(p4)
        if h["umaban"]:
            pw = (h["umaban"] - 1) / (n - 1)
            allw.append(pw)
            if h["chaku"] <= line:
                plw.append(pw)
    run = (_mean(all4) - _mean(pl4)) if all4 and pl4 else None
    waku = (_mean(allw) - _mean(plw)) if allw and plw else None
    return run, waku


def build_baseline(con, save=True):
    """全DBから (場,馬場,距離帯) ごとの per-race バイアスの平常水準(平均)を作る。
    これを引くことで『その日が平常比でどれだけ前/差し・内/外か』= 当日固有のバイアスを分離する。"""
    acc = defaultdict(lambda: {"run": [], "waku": []})
    dates = [x[0] for x in con.execute("SELECT DISTINCT date FROM ra").fetchall()]
    for day in dates:
        for jyo in ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10"):
            for r in load_day(con, day, jyo):
                if r["course"] == "障":
                    continue
                key = "%s|%s|%s" % (jyo, r["course"], distband(r["dist"]))
                ru, wa = race_bias(r)
                if ru is not None:
                    acc[key]["run"].append(ru)
                if wa is not None:
                    acc[key]["waku"].append(wa)
    base = {}
    for k, v in acc.items():
        if len(v["run"]) >= 20:
            base[k] = {"run": _mean(v["run"]), "waku": _mean(v["waku"]),
                       "n": len(v["run"])}
    if save:
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        json.dump(base, open(BASELINE, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    return base


def load_baseline(con):
    if os.path.exists(BASELINE):
        return json.load(open(BASELINE, encoding="utf-8"))
    return build_baseline(con)


def measure_bias(races, base=None):
    """races(同一馬場) → 平常比の脚質/枠バイアス(deviation)。
    base があれば各レースから (場,馬場,距離帯) の平常値を引いた偏差を平均=当日固有のバイアス。
    base が None なら生の平均(参考)。"""
    devr, devw, rawr, raww = [], [], [], []
    npl = 0
    for r in races:
        ru, wa = race_bias(r)
        line = fukuline(r["n"])
        if line:
            npl += sum(1 for h in r["horses"] if h["chaku"] <= line)
        bk = base.get("%s|%s|%s" % (r.get("jyo", "?"), r["course"], distband(r["dist"]))) if base else None
        if ru is not None:
            rawr.append(ru)
            devr.append(ru - bk["run"] if bk else ru)
        if wa is not None:
            raww.append(wa)
            devw.append(wa - bk["waku"] if bk else wa)
    return {"run": _mean(devr), "waku": _mean(devw),
            "raw_run": _mean(rawr), "raw_waku": _mean(raww),
            "n_races": len(races), "n_placed": npl}


def verbal(run, waku):
    """平常比(deviation)の言語化。"""
    def lab(v, hi, lo):
        if v is None:
            return "データ不足"
        a = abs(v)
        if a < 0.025:
            return "平常並み"
        s = "強い" if a >= 0.06 else "やや"
        return s + hi if v > 0 else s + lo
    return lab(run, "前残り(平常比・先行有利)", "差し・追込が届く(平常比)"), \
        lab(waku, "内枠有利(平常比)", "外枠有利(平常比)")


def cmd_readout(con, day, jyo, before):
    base = load_baseline(con)
    races = load_day(con, day, jyo)
    if before:
        races = [r for r in races if (r["race"] or 99) < before]
    jyoname = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
               "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}.get(jyo, jyo)
    title = "%s %s" % (day, jyoname)
    if before:
        title += " (R%d より前で測定)" % before
    print("=== 当日トラックバイアス(平常比): %s ===" % title)
    for surf in ("芝", "ダ"):
        rs = [r for r in races if r["course"] == surf]
        if not rs:
            continue
        b = measure_bias(rs, base)
        vr, vw = verbal(b["run"], b["waku"])
        print("\n[%s] 対象%dレース / 3着内サンプル%d頭" % (surf, b["n_races"], b["n_placed"]))
        print("  脚質バイアス: 平常比%+.3f  → %s" % (b["run"] or 0, vr))
        print("  枠バイアス  : 平常比%+.3f  → %s" % (b["waku"] or 0, vw))
        print("  (参考・生値: 脚質%+.3f / 枠%+.3f)" % (b["raw_run"] or 0, b["raw_waku"] or 0))
        rr = sorted(set(r["race"] for r in rs))
        print("  使用R: %s" % " ".join("%dR" % x for x in rr))


def cmd_validate(con):
    """枠バイアスの予測力(リーク無)。馬番は事前に分かるので検証可能。
    各(日,場,馬場)で「先行レース群」から枠バイアスを測り、後続レースで
    枠バイアスに沿う側(内有利日なら内枠)の馬と逆側の馬の3着内率を比較。"""
    base = load_baseline(con)
    dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM ra ORDER BY date").fetchall()]
    wk = {"align": [0, 0], "against": [0, 0], "flat": [0, 0]}
    rn = {"align": [0, 0], "against": [0, 0], "flat": [0, 0]}
    hist = defaultdict(lambda: [0.0, 0])   # ketto -> [sum normpos4, n]  (前日までの脚質)
    days = 0
    for day in dates:
        day_races = []  # (race) その日の全レース(履歴更新用)
        for jyo in ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10"):
            races = load_day(con, day, jyo)
            day_races += races
            for surf in ("芝", "ダ"):
                rs = [r for r in races if r["course"] == surf]
                if len(rs) < 6:
                    continue
                days += 1
                half = len(rs) // 2
                b = measure_bias(rs[:half], base)
                wbias, rbias = b["waku"], b["run"]
                for r in rs[half:]:
                    n = r["n"]
                    line = fukuline(n)
                    if n < 2 or not line:
                        continue
                    for h in r["horses"]:
                        placed = 1 if h["chaku"] <= line else 0
                        # --- 枠バイアス(馬番=事前既知でリーク無) ---
                        if h["umaban"] and wbias is not None:
                            side = (h["umaban"] - 1) / (n - 1) - 0.5  # 負=内
                            if abs(wbias) < 0.04:
                                bucket = "flat"
                            else:
                                bucket = "align" if ((side < 0) == (wbias > 0)) else "against"
                            wk[bucket][0] += 1
                            wk[bucket][1] += placed
                        # --- 脚質バイアス(過去走の脚質=前日まで=リーク無) ---
                        hh = hist[h["ketto"]]
                        if hh[1] >= 3 and rbias is not None:
                            style = hh[0] / hh[1]      # 0=逃げ先行型, 1=差し追込型
                            fwd = style < 0.5          # 先行型か
                            if abs(rbias) < 0.04:
                                bucket = "flat"
                            else:
                                # rbias>0 前残り日 → 先行型(fwd)がalign
                                bucket = "align" if (fwd == (rbias > 0)) else "against"
                            rn[bucket][0] += 1
                            rn[bucket][1] += placed
        # 一日終了後に履歴更新(当日のテストレースには使わない=リーク無)
        for r in day_races:
            if r["n"] < 2:
                continue
            for h in r["horses"]:
                if h["kado4"]:
                    hist[h["ketto"]][0] += (h["kado4"] - 1) / (r["n"] - 1)
                    hist[h["ketto"]][1] += 1

    def rate(x):
        return 100 * x[1] / x[0] if x[0] else 0
    print("=== トラックバイアスの予測力検証(先行Rで測定→後続Rで的中するか・全てリーク無)===")
    print("  対象(日×場×馬場)=%d\n" % days)
    print("【枠バイアス】馬番=事前既知")
    print("  順方向の馬(内有利日の内枠 等): 3着内率 %.1f%% (%d走)" % (rate(wk["align"]), wk["align"][0]))
    print("  逆方向の馬                   : 3着内率 %.1f%% (%d走)" % (rate(wk["against"]), wk["against"][0]))
    print("  フラット日                   : 3着内率 %.1f%% (%d走)" % (rate(wk["flat"]), wk["flat"][0]))
    print("  → 順方向-逆方向 = %+.1f pt" % (rate(wk["align"]) - rate(wk["against"])))
    print("\n【脚質バイアス】各馬の脚質=前日までの過去走4角位置(3走以上)")
    print("  順方向の馬(前残り日の先行型 等): 3着内率 %.1f%% (%d走)" % (rate(rn["align"]), rn["align"][0]))
    print("  逆方向の馬                     : 3着内率 %.1f%% (%d走)" % (rate(rn["against"]), rn["against"][0]))
    print("  フラット日                     : 3着内率 %.1f%% (%d走)" % (rate(rn["flat"]), rn["flat"][0]))
    print("  → 順方向-逆方向 = %+.1f pt" % (rate(rn["align"]) - rate(rn["against"])))


# ============ GUI/ボード連携API ============
JYO_NAME2CD = {"札幌": "01", "函館": "02", "福島": "03", "新潟": "04", "東京": "05",
               "中山": "06", "中京": "07", "京都": "08", "阪神": "09", "小倉": "10"}


def style_label(style):
    """0=最前(逃げ)〜1=最後方(追込) の平均位置 → 脚質ラベル。"""
    if style is None:
        return "?", None
    if style < 0.30:
        return "逃げ・先行", style
    if style < 0.48:
        return "先行", style
    if style < 0.64:
        return "中団", style
    if style < 0.80:
        return "差し", style
    return "追込", style


def horse_style(con, bamei, before_date, n=10):
    """馬名 → 直近n走(before_dateより前)の平均4角位置(0=前,1=後)。3走未満はNone。"""
    if not bamei:
        return None
    rows = con.execute(
        "SELECT se.raw, ra.raw FROM se JOIN ra ON se.racekey=ra.racekey "
        "WHERE se.bamei=? AND se.date<? ORDER BY se.date DESC LIMIT ?",
        (bamei, before_date, n)).fetchall()
    vals = []
    for sraw, rraw in rows:
        k4 = i(sraw, 358, 2)
        nf = i(rraw, 884, 2) or 0
        ch = i(sraw, 335, 2)
        if k4 and ch and ch > 0 and nf > 1:
            vals.append((k4 - 1) / (nf - 1))
    if len(vals) < 3:
        return None
    return sum(vals) / len(vals)


def day_bias_db(con, day, jyo, before_R=0, base=None):
    """その日・その場の確定済み先行レースから 芝/ダ の当日バイアス(平常比)を返す。
    結果未取得(出馬表のみ)なら各サーフェス None。"""
    if base is None:
        base = load_baseline(con)
    races = [r for r in load_day(con, day, jyo) if r["course"] in ("芝", "ダ")]
    if before_R:
        races = [r for r in races if (r["race"] or 99) < before_R]
    out = {}
    for surf in ("芝", "ダ"):
        rs = [r for r in races if r["course"] == surf]
        if not rs:
            out[surf] = None
            continue
        b = measure_bias(rs, base)
        vr, vw = verbal(b["run"], b["waku"])
        out[surf] = {"run": b["run"], "waku": b["waku"], "run_txt": vr, "waku_txt": vw,
                     "n_races": b["n_races"], "n_placed": b["n_placed"]}
    return out


def adequacy(style, umaban, nfield, bias, thr=0.04):
    """各馬の脚質/枠 と 当日バイアス → 適性タグ(◎○△✕)と理由。
    bias = {'run':float,'waku':float} (平常比)。データ不足は '-'。"""
    if bias is None or style is None or not umaban or not nfield or nfield < 2:
        return "-", ""
    score = 0
    why = []
    run, waku = bias.get("run"), bias.get("waku")
    if run is not None and abs(run) >= thr:
        fwd = style < 0.5
        fav_fwd = run > 0          # 前残り日
        if fwd == fav_fwd:
            score += 1
            why.append("脚質○")
        else:
            score -= 1
            why.append("脚質×")
    if waku is not None and abs(waku) >= thr:
        inside = (umaban - 1) / (nfield - 1) < 0.5
        fav_inside = waku > 0      # 内有利日
        if inside == fav_inside:
            score += 1
            why.append("枠○")
        else:
            score -= 1
            why.append("枠×")
    if not why:
        return "—", "当日バイアス薄"
    tag = "◎" if score >= 2 else ("○" if score == 1 else ("✕" if score < 0 else "△"))
    return tag, "/".join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day")
    ap.add_argument("--jyo")
    ap.add_argument("--before", type=int, default=0)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="平常水準を再計算して保存")
    a = ap.parse_args()
    con = sqlite3.connect(DB)
    if a.baseline:
        b = build_baseline(con)
        print("平常水準を保存: %s (%dキー)" % (BASELINE, len(b)))
    elif a.validate:
        cmd_validate(con)
    else:
        cmd_readout(con, a.day, a.jyo, a.before)
    con.close()


if __name__ == "__main__":
    main()
