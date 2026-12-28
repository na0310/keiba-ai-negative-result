# -*- coding: utf-8 -*-
"""JV-Link から出馬表(出走馬名表/出馬表)を取得し、モデル用カードを生成する(開発中)。★32bit Python専用(COM呼び出し時)。

Stage1: PCI計算関数＋自己テスト、JV-Linkからの出走馬(SE/RA)取得とバイトパース。
将来: 前走辿り(蓄積RACE→DB)、UM(父/母父)結合、47列出力、全レース対応。

レコードは全角混在のため、JVReadが返す文字列を cp932 バイト列に戻し、1始まりバイト位置でスライスして各フィールドを個別デコードする(O1オッズのstrスライスとは異なる)。

usage:
  python jv_card.py --selftest                 # PCI式を 627hakodate1.csv 16頭で検算(COM不要)
  python jv_card.py --entries 202606270201     # JV-Linkで1レースの出走馬を取得・表示(32bit, 発売中)
  python jv_card.py --verify-prev2 20260301 1  # live出馬表不要: 蓄積RACE(既DL)を馬名照合し
                                               #   前距離/前PCI/前RPCIを 627hakodate1.csv とdiff(狭い期間用)
  python jv_card.py --setup-dl 20260101        # 蓄積RACEの指定期間を option=4 でローカルDLのみ(広い履歴の準備)
  python jv_card.py --build-db 20260301        # 蓄積RACEを子プロセス分割でSQLite(jv_race.db)へ全期間バルク格納
                                               #   (32bitのJVGetsリーク回避; option=1=通常データ=DL済みローカル読取)
                                               #   ★カーソル(.last)は受信MakeDate最大でのみ前進(開催日で進めない=穴防止)
  python jv_card.py --build-week               # ★今週データ(JVOpen option=2)で当該週のRA/SE/HR/O1-O6を再取得しDBへ
                                               #   INSERT OR REPLACE。過去日(昨日以前)の確定着順/払戻が通常データ(option=1)
                                               #   /セットアップ(option=4)で落ちてこない穴を、JV-Linkの正規手段=今週データで埋める。
                                               #   ★fromtimeは全0固定(週スコープはoption=2側が決定/公式サンプル準拠)、通常データ用
                                               #   カーソル(.last)は前進させない(同一週を丸ごと取り直すため)。 [週開始日][no-o6]は任意。
  python jv_card.py --check-gaps               # 確定結果(着順/払戻)が欠けた開催日を検知(COM不要・SQLite読取のみ)
                                               #   odds_ts/bet_logの痕跡・出馬表・土日カレンダーとra収録日を突合
                                               #   穴埋め: 直近週(昨日以前)=(TARGET閉→) --build-week [今週データ]
                                               #          古い期間=(TARGET閉→) --setup-dl <日> → --build-db <日> (前走辿り用の歴史)
  python jv_card.py --setup-dl 20260101 SLOP   # 調教(坂路SLOP/ウッドWOOD)を option=4 でローカルDLのみ
  python jv_card.py --build-training 20260101  # 調教データ(SLOP=坂路HC/WOOD=ウッドWC)を生バイトでtrainingテーブルへ蓄積
                                               #   (子プロセス分割でリーク回避; パースは将来)
  python jv_card.py --verify-db                # 上記DBから前走辿りを全期間検証(COM不要・リーク無し)
  python jv_card.py --settle bet_log.csv       # 前向き台帳を(race_id,馬番)でDB突合し確定着順/実払戻を記帳(COM不要)
  python jv_card.py --assemble-race 20260627 02 01 out.csv  # DBから函館6/27 1Rの47列カード生成(父母父=all3.csv)
  python jv_card.py --assemble-day  20260627 outdir/        # DB収録分の その日の全レースを一括カード化(COM不要)
  python jv_card.py --assemble-live 20260628 outdir/        # 0B15(速報出馬表)から その日の全レースを一括(未来日/前日用, 32bit)
  python jv_card.py --diff-cards A.csv B.csv    # 47列カードを馬名で列単位diff(TARGET版と照合・検証用)
"""
import sys
import csv
import os
import sqlite3

# ---- PCI / RPCI ----
def pci(time_s, agari_s, dist):
    """走破タイム[秒]・上がり3F[秒]・距離[m] → PCI。TARGET式。"""
    if not (time_s and agari_s and dist and dist > 600 and agari_s > 0):
        return None
    ave3f = (time_s - agari_s) * 600.0 / (dist - 600.0)
    return round(ave3f / agari_s * 100.0 - 50.0, 1)


# ---- cp932 バイト・パースのヘルパ ----
def to_bytes(buff):
    """JVReadが返す文字列を生バイトに戻す。pywin32はJV-LinkのバイトをCP1252で文字列化
    する(1バイト=1文字, len維持)ため、CP1252で逆変換すると元バイトをほぼ復元できる
    (CP1252未定義の5バイトのみ0x3Fに化けるが、カタカナ馬名は0x83先頭で安全)。"""
    if isinstance(buff, (bytes, bytearray)):
        return bytes(buff)
    return buff.encode("cp1252", errors="replace")


def bs(b, pos, ln):          # 1始まり位置で生バイト
    return b[pos - 1:pos - 1 + ln]


def fstr(b, pos, ln):        # 文字列(cp932)→strip
    return bs(b, pos, ln).decode("cp932", "replace").strip()


def fnum(b, pos, ln):        # 数字文字列→strip
    return bs(b, pos, ln).decode("cp932", "replace").strip()


def time_to_sec(t):
    """SE.Time '1350' = 1分35秒0 → 95.0 。3桁(SSt)にも対応。"""
    t = (t or "").strip()
    if not t.isdigit():
        return None
    if len(t) == 4:           # MSSt
        return int(t[0]) * 60 + int(t[1:3]) + int(t[3]) / 10.0
    if len(t) == 3:           # SSt (上がり等)
        return int(t[0:2]) + int(t[2]) / 10.0
    return None


def haron_to_sec(h):
    """HaronTimeL3 '342' → 34.2"""
    h = (h or "").strip()
    return int(h) / 10.0 if h.isdigit() else None


# ---- SE / RA パーサ(出馬表に必要な項目) ----
def parse_se(b):
    return {
        "kubun": fnum(b, 3, 1),
        "waku": fnum(b, 28, 1),
        "umaban": fnum(b, 29, 2),
        "ketto": fnum(b, 31, 10),
        "bamei": fstr(b, 41, 36),
        "sei": fnum(b, 79, 1),
        "age": fnum(b, 83, 2),
        "chokyoshi": fstr(b, 91, 8),
        "kinryo": fnum(b, 289, 3),     # 0.1kg
        "kishu": fstr(b, 307, 8),
        # 成績(前走として使う時)
        "chaku": fnum(b, 335, 2),
        "time": fnum(b, 339, 4),
        "kado4": fnum(b, 358, 2),
        "ninki": fnum(b, 364, 2),
        "agari3f": fnum(b, 391, 3),
        "timediff": fnum(b, 532, 4),
    }


def parse_ra(b):
    return {
        "kubun": fnum(b, 3, 1),
        "year": fnum(b, 12, 4),
        "monthday": fnum(b, 16, 4),
        "jyo": fnum(b, 20, 2),
        "race": fnum(b, 26, 2),
        "kyori": fnum(b, 698, 4),
        "syusso": fnum(b, 884, 2),
        "race_agari3f": fnum(b, 976, 3),
    }


# ---- JV-Link 取得 ----
RT_RC_SEEN = set()   # このプロセスで観測した JVRTOpen の rc(認証系エラーの検知用)


def fetch_records(dataspec, raceid):
    import win32com.client
    jv = win32com.client.Dispatch("JVDTLab.JVLink")
    rc = jv.JVInit("UNKNOWN")
    if rc != 0:
        raise RuntimeError("JVInit rc=%s" % rc)
    rc = jv.JVRTOpen(dataspec, raceid)
    RT_RC_SEEN.add(rc)
    print("JVRTOpen('%s','%s') rc=%s" % (dataspec, raceid, rc))
    recs = []
    if rc == 0:
        # JVGets は (バイト数, memoryview=生Shift-JISバイト, ファイル名) を返す。
        # JVRead(文字列)はpywin32がcp1252化して漢字/長音符を欠落させるため使わない。
        buf = bytearray(150000)
        guard = 0
        while True:
            guard += 1
            if guard > 30000:
                break
            try:
                ret = jv.JVGets(buf, len(buf), "")
            except Exception as e:
                print("JVGets exception:", repr(e)); break
            code = ret[0]
            if code == 0:
                break
            if code == -1:
                continue
            if code < 0:
                print("JVGets stop code=%s" % code); break
            recs.append(bytes(ret[1])[:code])
    try:
        jv.JVClose()
    except Exception:
        pass
    return recs


def fetch_accum(dataspec, fromtime, option=1, max_records=None, progress=True,
                keep_kinds=None, max_calls=None):
    """蓄積データ取得: JVOpen→(ダウンロード待ち)→JVGetsループ。生バイトのレコードlist。
    keep_kinds={b"RA",b"SE"} を渡すと、その種別だけ保持し巨大なオッズ/票数(O6/H6等)は破棄。
    max_calls: JVGets呼び出し回数の上限。pywin32のJVGetsは1呼び出しごとに約バッファ分メモリを
      リークするため(32bit≒2GB上限)、上限に達したら読めた分で打ち切る=ハードクラッシュ回避。"""
    import win32com.client
    import time
    # JVOpen の fromtime は YYYYMMDDhhmmss(14桁)必須。8桁(YYYYMMDD)なら 000000 補完。
    fromtime = str(fromtime).strip()
    if fromtime.isdigit() and len(fromtime) == 8:
        fromtime += "000000"
    jv = win32com.client.Dispatch("JVDTLab.JVLink")
    if jv.JVInit("UNKNOWN") != 0:
        raise RuntimeError("JVInit失敗")
    ret = jv.JVOpen(dataspec, fromtime, option, 0, 0, "")
    rc = ret[0] if isinstance(ret, tuple) else ret
    readcount = ret[1] if isinstance(ret, tuple) and len(ret) > 1 else None
    dlcount = ret[2] if isinstance(ret, tuple) and len(ret) > 2 else None
    print("JVOpen('%s','%s',opt=%s) rc=%s readcount=%s dlcount=%s" %
          (dataspec, fromtime, option, rc, readcount, dlcount), flush=True)
    if rc != 0:
        try: jv.JVClose()
        except Exception: pass
        return [], rc
    # ダウンロード待ち
    if dlcount:
        waited = 0
        while waited < 600:
            st = jv.JVStatus()
            if st < 0:
                print("JVStatus err", st); break
            if st >= dlcount:
                break
            if progress:
                print("  download %s/%s (待ち%ss)..." % (st, dlcount, waited), flush=True)
            time.sleep(1); waited += 1
    recs = []
    buf = bytearray(160000)          # 最大級レコード(H6=約103KB)に余裕。大きすぎるとリークが速く上限到達
    g = 0
    neg3 = 0                          # 連続 -3(DL進行中)カウンタ
    print("  JVGets読み取り開始...", flush=True)
    while True:
        g += 1
        if max_calls and g > max_calls:
            print("  max_calls %d 到達(32bitメモリ保護)→読めた分で打ち切り recs=%d" %
                  (max_calls, len(recs)), flush=True)
            break
        if g > 5000000:
            break
        try:
            ret = jv.JVGets(buf, len(buf), "")
        except Exception as e:
            print("  JVGets例外 g=%d recs=%d: %r" % (g, len(recs), e), flush=True)
            break
        code = ret[0]
        if code == 0:
            break
        if code == -1:
            continue
        if code == -3:
            neg3 += 1
            if neg3 == 1:
                print("  code=-3(DL進行中/未完?) 待機開始 g=%d recs=%d" % (g, len(recs)), flush=True)
            if neg3 > 30:
                print("  code=-3が30s継続=DL未完の可能性。読めた分で打ち切り recs=%d" % len(recs), flush=True)
                break
            time.sleep(1); continue
        neg3 = 0
        if code < 0:
            print("  JVGets stop code=%s g=%d recs=%d" % (code, g, len(recs)), flush=True)
            break
        if ret[1] is None:
            continue
        kind = bytes(ret[1][:2])                 # 先頭2バイト=レコード種別(巨大化前に判定)
        if keep_kinds is not None and kind not in keep_kinds:
            continue                             # O6=83KB/H6=100KB等は materialize せず破棄
        recs.append(bytes(ret[1])[:code])
        if progress and (len(recs) <= 3 or len(recs) % 1000 == 0):
            print("  keep %d 件目 (g=%d, 種別=%s)" %
                  (len(recs), g, kind.decode("ascii", "replace")), flush=True)
        if max_records and len(recs) >= max_records:
            print("  max_records %d 到達で打ち切り" % max_records, flush=True)
            break
    print("  読み取り終了 recs=%d" % len(recs), flush=True)
    try:
        jv.JVClose()
    except Exception:
        pass
    return recs, rc


def cmd_accum_probe(fromtime):
    recs, rc = fetch_accum("RACE", fromtime, option=1, max_records=4000)
    ra = [r for r in recs if r[:2] == b"RA"]
    se = [r for r in recs if r[:2] == b"SE"]
    kinds = {}
    for r in recs:
        kinds[r[:2]] = kinds.get(r[:2], 0) + 1
    print("records=%d 種別=%s" % (len(recs), {k.decode(): v for k, v in kinds.items()}))
    out = r".\assembled\jv_accum_probe.txt"
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("fromtime=%s records=%d RA=%d SE=%d 種別=%s\n" %
                (fromtime, len(recs), len(ra), len(se), {k.decode(): v for k, v in kinds.items()}))
        f.write("--- SEサンプル(先頭10頭) ---\n")
        for r in se[:10]:
            h = parse_se(r)
            f.write("%s%s%s R%s 馬番%s %s 着%s Time%s 上%s 人%s\n" %
                    (parse_ra_key(r), "", "", "", h["umaban"], h["bamei"],
                     h["chaku"], h["time"], h["agari3f"], h["ninki"]))
    print("-> %s" % out)


def parse_ra_key(b):
    return "%s/%s 場%s R%s" % (fnum(b, 12, 4), fnum(b, 16, 4), fnum(b, 20, 2), fnum(b, 26, 2))


def _card_prev_map():
    """627hakodate1.csv: 馬名 -> (前距離, 前走平均1F, 前上り3F, 前PCI, 前RPCI)"""
    p = r".\627hakodate1.csv"
    m = {}
    with open(p, encoding="cp932", newline="") as f:
        for r in list(csv.reader(f))[1:]:
            if len(r) > 39 and r[3].strip():
                m[r[3].strip()] = tuple(r[i] for i in (20, 35, 36, 38, 39))
    return m


def cmd_verify_prev(raceid, fromtime):
    import os
    tdate = raceid[:8]   # YYYYMMDD
    # 1) 出走馬(0B15)
    erecs = fetch_records("0B15", raceid)
    entries = [parse_se(r) for r in erecs if r[:2] == b"SE"]
    print("出走馬 %d頭" % len(entries), flush=True)
    # 2) 蓄積RACE
    arecs, rc = fetch_accum("RACE", fromtime, option=4)
    ra_by_key, se_by_key, se_by_ketto = {}, {}, {}
    for r in arecs:
        k = bytes(r[11:27])
        if r[:2] == b"RA":
            ra_by_key[k] = r
        elif r[:2] == b"SE":
            se_by_key.setdefault(k, []).append(r)
            se_by_ketto.setdefault(fnum(r, 31, 10), []).append((fnum(r, 12, 8), r, k))
    print("蓄積: RA=%d SE=%d 馬=%d" % (len(ra_by_key), sum(len(v) for v in se_by_key.values()), len(se_by_ketto)), flush=True)
    card = _card_prev_map()

    lines = ["馬名 / 前走(JV) / 前PCI計 vs 表 / 前RPCI計 vs 表"]
    okp = okr = tot = 0
    for h in sorted(entries, key=lambda x: int(x["umaban"]) if x["umaban"].isdigit() else 0):
        nm = h["bamei"]
        races = [x for x in se_by_ketto.get(h["ketto"], []) if x[0] < tdate]
        if not races:
            lines.append("%s : 前走が窓内に無し" % nm); continue
        races.sort(key=lambda x: x[0], reverse=True)
        pdate, pse, pkey = races[0]
        pra = ra_by_key.get(pkey)
        ph = parse_se(pse)
        dist = int(fnum(pra, 698, 4)) if (pra and fnum(pra, 698, 4).isdigit()) else None
        t = time_to_sec(ph["time"]); a = haron_to_sec(ph["agari3f"])
        cpci = pci(t, a, dist) if (t and a and dist) else None
        # RPCI: 前走の1着馬Time + 前走RAのレース後半3F
        rpci = None
        if pra:
            ra_l3 = haron_to_sec(parse_ra(pra)["race_agari3f"])
            win = None
            for s in se_by_key.get(pkey, []):
                if fnum(s, 335, 2) == "01":
                    win = time_to_sec(parse_se(s)["time"]); break
            if win and ra_l3 and dist:
                rpci = pci(win, ra_l3, dist)
        exp = card.get(nm)
        epci = float(exp[3]) if exp and exp[3].replace('.', '').strip() else None
        erpci = float(exp[4]) if exp and exp[4].replace('.', '').strip() else None
        tot += 1
        pmark = rmark = ""
        if cpci is not None and epci is not None:
            if abs(cpci - epci) <= 0.2: okp += 1; pmark = "OK"
            else: pmark = "差%.1f" % (cpci - epci)
        if rpci is not None and erpci is not None:
            if abs(rpci - erpci) <= 0.2: okr += 1; rmark = "OK"
            else: rmark = "差%.1f" % (rpci - erpci)
        lines.append("%-16s 前走%s 距離%s 着%s | PCI %s vs %s %s | RPCI %s vs %s %s" %
                     (nm, pdate, dist, ph["chaku"], cpci, epci, pmark, rpci, erpci, rmark))
    lines.append("\nPCI一致 %d/%d, RPCI一致 %d/%d" % (okp, tot, okr, tot))
    out = r".\assembled\jv_verify_prev.txt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("PCI一致 %d/%d, RPCI一致 %d/%d -> %s" % (okp, tot, okr, tot, out))


# ---- 蓄積RACEのインデックス & 前走特徴(assemblerと検証で共用) ----
def index_accum(arecs):
    """蓄積RACEレコード群 → レース/馬の参照インデックス。
    レースキー=共通ヘッダの 開催年月日+場+回+日+R (1始まりpos12..27 = bytes[11:27])。"""
    ra_by_key, se_by_key, se_by_ketto, se_by_name = {}, {}, {}, {}
    for r in arecs:
        if r[:2] == b"RA":
            ra_by_key[bytes(r[11:27])] = r
        elif r[:2] == b"SE":
            k = bytes(r[11:27])
            d = fnum(r, 12, 8)                 # 開催年月日 YYYYMMDD
            se_by_key.setdefault(k, []).append(r)
            se_by_ketto.setdefault(fnum(r, 31, 10), []).append((d, r, k))
            se_by_name.setdefault(fstr(r, 41, 36), []).append((d, r, k))
    return {"ra": ra_by_key, "se_by_key": se_by_key,
            "se_by_ketto": se_by_ketto, "se_by_name": se_by_name}


def prev_features(idx, target_date, ketto=None, name=None):
    """target_date(YYYYMMDD)直前の前走から、47列カードの前走系特徴を算出して返す。
    血統登録番号(ketto)優先、無ければ馬名(name)で照合。見つからなければ None。
    ※assemble(全レース出力)と検証(verify-prev2)で共用する単一ロジック。"""
    cands = idx["se_by_ketto"].get(ketto) if ketto else None
    if not cands and name:
        cands = idx["se_by_name"].get(name)
    if not cands:
        return None
    races = sorted((c for c in cands if c[0] and c[0] < target_date),
                   key=lambda x: x[0], reverse=True)
    if not races:
        return None
    pdate, pse, pkey = races[0]
    pra = idx["ra"].get(pkey)
    ph = parse_se(pse)
    dist = int(fnum(pra, 698, 4)) if (pra and fnum(pra, 698, 4).isdigit()) else None
    t = time_to_sec(ph["time"]); a = haron_to_sec(ph["agari3f"])
    pci_v = pci(t, a, dist) if (t and a and dist) else None
    rpci_v = None
    if pra and dist:
        ra_l3 = haron_to_sec(parse_ra(pra)["race_agari3f"])
        win = None
        for s in idx["se_by_key"].get(pkey, []):
            if fnum(s, 335, 2) == "01":
                win = time_to_sec(parse_se(s)["time"]); break
        if win and ra_l3:
            rpci_v = pci(win, ra_l3, dist)
    avg1f = round(t / (dist / 200.0), 2) if (t and dist) else None   # 前走平均1F
    interval = None                                                   # 出走間隔(日数)
    try:
        from datetime import date
        interval = (date(int(target_date[:4]), int(target_date[4:6]), int(target_date[6:8]))
                    - date(int(pdate[:4]), int(pdate[4:6]), int(pdate[6:8]))).days
    except Exception:
        pass
    return {
        "prev_date": pdate, "prev_dist": dist, "prev_kinryo": ph["kinryo"],
        "prev_chaku": ph["chaku"], "prev_timediff": ph["timediff"],
        "prev_kado4": ph["kado4"], "prev_avg1f": avg1f, "prev_agari3f": a,
        "prev_pci": pci_v, "prev_rpci": rpci_v, "prev_ninki": ph["ninki"],
        "interval_days": interval,
    }


# ---- 検証(カードとの突き合わせ; verify-prev2 と verify-db で共用) ----
def _compare_card(idx, target_date, out_path, label):
    """idx(index_accum結果)の前走辿りを 627hakodate1.csv の前距離/前PCI/前RPCIとdiff。"""
    card = _card_prev_map()    # 馬名 -> (前距離,前平均1F,前上り3F,前PCI,前RPCI) すべてstr
    lines = ["%s  RA=%d SE馬名種=%d  target=%s" %
             (label, len(idx["ra"]), len(idx["se_by_name"]), target_date),
             "%-16s %-9s %-6s %-6s %-7s %-7s %-7s %-7s  判定" %
             ("馬名", "前走日", "距離計", "距離表", "PCI計", "PCI表", "RPCI計", "RPCI表")]
    okd = okp = okr = tot = miss = 0
    for nm in sorted(card):
        exp = card[nm]
        pf = prev_features(idx, target_date, name=nm)
        tot += 1
        if not pf:
            miss += 1
            lines.append("%-16s 前走が窓内に無し" % nm)
            continue

        def ef(i):
            try:
                return float(exp[i])
            except Exception:
                return None
        ed, epci, erpci = ef(0), ef(3), ef(4)
        dmark = pmark = rmark = "-"
        if ed is not None and pf["prev_dist"] is not None:
            if abs(pf["prev_dist"] - ed) < 1:
                okd += 1; dmark = "距OK"
            else:
                dmark = "距×"
        if epci is not None and pf["prev_pci"] is not None:
            if abs(pf["prev_pci"] - epci) <= 0.2:
                okp += 1; pmark = "P_OK"
            else:
                pmark = "P差%.1f" % (pf["prev_pci"] - epci)
        if erpci is not None and pf["prev_rpci"] is not None:
            if abs(pf["prev_rpci"] - erpci) <= 0.2:
                okr += 1; rmark = "R_OK"
            else:
                rmark = "R差%.1f" % (pf["prev_rpci"] - erpci)
        lines.append("%-16s %-9s %-6s %-6s %-7s %-7s %-7s %-7s  %s %s %s" %
                     (nm, pf["prev_date"], pf["prev_dist"], exp[0],
                      pf["prev_pci"], exp[3], pf["prev_rpci"], exp[4],
                      dmark, pmark, rmark))
    summary = "距離一致 %d/%d, 前PCI一致 %d/%d, 前RPCI一致 %d/%d (窓外 %d)" % \
              (okd, tot, okp, tot, okr, tot, miss)
    lines.append("\n" + summary)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(summary)
    print("-> %s" % out_path)
    return okd, okp, okr, tot


def cmd_verify_prev2(fromtime, option=1):
    """live 0B15不要・単一プロセス検証(狭い期間用)。蓄積RACEを馬名照合し前走をdiff。
    広期間は32bitリークで読み切れない→ --build-db(子プロセス分割)→ --verify-db を使う。"""
    arecs, rc = fetch_accum("RACE", fromtime, option=int(option),
                            keep_kinds={b"RA", b"SE"}, max_calls=9000)
    if not arecs:
        print("蓄積レコード0件。未DLなら option=4 で一度取得(先にTARGET終了):")
        print("  python jv_card.py --verify-prev2 %s 4" % fromtime)
        return
    idx = index_accum(arecs)
    _compare_card(idx, "20260627",
                  r".\assembled\jv_verify_prev2.txt",
                  "fromtime=%s option=%s" % (fromtime, option))


# ---- 前走DB(SQLite): 32bitのJVGetsリーク回避のため子プロセス分割でバルク格納 ----
DEFAULT_DB = r".\jv_race.db"


def db_open(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS ra(racekey TEXT PRIMARY KEY, date TEXT, raw BLOB)")
    con.execute("CREATE TABLE IF NOT EXISTS se(racekey TEXT, ketto TEXT, date TEXT, "
                "bamei TEXT, raw BLOB, PRIMARY KEY(racekey, ketto))")
    con.execute("CREATE INDEX IF NOT EXISTS ix_se_ketto ON se(ketto, date)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_se_bamei ON se(bamei, date)")
    con.execute("CREATE TABLE IF NOT EXISTS odds(racekey TEXT PRIMARY KEY, raw BLOB)")  # 確定O1(単複)
    con.execute("CREATE TABLE IF NOT EXISTS pay(racekey TEXT PRIMARY KEY, raw BLOB)")   # HR(確定払戻)
    con.execute("CREATE TABLE IF NOT EXISTS o5(racekey TEXT PRIMARY KEY, raw BLOB)")    # O5(3連複全オッズ)
    # 将来利用の生オッズ枠(馬連O2/ワイドO3/馬単O4/3連単O6)。既存DBに無くても IF NOT EXISTS で防御生成。
    con.execute("CREATE TABLE IF NOT EXISTS o2(racekey TEXT PRIMARY KEY, raw BLOB)")    # O2(馬連全オッズ)
    con.execute("CREATE TABLE IF NOT EXISTS o3(racekey TEXT PRIMARY KEY, raw BLOB)")    # O3(ワイド全オッズ)
    con.execute("CREATE TABLE IF NOT EXISTS o4(racekey TEXT PRIMARY KEY, raw BLOB)")    # O4(馬単全オッズ)
    con.execute("CREATE TABLE IF NOT EXISTS o6(racekey TEXT PRIMARY KEY, raw BLOB)")    # O6(3連単全オッズ)
    # 直前オッズ時系列(odds_watcher.pyが90秒間隔で追記)。★INSERT追記型=履歴保存。
    # 同一racekeyに複数tsの行を残す(REPLACE禁止)。arXiv 2509.14645の直前モメンタム検証用の生データ庫。
    con.execute("CREATE TABLE IF NOT EXISTS odds_ts(racekey TEXT, ts TEXT, raw BLOB, kind TEXT DEFAULT 'O1')")
    con.execute("CREATE INDEX IF NOT EXISTS ix_odds_ts ON odds_ts(racekey, ts)")
    # ★移行: 旧スキーマ(kind列なし)の odds_ts に kind 列を後付けする(次回アクセスで自動適用)。
    #   ALTER 後、既存の旧行は DEFAULT 'O1' 扱い(=これまで貯めた生O1時系列がそのままO1として読める)。
    #   PRAGMA で列の有無を検査し、無いときだけ ALTER(冪等・多重適用しない)。
    odds_ts_cols = {r[1] for r in con.execute("PRAGMA table_info(odds_ts)")}
    if "kind" not in odds_ts_cols:
        try:
            con.execute("ALTER TABLE odds_ts ADD COLUMN kind TEXT DEFAULT 'O1'")
        except sqlite3.OperationalError:
            pass   # 別プロセス(32bit収集/GUI)が先に追加済み=duplicate column 等は無害(冪等)
    con.execute("CREATE INDEX IF NOT EXISTS ix_odds_ts_kind ON odds_ts(racekey, kind, ts)")
    # 調教データ生保存庫(将来利用)。SLOP=坂路調教(HC)/WOOD=ウッドチップ調教(WC)を
    # --build-training で生バイトのまま蓄積する(パースは将来)。key=種別:raw内容ハッシュ
    # =再build冪等(同一レコードはIGNORE)。★内部フィールド位置は未確定のため推測パースはしない。
    con.execute("CREATE TABLE IF NOT EXISTS training("
                "rectype TEXT, key TEXT PRIMARY KEY, cdate TEXT, raw BLOB)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_training_rt ON training(rectype, cdate)")
    con.commit()
    return con


def _cursor_from_records(recs):
    """受信レコード群 → カーソル(.last)へ書く最大MakeDate(データ作成日=全レコード共通ヘッダ
    pos4,8, YYYYMMDD)。受信0件・日付が空/非数値のときは "" を返す=カーソルは前進しない。
    ★JVOpenのfromtimeは【データ作成日時】意味論のため、開催年月日(pos12)ではなくMakeDateで
      前進させる。開催日で進めると、出馬表(開催の数日前に作成=未来の開催日を持つ)を受信した
      だけでカーソルが未来へ飛び、まだ作成されていない当日結果を追い越して日付が穴になる
      (jv_race.db.last=20260705なのに7/4結果0件、というW2の本質バグ)。この関数が唯一の
      カーソル規約=cmd_accum_worker本体と--selftest(_selftest_cursor)が同一ロジックを共有する。"""
    last = ""
    for r in recs:
        c = fnum(r, 4, 8)
        if len(c) == 8 and c.isdigit() and c > last:
            last = c
    return last


def cmd_accum_worker(fromtime, max_calls, db_path, option=1, write_cursor=True, drop_o6=False):
    """【子プロセス】蓄積RACEを max_calls 回まで読み RA/SE/HR/O1-O6 を SQLite に格納し、
    読めた最大MakeDate(データ作成日)を <db>.last に書いて終了。プロセス終了でJVGetsリークを回収する。
    ★<db>.last は開催年月日ではなく MakeDate(受信0件なら空=前進しない)。理由は _cursor_from_records 参照。

    option: JVOpenのdata option。既定 1=通常データ(=DL済みローカルの差分読取; --build-dbが使う)。
            2=今週データ(--build-weekが使う; 当該週の確定成績・払戻を丸ごと再取得)。取得レコード種別は
            どちらも同じRACE系(RA/SE/HR/O1-O6)で、格納は全てINSERT OR REPLACE=出馬表段階を確定で上書き。
    write_cursor: True(既定)で <db>.last にMakeDate最大値を書く(--build-dbの丸め継続用)。False=書かない。
            ★今週データ(option=2)は同一週を丸ごと取り直すため、通常データ用カーソルを前進させてはいけない
            (未読の過去日を追い越して穴が固定化する)。--build-week は write_cursor=False で呼ぶ。
    drop_o6: True で O6(三連単全オッズ; 1レース約83KBと最大)を keep_kinds から除外=DB容量削減。
            確定着順(SE)/払戻(HR)には影響しない(穴埋め用途では既定Falseで可。容量が気になる週のみTrue)。"""
    con = db_open(db_path)
    keep = {b"RA", b"SE", b"O1", b"HR", b"O5", b"O2", b"O3", b"O4", b"O6"}
    if drop_o6:
        keep = keep - {b"O6"}          # 三連単全オッズ(最大容量)のみ除外。RA/SE/HR/他オッズは保持
    recs, rc = fetch_accum("RACE", fromtime, option=int(option),
                           keep_kinds=keep, max_calls=int(max_calls))
    nra = nse = no1 = nhr = no5 = 0
    no2 = no3 = no4 = no6 = 0
    # ★カーソル(.last)は「受信済みレコードのMakeDate(データ作成日 pos4,8)」の最大値でのみ前進する。
    #   開催年月日(pos12)ではない: JVOpenのfromtimeはMakeDateフィルタであり、開催日で進めると
    #   未来開催の出馬表を受信しただけでカーソルが飛び、未作成の当日結果を追い越して穴になる。
    #   受信0件なら "" のまま=前進しない(cmd_build_dbが空を検知して停止し、過去へ飛ばない)。
    last_cdate = _cursor_from_records(recs)
    for r in recs:
        key = bytes(r[11:27]).hex()
        d = fnum(r, 12, 8)             # 開催年月日(race day)=DBのdate列(レース検索キー; カーソルには使わない)
        if r[:2] == b"RA":
            # ra も REPLACE: 穴埋め再buildで『出馬表段階の暫定RA(出走頭数0/レース上がり未確定)』を
            #   確定RAで上書きする(se/pay/odds/o5・live_results.store_result と同じ格納規約に統一)。
            con.execute("INSERT OR REPLACE INTO ra VALUES(?,?,?)", (key, d, r)); nra += 1
        elif r[:2] == b"SE":
            con.execute("INSERT OR REPLACE INTO se VALUES(?,?,?,?,?)",   # REPLACE=再buildで出馬表→確定(着順)に更新
                        (key, fnum(r, 31, 10), d, fstr(r, 41, 36), r)); nse += 1
        elif r[:2] == b"O1":
            con.execute("INSERT OR REPLACE INTO odds VALUES(?,?)", (key, r)); no1 += 1  # 最後=確定が残る
        elif r[:2] == b"HR":
            con.execute("INSERT OR REPLACE INTO pay VALUES(?,?)", (key, r)); nhr += 1   # 確定払戻
        elif r[:2] == b"O5":
            con.execute("INSERT OR REPLACE INTO o5 VALUES(?,?)", (key, r)); no5 += 1    # 3連複全オッズ
        elif r[:2] == b"O2":
            con.execute("INSERT OR REPLACE INTO o2 VALUES(?,?)", (key, r)); no2 += 1    # 馬連全オッズ(将来利用・生保存)
        elif r[:2] == b"O3":
            con.execute("INSERT OR REPLACE INTO o3 VALUES(?,?)", (key, r)); no3 += 1    # ワイド全オッズ(将来利用・生保存)
        elif r[:2] == b"O4":
            con.execute("INSERT OR REPLACE INTO o4 VALUES(?,?)", (key, r)); no4 += 1    # 馬単全オッズ(将来利用・生保存)
        elif r[:2] == b"O6":
            con.execute("INSERT OR REPLACE INTO o6 VALUES(?,?)", (key, r)); no6 += 1    # 3連単全オッズ(将来利用・生保存)
    con.commit()
    tra = con.execute("SELECT COUNT(*) FROM ra").fetchone()[0]
    tse = con.execute("SELECT COUNT(*) FROM se").fetchone()[0]
    con.close()
    if write_cursor:
        with open(db_path + ".last", "w", encoding="utf-8") as f:
            f.write(last_cdate)         # ★開催日ではなくMakeDate最大値(受信0件なら空=前進しない)
    else:
        last_cdate = last_cdate + "(未書込=今週データ)"   # 表示のみ。.lastは触らない(通常データ用カーソル保護)
    print("WORKER_DONE opt=%s rc=%s read(RA+%d SE+%d O1+%d HR+%d O5+%d O2+%d O3+%d O4+%d O6+%d) last_cdate=%s db(RA=%d SE=%d)" %
          (option, rc, nra, nse, no1, nhr, no5, no2, no3, no4, no6, last_cdate, tra, tse), flush=True)


def cmd_build_db(start_fromtime, today=None, db_path=DEFAULT_DB,
                 max_calls=8000, max_rounds=30):
    """【親】子プロセス(worker)を fromtime を進めながら繰返し起動し、蓄積RACEを全期間DB化。
    各子は max_calls 回で終了→32bitリーク回収。option=1(DL済みローカル読取)前提。

    ★カーソル(.last)は各子が書く「受信MakeDate(データ作成日)の最大値」でのみ前進する(開催日ではない)。
      JVOpenのfromtimeはMakeDate意味論のため、開催日で進めると未作成の当日結果を追い越して穴が空く
      (W2修正: _cursor_from_records / cmd_accum_worker)。start_fromtime は .last を読まず引数から
      始めるので、既存カーソルより過去の日付を渡せば その日以降を再スキャンできる=穴埋めに使える。

    ■役割分担: setup-dl(option=4)+build-db(option=1=通常データ)は【広い履歴=前走辿り用の歴史データ】経路。
      直近週(昨日以前)の確定着順・払戻が通常データ/セットアップで落ちてこない穴は、--build-week
      (JV-Link今週データ=option=2)が正規の埋め手段。まず --check-gaps で欠落日と推奨経路を確認する。

    ■穴埋め手順(ある開催日の確定着順/払戻がDBに無いとき。まず --check-gaps で欠落日を特定):
      A) 直近週(今週〜先週)の穴: (TARGET閉→) python jv_card.py --build-week   # 今週データ=option=2で確定成績
      B) 古い期間の穴:
         1) (TARGET/ブラウザ版を閉じる →) python jv_card.py --setup-dl <YYYYMMDD>   # option=4でローカルDLのみ
         2) python jv_card.py --build-db <YYYYMMDD>                                 # option=1で読取・DB化
            └ <YYYYMMDD> は既存 .last より過去でも良い(上書きでなくupsert)。
      3) se/pay/odds/o5/o2..o6/ra はすべて INSERT OR REPLACE(本W2でraもREPLACEに統一)=
         出馬表段階の暫定行が確定着順・確定払戻・確定RAで上書きされる(重複行は増えない・冪等)。
      ※当日夜〜翌日に成績が作成されるため、レース当日に走らせても結果は入らないことがある。
        翌営業日以降に上記を実行するか、速報系(live_results.py=0B11)で当日確定を別途取り込む。"""
    import subprocess
    import datetime
    if not today:
        today = datetime.date.today().strftime("%Y%m%d")  # 旧ハードコード"20260627"を撤廃
    start_fromtime = str(start_fromtime).strip()
    if len(start_fromtime) == 8:
        start_fromtime += "000000"
    cursor = start_fromtime
    prev_last = ""
    lastfile = db_path + ".last"
    for rnd in range(1, max_rounds + 1):
        try:
            os.remove(lastfile)
        except OSError:
            pass
        print("=== round %d: worker fromtime=%s ===" % (rnd, cursor), flush=True)
        cp = subprocess.run([sys.executable, os.path.abspath(__file__),
                             "--accum-worker", cursor, str(max_calls), db_path])
        if cp.returncode != 0:
            print("worker異常終了 rc=%s → 中断(DBはcommit済み分まで有効)" % cp.returncode, flush=True)
            break
        ld = ""
        if os.path.exists(lastfile):
            with open(lastfile, encoding="utf-8") as f:
                ld = f.read().strip()
        if not ld:
            print("MakeDate(.last)取得できず=受信0件 → 終了(カーソルは前進しない)", flush=True)
            break
        if ld <= prev_last:
            print("MakeDateが前進せず(%s<=%s) → 完了とみなす" % (ld, prev_last), flush=True)
            break
        prev_last = ld
        if ld >= today:
            print("today(%s)到達 → 完了" % today, flush=True)
            break
        cursor = ld + "000000"      # 次round=このMakeDateから再開(同一MakeDate分はPKでdedup=取りこぼし無し)
    con = db_open(db_path)
    nra = con.execute("SELECT COUNT(*) FROM ra").fetchone()[0]
    nse = con.execute("SELECT COUNT(*) FROM se").fetchone()[0]
    rng = con.execute("SELECT MIN(date), MAX(date) FROM ra").fetchone()
    con.close()
    print("=== DB完成: RA=%d SE=%d 期間=%s..%s -> %s ===" %
          (nra, nse, rng[0], rng[1], db_path), flush=True)
    # ★欠落警告: 確定結果(着順/払戻)が無い過去開催日を列挙(odds_ts/bet_log痕跡・出馬表と突合)。COM不要。
    try:
        g = _find_gaps(db_path, today=today)
        if g["gaps"]:
            print("!! 欠落警告: 確定結果が無い過去開催日 %d件: %s" %
                  (len(g["gaps"]), " ".join(g["gaps"])), flush=True)
            print("   穴埋め: 直近週=(TARGET閉→) python jv_card.py --build-week  (今週データ=option=2で確定成績)",
                  flush=True)
            print("           古い期間=(TARGET閉→) --setup-dl <日> → --build-db <日>"
                  "  (se/pay/odds/raをREPLACEで確定値に上書き)", flush=True)
            print("   詳細: python jv_card.py --check-gaps", flush=True)
        else:
            print("   欠落チェック: 痕跡/出馬表のある過去日はすべて確定結果あり(穴なし)。", flush=True)
    except Exception as e:
        print("   (欠落チェックskip: %r)" % e, flush=True)


def cmd_build_week(week_start=None, db_path=DEFAULT_DB, drop_o6=False, max_calls=8000):
    """【親/COM】今週データ(JVOpen option=2)で当該週のRACE(RA/SE/HR/O1-O6)を1子プロセスで再取得し、
    INSERT OR REPLACE でDBへ格納する。過去日(昨日以前)の確定着順・確定払戻が、通常データ(option=1)や
    セットアップ(option=4)では落ちてこない穴を、JV-Linkの【正規手段=今週データ】で埋めるためのコマンド。

    ■一次情報で確認した今週データ(option=2)の仕様(報告参照):
      ・option=2 は非蓄積系ソフト向けの「今週分のデータのみ」の読み出し。直近・未来のレース情報(出走予定馬
        の過去走含む)に加え、【直前に行われたレースの成績関連データ(確定着順SE・払戻HR)】を含む。
      ・今週データで指定すべき dataspec は RACE(JRA-VAN公式回答)。RACE は RA/SE/HR/O1-O6/WF/JG 等を返す。
      ・週スコープは option=2 側が「最新週+前週」で決めるため、fromtime は選択に使わない。公式サンプルに
        倣い fromtime="00000000000000" を渡す(全期間指定でも実データは当該週に限定される=安全側)。
        →【重要】任意の過去週を狙い撃ちはできない。今週+先週分のみ。もっと古い穴は setup-dl→build-db。

    ■カーソル(.last)への影響:
      今週データは同一週を丸ごと取り直すため、通常データ(option=1)用のMakeDateカーソルは前進させない
      (write_cursor=0 で worker を起動)。もし前進させると、まだ通常データで読んでいない過去日を追い越して
      穴が固定化する。build-db の .last は本コマンドでは読み書きしない(build-db 側が毎回作り直す)。

    ■32bit安全機構:
      1スイープ=1子プロセス(終了でJVGetsリーク回収)。1週間分のRACEは数千レコード規模で max_calls=8000 の
      既定枠に収まる(=truncしない想定)。O6(三連単全オッズ,約83KB/レース)が容量的に大きいので、DBを軽く
      したい場合は 第2引数 no-o6 で除外可(確定着順/払戻には影響しない)。
      ※keep_kinds除外はJVGets呼数(=リーク量)自体は減らさない(容量削減のみ)。呼数が max_calls を超える異常
        に重い週は打ち切り警告が出る(option=2は再開ページングできないので、その際は no-o6 で容量を絞る)。

    使い方:
      python jv_card.py --build-week                 # 今週分(RA/SE/HR/O1-O6全部)を再取得しREPLACE
      python jv_card.py --build-week 20260629        # 週開始日=検証レポートの対象窓のみ(取得スコープは変えない)
      python jv_card.py --build-week 20260629 no-o6   # O6(三連単)除外で容量削減
    ★実行前に TARGET/ブラウザ版を閉じる(JV-Link二重起動 rc=-301 回避)。本コマンドはユーザーが実機で実行。"""
    import subprocess
    import datetime
    today = datetime.date.today().strftime("%Y%m%d")
    # 検証レポートの対象窓(取得スコープではない)。未指定なら直近9日=前週末〜当日をカバー。
    if week_start and str(week_start).strip().isdigit() and len(str(week_start).strip()) == 8:
        win_from = str(week_start).strip()
    else:
        win_from = (datetime.date.today() - datetime.timedelta(days=9)).strftime("%Y%m%d")
    # option=2 は週スコープをJV-Link側が決めるため fromtime は全0(公式サンプル準拠/安全側)。
    fromtime = "00000000000000"
    print("=== build-week: JVOpen option=2(今週データ) dataspec=RACE fromtime=%s ===" % fromtime, flush=True)
    print("    ★通常データ用カーソル(.last)は前進させない / 格納はINSERT OR REPLACE(出馬表→確定で上書き)", flush=True)
    if drop_o6:
        print("    O6(三連単全オッズ)除外モード=DB容量削減(確定着順/払戻には影響なし)", flush=True)
    # 1スイープ1子プロセス: --accum-worker <fromtime> <max_calls> <db> <option=2> <write_cursor=0> <drop_o6>
    cp = subprocess.run([sys.executable, os.path.abspath(__file__),
                         "--accum-worker", fromtime, str(max_calls), db_path,
                         "2", "0", "1" if drop_o6 else "0"])
    if cp.returncode != 0:
        print("worker異常終了 rc=%s → 中断(DBはcommit済み分まで有効)。rc=-301ならTARGETを閉じて再実行。"
              % cp.returncode, flush=True)
        return
    # 取得後チェック(COM不要/読み取り専用): 対象窓(win_from..today)で確定着順>0が入ったかを可視化。
    try:
        uri = "file:%s?mode=ro" % os.path.abspath(db_path).replace("\\", "/")
        con = sqlite3.connect(uri, uri=True)
        days = {}
        for (d, raw) in con.execute("SELECT date, raw FROM se WHERE date>=? AND date<=?", (win_from, today)):
            if not (d and len(d) == 8 and d.isdigit()):
                continue
            ch = fnum(bytes(raw), 335, 2)
            rec = days.setdefault(d, [0, 0])       # [総SE, 着順>0のSE]
            rec[0] += 1
            if ch.isdigit() and int(ch) > 0:
                rec[1] += 1
        paydays = {r[0] for r in con.execute(
            "SELECT DISTINCT r.date FROM pay p JOIN ra r ON p.racekey=r.racekey "
            "WHERE r.date>=? AND r.date<=?", (win_from, today)) if r[0]}
        con.close()
        print("--- 取得後チェック(window %s..%s) se確定着順>0 / 総se, HR有無 ---" % (win_from, today), flush=True)
        for d in sorted(days):
            tot, conf = days[d]
            mark = "確定OK" if conf > 0 else "未確定(結果未配信/要翌日再取得)"
            print("  %s  着順>0 %d/%d  HR=%s  %s" %
                  (d, conf, tot, ("有" if d in paydays else "無"), mark), flush=True)
        if not days:
            print("  対象窓にseレコードなし(今週未開催 or 別窓)。--build-week <週開始日> で窓を合わせて確認。", flush=True)
        print("  次に  python jv_card.py --check-gaps  で欠落が解消したか確認。", flush=True)
    except Exception as e:
        print("  (取得後チェックskip: %r)" % e, flush=True)


# ---- 欠落検知(--check-gaps): 開催があったはずなのに確定結果(着順/払戻)が無い日を列挙 ----
def _betlog_dates(base=r"."):
    """bet_log.csv および bet_log_*_quarantine.csv の race_id 先頭8桁(開催日)集合。
    ベット痕跡=その日レースが実在した強い証拠。race_id 空/旧形式の行は無視。"""
    import glob
    out = set()
    paths = [os.path.join(base, "bet_log.csv")] + sorted(glob.glob(os.path.join(base, "bet_log_*_quarantine.csv")))
    for p in paths:
        if not os.path.exists(p):
            continue
        try:
            with open(p, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    rid = (row.get("race_id") or "").strip()
                    if len(rid) >= 8 and rid[:8].isdigit():
                        out.add(rid[:8])
        except Exception:
            pass
    return out


def _weekend_uncovered(card_days, trace_days, today):
    """DB収録範囲内の土日で、ra(出馬表)も痕跡(odds_ts/bet_log)も無い日(=非開催の可能性/要人手確認)。
    ヒューリスティックの参考情報。today以降は結果待ちのため除外。"""
    import datetime
    known = card_days | trace_days
    if not known:
        return []
    lo, hi = min(known), min(max(known), today)
    try:
        d = datetime.date(int(lo[:4]), int(lo[4:6]), int(lo[6:8]))
        end = datetime.date(int(hi[:4]), int(hi[4:6]), int(hi[6:8]))
    except Exception:
        return []
    out = []
    while d <= end:
        if d.weekday() >= 5:                 # 5=土, 6=日
            s = d.strftime("%Y%m%d")
            if s < today and s not in card_days and s not in trace_days:
                out.append(s)
        d += datetime.timedelta(days=1)
    return out


def _find_gaps(db_path=DEFAULT_DB, today=None):
    """DBを【読み取り専用】で開き、確定結果が欠けている過去開催日を判定して dict で返す(印字しない)。
    ・card_days   : ra に1件でも行がある日(=出馬表/カードが存在した日)。
    ・result_days : 確定結果がある日 = HR(pay)が有る日、または se に確定着順(pos335>0)が1件でも有る日。
    ・trace_days  : odds_ts(racekey先頭8桁)/ bet_log の痕跡がある日(=レースが実在した証拠)。
    ・gaps        : (card_days ∪ trace_days) のうち result_days に無く、かつ today より前の日(=結果が
                    配信済みのはずなのに欠けている穴)。today以降は pending(結果待ち=正常)として分離。
    読み取り専用接続なので odds_watcher/GUI と同時でも安全。テーブル欠如はOperationalErrorを握って空扱い。"""
    import datetime
    if not today:
        today = datetime.date.today().strftime("%Y%m%d")
    uri = "file:%s?mode=ro" % os.path.abspath(db_path).replace("\\", "/")
    con = sqlite3.connect(uri, uri=True)

    def q(sql, params=()):
        try:
            return con.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

    def _valid(d):
        return bool(d) and len(d) == 8 and d.isdigit()

    card_days = {r[0] for r in q("SELECT DISTINCT date FROM ra") if _valid(r[0])}
    result_days = {r[0] for r in
                   q("SELECT DISTINCT r.date FROM pay p JOIN ra r ON p.racekey=r.racekey")
                   if _valid(r[0])}
    trace_days = {r[0] for r in q("SELECT DISTINCT substr(racekey,1,8) FROM odds_ts")
                  if _valid(str(r[0]))}
    trace_days |= _betlog_dates(os.path.dirname(os.path.abspath(db_path)) or ".")

    def _se_confirmed(d):                    # HR未取込でも se に確定着順があれば結果ありとみなす
        for (raw,) in q("SELECT raw FROM se WHERE date=?", (d,)):
            ch = fnum(bytes(raw), 335, 2)
            if ch.isdigit() and int(ch) > 0:
                return True
        return False

    expected = card_days | trace_days
    gaps, detail, pending = [], {}, []
    for d in sorted(expected):
        has_res = (d in result_days) or (d in card_days and _se_confirmed(d))
        if has_res:
            continue
        if d >= today:                       # 本日/未来=結果はまだ配信されない=正常(穴ではない)
            pending.append(d)
            continue
        gaps.append(d)
        detail[d] = ("結果欠落(出馬表あり/確定着順・払戻なし)" if d in card_days
                     else "完全欠落(ra/se自体が無し)")
    weekend_soft = _weekend_uncovered(card_days, trace_days, today)
    con.close()
    return {"today": today, "gaps": gaps, "detail": detail, "pending": pending,
            "card_days": card_days, "result_days": result_days,
            "trace_days": trace_days, "weekend_soft": weekend_soft}


def cmd_check_gaps(db_path=DEFAULT_DB):
    """DBの確定結果と痕跡(odds_ts/bet_log)・土日カレンダーを突合し、確定結果が欠けた開催日を列挙。
    COM不要・SQLite読み取りのみ。戻り値=欠落日list。

    ■穴埋め案内(各行に付記):
      ・直近週(昨日以前で今週〜先週)の確定着順・払戻が無い穴 → python jv_card.py --build-week
        (JV-Link今週データ=option=2。通常データ/セットアップでは落ちてこない最近の確定成績を正規手段で取得)。
      ・それより古い期間の穴 → (TARGET閉→) --setup-dl <日> → --build-db <日>(前走辿り用の歴史データ経路)。
      いずれも se/pay/odds/ra は INSERT OR REPLACE で確定値に上書きされる(冪等)。"""
    import datetime as _dt
    if not os.path.exists(db_path):
        print("DBが無い: %s → 先に --build-db" % db_path)
        return []
    g = _find_gaps(db_path)
    # 「直近週」の閾値(この日以降の穴は今週データ=--build-weekで埋められる)。今週+先週をカバーする9日窓。
    try:
        _recent_from = (_dt.date(int(g["today"][:4]), int(g["today"][4:6]), int(g["today"][6:8]))
                        - _dt.timedelta(days=9)).strftime("%Y%m%d")
    except Exception:
        _recent_from = g["today"]
    lines = ["=== 欠落検知 --check-gaps (today=%s, DB=%s) ===" % (g["today"], os.path.basename(db_path)),
             "収録: レース日(ra)=%d日 / 確定結果日=%d日 / 痕跡日(odds_ts+bet_log)=%d日" %
             (len(g["card_days"]), len(g["result_days"]), len(g["trace_days"]))]
    if g["gaps"]:
        lines.append("")
        lines.append("★欠落(開催があったはずなのに確定結果が無い過去日) %d件:" % len(g["gaps"]))
        for d in g["gaps"]:
            src = []
            if d in g["trace_days"]:
                src.append("odds_ts/bet_log痕跡")
            if d in g["card_days"]:
                src.append("出馬表あり")
            # 直近週の穴は今週データ(--build-week)、古い穴は setup-dl→build-db に案内を出し分ける。
            fix = ("python jv_card.py --build-week  (今週データ=option=2で確定成績取得)"
                   if d >= _recent_from
                   else "python jv_card.py --setup-dl %s → --build-db %s" % (d, d))
            lines.append("  %s  %s  [%s]  → 穴埋め: %s" %
                         (d, g["detail"][d], "/".join(src) or "?", fix))
    else:
        lines.append("欠落なし(痕跡/出馬表のある過去日はすべて確定結果あり)。")
    if g["pending"]:
        lines.append("")
        lines.append("結果待ち(本日以降・まだ結果が配信されていない=正常) %d件: %s" %
                     (len(g["pending"]), " ".join(g["pending"])))
    if g["weekend_soft"]:
        lines.append("")
        lines.append("参考(土日だがra/痕跡なし=非開催の可能性・要人手確認) %d件: %s" %
                     (len(g["weekend_soft"]), " ".join(g["weekend_soft"])))
    txt = "\n".join(lines)
    print(txt)
    out = r".\assembled\gap_report.txt"
    try:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print("-> %s" % out)
    except Exception as e:
        print("(gap_report書込skip: %r)" % e)
    return g["gaps"]


# ---- 調教データDB化(将来利用の下準備): 坂路(SLOP/HC)・ウッド(WOOD/WC)を生保存 ----
# データ種別(dataspec)とレコード種別ID(JV-Data仕様/EveryDB データ種別一覧で確認):
#   SLOP → HC(坂路調教, 2003-)   WOOD → WC(ウッドチップ調教, 2021-)
# build-db と同じ子プロセス分割+max_calls上限で32bitのJVGetsリークを回収する。
TRAINING_SPECS = (("SLOP", b"HC"), ("WOOD", b"WC"))


def cmd_training_worker(dataspec, fromtime, max_calls, db_path):
    """【子プロセス】調教データ(dataspec=SLOP/WOOD)を max_calls 回まで読み、生バイトのまま
    training(rectype,key,cdate,raw) に格納。key=種別:内容SHA1=冪等。読めた最終
    データ作成年月日(共通ヘッダpos4,8)を <db>.last に書いて終了(プロセス終了でリーク回収)。"""
    import hashlib
    keep = {kind for _, kind in TRAINING_SPECS}
    con = db_open(db_path)
    recs, rc = fetch_accum(dataspec, fromtime, option=1,
                           keep_kinds=keep, max_calls=int(max_calls))
    n = 0
    last_date = ""
    for r in recs:
        cdate = fnum(r, 4, 8)                    # データ作成年月日(全レコード共通ヘッダ)
        if cdate > last_date:
            last_date = cdate
        rectype = bytes(r[:2]).decode("ascii", "replace")
        key = "%s:%s" % (rectype, hashlib.sha1(bytes(r)).hexdigest())
        con.execute("INSERT OR IGNORE INTO training VALUES(?,?,?,?)",
                    (rectype, key, cdate, bytes(r)))
        n += 1
    con.commit()
    ttot = con.execute("SELECT COUNT(*) FROM training").fetchone()[0]
    con.close()
    with open(db_path + ".last", "w", encoding="utf-8") as f:
        f.write(last_date)
    print("TRAINING_WORKER_DONE spec=%s rc=%s read=%d last_cdate=%s db(training=%d)" %
          (dataspec, rc, n, last_date, ttot), flush=True)


def cmd_build_training(start_fromtime, today=None, db_path=DEFAULT_DB,
                       max_calls=8000, max_rounds=30):
    """【親】SLOP/WOOD 各dataspecについて子プロセス(training-worker)を fromtime を進めながら
    繰返し起動し、調教データを全期間で生保存。各子は max_calls 回で終了→32bitリーク回収。
    option=1(DL済みローカル読取)前提=先に  --setup-dl <fromtime> SLOP / WOOD  でDLしておくこと。
    ★このコマンドはCOM(JV-Link)を起動する。実行はユーザーのbuildセッションで(本エージェントは実行しない)。"""
    import subprocess
    import datetime
    if not today:
        today = datetime.date.today().strftime("%Y%m%d")
    start_fromtime = str(start_fromtime).strip()
    if len(start_fromtime) == 8:
        start_fromtime += "000000"
    lastfile = db_path + ".last"
    for dataspec, _kind in TRAINING_SPECS:
        cursor = start_fromtime
        prev_last = ""
        print("###### 調教dataspec=%s 収集開始 fromtime=%s ######" % (dataspec, cursor), flush=True)
        for rnd in range(1, max_rounds + 1):
            try:
                os.remove(lastfile)
            except OSError:
                pass
            print("=== %s round %d: worker fromtime=%s ===" % (dataspec, rnd, cursor), flush=True)
            cp = subprocess.run([sys.executable, os.path.abspath(__file__),
                                 "--training-worker", dataspec, cursor, str(max_calls), db_path])
            if cp.returncode != 0:
                print("worker異常終了 rc=%s → %s中断(commit済み分まで有効)" % (cp.returncode, dataspec), flush=True)
                break
            ld = ""
            if os.path.exists(lastfile):
                with open(lastfile, encoding="utf-8") as f:
                    ld = f.read().strip()
            if not ld:
                print("last_date取得できず(%s未DL?) → %s終了" % (dataspec, dataspec), flush=True)
                break
            if ld <= prev_last:
                print("日付が前進せず(%s<=%s) → %s完了" % (ld, prev_last, dataspec), flush=True)
                break
            prev_last = ld
            if ld >= today:
                print("today(%s)到達 → %s完了" % (today, dataspec), flush=True)
                break
            cursor = ld + "000000"
    con = db_open(db_path)
    thc = con.execute("SELECT COUNT(*) FROM training WHERE rectype='HC'").fetchone()[0]
    twc = con.execute("SELECT COUNT(*) FROM training WHERE rectype='WC'").fetchone()[0]
    rng = con.execute("SELECT MIN(cdate), MAX(cdate) FROM training").fetchone()
    con.close()
    print("=== 調教DB完成: HC(坂路)=%d WC(ウッド)=%d 期間=%s..%s -> %s ===" %
          (thc, twc, rng[0], rng[1], db_path), flush=True)


def cmd_setup_dl(fromtime, dataspec="RACE"):
    """【COM/32bit】指定dataspecの指定期間を option=4 でローカルにDLのみ(読み取らない=リーク無し)。
    広い履歴(例6ヶ月/1年)のDBを作る前の1回だけの準備。★TARGET終了。
    DLダイアログ(持っていない→ダウンロード)に即答し、中断しないこと。
    dataspec=RACE(既定)=レース系 / SLOP=坂路調教 / WOOD=ウッドチップ調教。"""
    import win32com.client
    import time
    dataspec = str(dataspec).strip() or "RACE"
    fromtime = str(fromtime).strip()
    if fromtime.isdigit() and len(fromtime) == 8:
        fromtime += "000000"
    jv = win32com.client.Dispatch("JVDTLab.JVLink")
    if jv.JVInit("UNKNOWN") != 0:
        raise RuntimeError("JVInit失敗")
    ret = jv.JVOpen(dataspec, fromtime, 4, 0, 0, "")
    rc = ret[0] if isinstance(ret, tuple) else ret
    dlcount = ret[2] if isinstance(ret, tuple) and len(ret) > 2 else 0
    print("JVOpen(%s,%s,opt=4) rc=%s dlcount=%s" % (dataspec, fromtime, rc, dlcount), flush=True)
    if rc != 0:
        try:
            jv.JVClose()
        except Exception:
            pass
        print("rc!=0: -301ならTARGETを閉じる / -303なら再起動して利用キー再読込")
        return
    waited = 0
    while dlcount and waited < 3600:
        st = jv.JVStatus()
        if st < 0:
            print("JVStatus err", st)
            break
        print("  download %s/%s (待ち%ss)" % (st, dlcount, waited), flush=True)
        if st >= dlcount:
            break
        time.sleep(2)
        waited += 2
    try:
        jv.JVClose()
    except Exception:
        pass
    nextcmd = ("--build-training %s" % fromtime[:8]) if dataspec in ("SLOP", "WOOD") \
        else ("--build-db %s" % fromtime[:8])
    print("DL完了。次に  %s  でDB化(option=1, 子プロセス分割でリーク回避)。" % nextcmd)


def cmd_verify_db(db_path=DEFAULT_DB):
    """DB(全期間)から前走辿りを検証。COM不要・リーク無し(SQLiteを読むだけ)。"""
    if not os.path.exists(db_path):
        print("DBが無い: %s → 先に --build-db を実行" % db_path)
        return
    con = db_open(db_path)
    arecs = [bytes(row[0]) for row in con.execute("SELECT raw FROM ra")]
    arecs += [bytes(row[0]) for row in con.execute("SELECT raw FROM se")]
    rng = con.execute("SELECT MIN(date), MAX(date) FROM ra").fetchone()
    con.close()
    idx = index_accum(arecs)
    _compare_card(idx, "20260627",
                  r".\assembled\jv_verify_db.txt",
                  "DB=%s 期間=%s..%s" % (os.path.basename(db_path), rng[0], rng[1]))


# ---- 回収率バックテスト(過去レース: 確定着順 × 複勝確定払戻HR) ----
def _fukuline(n):
    """出走頭数 n → 複勝対象の最大着順(≥8頭=3着 / 5-7頭=2着 / ≤4頭=複勝なし0)。"""
    return 3 if n >= 8 else (2 if n >= 5 else 0)


def parse_hr_fukusho(b):
    """HR(払戻)生バイト → {馬番str: 複勝確定払戻(円/100円)}。
    公式仕様(JV-Data470 フォーマット)で確定: <複勝払戻> 位置142・5枠・13byte刻み
    = 馬番[142,2] 払戻金[144,9] 人気[153,2]。払戻金は¥100あたりの払戻額。"""
    out = {}
    for i in range(5):
        p = 142 + i * 13
        ban = bs(b, p, 2).decode("cp932", "replace").strip()
        pay = bs(b, p + 2, 9).decode("cp932", "replace").strip()
        if ban.isdigit() and int(ban) > 0 and pay.isdigit() and int(pay) > 0:
            out[str(int(ban))] = int(pay)
    return out


def parse_hr_trio(b):
    """HR <3連複払戻> 位置550・3枠・18byte: 組番[550,6](3頭)+払戻金[556,9]。→ [(frozenset3頭, 払戻)]。"""
    out = []
    for i in range(3):
        p = 550 + i * 18
        kumi = bs(b, p, 6).decode("cp932", "replace").strip()
        pay = bs(b, p + 6, 9).decode("cp932", "replace").strip()
        if len(kumi) == 6 and kumi.isdigit() and pay.isdigit() and int(pay) > 0:
            out.append((frozenset([int(kumi[:2]), int(kumi[2:4]), int(kumi[4:])]), int(pay)))
    return out


def parse_hr_umatan(b):
    """HR <馬単払戻> 位置454・6枠・16byte = 組番[454,4](1着2着の順)+払戻金[458,9]+人気[467,3]。
    → [((1着馬番,2着馬番), 払戻)]。実証導出(hr_offsets_verify.json): 3494レースで
    先頭組番=確定1-2着 100%一致・全枠払戻数値化 OK。刻み16はワイド/馬連と同一(組番4+払戻9+人気3)。"""
    out = []
    for i in range(6):
        p = 454 + i * 16
        kumi = bs(b, p, 4).decode("cp932", "replace").strip()
        pay = bs(b, p + 4, 9).decode("cp932", "replace").strip()
        if len(kumi) == 4 and kumi.isdigit() and pay.isdigit() and int(pay) > 0:
            out.append(((int(kumi[:2]), int(kumi[2:])), int(pay)))
    return out


def parse_hr_sanrentan(b):
    """HR <三連単払戻> 位置604・6枠・18byte = 組番[604,6](1-2-3着の順)+払戻金[610,9]+人気[619,3]。
    → [((1着,2着,3着), 払戻)]。実証導出(hr_offsets_verify.json): 3494レースで
    先頭組番=確定1-2-3着 100%一致。刻み18は三連複と同一(組番6+払戻9+人気3)。

    ★3着同着レース(12件/0.34%)の堅牢化(第2ラウンド検収finding): 同着レースでは
    第1組番(=確定1-2-3着)は正しく[604]に整列するが、第2組番以降は追加の同着組が
    +1バイトずれて格納されており、固定18byte刻みで読むと別フィールドのバイトを拾って
    偽の組番(例 (0,80,71))+偽の9桁払戻(例 100002894)を吐く。→ 各枠を独立に検査し、
    馬番が1-18の範囲外/0を含む組は不正として除外する。第1組番は常に有効=挙動不変。
    (ずれた同着第2組は本ガードでは復元せず破棄。=偽陽性を出さないことを優先)"""
    out = []
    for i in range(6):
        p = 604 + i * 18
        kumi = bs(b, p, 6).decode("cp932", "replace").strip()
        pay = bs(b, p + 6, 9).decode("cp932", "replace").strip()
        if len(kumi) == 6 and kumi.isdigit() and pay.isdigit() and int(pay) > 0:
            a, c, d = int(kumi[:2]), int(kumi[2:4]), int(kumi[4:])
            if not (1 <= a <= 18 and 1 <= c <= 18 and 1 <= d <= 18):
                continue                       # 範囲外/0=別フィールドのバイト混入=破棄
            out.append(((a, c, d), int(pay)))
    return out


def parse_hr_tansho(b):
    """HR <単勝払戻> 位置103・3枠・13byte = 馬番[103,2]+払戻金[105,9]+人気[114,2]。
    → {馬番str: 単勝確定払戻(円/100円)}。edge_scan から移設し払戻parserを本ファイルに一本化(F-17/R-02)。"""
    out = {}
    for i in range(3):
        p = 103 + i * 13
        ban = bs(b, p, 2).decode("cp932", "replace").strip()
        pay = bs(b, p + 2, 9).decode("cp932", "replace").strip()
        if ban.isdigit() and int(ban) > 0 and pay.isdigit() and int(pay) > 0:
            out[str(int(ban))] = int(pay)
    return out


def parse_hr_combo(b, pos, count):
    """HR の組合せ払戻(枠連 pos=207/馬連 pos=246/ワイド pos=294): 組番[pos,4]+払戻金[pos+4,9]。
    → [(frozenset{馬番,馬番}, 払戻)]。edge_scan から移設(F-17/R-02)。"""
    out = []
    for i in range(count):
        p = pos + i * 16
        kumi = bs(b, p, 4).decode("cp932", "replace").strip()
        pay = bs(b, p + 4, 9).decode("cp932", "replace").strip()
        if len(kumi) == 4 and kumi.isdigit() and pay.isdigit() and int(pay) > 0:
            out.append((frozenset([int(kumi[:2]), int(kumi[2:])]), int(pay)))
    return out


def cmd_dump_hr(date, jyo, race, db_path=DEFAULT_DB):
    """HRの複勝オフセット検証: 該当レースのHR生バイト周辺をasciiで見て、着順1-3と突合する。"""
    con = db_open(db_path)
    jyo = str(jyo).zfill(2); race = str(race).zfill(2)
    rk = None
    for (k, raw) in con.execute("SELECT racekey, raw FROM ra WHERE date=?", (date,)):
        bb = bytes(raw)
        if fnum(bb, 20, 2) == jyo and fnum(bb, 26, 2) == race:
            rk = k; break
    prow = con.execute("SELECT raw FROM pay WHERE racekey=?", (rk,)).fetchone() if rk else None
    if not prow:
        print("HR無し(pay未格納→再build要)"); con.close(); return
    b = bytes(prow[0])
    print("HR len=%d 区分=%s" % (len(b), fnum(b, 3, 1)))
    print("単勝域 pos103-141: [%s]" % bs(b, 103, 39).decode("cp932", "replace"))
    print("複勝域 pos142-206: [%s]" % bs(b, 142, 65).decode("cp932", "replace"))
    print("parse_hr_fukusho:", parse_hr_fukusho(b))
    pl = []
    for (sraw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
        s = bytes(sraw); c = fnum(s, 335, 2)
        if c.isdigit() and 1 <= int(c) <= 3:
            pl.append((int(c), fnum(s, 29, 2)))
    print("着順1-3(複勝的中すべき馬番):", sorted(pl))
    con.close()


def cmd_backtest(orders_csv, db_path=DEFAULT_DB, brief=False):
    """bet_orders.csv(日付/場所/R/馬番/金額) を、DBの確定着順×複勝確定払戻(HR)で採点し回収率を出す。
    brief=True で個別行を省き日別+合計のみ(期間バックテスト用)。"""
    import jv_odds
    if not os.path.exists(db_path):
        print("DBが無い: %s" % db_path); return
    if not os.path.exists(orders_csv):
        print("bet_ordersが無い: %s" % orders_csv); return
    con = db_open(db_path)
    name_jyo = {v: k for k, v in JYO_NAME.items()}   # 場名 -> コード
    rows = list(csv.DictReader(open(orders_csv, encoding="utf-8-sig")))
    races = {}
    order = []
    for r in rows:
        if (r.get("式別") or "").strip() != "複勝":
            continue
        k = ((r.get("日付") or "").strip(), (r.get("場所") or "").strip(), (r.get("R") or "").strip())
        if k not in races:
            races[k] = []; order.append(k)
        races[k].append(r)
    lines = ["=== 回収率バックテスト (確定着順×複勝確定払戻HR / HR未取込は複勝下限で保守概算) ==="]
    tot_s = tot_r = hit = nbet = 0
    unconf = 0
    any_hr = False
    daily = {}
    for (date, loc, R) in order:
        bets = races[(date, loc, R)]
        jyo = name_jyo.get(loc, "")
        rk = ra = None
        for (k, raw) in con.execute("SELECT racekey, raw FROM ra WHERE date=?", (date,)):
            b = bytes(raw)
            if fnum(b, 20, 2) == jyo and fnum(b, 26, 2) == R.zfill(2):
                rk = k; ra = b; break
        if not rk:
            lines.append("%s %s %sR: DBに該当レース無し" % (date, loc, R)); continue
        n = int(fnum(ra, 884, 2)) if fnum(ra, 884, 2).isdigit() else 0
        line = _fukuline(n)
        chaku = {}
        for (raw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
            s = bytes(raw); ban = fnum(s, 29, 2); ch = fnum(s, 335, 2)
            if ban.isdigit():
                chaku[int(ban)] = int(ch) if (ch.isdigit() and int(ch) > 0) else None
        orow = con.execute("SELECT raw FROM odds WHERE racekey=?", (rk,)).fetchone()
        o1 = jv_odds.parse_o1(bytes(orow[0]).decode("cp932", "replace")) if orow else {}
        prow = con.execute("SELECT raw FROM pay WHERE racekey=?", (rk,)).fetchone()
        hrf = parse_hr_fukusho(bytes(prow[0])) if prow else {}
        if hrf:
            any_hr = True
        if all(v is None for v in chaku.values()):
            unconf += 1
            lines.append("%s %s %sR: 着順未確定(再buildで確定着順が入る)" % (date, loc, R)); continue
        rs = rr = rn = rh = 0
        sub = []
        for bt in bets:
            ban = int(str(bt.get("馬番")).strip()); yen = int(str(bt.get("金額")).strip())
            nm = (bt.get("馬名") or "").strip()
            cc = chaku.get(ban)
            od = o1.get(str(ban)) or {}
            placed = bool(line) and cc is not None and cc <= line
            hp = hrf.get(str(ban))
            if hp:                                   # 確定払戻あり=複勝的中(確定)
                ret = int(yen * hp / 100.0); disp = "確定%.1f倍" % (hp / 100.0); placed = True
            elif placed:                             # 着順は複勝圏だがHR未取込→複勝下限で保守概算
                lo = od.get("fuku_lo")
                ret = int(yen * lo) if lo else 0; disp = ("概算下限%.1f" % lo) if lo else "複勝?"
            else:
                rng = ("%.1f〜%.1f" % (od["fuku_lo"], od["fuku_hi"])) if (od.get("fuku_lo") and od.get("fuku_hi")) else "-"
                ret = 0; disp = "複勝%s" % rng
            rs += yen; rr += ret; rn += 1
            if placed:
                rh += 1
            sub.append("    馬番%2d %-12s 着%s %s %s 投%d→戻%d" %
                       (ban, nm, (cc if cc else "?"), ("的中" if placed else "外 "), disp, yen, ret))
        tot_s += rs; tot_r += rr; nbet += rn; hit += rh
        dd = daily.setdefault(date, [0, 0, 0, 0])
        dd[0] += rs; dd[1] += rr; dd[2] += rh; dd[3] += rn
        if not brief:
            lines.append("%s %s %sR (%d頭/%d着まで複勝) 投%d→戻%d 回収%.0f%%" %
                         (date, loc, R, n, line, rs, rr, 100 * rr / max(rs, 1)))
            lines += sub
    if daily:
        lines.append("")
        lines.append("--- 日別回収率 ---")
        for d in sorted(daily):
            s, r2, h2, nb2 = daily[d]
            lines.append("  %s  投%7d→戻%7d  回収%4.0f%%  的中%2d/%2d" %
                         (d, s, r2, 100 * r2 / max(s, 1), h2, nb2))
    lines.append("")
    lines.append("【合計】投下 %d円 → 払戻 %d円  回収率 %.1f%%  的中 %d/%d点 %s" %
                 (tot_s, tot_r, 100 * tot_r / max(tot_s, 1), hit, nbet,
                  ("(未確定%dレース除外)" % unconf if unconf else "")))
    if not any_hr:
        lines.append("※確定払戻(HR)が未取込→複勝下限の保守概算です。GUIの『前走DB更新』(再build)で")
        lines.append("  確定払戻が入り、正確な回収率になります(複勝オッズの中央値概算は廃止しました)。")
    con.close()
    out = r".\assembled\backtest.txt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("-> %s" % out)


def cmd_settle(bet_log_csv, db_path=DEFAULT_DB):
    """bet_log.csv(前向き台帳) の各行を (race_id, 馬番) でDBと突合し、
    確定着順(se pos335)と実払戻(複勝=parse_hr_fukusho)を埋めて上書き保存する(F-04 自動突合)。
    ・式別列があり複勝以外の行はスキップ(件数報告)。式別列が無ければ全て複勝とみなす(現行台帳=複勝のみ)。
    ・race_id が空/不正の行(旧形式)は突合不能としてスキップ。
    ・集計(的中率・実測ROI)をprintし、results/settle_history.csv に履歴を追記=蓄積。"""
    import datetime as _dt
    if not os.path.exists(db_path):
        print("DBが無い: %s" % db_path); return
    if not os.path.exists(bet_log_csv):
        print("bet_logが無い: %s" % bet_log_csv); return
    rows = list(csv.DictReader(open(bet_log_csv, encoding="utf-8-sig")))
    if not rows:
        print("bet_logが空: %s" % bet_log_csv); return
    fieldnames = list(rows[0].keys())
    for col in ("確定着順", "実払戻"):        # 結果列が無い旧台帳には追加
        if col not in fieldnames:
            fieldnames.append(col)
            for r in rows:
                r[col] = ""
    con = db_open(db_path)
    # レース単位でDBを一度だけ引く(race_id -> (chaku dict, fukusho dict) をキャッシュ)
    race_cache = {}

    def _lookup(rid):
        if rid in race_cache:
            return race_cache[rid]
        date, jyo, R = rid[:8], rid[8:10], rid[10:12]
        rk = None
        for (k, raw) in con.execute("SELECT racekey, raw FROM ra WHERE date=?", (date,)):
            b = bytes(raw)
            if fnum(b, 20, 2) == jyo and fnum(b, 26, 2) == R.zfill(2):
                rk = k; break
        if not rk:
            race_cache[rid] = (None, None); return race_cache[rid]
        chaku = {}
        for (raw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,)):
            s = bytes(raw); ban = fnum(s, 29, 2); ch = fnum(s, 335, 2)
            if ban.isdigit():
                chaku[int(ban)] = int(ch) if (ch.isdigit() and int(ch) > 0) else None
        prow = con.execute("SELECT raw FROM pay WHERE racekey=?", (rk,)).fetchone()
        hrf = parse_hr_fukusho(bytes(prow[0])) if prow else {}
        race_cache[rid] = (chaku, hrf)
        return race_cache[rid]

    n_target = n_skip_shiki = n_no_rid = n_no_race = n_unconf = 0
    n_match = n_hit = 0
    tot_s = tot_r = 0
    for r in rows:
        shiki = (r.get("式別") or "複勝").strip() or "複勝"   # 式別列が無い台帳は複勝扱い
        if shiki != "複勝":
            n_skip_shiki += 1
            continue
        n_target += 1
        rid = (r.get("race_id") or "").strip()
        if not (len(rid) == 12 and rid.isdigit()):
            n_no_rid += 1
            continue
        try:
            ban = int(str(r.get("馬番")).strip())
        except (ValueError, TypeError):
            n_no_rid += 1
            continue
        chaku, hrf = _lookup(rid)
        if chaku is None:
            n_no_race += 1
            continue
        if all(v is None for v in chaku.values()):     # 着順未確定(再build前)
            n_unconf += 1
            continue
        cc = chaku.get(ban)
        n_match += 1
        r["確定着順"] = str(cc) if cc else ""
        try:
            yen = int(str(r.get("stake")).strip())
        except (ValueError, TypeError):
            yen = 0
        hp = hrf.get(str(ban))                          # 複勝確定払戻(¥100あたり)
        if hp:
            ret = int(yen * hp / 100.0); n_hit += 1
        else:
            ret = 0
        r["実払戻"] = str(ret)
        tot_s += yen; tot_r += ret
    con.close()
    # 上書き保存(列順=元の順+結果列)
    with open(bet_log_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    roi = 100.0 * tot_r / max(tot_s, 1)
    print("=== --settle 自動突合結果 (%s) ===" % bet_log_csv)
    print("  対象(複勝)行 %d / 突合成功 %d / 式別スキップ %d / race_id無効 %d / DB該当なし %d / 着順未確定 %d"
          % (n_target, n_match, n_skip_shiki, n_no_rid, n_no_race, n_unconf))
    print("  的中 %d/%d点  投下 %d円 → 払戻 %d円  実測ROI %.1f%%"
          % (n_hit, n_match, tot_s, tot_r, roi))
    # 履歴蓄積(F-04): results/settle_history.csv に1行追記
    res_dir = r".\results"
    os.makedirs(res_dir, exist_ok=True)
    hist = os.path.join(res_dir, "settle_history.csv")
    newfile = not os.path.exists(hist)
    with open(hist, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if newfile:
            w.writerow(["実行日時", "対象行数", "突合成功数", "的中数", "投下", "払戻", "ROI"])
        w.writerow([_dt.datetime.now().isoformat(timespec="seconds"),
                    n_target, n_match, n_hit, tot_s, tot_r, "%.1f" % roi])
    print("  → 履歴を %s に追記(蓄積)。" % hist)


# ---- 47列フルカード生成(出走馬=DB/0B15, 前走=DB, 父母父=all3.csv) ----
SEX = {"1": "牡", "2": "牝", "3": "セ"}

# 47列ライブ形式の 出力位置 -> ヘッダ名(assemble_card.py と同一レイアウト)
OUT47 = {0: "枠番", 2: "番", 3: "馬名S", 4: "性別", 5: "年齢", 6: "斤量",
         8: "騎手", 9: "所属", 10: "調教師", 11: "父", 12: "母父",
         13: "人気", 14: "単勝", 18: "間隔", 24: "前距離", 28: "前走斤量", 30: "体重",
         33: "前走着順", 34: "前走着差", 38: "前4角", 39: "前走平均1F", 40: "前走上り3F",
         42: "前PCI", 43: "前RPCI", 44: "前走人気", 45: "複勝下限", 46: "複勝上限"}
OUT47_W = 47


def _out47_header():
    h = ["f%02d" % i for i in range(OUT47_W)]
    for i, n in OUT47.items():
        h[i] = n
    return h


def _sire_map(path=r".\all3.csv"):
    """all3.csv: 馬名 -> (種牡馬, 母父馬)。(同一馬は親が同じなので上書きで可)"""
    m = {}
    with open(path, encoding="cp932", newline="") as f:
        rows = csv.reader(f)
        next(rows, None)
        for r in rows:
            if len(r) > 15 and r[11].strip():
                m[r[11].strip()] = (r[14].strip(), r[15].strip())
    return m


def _kg(s):
    """斤量・前走斤量: '565'(0.1kg) -> '56.5'"""
    return ("%.1f" % (int(s) / 10.0)) if s and s.isdigit() else (s or "")


def _int(s):
    """'05' -> '5'(0埋め除去)。数字でなければそのまま。"""
    s = (s or "").strip()
    return str(int(s)) if s.lstrip("+-").isdigit() else s


def _chakusa(s):
    """SE TimeDiff '+007'/'0000' -> '0.7'/'0.0'(着差=勝ち馬からの秒差, 1/10秒)。'----'等は空。"""
    core = (s or "").strip().lstrip("+-")
    return ("%.1f" % (int(core) / 10.0)) if core.isdigit() else ""


def _find_racekey(con, yyyymmdd, jyo, race):
    jyo = str(jyo).zfill(2)
    race = str(race).zfill(2)
    for (raw,) in con.execute("SELECT raw FROM ra WHERE date=?", (yyyymmdd,)):
        b = bytes(raw)
        if fnum(b, 20, 2) == jyo and fnum(b, 26, 2) == race:
            return bytes(b[11:27]).hex(), b
    return None, None


JYO_NAME = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
            "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}


def race_cond(ra):
    """RA(生バイト) → レース条件 {dist, jyo, loc, race, course}。
    course: 芝/ダ/障 を TrackCD(pos706: 10-22芝 / 23-29ダ / 50+障)から判定。"""
    jyo = fnum(ra, 20, 2)
    tc = fnum(ra, 706, 2)
    course = "芝"
    if tc.isdigit():
        t = int(tc)
        course = "ダ" if 23 <= t <= 29 else ("障" if t >= 50 else "芝")
    return {"dist": fnum(ra, 698, 4), "jyo": jyo, "loc": JYO_NAME.get(jyo, jyo),
            "race": fnum(ra, 26, 2), "course": course}


def _load_idx_sire(con):
    arecs = [bytes(raw) for (raw,) in con.execute("SELECT raw FROM ra")]
    arecs += [bytes(raw) for (raw,) in con.execute("SELECT raw FROM se")]
    return index_accum(arecs), _sire_map()


def _write_card(rows, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="cp932", newline="") as f:
        csv.writer(f).writerows(rows)


def _write_outputs(rows, ra, out_path):
    """カード本体 + 条件サイドカー(.cond: dist,course,loc,cond)を書き出す。
    GUIがCOM無しで距離/コース/場を読めるようにするため(馬場condは既定'良')。"""
    _write_card(rows, out_path)
    if ra is not None:
        c = race_cond(ra)
        with open(os.path.splitext(out_path)[0] + ".cond", "w", encoding="cp932", newline="") as f:
            f.write("dist,course,loc,cond\n%s,%s,%s,良\n" % (c["dist"], c["course"], c["loc"]))


def _race_odds(con, rk):
    """DBの確定O1(racekey)を {馬番str: {tan,ninki,fuku_lo,fuku_hi}} に解析。無ければ空。"""
    row = con.execute("SELECT raw FROM odds WHERE racekey=?", (rk,)).fetchone()
    if not row:
        return {}
    try:
        import jv_odds
        return jv_odds.parse_o1(bytes(row[0]).decode("cp932", "replace"))
    except Exception:
        return {}


def _assemble_rows(entries, idx, sire, target_date, odds=None):
    """出走馬SE群 + 前走idx + 父母父map(+オッズ) → 47列カードの行list(ヘッダ込み)。
    出走馬=DB(蓄積)でも0B15(live)でも同じparse_seなので共用。
    odds={馬番str:{tan,ninki,fuku_lo,fuku_hi}} があれば 13人気/14単勝/45-46複勝 を埋める。"""
    odds = odds or {}
    rows = [_out47_header()]
    for se in sorted(entries, key=lambda b: int(fnum(b, 29, 2)) if fnum(b, 29, 2).isdigit() else 0):
        h = parse_se(se)
        pf = prev_features(idx, target_date, ketto=h["ketto"], name=h["bamei"])
        sm = sire.get(h["bamei"], ("不明", "不明"))
        o = [""] * OUT47_W
        o[0] = h["waku"]; o[2] = _int(h["umaban"]); o[3] = h["bamei"]
        o[4] = SEX.get(h["sei"], h["sei"]); o[5] = _int(h["age"])
        # 斤量(col6)は整数表記(例 55)・前走斤量(col28)は .1f(例 52.0): TARGETカードの流儀に合わせる
        o[6] = ("%g" % (int(h["kinryo"]) / 10.0)) if h["kinryo"].strip().isdigit() else (h["kinryo"] or "")
        o[8] = h["kishu"]; o[10] = h["chokyoshi"]; o[11] = sm[0]; o[12] = sm[1]
        if pf:
            o[18] = "" if pf["interval_days"] is None else str(round(pf["interval_days"] / 7.0))  # 週
            o[24] = "" if pf["prev_dist"] is None else str(pf["prev_dist"])
            o[28] = _kg(pf["prev_kinryo"])
            o[33] = _int(pf["prev_chaku"])
            o[34] = _chakusa(pf["prev_timediff"])
            o[38] = _int(pf["prev_kado4"])
            o[39] = "" if pf["prev_avg1f"] is None else ("%.2f" % pf["prev_avg1f"])
            o[40] = "" if pf["prev_agari3f"] is None else ("%.1f" % pf["prev_agari3f"])
            o[42] = "" if pf["prev_pci"] is None else ("%.1f" % pf["prev_pci"])
            o[43] = "" if pf["prev_rpci"] is None else ("%.1f" % pf["prev_rpci"])
            o[44] = _int(pf["prev_ninki"])
        od = odds.get(_int(h["umaban"])) or odds.get(h["umaban"])
        if od:
            if od.get("ninki") is not None:
                o[13] = od["ninki"]
            if od.get("tan") is not None:
                o[14] = od["tan"]
            if od.get("fuku_lo") is not None:
                o[45] = od["fuku_lo"]
            if od.get("fuku_hi") is not None:
                o[46] = od["fuku_hi"]
        rows.append(o)
    return rows


def cmd_assemble_race(yyyymmdd, jyo, race, out_path, db_path=DEFAULT_DB):
    """DB(全期間)から、指定レースの47列ライブカードを生成。"""
    if not os.path.exists(db_path):
        print("DBが無い: %s → 先に --build-db" % db_path)
        return
    con = db_open(db_path)
    rk, _ra = _find_racekey(con, yyyymmdd, str(jyo), str(race))
    if not rk:
        print("該当レース無し date=%s 場=%s R=%s" % (yyyymmdd, jyo, race))
        con.close()
        return
    entries = [bytes(raw) for (raw,) in con.execute("SELECT raw FROM se WHERE racekey=?", (rk,))]
    odds = _race_odds(con, rk)
    idx, sire = _load_idx_sire(con)
    con.close()
    _write_outputs(_assemble_rows(entries, idx, sire, yyyymmdd, odds=odds), _ra, out_path)
    print("assembled %d頭 (date=%s 場=%s R=%s) -> %s" % (len(entries), yyyymmdd, jyo, race, out_path))
    print("  ※オッズ4列(13人気/14単勝/45複勝下限/46複勝上限)と30体重は空欄=後段で差込/既定値")


def cmd_assemble_day(yyyymmdd, out_dir, db_path=DEFAULT_DB):
    """DB収録分の指定日・全レースを一括で47列カード化(過去日/既収録分。COM不要)。"""
    if not os.path.exists(db_path):
        print("DBが無い: %s → 先に --build-db" % db_path)
        return
    con = db_open(db_path)
    races = {}
    for (raw,) in con.execute("SELECT raw FROM ra WHERE date=?", (yyyymmdd,)):
        b = bytes(raw)
        races[bytes(b[11:27]).hex()] = (fnum(b, 20, 2), fnum(b, 26, 2), b)
    ent = {}
    for (rk, raw) in con.execute("SELECT racekey, raw FROM se WHERE date=?", (yyyymmdd,)):
        ent.setdefault(rk, []).append(bytes(raw))
    odm = {rk: _race_odds(con, rk) for rk in races}
    idx, sire = _load_idx_sire(con)
    con.close()
    if not races:
        print("DBに %s のレースが無い(未来日は --assemble-live を使う)" % yyyymmdd)
        return
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for rk, (jyo, r, ra) in sorted(races.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        entries = ent.get(rk, [])
        if not entries:
            continue
        _write_outputs(_assemble_rows(entries, idx, sire, yyyymmdd, odds=odm.get(rk)), ra,
                       os.path.join(out_dir, "%s_%s%s.csv" % (yyyymmdd, jyo, r)))
        n += 1
        print("  場%s R%s %d頭 オッズ%d頭 -> %s_%s%s.csv" %
              (jyo, r, len(entries), len(odm.get(rk) or {}), yyyymmdd, jyo, r))
    print("全%dレース生成 -> %s" % (n, out_dir))


def _live_race(raceid):
    """0B15(無ければ0B12)で1レースの (RA, [SE]) を取得。発売前でも枠順確定後なら出る。"""
    for ds in ("0B15", "0B12"):
        recs = fetch_records(ds, raceid)
        se = [r for r in recs if r[:2] == b"SE"]
        if se:
            ra = next((r for r in recs if r[:2] == b"RA"), None)
            return ra, se
    return None, []


def cmd_assemble_one(yyyymmdd, jyo, race, out_path, db_path=DEFAULT_DB):
    """【COM/32bit】1レースだけ 0B15出馬表 + 0B31速報オッズ で47列カード生成(本番のオッズ即更新用)。"""
    if not os.path.exists(db_path):
        print("DBが無い: %s" % db_path)
        return
    raceid = yyyymmdd + str(jyo).zfill(2) + str(race).zfill(2)
    ra, entries = _live_race(raceid)
    if not entries:
        print("出馬表なし(発売前/枠順前?) raceid=%s" % raceid)
        return
    od = {}
    try:
        import jv_odds
        od = jv_odds.fetch_odds(raceid)
    except Exception as e:
        print("オッズ取得失敗 %s: %r" % (raceid, e))
    con = db_open(db_path)
    idx, sire = _load_idx_sire(con)
    con.close()
    _write_outputs(_assemble_rows(entries, idx, sire, yyyymmdd, odds=od), ra, out_path)
    print("1レース更新 %d頭 オッズ%d頭 -> %s" % (len(entries), len(od), out_path))


def cmd_assemble_live(yyyymmdd, out_dir, db_path=DEFAULT_DB):
    """【COM/32bit】指定日の全場全Rを 0B15(速報出馬表)から取得して一括47列カード化。
    前走=DB, 父母父=all3.csv。0B15は枠順確定後に出る(未来日は要race-day/前日確認)。
    per-raceの0B15はレコード少=リーク無し(蓄積バルクと違い安全)。"""
    if not os.path.exists(db_path):
        print("DBが無い: %s → 先に --build-db" % db_path)
        return
    con = db_open(db_path)
    idx, sire = _load_idx_sire(con)
    con.close()
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for jyo in ["%02d" % j for j in range(1, 11)]:
        if not _live_race(yyyymmdd + jyo + "01")[1]:     # その場の1Rが無ければ非開催→スキップ
            continue
        print("== 場%s 開催あり ==" % jyo, flush=True)
        for ri in range(1, 13):
            raceid = yyyymmdd + jyo + "%02d" % ri
            ra, entries = _live_race(raceid)
            if not entries:
                continue
            od = {}
            try:
                import jv_odds
                od = jv_odds.fetch_odds(raceid)     # 0B31 速報オッズ(発売中のみ)
            except Exception as e:
                print("  オッズ取得失敗 %s: %r" % (raceid, e), flush=True)
            _write_outputs(_assemble_rows(entries, idx, sire, yyyymmdd, odds=od), ra,
                           os.path.join(out_dir, "%s_%s%02d.csv" % (yyyymmdd, jyo, ri)))
            n += 1
            print("  場%s R%d %d頭 オッズ%d頭 -> %s_%s%02d.csv" %
                  (jyo, ri, len(entries), len(od), yyyymmdd, jyo, ri), flush=True)
    print("liveで全%dレース生成 -> %s" % (n, out_dir))
    if n == 0:
        auth = RT_RC_SEEN & {-301, -302, -303}
        if auth:
            # 認証系エラーを「出馬表がまだ無い」と誤報告しない(2026-07-11の実障害で追加)
            print("  ★取得エラー rc=%s: 0レースの原因は認証系の失敗(枠順確定前ではない)。" % sorted(auth))
            print("    -301: 利用キーの同時使用 → TARGET/ブラウザ版を閉じて再実行")
            print("    -302: サービスキーの有効期限切れ → JRA-VAN契約を確認")
            print("    -303: JVLinkAgentが利用キーを見失った → PC再起動(JVLinkAgentの強制kill禁止)")
            print("    詳細: docs/手順_出馬表自動取得.md のトラブル表")
            sys.exit(2)
        print("  0レース: 0B15に出馬表がまだ無い(枠順確定前/前日発売前)。当日近くで再実行。")


def cmd_diff_cards(a_path, b_path):
    """2つの47列カードを【馬名】で突き合わせ列単位diff。枠順前後/オッズ/体重の想定内差は分離表示。"""
    def load(p):
        for enc in ("cp932", "utf-8-sig", "utf-8"):
            try:
                with open(p, encoding=enc, newline="") as f:
                    return list(csv.reader(f))
            except Exception:
                continue
        return []

    A, B = load(a_path), load(b_path)
    if not A or not B:
        print("読込失敗")
        return
    ha, hb = A[0], B[0]
    EXPECTED = {0, 2, 13, 14, 30, 45, 46}   # 枠番/馬番(枠順前後), 人気/単勝/複勝下限上限, 体重

    def by_name(rows):
        d = {}
        for r in rows[1:]:
            if len(r) > 3 and r[3].strip():
                d[r[3].strip()] = r
        return d

    da, db_ = by_name(A), by_name(B)
    width = max(len(ha), len(hb))
    print("差分(馬名照合) A=%s vs B=%s" % (os.path.basename(a_path), os.path.basename(b_path)))
    only = sorted((set(da) | set(db_)) - (set(da) & set(db_)))
    if only:
        print("  片方のみ存在: %s" % " ".join(only))
    real = exp = 0
    for nm in sorted(set(da) & set(db_)):
        ra, rb = da[nm], db_[nm]
        for i in range(width):
            va = ra[i].strip() if i < len(ra) else ""
            vb = rb[i].strip() if i < len(rb) else ""
            if va == vb:
                continue
            cn = ha[i] if (i < len(ha) and not ha[i].startswith("f")) else \
                 (hb[i] if (i < len(hb) and not hb[i].startswith("f")) else "f%02d" % i)
            if i in EXPECTED:
                exp += 1
            else:
                real += 1
                print("  ★%-12s [%02d %s] A=%r B=%r" % (nm, i, cn, va, vb))
    print("要確認の相違 %d 件 / 想定内(枠順前後・オッズ・体重)%d 件" % (real, exp))


def cmd_entries(raceid):
    # 0B15=速報レース情報(出走馬名表/出馬表)。データが無ければ 0B12 も試す。
    recs = []
    for ds in ("0B15", "0B12"):
        recs = fetch_records(ds, raceid)
        if any(r[:2] in (b"RA", b"SE") for r in recs):
            print("dataspec %s でRA/SE取得" % ds)
            break
    ra = [parse_ra(r) for r in recs if r[:2] == b"RA"]
    se = [parse_se(r) for r in recs if r[:2] == b"SE"]
    lines = ["records=%d RA=%d SE=%d" % (len(recs), len(ra), len(se))]
    if ra:
        r = ra[-1]
        lines.append("RA: 場=%s R=%s 距離=%s 出走頭数=%s 区分=%s" %
                     (r["jyo"], r["race"], r["kyori"], r["syusso"], r["kubun"]))
    lines.append("%-4s %-4s %-18s %-4s %-6s %-10s %-12s" %
                 ("枠", "馬番", "馬名", "齢", "斤量", "騎手", "調教師"))
    for h in sorted(se, key=lambda x: int(x["umaban"]) if x["umaban"].isdigit() else 0):
        kin = (int(h["kinryo"]) / 10.0) if h["kinryo"].isdigit() else h["kinryo"]
        lines.append("%-4s %-4s %-18s %-4s %-6s %-10s %-12s" %
                     (h["waku"], h["umaban"], h["bamei"], h["age"], kin, h["kishu"], h["chokyoshi"]))
    out = r".\assembled\jv_entries_check.txt"
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("records=%d RA=%d SE=%d -> %s" % (len(recs), len(ra), len(se), out))


# ---- 自己テスト: parse_hr_sanrentan の同着堅牢化(合成HRレコード) ----
def _mk_hr(sanrentan_region):
    """三連単域(pos604〜)に任意バイト列を置いた合成HRレコードを作る(他域は空白埋め)。"""
    b = bytearray(b" " * 760)
    reg = sanrentan_region.encode("cp932")
    b[603:603 + len(reg)] = reg           # pos604 = index603
    return bytes(b)


def _selftest_sanrentan():
    """同着レースの実データ形状(第1組=正常整列 / 第2組以降=+1ズレの偽組)で、
    parse_hr_sanrentan が『正しい第1組のみ』を返し偽組を出さないことを検証。"""
    ok = True
    # (1) 実データ 202510260404 の三連単域: 正解=(8,7,1)11350。第2組は+1ズレで (0,80,71) 偽。
    b1 = _mk_hr("08070100001135000700807110000289400196")
    r1 = parse_hr_sanrentan(b1)
    combos1 = [c for c, _ in r1]
    cond1 = (((8, 7, 1) in combos1) and all(1 <= a <= 18 and 1 <= c <= 18 and 1 <= d <= 18
                                            for (a, c, d) in combos1)
             and (0, 80, 71) not in combos1)
    print("  [sanrentan同着] 実形状1 parse=%s 判定=%s" % (r1, "OK" if cond1 else "NG"))
    ok = ok and cond1
    # (2) 通常レース(単一組)の第1組は不変であること: (5,3,9) pay 24680。
    b2 = _mk_hr("05030900002468000512")
    r2 = parse_hr_sanrentan(b2)
    cond2 = (r2 == [((5, 3, 9), 24680)])
    print("  [sanrentan通常] parse=%s 判定=%s" % (r2, "OK" if cond2 else "NG"))
    ok = ok and cond2
    return ok


# ---- 自己テスト: カーソル(.last)前進ロジック(モック受信レコードでCOM不要) ----
def _selftest_cursor():
    """_cursor_from_records の規約を検証: (1)受信0件→前進しない (2)受信あり→最大MakeDateまで前進し、
    開催日(pos12)が未来でもMakeDate(pos4)で決まる=W2バグ(開催日で飛ぶ)の再発防止 (3)不正日付は無視。"""
    def mk(makedate, raceday):
        b = bytearray(b" " * 30)
        b[3:11] = makedate.encode("ascii")     # pos4,8 = MakeDate(データ作成日)
        b[11:19] = raceday.encode("ascii")     # pos12,8 = 開催年月日(race day)
        return bytes(b)
    c0 = _cursor_from_records([])                                  # (1) 受信0件
    t0 = (c0 == "")
    recs = [mk("20260703", "20260704"),        # 7/4開催の出馬表(作成7/3)
            mk("20260702", "20260705"),        # 7/5開催の出馬表(作成7/2)=開催日は最大だがMakeDateは最小
            mk("20260704", "20260704")]        # 7/4作成の別レコード
    c1 = _cursor_from_records(recs)                               # (2) 最大MakeDate=7/4(開催日最大の7/5に飛ばない)
    t1 = (c1 == "20260704")
    c2 = _cursor_from_records([mk("        ", "20260705"),        # 空MakeDate
                              mk("2026070X", "20260705")])        # 非数値MakeDate
    t2 = (c2 == "")                                              # (3) 不正は前進させない
    print("  [cursor] 0件→%r(%s) 受信→%r(%s;開催日7/5に飛ばずMakeDate7/4) 不正→%r(%s)" %
          (c0, "OK" if t0 else "NG", c1, "OK" if t1 else "NG", c2, "OK" if t2 else "NG"))
    return t0 and t1 and t2


# ---- 自己テスト: 627hakodate1.csv の16頭でPCI式を検算 ----
def cmd_selftest():
    st_hr = _selftest_sanrentan()
    st_cur = _selftest_cursor()
    p = r".\627hakodate1.csv"
    with open(p, encoding="cp932", newline="") as f:
        rows = list(csv.reader(f))
    ok = 0; tot = 0
    print("%-16s %5s %7s %6s %7s %7s" % ("馬名", "前距離", "平均1F", "上3F", "PCI計", "PCI表"))
    for r in rows[1:]:
        if len(r) <= 39 or not r[3].strip():
            continue
        try:
            dist = float(r[20]); avg1f = float(r[35]); l3 = float(r[36]); pci_card = float(r[38])
        except ValueError:
            continue
        if dist <= 600 or l3 <= 0:
            continue
        time_s = avg1f * (dist / 200.0)          # 走破タイム = 平均1F × ハロン数
        val = pci(time_s, l3, dist)
        tot += 1
        if val is not None and abs(val - pci_card) <= 0.15:
            ok += 1
        print("%-16s %5.0f %7.2f %6.1f %7.1f %7.1f" % (r[3].strip(), dist, avg1f, l3, val, pci_card))
    print("\nPCI一致(|差|<=0.15): %d/%d" % (ok, tot))
    print("三連単同着ガード自己テスト: %s" % ("OK" if st_hr else "NG"))
    print("カーソル前進ロジック自己テスト: %s" % ("OK" if st_cur else "NG"))
    return (ok == tot and tot > 0) and st_hr and st_cur


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(0 if cmd_selftest() else 1)
    if len(sys.argv) >= 3 and sys.argv[1] == "--entries":
        cmd_entries(sys.argv[2])
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--accum-probe":
        cmd_accum_probe(sys.argv[2])
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "--verify-prev":
        cmd_verify_prev(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--verify-prev2":
        cmd_verify_prev2(sys.argv[2], sys.argv[3] if len(sys.argv) >= 4 else 1)
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "--accum-worker":
        # 位置引数: <fromtime> <max_calls> [db_path] [option] [write_cursor] [drop_o6]
        #   後半3つは任意で、省略時は既定(option=1/write_cursor=True/drop_o6=False)=--build-db挙動を不変に保つ。
        cmd_accum_worker(sys.argv[2], sys.argv[3],
                         sys.argv[4] if len(sys.argv) >= 5 else DEFAULT_DB,
                         option=int(sys.argv[5]) if len(sys.argv) >= 6 else 1,
                         write_cursor=(len(sys.argv) < 7 or sys.argv[6] != "0"),
                         drop_o6=(len(sys.argv) >= 8 and sys.argv[7] == "1"))
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--setup-dl":
        cmd_setup_dl(sys.argv[2], sys.argv[3] if len(sys.argv) >= 4 else "RACE")
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--build-db":
        cmd_build_db(sys.argv[2], db_path=sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_DB)
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--build-week":
        # --build-week [週開始日] [no-o6] [db_path]  (順不同で no-o6 を許容)
        wargs = [a for a in sys.argv[2:] if a != "no-o6"]
        cmd_build_week(wargs[0] if len(wargs) >= 1 else None,
                       db_path=wargs[1] if len(wargs) >= 2 else DEFAULT_DB,
                       drop_o6=("no-o6" in sys.argv[2:]))
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--build-training":
        cmd_build_training(sys.argv[2], db_path=sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_DB)
        return
    if len(sys.argv) >= 5 and sys.argv[1] == "--training-worker":
        cmd_training_worker(sys.argv[2], sys.argv[3], sys.argv[4],
                            sys.argv[5] if len(sys.argv) >= 6 else DEFAULT_DB)
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--verify-db":
        cmd_verify_db(sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_DB)
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--check-gaps":
        cmd_check_gaps(sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_DB)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--backtest":
        cmd_backtest(sys.argv[2], sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_DB)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--settle":
        cmd_settle(sys.argv[2], sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_DB)
        return
    if len(sys.argv) >= 5 and sys.argv[1] == "--dump-hr":
        cmd_dump_hr(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    if len(sys.argv) >= 5 and sys.argv[1] == "--assemble-race":
        out = sys.argv[5] if len(sys.argv) >= 6 else r".\assembled\jv_card_out.csv"
        cmd_assemble_race(sys.argv[2], sys.argv[3], sys.argv[4], out)
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "--diff-cards":
        cmd_diff_cards(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--assemble-day":
        cmd_assemble_day(sys.argv[2],
                         sys.argv[3] if len(sys.argv) >= 4 else r".\assembled\day")
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--assemble-live":
        cmd_assemble_live(sys.argv[2],
                          sys.argv[3] if len(sys.argv) >= 4 else r".\assembled\day")
        return
    if len(sys.argv) >= 6 and sys.argv[1] == "--assemble-one":
        cmd_assemble_one(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
