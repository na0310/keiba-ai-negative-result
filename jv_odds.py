# -*- coding: utf-8 -*-
"""JV-Link 速報オッズ 取得・解析(単複枠O1のパーサ本体)。★32bit Python 専用（COM呼び出し時）。

取得は fetch_records(raceid, spec) が spec を受ける: 既定 "0B30"(全賭式O1〜O6) / "0B31"(単複枠O1のみ)。
O1 の解析は本モジュール(parse_o1)。O2〜O6(馬連/ワイド/馬単/三連複/三連単)の解析は jv_odds_exotic.py。

確定したO1レイアウト(0始まりオフセット, レコード長962, cp932/全フィールドASCII数字):
  [0:2]   レコード種別ID "O1"
  [2:3]   データ区分 (1中間 2前日売最終 3最終 4確定 5確定(月) 9中止 0削除)
  [3:11]  データ作成年月日 YYYYMMDD
  [11:27] レースキー(年4/月日4/場2/回2/日2/R2)
  [37:39] 出走頭数
  単勝オッズ配列: pos = 43  + i*8  → 馬番[pos:pos+2] 単勝[pos+2:pos+6] 人気順[pos+6:pos+8]   (28頭)
  複勝オッズ配列: pos = 267 + i*12 → 馬番[pos:pos+2] 最低[pos+2:pos+6] 最高[pos+6:pos+10] 人気順[pos+10:pos+12] (28頭)
  オッズ実値 = int(格納4桁)/10。特殊値: "0000"無投票 / "----"発売前取消 / "****"発売後取消 / 空白=登録なし / "9999"=999.9倍以上

usage:
  python jv_odds.py <raceid> <out_odds.json>   # YYYYMMDDJJRR (例 202606270201)
  python jv_odds.py --dump <raceid> <out.txt>  # 生O1レコードをダンプ(当日のレイアウト確認用)
  python jv_odds.py --selftest                 # 合成レコードで解析器を検証(COM不要・どのPythonでも可)
場コード: 01札幌 02函館 03福島 04新潟 05東京 06中山 07中京 08京都 09阪神 10小倉
"""
import sys
import json

TAN_START = 43
TAN_BLK = 8
FUKU_START = 267
FUKU_BLK = 12
N_HORSE = 28


def _odds(s):
    """4桁オッズ文字列 → 実値(float) or None(無効/無投票/取消/未設定)。"""
    s = (s or "").strip()
    if not s or not s.isdigit():        # "", "----", "****", スペース
        return None
    if int(s) == 0:                     # "0000" 無投票
        return None
    return int(s) / 10.0


def _ban(s):
    s = (s or "").strip()
    if s.isdigit() and int(s) > 0:
        return str(int(s))              # "01" -> "1" (TARGETカードの番列と一致させる)
    return None


def parse_o1(rec):
    """O1レコード文字列 → {馬番(str): {tan, ninki, fuku_lo, fuku_hi}}。無効値はキー省略。"""
    if not rec or rec[:2] != "O1":
        return {}
    out = {}
    # 単勝
    for i in range(N_HORSE):
        p = TAN_START + i * TAN_BLK
        ban = _ban(rec[p:p + 2])
        if not ban:
            continue
        o = _odds(rec[p + 2:p + 6])
        nk = rec[p + 6:p + 8].strip()
        d = out.setdefault(ban, {})
        if o is not None:
            d["tan"] = o
        if nk.isdigit():
            d["ninki"] = int(nk)
    # 複勝
    for i in range(N_HORSE):
        p = FUKU_START + i * FUKU_BLK
        ban = _ban(rec[p:p + 2])
        if not ban:
            continue
        lo = _odds(rec[p + 2:p + 6])
        hi = _odds(rec[p + 6:p + 10])
        d = out.setdefault(ban, {})
        if lo is not None:
            d["fuku_lo"] = lo
        if hi is not None:
            d["fuku_hi"] = hi
    # 中身が空(全部無効)の馬は落とす
    return {k: v for k, v in out.items() if v}


def fetch_records(raceid, spec="0B30"):
    """JV-Link の速報オッズ(dataspec)を取得し 全レコード文字列のリストを返す。★32bit専用。

    spec="0B30"(既定)= 全賭式(O1単複枠 / O2馬連 / O3ワイド / O4馬単 / O5三連複 / O6三連単)。
    spec="0B31"       = 単複枠オッズのみ(O1)。フォールバック用。
    返り値はレコード種別で振り分ける前の生文字列。呼び手が r[:2] で O1〜O6 を仕分ける。
    """
    import win32com.client
    jv = win32com.client.Dispatch("JVDTLab.JVLink")
    rc = jv.JVInit("UNKNOWN")
    if rc != 0:
        raise RuntimeError("JVInit failed rc=%s" % rc)
    rc = jv.JVRTOpen(spec, raceid)
    print("JVRTOpen('%s',%s) rc=%s" % (spec, raceid, rc))
    if rc != 0:
        # -1 等: 該当データなし(発売中でない/前日夜など)
        try:
            jv.JVClose()
        except Exception:
            pass
        return []
    recs = []
    guard = 0
    while True:
        guard += 1
        if guard > 20000:
            break
        try:
            ret = jv.JVRead("", 130000, "")
        except Exception as e:
            print("JVRead exception:", repr(e))
            break
        code = ret[0] if isinstance(ret, tuple) else ret
        buff = ret[1] if (isinstance(ret, tuple) and len(ret) > 1) else ""
        if code == 0:
            break                        # EOF
        if code == -1:
            continue                     # ファイル切替
        if code < 0:
            print("JVRead stop code=%s" % code)
            break
        if isinstance(buff, bytes):
            buff = buff.decode("cp932", "replace")
        if buff:
            recs.append(buff)
    try:
        jv.JVClose()
    except Exception:
        pass
    return recs


def fetch_o1_records(raceid):
    """0B31(単複枠オッズのみ)を取得し 全レコード文字列のリストを返す(後方互換の薄いラッパ)。32bit専用。"""
    return fetch_records(raceid, "0B31")


def fetch_odds(raceid):
    """raceid の直前オッズを {馬番: {...}} で返す。O1が複数あれば最も中身の多いものを採用。"""
    recs = fetch_o1_records(raceid)
    o1s = [r for r in recs if r[:2] == "O1"]
    print("records=%d  O1=%d" % (len(recs), len(o1s)))
    best = {}
    for r in o1s:
        m = parse_o1(r)
        if len(m) >= len(best):
            best = m
    return best


# ---- 自己テスト: 既知値の合成O1を作って解析器を検証 ----
def _build_synthetic():
    buf = [" "] * 962
    def put(off, s):
        for j, ch in enumerate(s):
            buf[off + j] = ch
    put(0, "O1"); put(2, "4"); put(3, "20260627")
    put(11, "2026"); put(15, "0627"); put(19, "02"); put(21, "02"); put(23, "03"); put(25, "01")
    put(35, "16"); put(37, "16")
    # 単勝: 1番=2.1(人気1), 2番=15.0(人気5), 3番=無投票(0000), 残りは登録なし(空白)
    horses = {
        1: {"tan": "0021", "tn": "01", "lo": "0011", "hi": "0013", "fn": "01"},
        2: {"tan": "0150", "tn": "05", "lo": "0030", "hi": "0045", "fn": "05"},
        3: {"tan": "0000", "tn": "  ", "lo": "0000", "hi": "0000", "fn": "  "},
    }
    for i in range(N_HORSE):
        p = TAN_START + i * TAN_BLK
        h = horses.get(i + 1)
        if h:
            put(p, "%02d" % (i + 1)); put(p + 2, h["tan"]); put(p + 6, h["tn"])
        # それ以外は空白のまま(登録なし)
    for i in range(N_HORSE):
        p = FUKU_START + i * FUKU_BLK
        h = horses.get(i + 1)
        if h:
            put(p, "%02d" % (i + 1)); put(p + 2, h["lo"]); put(p + 6, h["hi"]); put(p + 10, h["fn"])
    return "".join(buf)


def _selftest():
    rec = _build_synthetic()
    assert len(rec) == 962, len(rec)
    m = parse_o1(rec)
    print("parsed:", json.dumps(m, ensure_ascii=False))
    ok = True
    exp = {"1": {"tan": 2.1, "ninki": 1, "fuku_lo": 1.1, "fuku_hi": 1.3},
           "2": {"tan": 15.0, "ninki": 5, "fuku_lo": 3.0, "fuku_hi": 4.5}}
    for ban, e in exp.items():
        if m.get(ban) != e:
            ok = False; print("  MISMATCH 馬番%s: got %r want %r" % (ban, m.get(ban), e))
    if "3" in m:
        ok = False; print("  馬番3(無投票)が残っている: %r" % m.get("3"))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(0 if _selftest() else 1)
    if len(sys.argv) >= 4 and sys.argv[1] == "--dump":
        recs = fetch_o1_records(sys.argv[2])
        with open(sys.argv[3], "w", encoding="cp932", newline="") as f:
            for r in recs:
                f.write(r.rstrip("\r\n") + "\n")
        print("dumped %d records -> %s" % (len(recs), sys.argv[3]))
        return
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    raceid, out_json = sys.argv[1], sys.argv[2]
    odds = fetch_odds(raceid)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(odds, f, ensure_ascii=False, indent=1)
    print("%d頭分のオッズ -> %s" % (len(odds), out_json))


if __name__ == "__main__":
    main()
