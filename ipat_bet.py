# -*- coding: utf-8 -*-
"""即PAT(JRAネット投票 Web) 自動投票。複勝専用。★実弾注意★

安全方針:
  - 既定はドライラン(購入確定の直前で停止し、買い目を表示するだけ)。
  - --confirm を明示した時だけ実際に購入。さらに合計金額の手入力確認を求める(設定で)。
  - 1点/1回/件数の上限を超えたら停止。
  - 認証情報は ipat_config.json から読む(無い項目は実行時に getpass で尋ねる)。画面・ログには出さない。

使い方:
  # 当日の発売中に、まずDOM採取(セレクタ最終確定用):
  python ipat_bet.py --recon
  # ドライラン(買い目を即PATに入力するが購入はしない):
  python ipat_bet.py --orders bet_orders.csv --date 20260627 --loc 函館 --race 1
  # 実投票(上限内・確認あり):
  python ipat_bet.py --orders bet_orders.csv --date 20260627 --loc 函館 --race 1 --confirm

注意: 即PATログイン画面/投票フォームは「発売時間内」のみ表示。時間外は実行できない。
"""
import os
import sys
import csv
import json
import argparse
import getpass

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "ipat_config.json")
IPAT_URL = "https://www.ipat.jra.go.jp/"

DEFAULT_SAFETY = {
    "dry_run_default": True,
    "max_yen_per_bet": 10000,
    "max_yen_per_run": 30000,
    "max_bets_per_run": 12,
    "headful": True,
    "require_typed_total_confirm": True,
}


def load_config():
    cfg = {"safety": dict(DEFAULT_SAFETY)}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            user = json.load(f)
        for k in ("inet_id", "kanyusha_bango", "pin", "pars_bango"):
            cfg[k] = user.get(k, "")
        cfg["safety"].update(user.get("safety", {}))
    else:
        print("※ ipat_config.json が無いので認証情報は実行時に入力します。")
        for k in ("inet_id", "kanyusha_bango", "pin", "pars_bango"):
            cfg[k] = ""
    return cfg


def get_secret(cfg, key, label):
    v = cfg.get(key) or ""
    if v:
        return v
    return getpass.getpass("%s を入力(表示されません): " % label)


def load_bets(orders_csv, max_per_bet, max_total, max_count, date=None, loc=None, race=None):
    """bet_orders.csv(日付/場所/R/式別/馬番/金額) → 指定レースの複勝買い目リスト。上限を検証。
    場所/Rが入っていれば date/loc/race で絞り込む(空欄の旧形式は絞らない=後方互換)。"""
    path = orders_csv if os.path.isabs(orders_csv) else os.path.join(HERE, orders_csv)
    bets = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            shiki = (row.get("式別") or "").strip()
            if shiki != "複勝":
                continue
            rloc = (row.get("場所") or "").strip()
            rrace = (row.get("R") or "").strip()
            rdate = (row.get("日付") or "").strip()
            if loc and rloc and rloc != loc:
                continue
            if race and rrace and rrace != str(race):
                continue
            if date and rdate and rdate not in (str(date), str(date)[4:]):
                continue
            try:
                uma = int(str(row.get("馬番")).strip())
                yen = int(str(row.get("金額")).strip())
            except (ValueError, TypeError):
                continue
            bets.append({"umaban": uma, "yen": yen, "name": (row.get("馬名") or "").strip()})
    # --- 安全検証 ---
    errs = []
    if not bets:
        errs.append("複勝の買い目が0件")
    if len(bets) > max_count:
        errs.append("点数 %d > 上限 %d" % (len(bets), max_count))
    total = sum(b["yen"] for b in bets)
    for b in bets:
        if b["yen"] < 100 or b["yen"] % 100 != 0:
            errs.append("金額が100円単位でない: %r" % b)
        if b["yen"] > max_per_bet:
            errs.append("1点 %d円 > 上限 %d円: %r" % (b["yen"], max_per_bet, b))
    if total > max_total:
        errs.append("合計 %d円 > 1回上限 %d円" % (total, max_total))
    return bets, total, errs


# ============================================================
#  Playwright 操作（★ログイン/投票のセレクタは当日DOMで最終確定）
# ============================================================
RECON_DIR = os.path.join(HERE, "assembled", "ipat_recon")


def click_any(page, *cands, timeout=5000):
    """候補セレクタ/テキストを順に試し、最初に見つかったものをクリック。"""
    for c in cands:
        try:
            loc = page.locator(c)
            if loc.count() > 0 and loc.first.is_visible():
                loc.first.click(timeout=timeout)
                return c
        except Exception:
            continue
    raise RuntimeError("クリック対象が見つからない: %r" % (cands,))


def dump_page(page, tag):
    """現在ページのDOM(操作要素)をファイルとstdoutに保存。入力値(value)は出さない。"""
    os.makedirs(RECON_DIR, exist_ok=True)
    lines = ["URL: %s" % page.url, "TITLE: %s" % page.title(), ""]
    for fr in page.frames:
        ctrls = fr.query_selector_all(
            "input, button, select, textarea, a[href], [ng-click], [ui-sref]")
        if not ctrls:
            continue
        lines.append("--- frame %s ---" % fr.url[:90])
        shown = 0
        for el in ctrls:
            try:
                if not el.is_visible():
                    continue
            except Exception:
                continue
            shown += 1
            if shown > 170:
                break
            try:
                tagn = el.evaluate("e=>e.tagName")
                name = el.get_attribute("name")
                eid = el.get_attribute("id")
                typ = el.get_attribute("type")
                ph = el.get_attribute("placeholder")
                txt = (el.inner_text() or "").strip().replace("\n", " ")[:30]
                try:
                    oh = el.evaluate("e=>e.outerHTML").replace("\n", " ")[:140]
                except Exception:
                    oh = ""
                lines.append("  %-7s name=%s id=%s type=%s ph=%s text=%s\n        html=%s"
                             % (tagn, name, eid, typ, ph, txt, oh))
            except Exception:
                pass
    body = "\n".join(lines)
    with open(os.path.join(RECON_DIR, tag + ".txt"), "w", encoding="utf-8") as f:
        f.write(body)
    try:
        page.screenshot(path=os.path.join(RECON_DIR, tag + ".png"), full_page=True)
    except Exception:
        pass
    print("[dump] %s -> %s.txt/.png" % (tag, tag))


def run_login_recon(cfg, headful):
    """★ログインして各画面のDOMをファイル保存するだけ(投票しない)。ユーザー自身が実行する想定。"""
    from playwright.sync_api import sync_playwright
    os.makedirs(RECON_DIR, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=not headful)
        pg = b.new_page()
        try:
            pg.goto(IPAT_URL, wait_until="domcontentloaded", timeout=30000)
            pg.wait_for_timeout(2000)
            dump_page(pg, "01_inetid")
            # INET-ID(確認済セレクタ)
            pg.fill("input[name='inetid']", get_secret(cfg, "inet_id", "INET-ID"))
            click_any(pg, "a[title='ログイン']", "a:has-text('ログイン')",
                      "input[type=submit]", "button:has-text('ログイン')", "text=ログイン")
            pg.wait_for_timeout(2500)
            dump_page(pg, "02_kanyusha")
            # 加入者情報: 表示中の text/password/tel 入力を順に(加入者番号/暗証番号/P-ARS)
            try:
                pg.fill("input[name='i']", get_secret(cfg, "kanyusha_bango", "加入者番号"))
                pg.fill("input[name='p']", get_secret(cfg, "pin", "暗証番号"))
                pg.fill("input[name='r']", get_secret(cfg, "pars_bango", "P-ARS番号"))
                click_any(pg, "a[title='ネット投票メニューへ']", "a[title*='メニュー']")
                pg.wait_for_timeout(3000)
                dump_page(pg, "03_menu")
            except Exception as e:
                print("加入者情報→メニュー遷移は要確認:", e)
                dump_page(pg, "03_after_kanyusha")
            # メニュー上のモーダル(入金案内等)があれば閉じる
            try:
                click_any(pg, "button:has-text('このまま進む')", "button:has-text('閉じる')", timeout=2500)
                pg.wait_for_timeout(800)
            except Exception:
                pass
            # 通常投票 → 出馬表/投票フォーム
            try:
                click_any(pg, "button[ui-sref='bet.basic']", "button:has-text('通常')")
                pg.wait_for_timeout(2500)
                try:
                    click_any(pg, "button:has-text('このまま進む')", timeout=2000)
                    pg.wait_for_timeout(800)
                except Exception:
                    pass
                dump_page(pg, "04_bet")
                # 函館（土） → 1R を選び 出馬表/投票入力フォームを採取
                try:
                    click_any(pg, "button:has-text('函館（土）')")
                    pg.wait_for_timeout(1500)
                    click_any(pg, "button:has-text('1R (')", "button:has-text('1R(')")
                    pg.wait_for_timeout(2500)
                    try:
                        click_any(pg, "button:has-text('このまま進む')", timeout=2000)
                        pg.wait_for_timeout(800)
                    except Exception:
                        pass
                    dump_page(pg, "05_card")
                except Exception as e2:
                    print("出馬表への遷移は要確認:", e2)
                    dump_page(pg, "05_after_race")
            except Exception as e:
                print("通常投票への遷移は要確認:", e)
                dump_page(pg, "04_after_menu")
            print("\n採取完了 ->", RECON_DIR)
            print("※ 投票は一切していません。保存された 0X_*.txt / *.png を共有してください。")
        finally:
            b.close()


def login(page, cfg):
    """即PAT Webにログイン → IPATメニュー。★加入者情報以降のセレクタは recon の結果で確定。"""
    page.goto(IPAT_URL, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(2000)
    # 1) INET-ID 画面(確認済)
    page.fill("input[name='inetid']", get_secret(cfg, "inet_id", "INET-ID"))
    click_any(page, "a[title='ログイン']", "a:has-text('ログイン')",
              "input[type=submit]", "button:has-text('ログイン')", "text=ログイン")
    page.wait_for_timeout(2000)
    # 2) 加入者情報画面(確認済: i=加入者番号 p=暗証番号 r=P-ARS番号)
    page.fill("input[name='i']", get_secret(cfg, "kanyusha_bango", "加入者番号"))
    page.fill("input[name='p']", get_secret(cfg, "pin", "暗証番号"))
    page.fill("input[name='r']", get_secret(cfg, "pars_bango", "P-ARS番号"))
    click_any(page, "a[title='ネット投票メニューへ']", "a[title*='メニュー']")
    page.wait_for_timeout(3000)
    # メニュー到着。モーダル(入金案内等)があれば閉じる(通常投票は place_bets で)
    try:
        click_any(page, "button:has-text('このまま進む')", "button:has-text('閉じる')", timeout=2500)
        page.wait_for_timeout(600)
    except Exception:
        pass


def _uncheck_all(page):
    try:
        for cb in page.locator("input[id^='no']").all():
            try:
                if cb.is_checked():
                    cb.uncheck(force=True)
            except Exception:
                pass
    except Exception:
        pass


def _check_horse(page, n):
    """装飾チェックボックス(span/labelがinputを覆う)を確実にON。Angularのng-changeを発火させる。"""
    base = page.locator("#no%d" % n)
    if base.count() == 0:
        raise RuntimeError("馬番%d のチェックボックスが無い(出走頭数を確認)" % n)
    cb = base.first
    # span(隣接) → 親label → force の順に試し、is_checkedで検証
    for sel in ("#no%d + span" % n, "#no%d ~ span.check" % n):
        loc = page.locator(sel)
        if loc.count() > 0:
            try:
                loc.first.click(force=True)
            except Exception:
                pass
            if cb.is_checked():
                return
    try:
        lab = cb.locator("xpath=ancestor::label[1]")
        if lab.count() > 0:
            lab.first.click(force=True)
            if cb.is_checked():
                return
    except Exception:
        pass
    try:
        cb.check(force=True)
    except Exception:
        pass
    if not cb.is_checked():
        try:
            html = cb.evaluate("e=>e.parentElement.outerHTML")
            print("  [診断] 馬番%d 親HTML: %s" % (n, str(html)[:320]), flush=True)
        except Exception:
            pass
        raise RuntimeError("馬番%d をチェックできない(Angular未反映)" % n)


def place_bets(page, loc, race, day, bets, do_purchase, safety, confirm_total=None):
    """通常投票で複勝を入力。do_purchase=False ならドライラン(購入予定リストで停止=購入しない)。"""
    page.set_default_timeout(20000)

    def step(m):
        print(m, flush=True)
    # メニューのモーダル(入金案内等)を先に閉じる
    try:
        click_any(page, "button:has-text('このまま進む')", "button:has-text('閉じる')", timeout=3000)
        page.wait_for_timeout(600)
    except Exception:
        pass
    step("[1] 通常投票へ")
    click_any(page, "button[ui-sref='bet.basic']", "a[ui-sref='bet.basic']")
    page.wait_for_timeout(2000)
    try:
        click_any(page, "button:has-text('このまま進む')", timeout=2500)
        page.wait_for_timeout(600)
    except Exception:
        pass
    step("[2] 場名=%s（%s）選択" % (loc, day))
    click_any(page, "button:has-text('%s（%s）')" % (loc, day))
    page.wait_for_timeout(1500)
    step("[3] レース=%dR 選択" % race)
    click_any(page, "button:has-text('%dR (')" % race, "button:has-text('%dR(')" % race)
    page.wait_for_timeout(2500)
    try:
        click_any(page, "button:has-text('このまま進む')", timeout=2500)
        page.wait_for_timeout(600)
    except Exception:
        pass
    step("[4] 式別=複勝")
    page.select_option("#bet-basic-type", label="複勝")
    page.wait_for_timeout(1000)
    # 各馬: チェック → 金額(100円単位) → セット
    for b in bets:
        n, units = b["umaban"], b["yen"] // 100
        step("  馬番%d をチェック" % n)
        _check_horse(page, n)
        page.wait_for_timeout(400)
        # 金額欄(有効=非disabledなもの。一括用のdisabledフィールドを避ける)
        amt = page.locator("input.form-control.text-right[maxlength='4']:not([disabled])")
        amt.first.fill(str(units))
        page.get_by_role("button", name="セット", exact=True).click()
        page.wait_for_timeout(1300)
        step("  セット完了: 馬番%d 複勝 %d円(%d単位)" % (n, b["yen"], units))
    # 入力終了 → 購入予定リスト
    page.get_by_role("button", name="入力終了", exact=True).click()
    page.wait_for_timeout(2000)
    dump_page(page, "06_betlist")
    total = sum(b["yen"] for b in bets)
    print("[place_bets] 購入予定リスト表示。複勝%d点 合計%d円。" % (len(bets), total))
    if not do_purchase:
        print("=== ドライラン: 購入は実行しません(購入予定リストで停止) ===")
        return
    # --- 実購入(--confirm 時のみ) ---
    # 安全1: 購入予定リストの件数が想定と一致(二重投入防止)
    cart_rows = page.locator("button[title='この投票内容を削除します。']").count()
    if cart_rows != len(bets):
        print("！購入予定リストの件数 %d が想定 %d と不一致 → 中止(二重防止)" % (cart_rows, len(bets)))
        return
    # 安全2: 合計金額の確認
    if safety.get("require_typed_total_confirm", True):
        if confirm_total is not None:
            if int(confirm_total) != total:
                print("--confirm-total(%s) が合計%d円と不一致 → 中止" % (confirm_total, total))
                return
        else:
            typed = input("実際に購入します。合計%d円。確認のため合計金額を入力: " % total)
            if typed.strip() != str(total):
                print("合計不一致 → 中止")
                return
    step("[購入] 合計金額入力 %d円" % total)
    page.locator("input[maxlength='7']").first.fill(str(total))  # 合計金額入力欄
    page.wait_for_timeout(600)
    dump_page(page, "07_before_purchase")
    step("[購入] 「購入する」をクリック")
    page.get_by_role("button", name="購入する", exact=True).click()  # vm.clickPurchase()
    page.wait_for_timeout(2000)
    # 確認ダイアログ(はい/OK等)があれば確定 ★funded実テストで最終確認
    try:
        click_any(page, "button.btn-ok:has-text('はい')", "button:has-text('はい')",
                  "button.btn-ok:has-text('OK')", "button.btn-ok", timeout=5000)
    except Exception:
        print("確認ダイアログのボタンは要確認(07/08のDOM参照)", flush=True)
    page.wait_for_timeout(2500)
    dump_page(page, "08_purchase_result")
    step("[購入] 完了処理を実行。結果は『投票履歴』で必ず確認してください。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="bet_orders.csv")
    ap.add_argument("--date", help="YYYYMMDD")
    ap.add_argument("--loc", help="競馬場名 例:函館")
    ap.add_argument("--race", type=int, help="レース番号")
    ap.add_argument("--day", default="土", help="開催曜日(場名ボタン用) 土/日")
    ap.add_argument("--confirm", action="store_true", help="実際に購入する(既定はドライラン)")
    ap.add_argument("--confirm-total", dest="confirm_total", type=int, default=None,
                    help="合計金額(円)を明示して確認(--confirmと併用、合計一致時のみ購入)")
    ap.add_argument("--recon", action="store_true", help="ログイン前(INET-ID画面)のDOMを採取して終了")
    ap.add_argument("--login-recon", dest="login_recon", action="store_true",
                    help="ログインして各画面のDOMをファイル採取(投票しない)")
    ap.add_argument("--headful", dest="headful", action="store_true", default=None)
    ap.add_argument("--headless", dest="headful", action="store_false")
    args = ap.parse_args()

    cfg = load_config()
    safety = cfg["safety"]
    headful = safety.get("headful", True) if args.headful is None else args.headful

    if args.recon:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(headless=not headful)
            pg = b.new_page()
            pg.goto(IPAT_URL, wait_until="domcontentloaded", timeout=30000)
            pg.wait_for_timeout(2500)
            dump_page(pg, "01_inetid")
            b.close()
        return

    if args.login_recon:
        run_login_recon(cfg, headful)
        return

    if not (args.date and args.loc and args.race):
        sys.exit("--date --loc --race を指定してください")

    bets, total, errs = load_bets(args.orders, safety["max_yen_per_bet"],
                                  safety["max_yen_per_run"], safety["max_bets_per_run"],
                                  date=args.date, loc=args.loc, race=args.race)
    print("買い目: %d点 合計%d円 (%s %s %dR)" % (len(bets), total, args.date, args.loc, args.race))
    if errs:
        print("■ 安全チェックNG:")
        for e in errs:
            print("  -", e)
        sys.exit("中止")

    do_purchase = bool(args.confirm)
    if not do_purchase:
        print("※ ドライランモード(実購入は --confirm 指定時のみ)")

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=not headful)
        pg = b.new_page()
        try:
            login(pg, cfg)
            place_bets(pg, args.loc, args.race, args.day, bets, do_purchase, safety,
                       confirm_total=args.confirm_total)
        finally:
            if headful and sys.stdin and sys.stdin.isatty():
                print("Enterでブラウザを閉じる。")
                try:
                    input()
                except EOFError:
                    pass
            b.close()


if __name__ == "__main__":
    main()
