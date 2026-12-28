# -*- coding: utf-8 -*-
"""
============================================================================
 keiba_ai.py  —  競馬AI 統合運用プログラム (運用エンジン)
============================================================================
本番構成(複勝・gate0.75・軸上位3・EV配分)。リークフリー実払戻BT 回収率93.8%、
95%CI[83.4,104.3](2026-03〜06、501点)。市場を上回る根拠は確認されていない。

【本番構成】5年データ(all3.csv,2021-2026)で学習した本番複勝戦略。
  実払戻walk-forward BT 回収率93.8% (95%CI [83.4%, 104.3%], 日次クラスタ・ブート n=33日/10000反復/seed20260703)
  (2026-03..06, 501点, gate0.75×軸上位3×EV配分,
  出所 assembled/_btp_4mo.log / results/fukusho_bt_ci.json / 確認用docs(非公開))。
  ※旧近似の上振れ記載はmid近似・確定オッズ依存の上振れ値であり無効
    (監査F-01/F-09で下方確定)。点推定は<100%=赤字だが95%CI上限は104.3%>100%のため、
    現状の33日標本では「赤字」は統計的に未確定(点推定は負けだが有意ではない)。
  ・複勝のみ。単勝/馬連/ワイド/三連複/三連単/紐AI選択/複勝EVフィルタは全て検証で不採用。
  ・モデル   : 軸AI=スタッキング(LGB+HGB+ExtraTrees)。単一LGBより複勝ROI +11pt(旧環境mid近似時代の値・未再検証)。
  ・レース選別: 軸AI(オッズあり)の最上位確率 >= GATE のレースだけ参加(=見送り判定)。
  ・馬選択   : 軸AI上位3頭を複勝で買う(紐AIやEV選択より当たりやすく回収率も上)。
  ・賭け金配分: EV傾斜(∝p_axis×複勝オッズ)。過剰人気の1位を抑え2,3位へ。均等より+3.6pt(旧環境mid近似時代の値・未再検証)。
  ・1点額   : 運用資金 × STAKE_FRAC (資金は即決済で回収されるので元手は小さくて足りる)。

【使い方】
  1) weekly_races.csv に今週のレースを記載(無ければ雛形を自動生成):
       live_csv,dist,course,loc,cond     例) 621tokyo3.csv,2100,ダ,東京,良
  2) 実行:
       conda run -n tobira python keiba_ai.py --bankroll 150000
     主な引数: --bankroll 資金(円) / --gate 参加閾値(既定0.75,量重視0.70/閾値0.80)
               --alloc ev|flat 配分 / --cutoff YYMMDD 過去レース予想(リーク防止)
               --frac 1点の資金比率 / --retrain モデル再学習を強制
  → 参加レース・複勝買い目・賭け金・週サマリーを出力し、bet_log.csv に記録。
     ※初回はモデル学習(スタッキング+能力推定で数分)。以降は all3.csv 不変ならキャッシュで即起動。
============================================================================
"""
import os
import sys
import glob
import pickle
import hashlib
import io
import argparse
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
from competition_starter import load_v10

# ====================================================================
#  Spyder等でF5実行する人向けの設定（ここを編集すれば引数なしで動く）
#  ※ターミナルから --bankroll 等で渡せば、そちらが優先されます。
# ====================================================================
BANKROLL = 150000   # 運用資金(円)。毎週、実際の資金額に更新する(複利の核心)
GATE = 0.75         # 参加閾値(軸AI最上位確率)。複勝は0.75が最適(0.70は量重視)
ALLOC = 'ev'        # 賭け金配分: 'ev'(EV傾斜=推奨) / 'flat'(均等)
FRAC = 0.021        # 1点=資金×2.1%(15万→1点約3170円)=週2万ペース。資金が育てば自動で増える
CUTOFF = ''         # ライブ運用は空。過去レース答え合わせ時のみ日付(YYMMDD)を入れる
#   例 '250621' → 2025/6/21以降を学習除外してリークなし予想。未来レースは空のまま。
# ====================================================================

TRAIN_CSV = 'all3.csv'  # 5年データ(2021-2026)。
V10 = 'keiba_ai_v10.py'
MANIFEST = 'weekly_races.csv'
CACHE = '.keiba_ai_models.pkl'
BET_LOG = 'bet_log.csv'
TE_COLS = ['騎手', '種牡馬', '母父馬', '調教師']
MODEL_VERSION = 'axis-stack-v2'  # モデル構成を変えたらここを更新→キャッシュ自動無効化 (v2: race_id に芝ダ+頭数追加=F-06衝突解消)
BET_ORDERS = 'bet_orders.csv'    # 構造化買い目(TARGET/IPAT連携用)
# 台帳の列仕様(既存列の後ろに拡張列を追加。順序変更禁止=後続の突合・IPAT連携が位置非依存でも名前で参照)
BET_ORDERS_COLS = ['日付', '場所', 'R', '式別', '馬番', '馬名', '金額',
                   'race_id', 'p_axis', 'p_himo', '単勝オッズ', '複勝下限', '複勝上限', '記録時刻']
BET_LOG_COLS = ['run', 'card', 'cond', '馬番', '馬名', 'stake', 'result_chaku',
                'race_id', 'p_axis', 'p_himo', '単勝オッズ', '複勝下限', '複勝上限', '記録時刻',
                '確定着順', '実払戻']
ROMA = {'tokyo': '東京', 'nakayama': '中山', 'hanshin': '阪神', 'kyoto': '京都',
        'chukyo': '中京', 'hakodate': '函館', 'sapporo': '札幌', 'fukushima': '福島',
        'niigata': '新潟', 'kokura': '小倉'}


JYO_CODE = {'01': '札幌', '02': '函館', '03': '福島', '04': '新潟', '05': '東京',
            '06': '中山', '07': '中京', '08': '京都', '09': '阪神', '10': '小倉'}


def parse_card_id(fn):
    """カード名 → (日付, 場所, レース番号)。判別不能は (None,None,None)。
    新形式 20260627_0201.csv → ('20260627','函館',1) / 旧形式 621tokyo3.csv → ('621','東京',3)。
    フルパスでもbasenameで解釈する。"""
    import re
    import os as _os
    stem = _os.path.basename(str(fn))
    if stem.endswith('.csv'):
        stem = stem[:-4]
    m2 = re.match(r'^(\d{8})_(\d{2})(\d{2})$', stem)     # jv_card 形式 YYYYMMDD_場R
    if m2:
        ymd, jj, rr = m2.groups()
        return ymd, JYO_CODE.get(jj, jj), int(rr)
    m = re.match(r'^(\d{3,4})([a-z]+)(\d+)$', stem)      # 旧 621tokyo3 形式
    if not m:
        return None, None, None
    dg, tr, rno = m.groups()
    mmdd = (f"{int(dg[0]):d}{int(dg[1:]):02d}" if len(dg) == 3 else f"{int(dg[:2]):02d}{int(dg[2:]):02d}")
    return mmdd, ROMA.get(tr, tr), int(rno)


JYO_CODE_INV = {v: k for k, v in JYO_CODE.items()}   # 場所名 → 場コード2桁(race_id構成用)


def build_race_id(ymd, basho, rno):
    """(日付, 場所名, R) → race_id = YYYYMMDD+場コード2桁+R2桁 の12桁文字列。
    jv_card の racekey と date/場/R で突合可能な形式。構成不能(旧621形式=年不明 等)は空文字。"""
    s = str(ymd) if ymd is not None else ''
    code = JYO_CODE_INV.get(basho)
    if len(s) == 8 and s.isdigit() and code and rno:
        try:
            return f"{s}{code}{int(rno):02d}"
        except (ValueError, TypeError):
            return ''
    return ''


def data_signature(path):
    st = os.stat(path)
    return hashlib.md5(f"{path}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()


def get_models(mod, retrain=False, cutoff=''):
    """学習済み 軸AI/紐AI と能力推定ルックアップを取得(キャッシュ優先)。
    cutoff(YYMMDD)指定時は その日「以降」を学習から除外(過去レース予想のリーク防止)。"""
    sig = data_signature(TRAIN_CSV) + '|' + (cutoff or 'live') + '|' + MODEL_VERSION
    cache = CACHE if not cutoff else f'.keiba_ai_models_{cutoff}.pkl'
    if not retrain and os.path.exists(cache):
        try:
            with open(cache, 'rb') as f:
                c = pickle.load(f)
            if c.get('sig') == sig:
                print(f"学習済みモデルをキャッシュから読込(即起動)。{'[cutoff '+cutoff+']' if cutoff else ''}")
                return c['axis'], c['himo'], c['look']
        except Exception:
            pass
    if cutoff:
        print(f"モデル学習中(cutoff={cutoff}: この日以降を除外したリークなし学習)...")
    else:
        print("モデル学習中(能力推定Glickoの計算で数分)...")
    base = dict(axis_thr=0.75, min_hit=25.0, n_partners=6, k_partners=6, strong_thr=0.55,
                top3_sum_thr=0.0, use_class=None, te_cols=TE_COLS, strat='auto',
                train_csv=TRAIN_CSV, mode='1', cutoff_date=cutoff,
                cur={'dist': 1600, 'course': 'ダート', 'loc': '東京', 'cond': '良'})
    df = mod.preprocess_train(base)
    # 軸AI=戦略を決めるモデル。最終検証で スタッキング(LGB+HGB+ET) が単一LGBより
    # 複勝ROIが高いと旧環境(mid近似時代)で観測したが未再検証 → スタッキングを採用。
    axis = mod.train_stack(df, mod.axis_features(), TE_COLS, verbose=False, tag='軸AI')
    # 紐AIは表示専用(買い目に不使用)なので単一LGBで高速化。
    himo = mod.train_single(df, mod.himo_features(), TE_COLS, tag='紐AI')
    look = mod.build_rating_lookup(df)
    try:
        with open(cache, 'wb') as f:
            pickle.dump({'sig': sig, 'axis': axis, 'himo': himo, 'look': look}, f)
        print(f"モデルを {cache} に保存(次回から即起動)。")
    except Exception as e:
        print(f"キャッシュ保存スキップ: {e}")
    return axis, himo, look


def make_template():
    cards = []
    for f in sorted(glob.glob('*.csv')):
        if f in (TRAIN_CSV, MANIFEST, BET_LOG) or f.startswith(('training_', 'wide_payouts')):
            continue
        try:
            head = open(f, 'rb').read(200).decode('cp932', errors='ignore')
        except Exception:
            continue
        if '馬名S' in head or ('馬名' in head and '枠番' in head):
            cards.append(f)
    with open(MANIFEST, 'w', encoding='utf-8') as w:
        w.write('live_csv,dist,course,loc,cond\n')
        for c in cards[:30]:
            w.write(f'{c},1600,ダ,東京,良\n')
    return cards[:30]


def per_point_stake(bankroll, frac):
    return max(100, int(round(bankroll * frac / 100.0)) * 100)


def card_fukusho_mid(mod, path):
    """出馬表から 馬番→複勝オッズ中央値(下限上限の平均) を抽出(EV配分用)。"""
    try:
        raw = open(path, 'rb').read()
        text = None
        for enc in ('cp932', 'utf-8', 'shift_jis'):
            try:
                text = raw.decode(enc); break
            except Exception:
                continue
        dfr = pd.read_csv(io.StringIO(text), header=None, dtype=str)
        first = [str(x) for x in dfr.iloc[0].tolist()]
        if any(('馬名S' in c) or (c == '番') for c in first):
            dfr.columns = first
            dfr = dfr[1:].reset_index(drop=True)
        ban = pd.to_numeric(mod.get_safe_col(dfr, ['番', '馬番', 2], np.nan), errors='coerce')
        lo = pd.to_numeric(mod.get_safe_col(dfr, ['複勝下限', '複勝オッズ下限'], np.nan), errors='coerce')
        hi = pd.to_numeric(mod.get_safe_col(dfr, ['複勝上限', '複勝オッズ上限'], np.nan), errors='coerce')
        mid = (lo + hi) / 2
        return {int(b): float(m) for b, m in zip(ban, mid)
                if pd.notna(b) and pd.notna(m) and m > 0}
    except Exception:
        return {}


def card_fukusho_range(mod, path):
    """出馬表から 馬番→(複勝下限, 複勝上限) を抽出(台帳の購入判断時点オッズ記録用)。
    card_fukusho_mid と同じ読み方で下限・上限を分けて返す。欠損は記録しない。"""
    try:
        raw = open(path, 'rb').read()
        text = None
        for enc in ('cp932', 'utf-8', 'shift_jis'):
            try:
                text = raw.decode(enc); break
            except Exception:
                continue
        dfr = pd.read_csv(io.StringIO(text), header=None, dtype=str)
        first = [str(x) for x in dfr.iloc[0].tolist()]
        if any(('馬名S' in c) or (c == '番') for c in first):
            dfr.columns = first
            dfr = dfr[1:].reset_index(drop=True)
        ban = pd.to_numeric(mod.get_safe_col(dfr, ['番', '馬番', 2], np.nan), errors='coerce')
        lo = pd.to_numeric(mod.get_safe_col(dfr, ['複勝下限', '複勝オッズ下限'], np.nan), errors='coerce')
        hi = pd.to_numeric(mod.get_safe_col(dfr, ['複勝上限', '複勝オッズ上限'], np.nan), errors='coerce')
        out = {}
        for b, l, h in zip(ban, lo, hi):
            if pd.notna(b):
                out[int(b)] = (float(l) if pd.notna(l) else None,
                               float(h) if pd.notna(h) else None)
        return out
    except Exception:
        return {}


def ev_weights(picks, mid_map):
    """3頭の賭け金重み ∝ p_axis × 複勝オッズ中央値。合計1で返す(入出力契約は不変)。
    複勝オッズ欠損時のサイレント均等フォールバックを改修(F-12対策):
      ・欠損馬がいれば print で警告(何頭欠損か)。
      ・一部のみ欠損なら、取得できた馬はEV重み・欠損馬は取得済み馬の平均EV重みを与える(部分維持)。
      ・全馬欠損時のみ従来どおり均等(+警告)。"""
    n = len(picks)
    ev = []                              # 取得できた馬のEV(欠損は None)
    for _, r in picks.iterrows():
        m = mid_map.get(int(r['馬番']))
        ev.append(float(r['p_axis']) * m if m else None)
    n_miss = sum(1 for x in ev if x is None)
    if n_miss:
        print(f"    ※複勝オッズ欠損 {n_miss}/{n}頭 → 欠損馬は取得済み馬の平均EV重みで補完(全欠損時は均等)")
    got = [x for x in ev if x is not None]
    if not got:                          # 全馬欠損 → 均等
        return [1.0 / n] * n
    avg = sum(got) / len(got)            # 取得済み馬の平均EVで欠損馬を補完(部分維持)
    w = [x if x is not None else avg for x in ev]
    s = sum(w)
    return [x / s for x in w] if s > 0 else [1.0 / n] * n


def analyze_race(mod, axis, himo, look, base, f, dist, course, loc, cond, gate):
    """1レースを解析し (qualifies, top_p, picks, ga) を返す。失敗時 None。"""
    crs = '芝' if str(course).strip().startswith('芝') else 'ダート'
    cur = {'dist': int(dist), 'course': crs, 'loc': str(loc).strip(), 'cond': str(cond).strip()}
    cfg = dict(base, live_csv=f, cur=cur)
    dl = mod.parse_live(cfg, look)
    dl['p_axis'] = mod.stack_predict(axis, dl)
    dl['p_himo'] = mod.stack_predict(himo, dl)
    ga = dl.sort_values('p_axis', ascending=False).reset_index(drop=True)
    top_p = float(ga.iloc[0]['p_axis'])
    return (top_p >= gate), top_p, ga, cur


def main():
    ap = argparse.ArgumentParser(description='競馬AI 統合運用プログラム(複勝・確定戦略)')
    ap.add_argument('--bankroll', type=int, default=BANKROLL, help='運用資金(円)')
    ap.add_argument('--gate', type=float, default=GATE, help='参加閾値(軸AI最上位確率)。量重視なら0.70')
    ap.add_argument('--frac', type=float, default=FRAC, help='1点の賭け金 = 資金×これ(既定2.1%%)')
    ap.add_argument('--races', default=MANIFEST, help='レースmanifest CSV')
    ap.add_argument('--edge', type=float, default=0.10, help='仮定上の損益の概算エッジ(既定10%%)')
    ap.add_argument('--alloc', choices=['ev', 'flat'], default=ALLOC,
                    help='賭け金配分 ev=EV傾斜(1位を抑え2,3位へ,+3.6pt) / flat=均等')
    ap.add_argument('--cutoff', default=CUTOFF,
                    help='過去レース予想用(YYMMDD)。その日以降を学習除外しリーク防止。未来は空')
    ap.add_argument('--retrain', action='store_true', help='モデル再学習を強制')
    ap.add_argument('--dump-pred', dest='dump_pred', default=None,
                    help='全馬の予測(p_himo/p_axis/複勝オッズmid)をCSV出力(オーバーレイ検証用)')
    ap.add_argument('--no-orders', dest='no_orders', action='store_true',
                    help='複勝の買い目コンソール出力と bet_orders.csv/bet_log.csv 書込みをスキップ'
                         '(予測表示・--dump-pred は従来通り)。GUIの「②予想データ生成」が付与。'
                         'CLI既定は付けない=従来動作(backtest_period等の互換維持)')
    # Spyder/IPythonが渡す余分な引数を無視(parse_known_args)してF5実行でも落ちないように
    args, _ = ap.parse_known_args()
    no_orders = bool(args.no_orders)   # True=②予想データ生成(買い目・台帳書込みなし)

    if not os.path.exists(args.races):
        cards = make_template()
        print(f"雛形 {args.races} を生成しました(検出カード{len(cards)}件)。")
        print("dist/course/loc/cond を実際のレース条件に編集して再実行してください。")
        print("(course=芝/ダ, cond=良/稍/重/不良。買わないカードは行を削除)")
        return

    races = pd.read_csv(args.races)
    cutoff = str(args.cutoff).strip()
    mod = load_v10(V10)
    if cutoff:
        print(f"★過去レース予想モード: cutoff={cutoff}(この日以降を学習除外=リークなし)。")
    axis, himo, look = get_models(mod, retrain=args.retrain, cutoff=cutoff)
    base = dict(te_cols=TE_COLS, cur={'dist': 1600, 'course': 'ダート', 'loc': '東京', 'cond': '良'})

    pp = per_point_stake(args.bankroll, args.frac)
    print("\n" + "=" * 80)
    print(f" 競馬AI 今週の複勝運用プラン")
    alloc_name = 'EV傾斜(1位↓2,3位↑)' if args.alloc == 'ev' else '均等'
    print(f"  資金 {args.bankroll:,}円 / 1レース計 {pp*3:,}円 / 参加閾値 軸AI>={args.gate}")
    print(f"  戦略=複勝・軸AI上位3頭 / 賭け金配分={alloc_name}")
    print("=" * 80)

    total_stake = 0
    plays = []
    log_rows = []
    order_rows = []
    pred_rows = []
    run_ts = datetime.now().strftime('%Y-%m-%d %H:%M')
    rec_ts = datetime.now().isoformat(timespec='seconds')   # 台帳の記録時刻(発走前タイムスタンプ)
    for _, row in races.iterrows():
        f = str(row['live_csv']).strip()
        if not f.endswith('.csv'):
            f += '.csv'
        if not os.path.exists(f):
            print(f"\n[{f}] ファイルなし → スキップ")
            continue
        try:
            qual, top_p, ga, cur = analyze_race(mod, axis, himo, look, base,
                                                f, row['dist'], row['course'], row['loc'], row['cond'], args.gate)
        except Exception as e:
            print(f"\n[{f}] 解析失敗 → スキップ ({e})")
            continue
        cond_s = f"{cur['loc']}{cur['course']}{cur['dist']}m/{cur['cond']}"
        if args.dump_pred:
            mm = card_fukusho_mid(mod, f)
            d8, basho, rno = parse_card_id(f)
            for _, rr in ga.iterrows():
                bn = int(rr['馬番'])
                pred_rows.append([d8, basho, rno, bn, '%.4f' % float(rr['p_himo']),
                                  '%.4f' % float(rr['p_axis']), mm.get(bn, '')])
        print(f"\n■ {f}  ({cond_s})  軸AI最上位 {top_p*100:.1f}%")
        show = ga.head(5)[['馬番', '馬名', '人気_v', 'p_axis', 'p_himo']].copy()
        show['p_axis'] = (show['p_axis'] * 100).round(1).astype(str) + '%'
        show['p_himo'] = (show['p_himo'] * 100).round(1).astype(str) + '%'
        show.columns = ['馬番', '馬名', '人気', '軸AI', '紐AI']
        print(show.to_string(index=False))
        if qual and no_orders:
            # ②予想データ生成: 参加圏だが買い目・金額は出さない(意見モードで作成)
            print(f"  ◎参加圏 (軸AI最上位 {top_p*100:.1f}% >= {args.gate*100:.0f}%) … 買い目は意見モードで作成")
        elif qual:
            picks = ga.head(3).reset_index(drop=True)
            race_budget = pp * 3
            # 賭け金配分: EV傾斜(∝p_axis×複勝オッズ) or 均等。100円単位に丸め。
            if args.alloc == 'ev':
                mid_map = card_fukusho_mid(mod, f)
                w = ev_weights(picks, mid_map)
            else:
                w = [1.0 / 3] * 3
            stakes = [max(100, int(round(race_budget * x / 100.0)) * 100) for x in w]
            nums = picks['馬番'].astype(int).tolist()
            rstake = sum(stakes)
            total_stake += rstake
            plays.append((f, nums, rstake))
            mmdd, basho, rno = parse_card_id(f)
            rid = build_race_id(mmdd, basho, rno)     # 12桁race_id(旧形式=年不明は空)
            frange = card_fukusho_range(mod, f)       # 馬番→(複勝下限,複勝上限) 購入判断時点値
            print(f"  ◎参加 → 複勝（計{rstake:,}円）")
            for i, r in picks.iterrows():
                bn = int(r['馬番'])
                pax = float(r['p_axis']); phi = float(r['p_himo'])
                tan = float(r['単勝オッズ_v']) if pd.notna(r.get('単勝オッズ_v')) else ''
                flo, fhi = frange.get(bn, (None, None))
                flo = flo if flo is not None else ''
                fhi = fhi if fhi is not None else ''
                print(f"    {bn}番 {r['馬名']}（軸AI{pax*100:.0f}%） … {stakes[i]:,}円")
                # bet_log(台帳): 既存7列 + 拡張列 + 結果列(--settleが埋める)
                log_rows.append([run_ts, f, cond_s, bn, r['馬名'], stakes[i], '',
                                 rid, '%.4f' % pax, '%.4f' % phi, tan, flo, fhi, rec_ts, '', ''])
                # bet_orders(構造化買い目): 既存7列 + 拡張列
                order_rows.append([mmdd, basho, rno, '複勝', bn, r['馬名'], stakes[i],
                                   rid, '%.4f' % pax, '%.4f' % phi, tan, flo, fhi, rec_ts])
        else:
            print(f"  ―見送り (軸AI最上位 {top_p*100:.1f}% < {args.gate*100:.0f}%)")

    if no_orders:
        # ②予想データ生成モード: 予測(--dump-pred)だけ出力し、買い目・台帳(bet_orders/bet_log)は書かない。
        #   これにより GUI の「②予想データ生成」は意見モードの bet_orders を上書きしない(B11解消)。
        print("\n予想データを生成しました(買い目は出力なし=意見モードで作成します)。")
        print("  ※ bet_orders.csv / bet_log.csv は更新していません(②予想データ生成は書込みなし)。")
        if args.dump_pred and pred_rows:
            pd.DataFrame(pred_rows, columns=['日付', '場所', 'R', '馬番', 'p_himo', 'p_axis', '複勝mid']).to_csv(
                args.dump_pred, index=False, encoding='utf-8-sig')
            print(f"  全馬予測を {args.dump_pred} に出力({len(pred_rows)}頭)。")
        return

    print("\n" + "=" * 80)
    print(" 今週のサマリー")
    print("=" * 80)
    print(f"  参加 {len(plays)}レース / 投下総額 {total_stake:,}円 / "
          f"仮定上の損益(エッジ{args.edge*100:.0f}%想定) 約{int(total_stake*args.edge):,}円")
    if plays:
        print("\n  買い目一覧:")
        for f, nums, st in plays:
            print(f"    {f:22s} 複勝{nums}  {st:,}円")
    else:
        print("  今週は該当レースなし(全て見送り)。堅く読めるレースが無い週は買わないのが正解。")
    print("\n  ※複勝は各レース即決済。早いレースの払戻が後の原資になり、必要な手元資金は")
    print("    投下総額より小さい(累積DDベース、週2万円規模で元手~15万)。万馬券依存はゼロ。")

    # 賭け記録(前向き台帳): 追記でなく upsert(キー重複は最新で上書き)。
    #   拡張列 = race_id/p_axis/p_himo/単勝オッズ/複勝下限/複勝上限/記録時刻 + 結果列(確定着順/実払戻)。
    #   旧7列形式の行(拡張列なし)も許容し、欠損は空(NaN)として読み込む。
    if log_rows:
        new = pd.DataFrame(log_rows, columns=BET_LOG_COLS)
        if os.path.exists(BET_LOG):
            try:
                old = pd.read_csv(BET_LOG, dtype=str, encoding='utf-8-sig')
            except Exception:
                old = pd.DataFrame(columns=BET_LOG_COLS)
        else:
            old = pd.DataFrame(columns=BET_LOG_COLS)
        merged = pd.concat([old, new.astype(object)], ignore_index=True)
        merged = merged.reindex(columns=BET_LOG_COLS)   # 列順を固定(拡張列は末尾)
        # キー: race_id空でなければ race_id+馬番、空なら card+馬番。重複は最新(keep=last)。
        def _lkey(row):
            rid = str(row.get('race_id') or '').strip()
            if rid and rid.lower() != 'nan':
                return rid + '|' + str(row['馬番'])
            return str(row.get('card') or '') + '|' + str(row['馬番'])
        merged['_k'] = merged.apply(_lkey, axis=1)
        merged = merged.drop_duplicates(subset='_k', keep='last').drop(columns='_k')
        merged.to_csv(BET_LOG, index=False, encoding='utf-8-sig')
        print(f"\n  買い目を {BET_LOG} に台帳記録(upsert)。--settle で確定着順/実払戻を自動突合。")
    # 構造化買い目(TARGET/IPAT連携用): その実行分で必ず上書き(見送り週の残置ガード=B01)。
    #   参加ありなら買い目行を、全レース見送り(order_rows空)ならヘッダのみで空化する。
    #   これにより前週の買い目が bet_orders.csv に残置し、GUI④投票で古い買い目を実弾候補として
    #   提示・誤発注する事故経路(0参加週の唯一の実弾リスク)を塞ぐ。
    od = pd.DataFrame(order_rows, columns=BET_ORDERS_COLS)
    od.to_csv(BET_ORDERS, index=False, encoding='utf-8-sig')
    if order_rows:
        print(f"  構造化買い目を {BET_ORDERS} に出力(TARGET/IPAT連携用: 日付/場所/R/式別/馬番/金額+予測/オッズ/時刻)。")
    else:
        print(f"  参加レースなし=bet_ordersを空化しました({BET_ORDERS} を14列ヘッダのみで上書き。前週の買い目残置を防止)。")
    if args.dump_pred and pred_rows:
        pd.DataFrame(pred_rows, columns=['日付', '場所', 'R', '馬番', 'p_himo', 'p_axis', '複勝mid']).to_csv(
            args.dump_pred, index=False, encoding='utf-8-sig')
        print(f"  全馬予測を {args.dump_pred} に出力({len(pred_rows)}頭)。")


if __name__ == "__main__":
    main()
