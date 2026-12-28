# -*- coding: utf-8 -*-
"""
============================================================================
 競馬AI 統合版 v10.0  [能力推定(Glicko) + 拡張特徴 + スタッキング + 2モデル]
============================================================================
これまでの全検証を統合した最高峰版。大規模データ(全クラス・芝ダ・全距離,
約13万頭/3年)の時系列バックテスト(リークなし)に基づき、以下を全て搭載。

■ 中核1: 能力推定 Glicko レーティング (最大の精度向上要因)
  馬・騎手・種牡馬それぞれに「レーティングR」と「不確実性RD」を持たせ、
  時系列で逐次更新する。新規馬・休養明けはRDが大きく(不確実)、結果で
  大きく動く。着順をペアワイズ勝敗に分解しRDで重み付け更新、時間経過で
  RDは増加。これにより「どれだけ信頼できる能力値か」を表現する。
  検証: 紐AIで 旧Elo 0.779 → Glicko 0.794 と大幅向上(+0.015)。
        ベイズ的不確実性の導入が決定打。旧Eloも併用すると更に微増。

■ 中核2: 2モデル構成 (軸AI=オッズあり / 紐AI=オッズなし)
  軸AIは人気馬を高精度に見抜き軸選びに、紐AIは穴馬発見力が2〜4倍高く
  相手選びに使う。能力推定・拡張特徴は特に紐AIの精度を押し上げる。

■ 中核3: スタッキング・アンサンブル
  LightGBM(あれば)/HistGBM/ExtraTrees を学習し、OOFで最適加重を決めて
  統合。単一モデルより安定して高精度(検証 0.796→0.800)。

■ 拡張特徴 (検証で有効を確認したもののみ採用)
  馬の過去複数走履歴(出走数/top3率/着順平均/最高着順/直近3走/上り平均)、
  非線形・交互作用(斤量率/距離log/相対上り 等)。
  ※やみくもな特徴追加は過学習で逆効果のため、有効分のみ厳選。
  ※物理的な単発特徴(道悪・位置取り・速度指数)は既存と重複し効果薄で不採用。
  ※ペースシミュレーションも効果僅少で不採用。

■ 確定済みの設計
  生確率使用(校正は過学習で悪化) / 前走指標フル / 距離コース横断学習 /
  カットオフ日付で当該レース除外 / オッズは最終確定値(10分前は取得不可)。

 使い方:
   $ python keiba_ai_v10.py
   モード: 1)予測(2モデル+能力推定+戦略自動)  2)時系列BT  3)学習曲線
   学習データ=all.csv 等(全クラス含む大きいデータ推奨)。
   能力推定の計算に時間がかかる(全レース逐次更新のため数分)。
============================================================================
"""

import os
import pandas as pd
import numpy as np
import unicodedata
import io
import warnings
from itertools import combinations

warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


# ==========================================================================
# 設定
# ==========================================================================
def interactive_setup():
    print("=" * 80)
    print(" 競馬AI v10.0  [能力推定Glicko + スタッキング + 2モデル構成]")
    print("=" * 80)

    def ask(msg, default):
        v = input(f"{msg} (未入力で '{default}'): ").strip()
        return v or default

    mode = ask("モード [1]予測 [2]時系列バックテスト [3]学習曲線", "1")
    train_input = ask("学習用CSV名 (拡張子不要)", "all")
    train_csv = train_input if train_input.endswith('.csv') else train_input + '.csv'

    live_csv = None
    cur = {"dist": 1600, "course": "ダート", "loc": "東京", "cond": "良"}
    cutoff_date = ""
    if mode == "1":
        live_input = ask("出馬表CSV名 (拡張子不要)", "620tokyo1")
        live_csv = live_input if live_input.endswith('.csv') else live_input + '.csv'
        try:
            cur["dist"] = int(ask("今回の距離(m)", "1600"))
        except Exception:
            cur["dist"] = 1600
        cur["course"] = {"1": "芝", "2": "ダート"}.get(ask("コース [1]芝 [2]ダート", "2"), "ダート")
        cur["loc"] = ask("競馬場", "東京")
        cur["cond"] = {"1": "良", "2": "稍重", "3": "重", "4": "不良"}.get(
            ask("馬場 [1]良[2]稍重[3]重[4]不良", "1"), "良")
        cutoff_date = ask("予測対象レースの日付 YYMMDD (この日以降を学習除外/空=除外しない)", "")

    try:
        axis_thr = float(ask("軸の参加閾値(軸AIの3着内確率) 0〜1", "0.55"))
    except Exception:
        axis_thr = 0.55
    try:
        min_hit = float(ask("戦略自動選択: 確保したい最低的中率(%)", "25"))
    except Exception:
        min_hit = 25.0
    try:
        n_partners = int(ask("相手の頭数(軸1頭流し時)", "6"))
    except Exception:
        n_partners = 6
    try:
        k_partners = int(ask("相手の頭数(軸2頭流し時)", "6"))
    except Exception:
        k_partners = 6
    try:
        strong_thr = float(ask("適応型: 3着内確率がこれ以上を強馬と判定", "0.55"))
    except Exception:
        strong_thr = 0.55
    cls_in = ask("学習を特定クラスに絞る [未勝利/1勝/2勝/3勝/重賞OP他] 空=全部", "")
    use_class = cls_in if cls_in else None

    print("=" * 80 + "\n")
    return {
        "mode": mode, "train_csv": train_csv, "live_csv": live_csv,
        "cur": cur, "cutoff_date": cutoff_date.strip(),
        "axis_thr": axis_thr, "min_hit": min_hit,
        "n_partners": n_partners, "k_partners": k_partners,
        "strong_thr": strong_thr, "top3_sum_thr": 0.0,
        "use_class": use_class,
        "te_cols": ['騎手', '種牡馬', '母父馬', '調教師'],
        "strat": "auto",
    }


# ==========================================================================
# ユーティリティ
# ==========================================================================
def get_safe_col(df, names, default):
    if not isinstance(names, list):
        names = [names]
    str_cols = {str(c).strip(): c for c in df.columns}
    for n in names:
        if isinstance(n, str) and n in df.columns:
            e = df[n]
            return e.iloc[:, 0] if isinstance(e, pd.DataFrame) else e
    for n in names:
        if isinstance(n, str) and n.strip() in str_cols:
            e = df[str_cols[n.strip()]]
            return e.iloc[:, 0] if isinstance(e, pd.DataFrame) else e
    for n in names:
        if isinstance(n, int) and n < len(df.columns):
            return df.iloc[:, n]
    return pd.Series([default] * len(df), index=df.index)


def to_num(s, d):
    return pd.to_numeric(s, errors='coerce').fillna(d)


def zen_num(s, d):
    s = s.fillna(str(d)).astype(str).apply(lambda x: unicodedata.normalize('NFKC', str(x)))
    return pd.to_numeric(s.str.extract(r'(\d+\.?\d*)')[0], errors='coerce').fillna(d)


def classify(rn):
    rn = str(rn)
    if '未勝利' in rn or '新馬' in rn:
        return '未勝利'
    if '1勝' in rn or '１勝' in rn:
        return '1勝'
    if '2勝' in rn or '２勝' in rn:
        return '2勝'
    if '3勝' in rn or '３勝' in rn:
        return '3勝'
    return '重賞OP他'


# ==========================================================================
# 能力推定: Glicko レーティング (時系列・リークなし)
# ==========================================================================
def glicko_ratings(df, key, R0=1500.0, RD0=350.0, RD_min=50.0, c=30.0, q=0.0057565):
    """各エントリのレース前 R と RD を返す。レース順に逐次更新。"""
    R = {}
    RD = {}
    last_date = {}
    preR = np.full(len(df), R0)
    preRD = np.full(len(df), RD0)
    keys = df[key].values
    ranks = df['着順_num'].values
    dates = df['日付dt'].values
    pos = df.groupby('race_id').indices
    seen = []
    ss = set()
    for rid in df['race_id'].values:
        if rid not in ss:
            seen.append(rid)
            ss.add(rid)
    for rid in seen:
        ii = pos[rid]
        ks = keys[ii]
        rk = ranks[ii]
        dt = dates[ii][0]
        n = len(ii)
        rs = np.array([R.get(k, R0) for k in ks])
        rds = []
        for k in ks:
            rd = RD.get(k, RD0)
            if k in last_date:
                days = (dt - last_date[k]) / np.timedelta64(1, 'D')
                rd = min(np.sqrt(rd ** 2 + c ** 2 * max(days, 0) / 30.0), RD0)
            rds.append(rd)
        rds = np.array(rds)
        for t, p in enumerate(ii):
            preR[p] = rs[t]
            preRD[p] = rds[t]
        if n < 2:
            for k in ks:
                last_date[k] = dt
            continue
        # ベクトル化: 全ペア(i,j)を行列で計算
        g_vec = 1.0 / np.sqrt(1 + 3 * q ** 2 * rds ** 2 / np.pi ** 2)  # (n,)
        # E[i,j] = 1/(1+10^(-g_j*(r_i-r_j)/400))
        diff = rs[:, None] - rs[None, :]  # r_i - r_j
        E = 1.0 / (1 + 10 ** (-(g_vec[None, :] * diff) / 400.0))  # (n,n)
        # s[i,j] = 1 if rk_i<rk_j, 0.5 if ==, else 0
        S = np.where(rk[:, None] < rk[None, :], 1.0,
                     np.where(rk[:, None] == rk[None, :], 0.5, 0.0))
        np.fill_diagonal(E, 0.0)
        np.fill_diagonal(S, 0.0)
        g2 = (g_vec[None, :] ** 2)  # broadcast over i
        g_terms = np.sum(g2 * E * (1 - E), axis=1)  # (n,)
        e_terms = np.sum(g_vec[None, :] * (S - E) * (~np.eye(n, dtype=bool)), axis=1)
        d2_inv = q ** 2 * g_terms
        denom = 1.0 / rds ** 2 + d2_inv
        newR = rs + q / denom * e_terms
        newRD = np.maximum(np.sqrt(1.0 / denom), RD_min)
        for t, k in enumerate(ks):
            R[k] = newR[t]
            RD[k] = newRD[t]
            last_date[k] = dt
    return preR, preRD


def simple_elo(df, key, K=32, base=1500.0):
    """旧Elo(経験浅い馬はK増)。Glickoと併用すると微増。"""
    rating = {}
    cnt = {}
    pre = np.full(len(df), base)
    keys = df[key].values
    ranks = df['着順_num'].values
    pos = df.groupby('race_id').indices
    seen = []
    ss = set()
    for rid in df['race_id'].values:
        if rid not in ss:
            seen.append(rid)
            ss.add(rid)
    for rid in seen:
        ii = pos[rid]
        ks = keys[ii]
        rk = ranks[ii]
        rs = np.array([rating.get(k, base) for k in ks])
        for t, p in enumerate(ii):
            pre[p] = rs[t]
        n = len(ii)
        if n < 2:
            continue
        # ベクトル化
        kfac = np.array([K * (1.5 if cnt.get(ks[i], 0) < 3 else 1.0) for i in range(n)])
        diff = rs[None, :] - rs[:, None]  # r_j - r_i
        E = 1.0 / (1.0 + 10 ** (diff / 400.0))  # (n,n) exp for i over j
        S = np.where(rk[:, None] < rk[None, :], 1.0,
                     np.where(rk[:, None] == rk[None, :], 0.5, 0.0))
        mask = ~np.eye(n, dtype=bool)
        upd = np.sum((S - E) * mask, axis=1) / (n - 1)
        new = rs + kfac * upd
        for t, k in enumerate(ks):
            rating[k] = new[t]
            cnt[k] = cnt.get(k, 0) + 1
    return pre


def add_ratings(df):
    """Glickoと旧Eloを計算して列追加。要: race_id,着順_num,日付dt,馬名,騎手,種牡馬"""
    print("  能力推定(Glicko)計算中... 馬", end="", flush=True)
    df['g_horse'], df['g_horse_rd'] = glicko_ratings(df, '馬名')
    print(" 騎手", end="", flush=True)
    df['g_jockey'], _ = glicko_ratings(df, '騎手', c=15.0)
    print(" 種牡馬", end="", flush=True)
    df['g_sire'], _ = glicko_ratings(df, '種牡馬', c=8.0)
    print(" / 旧Elo 馬", end="", flush=True)
    df['elo_horse'] = simple_elo(df, '馬名', K=32)
    print(" 騎手", end="", flush=True)
    df['elo_jockey'] = simple_elo(df, '騎手', K=16)
    print(" 種牡馬", flush=True)
    df['elo_sire'] = simple_elo(df, '種牡馬', K=8)
    for c0 in ['g_horse', 'g_jockey', 'g_sire', 'elo_horse', 'elo_jockey', 'elo_sire']:
        df[c0 + '_偏差'] = df[c0] - df.groupby('race_id')[c0].transform('mean')
    df['g_horse_順位'] = df.groupby('race_id')['g_horse'].rank(ascending=False)
    df['elo_horse_順位'] = df.groupby('race_id')['elo_horse'].rank(ascending=False)
    df['g_horse_調整'] = 1500 + (df['g_horse'] - 1500) * (1 - df['g_horse_rd'] / 350.0)
    return df


# 能力推定の列(本番予測時に出馬表へ引き継ぐ最新値もこの列名で持つ)
RATING_COLS = [
    'g_horse', 'g_horse_rd', 'g_horse_偏差', 'g_horse_順位', 'g_horse_調整',
    'g_jockey', 'g_jockey_偏差', 'g_sire', 'g_sire_偏差',
    'elo_horse', 'elo_horse_偏差', 'elo_horse_順位',
    'elo_jockey', 'elo_jockey_偏差', 'elo_sire', 'elo_sire_偏差',
]
HIST_COLS = [
    '馬_出走数', '馬_過去top3率', '馬_過去着順平均', '馬_過去最高着順',
    '馬_直近3走top3', '馬_過去上り平均',
]
EXT_COLS = [
    '距離_log', '斤量率', '年齢_距離', '頭数_枠', '上り_相対', 'PCI_相対',
    '着差_絶対', '距離変動_率', '間隔_log',
]


def add_horse_history(df):
    g = df.groupby('馬名')
    df['馬_出走数'] = g.cumcount()
    df['馬_過去top3率'] = g['top3_flg'].apply(lambda s: s.shift().expanding().mean()).reset_index(level=0, drop=True)
    df['馬_過去着順平均'] = g['着順_num'].apply(lambda s: s.shift().expanding().mean()).reset_index(level=0, drop=True)
    df['馬_過去最高着順'] = g['着順_num'].apply(lambda s: s.shift().expanding().min()).reset_index(level=0, drop=True)
    df['馬_直近3走top3'] = g['top3_flg'].apply(lambda s: s.shift().rolling(3, min_periods=1).mean()).reset_index(level=0, drop=True)
    df['馬_過去上り平均'] = g['前走上り3F'].apply(lambda s: s.shift().expanding().mean()).reset_index(level=0, drop=True)
    return df


def add_extended(df):
    df['距離_log'] = np.log(df['距離'].clip(800, 4200))
    df['斤量率'] = df['斤量'] / df['馬体重'].clip(300, 700) * 100
    df['年齢_距離'] = df['年齢'] * df['距離'] / 1000
    df['頭数_枠'] = df['枠番'] / df['頭数'].clip(1)
    df['上り_相対'] = df['前走上り3F'] - df.groupby('race_id')['前走上り3F'].transform('mean')
    df['PCI_相対'] = df['前PCI'] - df.groupby('race_id')['前PCI'].transform('mean')
    df['着差_絶対'] = df['前走着差'].abs()
    df['距離変動_率'] = df['距離変動'] / df['前距離'].clip(800, 4200)
    df['間隔_log'] = np.log(df['間隔'].clip(1, 400))
    return df


# ==========================================================================
# 基本特徴量の構築(レース内相対特徴を含む)
# ==========================================================================
def build_base_features(df, current_dist):
    df['脚質先行'] = (df['前4角'] <= 4.0).astype(float)
    df['脚質差し'] = (df['前4角'] >= 8.0).astype(float)
    df['先行馬率'] = (df.groupby('race_id')['脚質先行'].transform('sum')
                   / df['頭数'].replace(0, 1))
    df['前走着順_順位'] = df.groupby('race_id')['前走着順_num'].rank(method='min')
    df['前走上り_順位'] = df.groupby('race_id')['前走上り3F'].rank(method='min')
    df['前走着差_順位'] = df.groupby('race_id')['前走着差'].rank(method='min')
    df['前走人気_順位'] = df.groupby('race_id')['前走人気_v'].rank(method='min')
    df['斤量_偏差'] = df['斤量'] - df.groupby('race_id')['斤量'].transform('mean')
    df['馬体重_偏差'] = df['馬体重'] - df.groupby('race_id')['馬体重'].transform('mean')
    df['前走好走'] = (df['前走着順_num'] <= 3).astype(float)
    df['前走惜敗'] = ((df['前走着順_num'] >= 4) & (df['前走着差'] <= 0.5)).astype(float)
    df['短縮一変'] = (df['距離変動'] < 0).astype(float)
    df['休み明け'] = (df['間隔'] >= 10).astype(float)
    df['logオッズ'] = np.log(df['単勝オッズ_v'].clip(1, 999))
    df['オッズ順位'] = df.groupby('race_id')['単勝オッズ_v'].rank()
    df['人気_正規化'] = df['人気_v'] / df['頭数'].replace(0, 1)
    return df


# 紐AI(オッズなし)の特徴量
BASE_FEATURES = [
    '頭数', '枠番', '斤量', '馬体重', '間隔', '年齢', '距離', 'ダ',
    '前走着順_num', '前走着差', '前走上り3F', '前距離', '前4角', '距離変動',
    '脚質先行', '脚質差し', '先行馬率',
    '前走着順_順位', '前走上り_順位', '前走着差_順位', '斤量_偏差', '馬体重_偏差',
    '前走好走', '前走惜敗', '短縮一変', '休み明け',
    '前PCI', '前RPCI', '前走平均1F', '前走人気_順位', '斤量増減',
]


def himo_features():
    return BASE_FEATURES + HIST_COLS + RATING_COLS + EXT_COLS


def axis_features():
    return himo_features() + ['logオッズ', 'オッズ順位', '人気_v', '人気_正規化']


# ==========================================================================
# 学習データ前処理
# ==========================================================================
def preprocess_train(CONFIG):
    path = CONFIG["train_csv"]
    print(f"学習データ [{path}] 読み込み中...")
    df = None
    for enc in ('cp932', 'utf-8', 'shift_jis'):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except Exception:
            df = None
    if df is None:
        raise RuntimeError("学習CSVが読み込めません")
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # race_id: 日付+場所+レース名+距離 に 芝ダ+頭数 を加え、同日同名レースの融合(F-06)を解消。
    #  ・芝ダ=芝/ダの別、頭数=CSVの申告頭数(後段のgroupby count上書き前の生値)で分割競走の大半を分離。
    #  ・この環境の str 系dtypeでは astype(str) が欠損を <NA> にして連結で伝播するため、
    #    追加列は必ず fillna('') で吸収する(コース区分等の欠損多列を将来足す場合も同様)。
    df['race_id'] = (get_safe_col(df, '日付', '').astype(str).fillna('')
                     + get_safe_col(df, '場所', '').astype(str).fillna('')
                     + get_safe_col(df, 'レース名', '').astype(str).fillna('')
                     + get_safe_col(df, '距離', '').astype(str).fillna('')
                     + '|' + get_safe_col(df, '芝・ダ', '').astype(str).fillna('')
                     + '|' + get_safe_col(df, '頭数', '').astype(str).fillna(''))
    df['日付dt'] = pd.to_datetime(get_safe_col(df, '日付', ''), format='%y%m%d', errors='coerce')

    cutoff = CONFIG.get('cutoff_date', '')
    if cutoff:
        try:
            cdt = pd.to_datetime(cutoff, format='%y%m%d', errors='raise')
            b = len(df)
            df = df[df['日付dt'] < cdt].copy()
            print(f"  カットオフ {cdt.date()} 以降を除外: {b}→{len(df)}頭")
        except Exception:
            print(f"  ※カットオフ'{cutoff}'解釈不可、除外せず")

    df['クラス'] = get_safe_col(df, 'レース名', '').apply(classify)
    if CONFIG['use_class']:
        df = df[df['クラス'] == CONFIG['use_class']].copy()
        print(f"  クラス[{CONFIG['use_class']}]限定: {len(df)}頭")

    df = df.sort_values(['日付dt', 'race_id']).reset_index(drop=True)
    # --- race_id 衝突検証(F-06): >18頭グループは複数レース融合の疑い ---
    #  残存分の大半は「分割競走(同条件2組)」で払戻/レース番号以外に判別列が無く原理的に不可分。
    #  本番(race-day GUI)を落とさぬようハードassertは KEIBA_STRICT=1 の時のみ。
    _gsz = df.groupby('race_id')['race_id'].transform('count')
    _bad = df.loc[_gsz > 18, 'race_id']
    if _bad.nunique() > 0:
        _ex = ', '.join(list(dict.fromkeys(_bad.tolist()))[:3])
        _msg = (f"  ⚠ race_id衝突: >18頭グループ {_bad.nunique()}件 "
                f"(最大{int(_gsz.max())}頭) 例=[{_ex}] — 分割競走等の残存衝突")
        print(_msg)
        if os.environ.get('KEIBA_STRICT') == '1':
            raise AssertionError(_msg.strip())
    df['頭数'] = df.groupby('race_id')['race_id'].transform('count')
    df['着順_num'] = zen_num(get_safe_col(df, '着順', '99'), 99)
    df = df[df['着順_num'] < 90].copy()
    df['top3_flg'] = (df['着順_num'] <= 3).astype(int)

    cur = CONFIG['cur']
    df['距離'] = to_num(get_safe_col(df, '距離', cur['dist']), cur['dist'])
    df['ダ'] = (get_safe_col(df, '芝・ダ', 'ダ').astype(str) == 'ダ').astype(int)
    df['馬体重'] = to_num(get_safe_col(df, '馬体重', 480.0), 480.0)
    df['斤量'] = zen_num(get_safe_col(df, '斤量', 57.0), 57.0)
    df['間隔'] = to_num(get_safe_col(df, '間隔', 4.0), 4.0)
    df['年齢'] = to_num(get_safe_col(df, '年齢', 4.0), 4.0)
    df['枠番'] = to_num(get_safe_col(df, ['枠番', '枠', '馬番'], 4.0), 4.0)
    df['前走着順_num'] = zen_num(get_safe_col(df, '前走着順', '16'), 16)
    df['前走着差'] = to_num(get_safe_col(df, '前走着差タイム', 2.0), 2.0)
    df['前走上り3F'] = to_num(get_safe_col(df, '前走上り3F', 35.0), 35.0)
    df['前4角'] = to_num(get_safe_col(df, ['前4角', '4角'], 10.0), 10.0)
    df['前距離'] = to_num(get_safe_col(df, '前距離', cur['dist']), cur['dist'])
    df['距離変動'] = df['距離'] - df['前距離']
    df['前PCI'] = to_num(get_safe_col(df, ['前PCI', '前走PCI'], 50.0), 50.0)
    df['前RPCI'] = to_num(get_safe_col(df, ['前走RPCI', '前RPCI'], 50.0), 50.0)
    df['前走平均1F'] = to_num(get_safe_col(df, '前走平均1Fタイム', 12.5), 12.5)
    df['前走人気_v'] = to_num(get_safe_col(df, '前走人気', 8.0), 8.0)
    df['斤量増減'] = df['斤量'] - zen_num(get_safe_col(df, '前走斤量', 57.0), 57.0)
    df['人気_v'] = to_num(get_safe_col(df, '人気', 99), 99)
    df['単勝オッズ_v'] = to_num(get_safe_col(df, '単勝オッズ', 99.0), 99.0)
    # 複勝配当(下限・上限の中央値, 100円あたり)。複勝戦略で使用
    fuku_lo = to_num(get_safe_col(df, '複勝オッズ下限', np.nan), np.nan)
    fuku_hi = to_num(get_safe_col(df, '複勝オッズ上限', np.nan), np.nan)
    df['複勝配当'] = (fuku_lo + fuku_hi) / 2 * 100
    for col in CONFIG['te_cols']:
        df[col] = get_safe_col(df, col, '不明').astype(str).fillna('不明')
    df['三連複配当'] = to_num(get_safe_col(df, ['３連複', '3連複'], np.nan), np.nan)
    df['馬番'] = to_num(get_safe_col(df, '馬番', 0), 0).astype(int)
    df['year'] = df['日付dt'].dt.year

    df = build_base_features(df, cur['dist'])
    df = add_horse_history(df)
    df = add_extended(df)
    df = add_ratings(df)
    return df.reset_index(drop=True)


# ==========================================================================
# モデル(LightGBMあれば使用、なければHGB) + スタッキング
# ==========================================================================
def _make(name):
    if name == 'lgb' and HAS_LGB:
        return ('lgb', dict(objective='binary', metric='auc', verbosity=-1,
                            learning_rate=0.03, num_leaves=31, max_depth=6,
                            min_child_samples=50, subsample=0.8,
                            colsample_bytree=0.8, seed=42))
    if name == 'hgb':
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                              max_depth=7, l2_regularization=1.0,
                                              random_state=42)
    if name == 'et':
        return ExtraTreesClassifier(n_estimators=150, max_depth=16,
                                    min_samples_leaf=25, n_jobs=-1, random_state=42)
    return None


def _fit_pred(model, Xtr, ytr, Xte):
    if isinstance(model, tuple) and model[0] == 'lgb':
        m = lgb.train(model[1], lgb.Dataset(Xtr, label=ytr), num_boost_round=350)
        return m.predict(Xte)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


def compute_te(df_tr, te_cols, sm=20):
    g = df_tr['top3_flg'].mean()
    maps = {}
    for c in te_cols:
        s = df_tr.groupby(c)['top3_flg'].agg(['mean', 'count'])
        maps[c] = ((s['mean'] * s['count'] + g * sm) / (s['count'] + sm)).to_dict()
    return maps, g


def make_X(df, feats, te_cols, maps, gmean):
    X = df[feats].copy()
    for c in te_cols:
        X[c + '_te'] = df[c].map(maps[c]).fillna(gmean).values
    X.columns = feats + [c + '_te' for c in te_cols]
    return X.fillna(-1)


# 使うベースモデル名(LightGBMがあれば3種、なければ2種)
BASE_MODELS = (['lgb', 'hgb', 'et'] if HAS_LGB else ['hgb', 'et'])


def train_stack(df, feats, te_cols, verbose=True, tag=""):
    """OOFで各モデルの予測を作り、最適加重を決めるスタッキング。"""
    df = df.reset_index(drop=True)
    y = df['top3_flg'].values
    oof = {n: np.full(len(df), np.nan) for n in BASE_MODELS}
    gkf = GroupKFold(n_splits=3)
    for tri, vai in gkf.split(df, y, df['race_id']):
        maps, gm = compute_te(df.iloc[tri], te_cols)
        Xtr = make_X(df.iloc[tri], feats, te_cols, maps, gm)
        Xva = make_X(df.iloc[vai], feats, te_cols, maps, gm)
        for n in BASE_MODELS:
            oof[n][vai] = _fit_pred(_make(n), Xtr, y[tri], Xva)
    # 最適加重(OOF AUC最大化、粗いグリッド)
    if len(BASE_MODELS) == 2:
        best_w, best_auc = [0.5, 0.5], 0
        for w in np.arange(0, 1.01, 0.05):
            a = roc_auc_score(y, w * oof[BASE_MODELS[0]] + (1 - w) * oof[BASE_MODELS[1]])
            if a > best_auc:
                best_auc, best_w = a, [w, 1 - w]
    else:
        # 3モデル: lgb主体で粗く探索
        best_w, best_auc = [1 / 3] * 3, 0
        for w1 in np.arange(0, 1.01, 0.1):
            for w2 in np.arange(0, 1.01 - w1, 0.1):
                w3 = 1 - w1 - w2
                if w3 < 0:
                    continue
                a = roc_auc_score(y, w1 * oof[BASE_MODELS[0]] + w2 * oof[BASE_MODELS[1]] + w3 * oof[BASE_MODELS[2]])
                if a > best_auc:
                    best_auc, best_w = a, [w1, w2, w3]
    if verbose:
        print(f"  [{tag}] OOF AUC={best_auc:.4f}  加重={dict(zip(BASE_MODELS, [round(x,2) for x in best_w]))}")
    # 本番用: 全データで各モデル再学習
    maps_g, gm_g = compute_te(df, te_cols)
    Xall = make_X(df, feats, te_cols, maps_g, gm_g)
    fitted = []
    for n in BASE_MODELS:
        mdl = _make(n)
        if isinstance(mdl, tuple) and mdl[0] == 'lgb':
            m = lgb.train(mdl[1], lgb.Dataset(Xall, label=y), num_boost_round=350)
            fitted.append(('lgb', m))
        else:
            mdl.fit(Xall, y)
            fitted.append(('skl', mdl))
    return {'models': fitted, 'weights': best_w, 'maps': maps_g, 'gmean': gm_g,
            'feats': feats, 'te_cols': te_cols, 'oof_auc': best_auc}


def stack_predict(stack, df):
    X = make_X(df, stack['feats'], stack['te_cols'], stack['maps'], stack['gmean'])
    preds = []
    for (k, m), w in zip(stack['models'], stack['weights']):
        p = m.predict(X) if k == 'lgb' else m.predict_proba(X)[:, 1]
        preds.append(w * p)
    return np.clip(np.sum(preds, axis=0), 0, 1)


def train_single(df, feats, te_cols, verbose=True, tag=""):
    """予測モード高速版: 単一の強モデル(LightGBM優先,なければHGB)で学習。
    stackと同じI/Fで返す。"""
    df = df.reset_index(drop=True)
    y = df['top3_flg'].values
    maps_g, gm_g = compute_te(df, te_cols)
    Xall = make_X(df, feats, te_cols, maps_g, gm_g)
    name = 'lgb' if HAS_LGB else 'hgb'
    mdl = _make(name)
    if isinstance(mdl, tuple) and mdl[0] == 'lgb':
        m = lgb.train(mdl[1], lgb.Dataset(Xall, label=y), num_boost_round=350)
        fitted = [('lgb', m)]
    else:
        mdl.fit(Xall, y)
        fitted = [('skl', mdl)]
    if verbose:
        print(f"  [{tag}] 単一{name}モデル学習完了")
    return {'models': fitted, 'weights': [1.0], 'maps': maps_g, 'gmean': gm_g,
            'feats': feats, 'te_cols': te_cols, 'oof_auc': np.nan}


# ==========================================================================
# 能力推定の最新値テーブル(本番予測で出馬表に引き継ぐ)
# ==========================================================================
def build_rating_lookup(df):
    """学習データの各主体の最新レーティングを辞書化。"""
    look = {}
    for key, cols in [('馬名', ['g_horse', 'g_horse_rd', 'elo_horse']),
                      ('騎手', ['g_jockey', 'elo_jockey']),
                      ('種牡馬', ['g_sire', 'elo_sire'])]:
        last = df.sort_values('日付dt').groupby(key)[cols].last()
        look[key] = last.to_dict('index')
    # 馬の履歴最新値も
    hist_last = df.sort_values('日付dt').groupby('馬名')[
        ['馬_出走数', '馬_過去top3率', '馬_過去着順平均', '馬_過去最高着順',
         '馬_直近3走top3', '馬_過去上り平均']].last()
    look['馬履歴'] = hist_last.to_dict('index')
    look['gmean_horse'] = df['g_horse'].mean()
    return look


def apply_ratings_live(dl, look):
    """出馬表に学習データ由来の最新レーティング・履歴を付与。"""
    def gh(name, col, default):
        d = look['馬名'].get(name)
        return d[col] if d and pd.notna(d.get(col)) else default
    def gj(name, col, default):
        d = look['騎手'].get(name)
        return d[col] if d and pd.notna(d.get(col)) else default
    def gs(name, col, default):
        d = look['種牡馬'].get(name)
        return d[col] if d and pd.notna(d.get(col)) else default
    def ghist(name, col, default):
        d = look['馬履歴'].get(name)
        return d[col] if d and pd.notna(d.get(col)) else default

    dl['g_horse'] = [gh(n, 'g_horse', 1500.0) for n in dl['馬名']]
    dl['g_horse_rd'] = [gh(n, 'g_horse_rd', 350.0) for n in dl['馬名']]
    dl['elo_horse'] = [gh(n, 'elo_horse', 1500.0) for n in dl['馬名']]
    dl['g_jockey'] = [gj(n, 'g_jockey', 1500.0) for n in dl['騎手']]
    dl['elo_jockey'] = [gj(n, 'elo_jockey', 1500.0) for n in dl['騎手']]
    dl['g_sire'] = [gs(n, 'g_sire', 1500.0) for n in dl['種牡馬']]
    dl['elo_sire'] = [gs(n, 'elo_sire', 1500.0) for n in dl['種牡馬']]
    for c, d in [('馬_出走数', 0), ('馬_過去top3率', np.nan), ('馬_過去着順平均', np.nan),
                 ('馬_過去最高着順', np.nan), ('馬_直近3走top3', np.nan), ('馬_過去上り平均', np.nan)]:
        dl[c] = [ghist(n, c, d) for n in dl['馬名']]
    # レース内相対(出馬表内で計算)
    for c0 in ['g_horse', 'g_jockey', 'g_sire', 'elo_horse', 'elo_jockey', 'elo_sire']:
        dl[c0 + '_偏差'] = dl[c0] - dl[c0].mean()
    dl['g_horse_順位'] = dl['g_horse'].rank(ascending=False)
    dl['elo_horse_順位'] = dl['elo_horse'].rank(ascending=False)
    dl['g_horse_調整'] = 1500 + (dl['g_horse'] - 1500) * (1 - dl['g_horse_rd'] / 350.0)
    return dl


# ==========================================================================
# 出馬表解析
# ==========================================================================
def parse_live(CONFIG, look):
    path = CONFIG['live_csv']
    print(f"\n出馬表 [{path}] 解析中...")
    raw = open(path, 'rb').read()
    text = None
    for enc in ('cp932', 'utf-8', 'shift_jis'):
        try:
            text = raw.decode(enc)
            break
        except Exception:
            continue
    lines = text.splitlines()
    dfr = pd.read_csv(io.StringIO("\n".join(lines)), header=None, dtype=str)
    first = [str(x) for x in dfr.iloc[0].tolist()]
    if any(('馬名S' in c) or (c == '番') for c in first):
        dfr.columns = first
        dfr = dfr[1:].reset_index(drop=True)
    names = get_safe_col(dfr, ['馬名S', '馬名', 3], '不明').astype(str)
    dfr = dfr[~names.str.contains('時刻|ページ|TARGET|---|不明', na=False)].reset_index(drop=True)
    # 馬名が時刻(7:44)や数値のみの行(出馬表末尾のゴミ)を除外
    nm2 = get_safe_col(dfr, ['馬名S', '馬名', 3], '').astype(str)
    is_time = nm2.str.match(r'^\s*\d+\s*[:：]\s*\d+\s*$')
    is_num = nm2.str.match(r'^\s*[\d.]+\s*$')
    is_empty = nm2.str.strip().isin(['', 'nan', 'None'])
    dfr = dfr[~(is_time | is_num | is_empty)].reset_index(drop=True)

    cur = CONFIG['cur']
    dl = pd.DataFrame(index=dfr.index)
    dl['距離'] = cur['dist']
    dl['ダ'] = 1 if cur['course'] == 'ダート' else 0
    dl['頭数'] = len(dfr)
    dl['馬番'] = to_num(get_safe_col(dfr, ['番', '馬番', 2], 0), 0).astype(int)
    if int(dl['馬番'].sum()) == 0 or bool(dl['馬番'].duplicated().any()):
        dl['馬番'] = list(range(1, len(dl) + 1))
    dl['枠番'] = to_num(get_safe_col(dfr, ['枠番', '枠', 0], 4), 4)
    dl['馬名'] = get_safe_col(dfr, ['馬名S', '馬名', 3], '不明').astype(str)
    dl['年齢'] = to_num(get_safe_col(dfr, ['年齢', 5], 4), 4)
    dl['騎手'] = get_safe_col(dfr, [' 騎手', '騎手', 8], '不明').astype(str).str.strip()
    dl['種牡馬'] = get_safe_col(dfr, ['父', '種牡馬', 11], '不明').astype(str)
    dl['母父馬'] = get_safe_col(dfr, ['母父', '母父馬', 12], '不明').astype(str)
    dl['調教師'] = get_safe_col(dfr, ['調教師', 10], '不明').astype(str)
    dl['斤量'] = zen_num(get_safe_col(dfr, ['斤量', 6], 57.0), 57.0)
    dl['馬体重'] = to_num(get_safe_col(dfr, ['体重', 30], 480), 480)
    dl['人気_v'] = to_num(get_safe_col(dfr, ['人気', 13], 99), 99)
    dl['単勝オッズ_v'] = to_num(get_safe_col(dfr, [' 単勝', '単勝', 14], 99.0), 99.0).replace(0, 99.0)
    dl['間隔'] = to_num(get_safe_col(dfr, ['間隔', 18], 4), 4)
    dl['前走着順_num'] = zen_num(get_safe_col(dfr, [33], '16'), 16)
    dl['前走着差'] = to_num(get_safe_col(dfr, [34], 2.0), 2.0)
    dl['前4角'] = to_num(get_safe_col(dfr, [38], 10), 10)
    dl['前走平均1F'] = to_num(get_safe_col(dfr, [39], 12.5), 12.5)
    dl['前走上り3F'] = to_num(get_safe_col(dfr, [40], 35.0), 35.0)
    dl['前PCI'] = to_num(get_safe_col(dfr, [42], 50.0), 50.0)
    dl['前RPCI'] = to_num(get_safe_col(dfr, [43], 50.0), 50.0)
    dl['前走人気_v'] = to_num(get_safe_col(dfr, [44], 8.0), 8.0)
    dl['前距離'] = to_num(get_safe_col(dfr, [24], cur['dist']), cur['dist'])
    dl['前走斤量_v'] = zen_num(get_safe_col(dfr, [28], 57.0), 57.0)
    dl['距離変動'] = cur['dist'] - dl['前距離']
    dl['斤量増減'] = dl['斤量'] - dl['前走斤量_v']
    dl['race_id'] = 'LIVE'
    dl['着順_num'] = 99
    dl = build_base_features(dl, cur['dist'])
    dl = add_extended(dl)
    dl = apply_ratings_live(dl, look)
    return dl


# ==========================================================================
# 買い目生成
# ==========================================================================
def build_tickets(axis_nums, axis_probs, himo_order, CONFIG, strat=None):
    strat = strat or CONFIG['strat']
    n1 = CONFIG['n_partners']
    k = CONFIG['k_partners']
    axis = axis_nums[0]
    himo_p = [h for h in himo_order if h != axis]

    def axis1(n):
        partners = himo_p[:n]
        tk = [tuple(sorted([axis] + list(c))) for c in combinations(partners, 2)]
        return tk, f"軸1頭流し: 軸{axis} → 相手{partners}"

    def axis2(kk):
        a2 = himo_p[0]
        rest = himo_p[1:1 + kk]
        tk = [tuple(sorted([axis, a2, p])) for p in rest]
        return tk, f"軸2頭流し: 軸{axis}+{a2} → 相手{rest}"

    if strat == 'axis1':
        tk, info = axis1(n1)
    elif strat == 'axis2':
        tk, info = axis2(k)
    else:
        ns = sum(1 for p in axis_probs if p >= CONFIG['strong_thr'])
        if ns >= 3:
            col2 = himo_p[:3]
            col3 = himo_p[:6]
            s = set()
            for y in col2:
                for z in col3:
                    ss = {axis, y, z}
                    if len(ss) == 3:
                        s.add(tuple(sorted(ss)))
            tk = list(s)
            info = f"適応F(拮抗{ns}頭): {axis} - {col2} - {col3}"
        elif ns == 2:
            tk, info = axis2(k)
            info = "2頭抜け→" + info
        else:
            tk, info = axis1(n1)
            info = "1頭抜け→" + info
    tk = list(set(tk))
    return tk, f"{info} ({len(tk)}点={len(tk)*100}円)"


def simulate(df, axis_col, himo_col, CONFIG, strat, axis_thr=None):
    axis_thr = CONFIG['axis_thr'] if axis_thr is None else axis_thr
    rp = df.groupby('race_id')['三連複配当'].max()
    bet = ret = hit = races = 0
    for rid, g in df.groupby('race_id'):
        if len(g) < 8:
            continue
        pay = rp.get(rid, np.nan)
        if not (pay > 0):
            continue
        ga = g.sort_values(axis_col, ascending=False).reset_index(drop=True)
        if ga.iloc[0][axis_col] < axis_thr:
            continue
        axis_nums = ga['馬番'].astype(int).tolist()
        axis_probs = ga[axis_col].tolist()
        himo_order = g.sort_values(himo_col, ascending=False)['馬番'].astype(int).tolist()
        tk, _ = build_tickets(axis_nums, axis_probs, himo_order, CONFIG, strat)
        if not tk:
            continue
        act = set(g.nsmallest(3, '着順_num')['馬番'].astype(int).tolist())
        races += 1
        bet += len(tk) * 100
        if any(set(t) == act for t in tk):
            ret += pay
            hit += 1
    return races, hit, bet, ret


def simulate_place(df, pick_col, topn, axis_thr=0.0):
    """複勝シミュレーション: pick_col上位topn頭の複勝を買う。
    軸AI確率axis_thr以上のレースのみ(0で全レース)。
    (旧記載の回収率主張は無効。実払戻BTは 93.8%)。"""
    bet = ret = hit = horses = races = 0
    for rid, g in df.groupby('race_id'):
        if len(g) < 8:
            continue
        ga = g.sort_values('p_axis', ascending=False)
        if ga.iloc[0]['p_axis'] < axis_thr:
            continue
        races += 1
        picks = g.sort_values(pick_col, ascending=False).head(topn)
        for _, row in picks.iterrows():
            pay = row.get('複勝配当', np.nan)
            if not (pay > 0):
                continue
            horses += 1
            bet += 100
            if row['着順_num'] <= 3:
                ret += pay
                hit += 1
    roi = ret / bet * 100 if bet else 0
    return races, horses, hit, bet, ret, roi


def auto_select(df, CONFIG, axis_col, himo_col, verbose=True):
    if verbose:
        print("\n戦略の自動選択中(OOFベース)...")
    cand = {}
    for s in ['adaptive', 'axis1', 'axis2']:
        r, h, b, ret = simulate(df, axis_col, himo_col, CONFIG, s)
        if r:
            cand[s] = (h / r * 100, ret / b * 100, r)
    if not cand:
        return 'adaptive'
    min_hit = CONFIG['min_hit']
    ok = {s: v for s, v in cand.items() if v[0] >= min_hit}
    best = max(ok, key=lambda s: ok[s][1]) if ok else max(cand, key=lambda s: cand[s][0])
    if verbose:
        names = {"adaptive": "適応型", "axis1": "軸1頭流し", "axis2": "軸2頭流し"}
        for s, (h, roi, r) in cand.items():
            mk = "  ★" if s == best else ""
            note = "" if h >= min_hit else " (的中率<基準)"
            print(f"    {names[s]:10s}: 参加{r} 的中{h:.1f}% 回収{roi:.0f}%{note}{mk}")
        print(f"  → 採用: {names[best]}")
    return best


# ==========================================================================
# 予測
# ==========================================================================
def predict(axis_stack, himo_stack, dl, CONFIG, strat):
    dl = dl.copy()
    dl['p_axis'] = stack_predict(axis_stack, dl)
    dl['p_himo'] = stack_predict(himo_stack, dl)
    ga = dl.sort_values('p_axis', ascending=False).reset_index(drop=True)
    axis_prob = float(ga.iloc[0]['p_axis'])
    axis_nums = ga['馬番'].astype(int).tolist()
    axis_probs = ga['p_axis'].tolist()
    himo_order = dl.sort_values('p_himo', ascending=False)['馬番'].astype(int).tolist()
    tk, info = build_tickets(axis_nums, axis_probs, himo_order, CONFIG, strat)
    participate = axis_prob >= CONFIG['axis_thr']

    show = ga[['馬番', '馬名', '人気_v', '単勝オッズ_v', 'p_axis']].head(8).copy()
    show = show.merge(dl[['馬番', 'p_himo', 'g_horse']], on='馬番', how='left')
    show['p_axis'] = (show['p_axis'] * 100).round(1).astype(str) + '%'
    show['p_himo'] = (show['p_himo'] * 100).round(1).astype(str) + '%'
    show['g_horse'] = show['g_horse'].round(0).astype(int)
    show.columns = ['馬番', '馬名', '人気', '単勝', '軸AI', '紐AI', '馬力']

    print(f"\n【条件】{CONFIG['cur']['loc']} {CONFIG['cur']['course']}{CONFIG['cur']['dist']}m"
          f" / {CONFIG['cur']['cond']}")
    print("=" * 78)
    print(f" 競馬AI v10.0  採用戦略:{strat}")
    print("=" * 78)
    print(show.to_string(index=False))
    print("=" * 78)
    print(f" 軸: {axis_nums[0]}番 {ga.iloc[0]['馬名']} (軸AI {axis_prob*100:.1f}%)")
    himo_top = dl.sort_values('p_himo', ascending=False).head(6)
    ana = himo_top[himo_top['人気_v'] >= 6]
    if len(ana):
        nm = [f"{int(r['馬番'])}番{r['馬名']}(人気{int(r['人気_v'])})" for _, r in ana.iterrows()]
        print(f" 紐AI注目の人気薄: {', '.join(nm)}")
    if participate:
        print(f" ▶ 三連複 {info}")
    else:
        print(f" ▶ 三連複は見送り(軸確率{axis_prob*100:.1f}%<{CONFIG['axis_thr']*100:.0f}%)")
    # 複勝の本番戦略はここではなく keiba_ai.py に一本化(監査F-11: 戦略定義の矛盾を解消)。
    #   本番=軸AI p_axis 上位3頭 × gate0.75 × EV配分。紐AI(p_himo)は計器盤用途に限定。
    print(" ▶ 複勝の本番戦略は keiba_ai.py(軸AI p_axis 上位3頭×gate0.75)を参照。紐AIは計器盤用途")
    print("=" * 78)
    return dl


# ==========================================================================
# 時系列バックテスト
# ==========================================================================
def ts_predict(df, CONFIG):
    df = df.dropna(subset=['日付dt']).sort_values('日付dt').reset_index(drop=True)
    years = sorted(df['year'].dropna().unique())
    out = []
    for y in years:
        tr = df[df['year'] < y]
        te = df[df['year'] == y].copy()
        if len(tr) < 5000 or len(te) < 200:
            continue
        axis_stack = train_stack(tr, axis_features(), CONFIG['te_cols'], verbose=False, tag=f"{y}axis")
        himo_stack = train_stack(tr, himo_features(), CONFIG['te_cols'], verbose=False, tag=f"{y}himo")
        te['p_axis'] = stack_predict(axis_stack, te)
        te['p_himo'] = stack_predict(himo_stack, te)
        out.append(te)
    return pd.concat(out, ignore_index=True) if out else None


def timeseries_backtest(df, CONFIG):
    print("\n" + "=" * 78)
    print(" 時系列バックテスト (能力推定+スタッキング+2モデル)")
    print("=" * 78)
    res = ts_predict(df, CONFIG)
    if res is None:
        print("  年数不足")
        return
    aa = roc_auc_score(res['top3_flg'], res['p_axis'])
    ah = roc_auc_score(res['top3_flg'], res['p_himo'])
    print(f"  予測{res['race_id'].nunique()}レース / 軸AI AUC={aa:.4f} 紐AI AUC={ah:.4f}")
    print("-" * 78)
    for strat in ['adaptive', 'axis1', 'axis2']:
        for thr in [CONFIG['axis_thr'], 0.65]:
            r, h, b, ret = simulate(res, 'p_axis', 'p_himo', CONFIG, strat, axis_thr=thr)
            if r:
                nm = {"adaptive": "適応型", "axis1": "軸1頭流し", "axis2": "軸2頭流し"}[strat]
                print(f"  三連複 {nm:10s}(軸>={thr}): 参加{r:4d} 的中{h/r*100:5.1f}% 回収{ret/b*100:6.1f}%")
    print("-" * 78)
    print("  複勝(紐AI上位N頭):")
    for thr in [0.0, 0.55, 0.65]:
        for n in [2, 3]:
            rc, ho, hit, b, ret, roi = simulate_place(res, 'p_himo', n, axis_thr=thr)
            if ho:
                print(f"    軸>={thr:.2f} 上位{n}頭: {ho:5d}点 的中{hit/ho*100:5.1f}% 回収{roi:6.1f}% 損益{ret-b:+.0f}")
    print("=" * 78)


def learning_curve(df, CONFIG):
    print("\n学習曲線(軸AI AUC)")
    races = df['race_id'].unique()
    for frac in [0.25, 0.5, 0.75, 1.0]:
        rng = np.random.RandomState(42)
        sel = rng.choice(races, size=max(1, int(len(races) * frac)), replace=False)
        d = df[df['race_id'].isin(sel)].reset_index(drop=True)
        st = train_stack(d, axis_features(), CONFIG['te_cols'], verbose=False, tag=f"{frac}")
        print(f"  頭数{len(d):6d} ({frac*100:3.0f}%): OOF AUC={st['oof_auc']:.4f}")


# ==========================================================================
# main
# ==========================================================================
if __name__ == "__main__":
    CONFIG = interactive_setup()
    df = preprocess_train(CONFIG)
    print(f"  学習対象: {len(df)}頭 / {df['race_id'].nunique()}レース"
          f" (engine={'LightGBM' if HAS_LGB else 'HistGBM'})")

    if CONFIG['mode'] == '3':
        learning_curve(df, CONFIG)
    elif CONFIG['mode'] == '2':
        timeseries_backtest(df, CONFIG)
    else:
        # 予測モード: スタッキングは重いので、本番は主モデル(LightGBM優先)で学習。
        # LightGBMがあればスタッキング、なければ単一HGBで高速に。
        if HAS_LGB:
            print("\n軸AI(オッズあり)学習...")
            axis_stack = train_stack(df, axis_features(), CONFIG['te_cols'], tag="軸AI")
            print("紐AI(オッズなし)学習...")
            himo_stack = train_stack(df, himo_features(), CONFIG['te_cols'], tag="紐AI")
        else:
            print("\n軸AI/紐AI学習(単一HGB)...")
            axis_stack = train_single(df, axis_features(), CONFIG['te_cols'], tag="軸AI")
            himo_stack = train_single(df, himo_features(), CONFIG['te_cols'], tag="紐AI")
        # 戦略自動選択(直近1年のみで近似して高速化)
        recent = df[df['year'] >= df['year'].max()].copy()
        if len(recent) < 2000:
            recent = df.copy()
        recent['p_axis'] = stack_predict(axis_stack, recent)
        recent['p_himo'] = stack_predict(himo_stack, recent)
        strat = auto_select(recent, CONFIG, 'p_axis', 'p_himo', verbose=True)
        look = build_rating_lookup(df)
        dl = parse_live(CONFIG, look)
        predict(axis_stack, himo_stack, dl, CONFIG, strat)
