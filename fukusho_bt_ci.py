# -*- coding: utf-8 -*-
"""B06 / F-08 完結: 実払戻93.8%へ日次クラスタ・ブートストラップで95%CIを付与。
assembled/_btp_4mo.log の日別行(33日)をパースし、日をクラスタとして
resample(置換あり, 10000回, seed固定)→ 各反復で ROI=Σ戻/Σ投 を集計し 2.5/97.5 分位でCI。
numpy不使用(polyfit/LAPACK/BLASクラッシュ回避)=標準ライブラリのみ。"""
import re
import os
import csv
import json
import random
from datetime import date

LOG = 'results/_btp_4mo.log'
OUT = 'results/fukusho_bt_ci.json'
LEDGER = 'results/trial_ledger.csv'
N_BOOT = 10000
SEED = 20260703

# --- 日別行のパース ---
# 例: '  20260301  投  77000→戻  74890  回収  97%  的中19/24'
pat = re.compile(r'(\d{8})\s+投\s*(\d+)\s*→\s*戻\s*(\d+)\s+回収\s*(\d+)%\s+的中\s*(\d+)\s*/\s*(\d+)')
days = []
with open(LOG, 'r', encoding='utf-8') as f:
    for line in f:
        m = pat.search(line)
        if m:
            ymd, inv, ret, roi_pct, hit, pts = m.groups()
            days.append({'ymd': ymd, 'inv': int(inv), 'ret': int(ret),
                         'hit': int(hit), 'pts': int(pts)})

n_days = len(days)
tot_inv = sum(d['inv'] for d in days)
tot_ret = sum(d['ret'] for d in days)
tot_hit = sum(d['hit'] for d in days)
tot_pts = sum(d['pts'] for d in days)
point_roi = tot_ret / tot_inv

print(f"パース日数 n_days={n_days}")
print(f"合計 投={tot_inv} 戻={tot_ret} 的中={tot_hit}/{tot_pts}")
print(f"点推定 回収率 = {point_roi*100:.2f}% (期待 93.8%)")
assert n_days == 33, f"日数が33でない: {n_days}"
assert tot_inv == 1602600 and tot_ret == 1503350, f"合計不一致 inv={tot_inv} ret={tot_ret}"

# --- 日次クラスタ・ブートストラップ ---
rng = random.Random(SEED)
invs = [d['inv'] for d in days]
rets = [d['ret'] for d in days]
idx = list(range(n_days))
boot_rois = []
for _ in range(N_BOOT):
    si = 0
    sr = 0
    for _ in range(n_days):
        j = rng.randrange(n_days)  # 日単位で置換ありリサンプル
        si += invs[j]
        sr += rets[j]
    boot_rois.append(sr / si)

boot_rois.sort()


def pct(sorted_vals, p):
    """線形補間分位(numpy既定と同じ 'linear' 法)。p は 0..100。"""
    if not sorted_vals:
        return float('nan')
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (n - 1)
    lo = int(rank)
    frac = rank - lo
    if lo + 1 >= n:
        return sorted_vals[-1]
    return sorted_vals[lo] + frac * (sorted_vals[lo + 1] - sorted_vals[lo])


ci_low = pct(boot_rois, 2.5)
ci_high = pct(boot_rois, 97.5)
boot_mean = sum(boot_rois) / len(boot_rois)

print(f"95%CI = [{ci_low*100:.2f}%, {ci_high*100:.2f}%]  (boot平均 {boot_mean*100:.2f}%)")
print(f"CI上限<100%? {'YES=赤字が統計的に確定' if ci_high < 1.0 else 'NO'}")

# --- JSON保存 ---
os.makedirs('results', exist_ok=True)
result = {
    'task': 'B06 / F-08 完結 — 複勝実払戻BT 93.8% への95%CI付与',
    'source_log': LOG,
    'period': '2026-03..06 (33営業日, gate=0.75 × 軸AI上位3 × EV配分, リークフリー月次walk-forward)',
    'point_roi': round(point_roi, 6),
    'point_roi_pct': round(point_roi * 100, 2),
    'ci95_low': round(ci_low, 6),
    'ci95_high': round(ci_high, 6),
    'ci95_low_pct': round(ci_low * 100, 2),
    'ci95_high_pct': round(ci_high * 100, 2),
    'boot_mean_roi': round(boot_mean, 6),
    'n_days': n_days,
    'n_points': tot_pts,
    'n_hits': tot_hit,
    'total_invested': tot_inv,
    'total_returned': tot_ret,
    'method': ('日次クラスタ・ブートストラップ(day-block bootstrap): '
               '日をクラスタとし33日を置換ありでリサンプル、各反復で ROI=Σ戻/Σ投 を集計、'
               '10000反復の 2.5/97.5 パーセンタイル(線形補間)を95%CIとする。seed固定。'),
    'n_boot': N_BOOT,
    'seed': SEED,
    'deficit_statistically_confirmed': bool(ci_high < 1.0),
    'verdict': ('CI上限<100% → 複勝本番戦略の赤字が統計的に確定'
                if ci_high < 1.0 else 'CI上限>=100% → 100%到達を棄却できない'),
    'generated': date.today().isoformat(),
}
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(f"保存: {OUT}")

# --- trial_ledger.csv に1行記帳(非冪等=自行除去後に追記) ---
COLS = ['date', 'script', 'config', 'period_select', 'period_confirm', 'metric', 'value', 'notes']
rows = []
if os.path.exists(LEDGER):
    with open(LEDGER, 'r', encoding='utf-8-sig', newline='') as f:
        r = csv.reader(f)
        header = next(r, None)
        for row in r:
            if row and row[1].strip() != 'fukusho_bt_ci':  # 自スクリプト行を除去
                rows.append(row)
new_row = [
    date.today().isoformat(),
    'fukusho_bt_ci',
    'F-08完結 複勝実払戻BT 93.8% へ日次クラスタ・ブート95%CI付与(gate0.75×軸上位3×EV配分)',
    '',  # period_select: なし(選択でなく既存BT結果へのCI付与=確認/報告のみ)
    '2026-03..06',
    'roi_daily_boot_ci95',
    f'{point_roi:.4f}',
    (f'点推定93.8% / 95%CI[{ci_low*100:.1f}%,{ci_high*100:.1f}%] '
     f'n_days=33 n_boot=10000 seed={SEED} 出所{LOG} / '
     + ('CI上限<100%=赤字が統計的に確定' if ci_high < 1.0 else 'CI上限>=100%')),
]
rows.append(new_row)
with open(LEDGER, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(COLS)
    for row in rows:
        w.writerow(row)
print(f"trial_ledger 記帳完了(自行除去後追記): 現行データ行数={len(rows)}")
