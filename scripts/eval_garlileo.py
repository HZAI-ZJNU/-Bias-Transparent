#!/usr/bin/env python3
"""Rescore every GaRLILEO run under results/explore_garlileo/ from its poses.txt.

For each <variant>/<sequence>/rep<N> with a trail_output/poses.txt, runs the same evo APE
(-a, SE(3) alignment, trans_part), evo RPE (1 m, all pairs) and world-frame position RPE as
scripts/eval_traj.py does, against data/GaRLILEO/GT_Trajectory/<sequence>_gt.txt, and writes
results/summaries/eval_garlileo.csv together with each run's commit and start/end time from
its run.json, so every row can be traced to the code and run that produced it.

No lever-arm or latency correction is applied (GaRLILEO GT is used as released).
Usage: python3 scripts/eval_garlileo.py [--variants V4 PROXOBSEGW PROXOBSEGWF ...]
"""
import argparse
import csv
import importlib.util
import io
import contextlib
import json
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('eval_traj', REPO_ROOT / 'scripts' / 'eval_traj.py')
et = importlib.util.module_from_spec(spec)
spec.loader.exec_module(et)

RUNS = REPO_ROOT / 'results' / 'explore_garlileo'
GT_DIR = REPO_ROOT / 'data' / 'GaRLILEO' / 'GT_Trajectory'
FIELDS = ['variant', 'sequence', 'rep', 'ate_rmse', 'rpe_evo_rmse', 'rpe_position_rmse',
          'trail_odom_commit', 'research_commit', 'start_time', 'end_time']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='*', default=None, help='default: every variant dir')
    args = ap.parse_args()
    variants = args.variants or sorted(p.name for p in RUNS.iterdir() if p.is_dir())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for v in variants:
            for run in sorted((RUNS / v).glob('*/rep*')):
                est = run / 'trail_output' / 'poses.txt'
                seq = run.parent.name
                gt = GT_DIR / f'{seq}_gt.txt'
                if not est.exists() or not gt.exists():
                    continue
                meta = json.loads((run / 'run.json').read_text()) if (run / 'run.json').exists() else {}
                with contextlib.redirect_stdout(io.StringIO()):
                    et.run_evo('ape', gt, est, tmp / 'ape.zip', [])
                    ape = et.read_stats(tmp / 'ape.zip')
                    et.run_evo('rpe', gt, est, tmp / 'rpe.zip', ['--delta', '1', '--delta_unit', 'm', '--all_pairs'])
                    rpe = et.read_stats(tmp / 'rpe.zip')
                    rpp = et.position_rpe(gt, est)
                rows.append(dict(
                    variant=v, sequence=seq, rep=run.name[3:], ate_rmse=ape['rmse'],
                    rpe_evo_rmse=rpe['rmse'], rpe_position_rmse=rpp['rmse'],
                    trail_odom_commit=meta.get('trail_odom_commit', '')[:7],
                    research_commit=meta.get('research_commit', '')[:7],
                    start_time=meta.get('start_time', ''), end_time=meta.get('end_time', '')))
                print(f"{v} {seq} rep{run.name[3:]}: ATE {ape['rmse']:.4f}", flush=True)
    out = REPO_ROOT / 'results' / 'summaries' / 'eval_garlileo.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
