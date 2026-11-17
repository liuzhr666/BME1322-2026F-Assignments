"""Reproduce Assignment 4 (Python 3.13.9; exact dependencies in requirements.txt).

Usage: python main.py --data-dir ../../assignment4-data
All outputs go beside this script, independent of the current working directory.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

import numpy as np

import ablations
import classify
import regress
from common import CLS_METRICS, FEATURES, REG_METRICS, ROOT, find_data, hash_file, load_data, write_json


def verify_baselines(data_dir, cls, reg):
    child_env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    proc = subprocess.run([sys.executable, str(data_dir/'baselines.py'), '--json'],
                          cwd=data_dir, env=child_env, capture_output=True, text=True, encoding='utf-8', check=True)
    start = proc.stdout.rfind('\n{\n')
    if start < 0:
        raise ValueError('Cannot locate JSON object in baseline stdout')
    reference = json.loads(proc.stdout[start:])
    mine = {
        'cleveland/cls/SVM (linear)': {k: cls['linear']['1']['mean'][k] for k in CLS_METRICS},
        'cleveland/cls/SVM (RBF)': {k: cls['rbf']['1/scale']['mean'][k] for k in CLS_METRICS},
        'cleveland/reg/Ridge (alpha=1)': {k: reg['ridge']['1']['mean'][k] for k in REG_METRICS},
        'cleveland/reg/Lasso (alpha=0.01)': {k: reg['lasso']['0.01']['mean'][k] for k in REG_METRICS},
        'cleveland/reg/Regression Tree (d=3)': {k: reg['depths']['3']['mean'][k] for k in REG_METRICS},
    }
    rows = [dict(model=model, metric=metric, reference=reference[model][metric], mine=value,
                 difference=value-reference[model][metric]) for model, metrics in mine.items()
            for metric, value in metrics.items()]
    assert all(abs(row['difference']) <= 0.01 for row in rows), 'Baseline alignment failed'
    write_json(ROOT/'results/mine.json', mine)
    write_json(ROOT/'results/baseline.json', reference)
    check = subprocess.run([sys.executable, str(data_dir/'baselines.py'), '--verify', str(ROOT/'results/mine.json')],
                           cwd=data_dir, env=child_env, capture_output=True, text=True, encoding='utf-8', check=True)
    (ROOT/'results/baseline-verify.txt').write_text(check.stdout, encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=str)
    parser.add_argument('--experiments-only', action='store_true', help='Save results without rendering documents')
    parser.add_argument('--render-only', action='store_true', help='Rebuild documents from existing results')
    args = parser.parse_args()
    data_dir = find_data(args.data_dir)
    df, cv = load_data(data_dir)
    X = df[FEATURES].to_numpy(float)
    y = df['num'].to_numpy(float)
    if args.render_only:
        result = json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))
        expected = result['environment']['data_sha256']
        assert all(hash_file(data_dir/name) == digest for name, digest in expected.items())
        reg = result['regression']
        model = regress.pruning_factory(float(reg['best_pruned']))(X, y).fit(X, y)
    else:
        print('1/4: SVM classification scans', flush=True)
        cls = classify.run(X, (y > 0).astype(int), cv)
        print('2/4: Regression and training-only pruning paths', flush=True)
        reg, model = regress.run(X, y, cv)
        print('3/4: Independent alignment with course baseline', flush=True)
        baseline = verify_baselines(data_dir, cls, reg)
        print(f'  aligned {len(baseline)} metrics; max delta={max(abs(r["difference"]) for r in baseline):.2g}', flush=True)
        print('4/4: Ablations and task transfer', flush=True)
        controls = ablations.run(X, y, cv, cls, reg)
        corr = df[FEATURES].corr()
        pairs = sorted([dict(a=a, b=b, r=float(corr.loc[a, b])) for i, a in enumerate(FEATURES)
                        for b in FEATURES[i+1:]], key=lambda r: -abs(r['r']))
        result = dict(classification=cls, regression=reg, ablations=controls, baseline=baseline,
                      data=dict(n=len(df), features=FEATURES,
                                labels={str(int(k)): int(v) for k, v in df['num'].value_counts().sort_index().items()},
                                missing={k: int(v) for k, v in df.isna().sum().items()},
                                ranges={k: [float(df[k].min()), float(df[k].max())] for k in FEATURES},
                                correlations=pairs,
                                folds=[dict(fold=i, n=len(test), positives=int((y[test]>0).sum()))
                                       for i, (_, test) in enumerate(cv)]),
                      environment=dict(python=platform.python_version(), seed=42,
                                       packages={name: importlib.metadata.version(name) for name in
                                                 ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib']},
                                       data_sha256={name: hash_file(data_dir/name) for name in
                                                    ['heart_cleveland.csv', 'splits.json', 'baselines.py']}))
        write_json(ROOT/'results/summary.json', result)
        print('Saved results/summary.json', flush=True)
    if not args.experiments_only:
        from figures import render_figures
        from reporting import render_report
        render_figures(df, result, model)
        render_report(result, model)
        print('Rebuilt report.md, analysis.md, tables and figures', flush=True)


if __name__ == '__main__':
    main()
