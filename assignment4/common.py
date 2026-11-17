"""Shared fold-local evaluation. No model is imported from the course baseline."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent
FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
CLS_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
REG_METRICS = ['r2', 'mae', 'rmse']


def find_data(explicit=None):
    candidates = [Path(explicit)] if explicit else [
        ROOT.parent / 'assignment4-data', ROOT.parent.parent / 'assignment4-data',
        Path.cwd() / 'assignment4-data',
    ]
    for path in candidates:
        if all((path / f).is_file() for f in ['heart_cleveland.csv', 'splits.json', 'baselines.py']):
            return path.resolve()
    raise FileNotFoundError('Course data not found; pass --data-dir PATH (CSV, splits.json, baselines.py).')


def load_data(data_dir):
    df = pd.read_csv(data_dir / 'heart_cleveland.csv')
    assert list(df.columns) == FEATURES + ['num'], 'Unexpected columns/order'
    assert len(df) == 303 and df['num'].isin(range(5)).all()
    assert not np.isinf(df.to_numpy(float)).any()
    spec = json.loads((data_dir / 'splits.json').read_text(encoding='utf-8'))['cleveland']
    folds = [np.asarray(f, dtype=int) for f in spec['folds']]
    assert spec['n'] == len(df) and sorted(map(len, folds)) == [60, 60, 61, 61, 61]
    assert np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(df))), 'Invalid fold coverage'
    cv = [(np.setdiff1d(np.arange(len(df)), test), test) for test in folds]
    return df, cv


def pipeline(model, scale=True, polynomial=False):
    steps = [('impute', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('scale', StandardScaler()))
    if polynomial:
        steps.extend([('poly', PolynomialFeatures(2, include_bias=False)),
                      ('poly_scale', StandardScaler())])
    return Pipeline(steps + [('model', model)])


def classification_metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), auc=roc_auc_score(y, score),
                negative_precision=precision_score(y, pred, pos_label=0, zero_division=0),
                negative_recall=recall_score(y, pred, pos_label=0, zero_division=0),
                negative_f1=f1_score(y, pred, pos_label=0, zero_division=0),
                negative_auc=roc_auc_score(1-y, -score),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                hard_auc=roc_auc_score(y, pred))


def regression_metrics(y, pred):
    return dict(r2=r2_score(y, pred), mae=mean_absolute_error(y, pred),
                mse=mean_squared_error(y, pred), rmse=np.sqrt(mean_squared_error(y, pred)))


def continuous_score(pipe, X):
    if hasattr(pipe, 'decision_function'):
        return pipe.decision_function(X)
    return pipe.predict_proba(X)[:, 1]


def evaluate(X, y, cv, estimator, task, factory=None):
    """factory, if present, sees ONLY training rows (used for pruning paths)."""
    pred = np.empty(len(y), dtype=float)
    score = np.empty(len(y), dtype=float)
    fold_of_row = np.full(len(y), -1, dtype=int)
    records, fitted = [], []
    for fold, (train, test) in enumerate(cv):
        assert not np.intersect1d(train, test).size
        pipe = factory(X[train], y[train]) if factory else clone(estimator)
        pipe.fit(X[train], y[train])
        yp, yt = pipe.predict(X[test]), pipe.predict(X[train])
        pred[test] = yp
        fold_of_row[test] = fold
        if task == 'cls':
            sp = continuous_score(pipe, X[test])
            score[test] = sp
            vals = classification_metrics(y[test], yp, sp)
            training = classification_metrics(y[train], yt, continuous_score(pipe, X[train]))
        else:
            vals = regression_metrics(y[test], yp)
            training = regression_metrics(y[train], yt)
        record = dict(fold=fold, n_train=len(train), n_test=len(test), **vals,
                      **{'train_'+k: v for k, v in training.items()})
        model = pipe.named_steps['model']
        if hasattr(model, 'tree_'):
            leaves = model.tree_.children_left == -1
            counts = model.tree_.n_node_samples[leaves]
            record.update(depth=model.get_depth(), leaves=model.get_n_leaves(),
                          leaf_samples_mean=float(counts.mean()), leaf_samples_min=int(counts.min()),
                          singleton_fraction=float((counts == 1).mean()), ccp_alpha=model.ccp_alpha)
        records.append(record)
        fitted.append(pipe)
    assert (fold_of_row >= 0).all()
    keys = [k for k in records[0] if k not in ['fold', 'n_train', 'n_test']]
    mean = {k: float(np.mean([r[k] for r in records])) for k in keys}
    sd = {k: float(np.std([r[k] for r in records], ddof=0)) for k in keys}
    if task == 'reg':
        # Match the supplied script: sqrt(mean(fold MSE)), not mean(fold RMSE).
        mean['rmse'] = float(np.sqrt(mean['mse']))
        mean['train_rmse'] = float(np.sqrt(mean['train_mse']))
    result = dict(mean=mean, sd=sd, folds=records, pred=pred.tolist(), fold=fold_of_row.tolist())
    if task == 'cls':
        result.update(score=score.tolist(), confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist())
    else:
        errors = np.abs(pred-y)
        large = errors > 1
        # Split each fold's 1-R2 = SSE/SST by error size, then average over folds like R2 itself.
        parts = [(np.sum(errors[test][large[test]]**2)/np.sum((y[test]-y[test].mean())**2),
                  np.sum(errors[test][~large[test]]**2)/np.sum((y[test]-y[test].mean())**2)) for _, test in cv]
        result['large_errors'] = dict(count=int(large.sum()),
                                     large_part=float(np.mean([p[0] for p in parts])),
                                     small_part=float(np.mean([p[1] for p in parts])),
                                     squared_share=float(np.sum(errors[large]**2)/np.sum(errors**2)),
                                     absolute_share=float(errors[large].sum()/errors.sum()),
                                     worst_row=int(errors.argmax()), max_error=float(errors.max()))
    if hasattr(fitted[0].named_steps['model'], 'coef_'):
        coefs = np.asarray([p.named_steps['model'].coef_.ravel() for p in fitted])
        result['fold_coefficients'] = coefs.tolist()
    return result


def best(results, metric):
    return max(results, key=lambda key: results[key]['mean'][metric])


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    def native(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f'Unsupported JSON type: {type(obj).__name__}')
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=native)+'\n', encoding='utf-8')


def write_md(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip()+'\n', encoding='utf-8-sig')
