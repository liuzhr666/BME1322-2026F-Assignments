"""Four required controls and regression-as-classification diagnostics."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from classify import C_VALUES, svm
from common import FEATURES, SEED, best, classification_metrics, evaluate, pipeline, regression_metrics
from regress import tree


TREE_SEED_DEPTHS = [3, 4, 5]
# Example numbers printed in the assignment handout (sections 4.4); quoted, never used as results.
HANDOUT_EXAMPLES = {
    'SVM linear C=1 / AUC': 0.905, 'SVM RBF C=1 / AUC': 0.898,
    'Ridge alpha=10 / R2': 0.530, 'Ridge alpha=10 / MAE': 0.634,
    'Tree depth=3 / R2': 0.295, 'Tree depth=3 / MAE': 0.723,
    'Tree depth=5 / R2': 0.271, 'Tree depth=5 / MAE': 0.693,
}


def handout_convention(X, y, binary, cv, cls, reg):
    """Which convention reproduces the handout's printed examples?

    Candidate: metrics computed once on the 303 concatenated out-of-fold predictions
    (the handout suggests cross_val_predict), with tree random_state=0.
    """
    def pooled_reg(result):
        pred = np.asarray(result['pred'])
        return r2_score(y, pred), mean_absolute_error(y, pred), result['mean']['r2'], result['mean']['mae']
    rows = []
    for name, result in [('SVM linear C=1', cls['linear']['1']), ('SVM RBF C=1', cls['rbf']['1/scale'])]:
        rows.append(dict(item=name+' / AUC', tree_seed=None, handout=HANDOUT_EXAMPLES[name+' / AUC'],
                         pooled=roc_auc_score(binary, np.asarray(result['score'])),
                         fold_mean=result['mean']['auc']))
    candidates = [('Ridge alpha=10', None, evaluate(X, y, cv, pipeline(Ridge(alpha=10)), 'reg'))]
    for seed in [0, SEED]:
        candidates += [(f'Tree depth={d}', seed, evaluate(X, y, cv, tree(d, seed=seed), 'reg')) for d in [3, 5]]
    for name, seed, result in candidates:
        r2, mae, fold_r2, fold_mae = pooled_reg(result)
        rows.append(dict(item=name+' / R2', tree_seed=seed, handout=HANDOUT_EXAMPLES[name+' / R2'], pooled=r2, fold_mean=fold_r2))
        rows.append(dict(item=name+' / MAE', tree_seed=seed, handout=HANDOUT_EXAMPLES[name+' / MAE'], pooled=mae, fold_mean=fold_mae))
    return rows


def run(X, y, cv, cls, reg):
    binary = (y > 0).astype(int)
    linear_c = float(cls['best_linear'])
    rbf_c, gamma = cls['best_rbf'].split('/')
    gamma = gamma if gamma == 'scale' else float(gamma)
    ridge_alpha = float(reg['best_ridge'])
    depth = None if reg['best_depth'] == 'None' else int(reg['best_depth'])
    configs = {
        'linear_fixed': (svm('linear'), 'cls'),
        'rbf_fixed': (svm('rbf'), 'cls'),
        'tree_fixed': (tree(3), 'reg'),
        'ridge_fixed': (pipeline(Ridge(alpha=1)), 'reg'),
        'linear_selected': (svm('linear', linear_c), 'cls'),
        'rbf_selected': (svm('rbf', float(rbf_c), gamma), 'cls'),
        'tree_selected': (tree(depth), 'reg'),
        'ridge_selected': (pipeline(Ridge(alpha=ridge_alpha)), 'reg'),
    }
    removed = {name: evaluate(X[:, :-2], binary if task == 'cls' else y, cv, pipe, task)
               for name, (pipe, task) in configs.items()}
    # On these standardized, nonconstant features, full-data gamma='scale' is 1/p in every training fold.
    full_gamma = 1 / X.shape[1]
    fixed_gamma = dict(gamma=full_gamma,
                       full=evaluate(X, binary, cv, svm('rbf', C=1, gamma=full_gamma), 'cls'),
                       removed=evaluate(X[:, :-2], binary, cv, svm('rbf', C=1, gamma=full_gamma), 'cls'))
    # Which of the two columns moves the tree? Same folds and frozen hyperparameters, one column out at a time.
    removed_single = {FEATURES[col]: dict(tree=evaluate(np.delete(X, col, axis=1), y, cv, tree(3), 'reg'),
                                          ridge=evaluate(np.delete(X, col, axis=1), y, cv, pipeline(Ridge(alpha=1)), 'reg'))
                      for col in [len(FEATURES)-2, len(FEATURES)-1]}
    raw = {}
    for kernel in ['linear', 'rbf']:
        print(f'  unscaled {kernel} C scan', flush=True)
        raw[kernel] = {str(C): evaluate(X, binary, cv, svm(kernel, C, scale=False), 'cls') for C in C_VALUES}
    random_splits = []
    for seed in range(10):
        train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                       stratify=binary, random_state=seed)
        pipe = tree(3).fit(X[train], y[train])
        random_splits.append(dict(seed=seed, **regression_metrics(y[test], pipe.predict(X[test]))))
    # The handout does not ask for stratification; report the plain random split as well.
    plain_splits = []
    for seed in range(10):
        train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed)
        pipe = tree(3).fit(X[train], y[train])
        plain_splits.append(dict(seed=seed, **regression_metrics(y[test], pipe.predict(X[test]))))
    # Same fixed folds, only the tree's own random_state changes (tie-breaking among equal splits).
    tree_seeds = [dict(seed=seed, depth=d, **{k: evaluate(X, y, cv, tree(d, seed=seed), 'reg')['mean'][k]
                                              for k in ['r2', 'mae']})
                  for seed in range(10) for d in TREE_SEED_DEPTHS]
    handout = handout_convention(X, y, binary, cv, cls, reg)
    poly = {str(a): evaluate(X, y, cv, pipeline(Ridge(alpha=a), polynomial=True), 'reg')
            for a in [1, 10, 100, 1000, 10000]}
    transfer = {}
    for name, res in [('ridge', reg['ridge'][reg['best_ridge']]), ('tree', reg['depths'][reg['best_depth']])]:
        scores = np.asarray(res['pred'])
        transfer[name] = {}
        for threshold in [0.3, 0.5, 0.7, 1.0]:
            rows = [classification_metrics(binary[test], (scores[test] > threshold).astype(int), scores[test])
                    for _, test in cv]
            transfer[name][str(threshold)] = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
    return dict(removed=removed, removed_single=removed_single, fixed_gamma=fixed_gamma, raw=raw,
                raw_best={k: best(v, 'auc') for k, v in raw.items()},
                random_splits=random_splits, plain_splits=plain_splits, tree_seeds=tree_seeds,
                handout=handout, polynomial=poly, best_polynomial=best(poly, 'r2'), transfer=transfer)
