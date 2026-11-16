"""Task B: depth control, training-only pruning paths, and regularization."""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor

from common import SEED, best, evaluate, pipeline

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, None]
ALPHAS = [0, 0.01, 0.1, 1, 10, 100, 1000]
PRUNING_QUANTILES = [0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1]
LASSO_ALPHAS = [0.001, 0.01, 0.1, 1, 10]


def tree(depth=None, alpha=0, seed=SEED):
    return pipeline(DecisionTreeRegressor(max_depth=depth, ccp_alpha=alpha, random_state=seed), False)


def pruning_factory(q):
    def create(X_train, y_train):
        # Never derive a supervised alpha grid from the complete dataset.
        X_imp = SimpleImputer(strategy='median').fit_transform(X_train)
        path = DecisionTreeRegressor(random_state=SEED).cost_complexity_pruning_path(X_imp, y_train)
        index = int(round(q*(len(path.ccp_alphas)-1)))
        alpha = max(0.0, float(path.ccp_alphas[index]))
        # nextafter makes a knot effective despite floating-point boundary roundoff.
        if alpha > 0:
            alpha = float(np.nextafter(alpha, np.inf))
        return tree(alpha=alpha)
    return create


def run(X, y, cv):
    depths = {str(d): evaluate(X, y, cv, tree(d), 'reg') for d in DEPTHS}
    pruned = {str(q): evaluate(X, y, cv, None, 'reg', factory=pruning_factory(q))
              for q in PRUNING_QUANTILES}
    ridge = {str(a): evaluate(X, y, cv, pipeline(Ridge(alpha=a)), 'reg') for a in ALPHAS}
    # Diagnostic only: test the lecture's sparsity claims, not an additional main model.
    lasso = {str(a): evaluate(X, y, cv, pipeline(Lasso(alpha=a, max_iter=20000, tol=1e-8)), 'reg')
             for a in LASSO_ALPHAS}
    best_ridge = best(ridge, 'r2')
    fit = pipeline(Ridge(alpha=float(best_ridge))).fit(X, y)
    unregularized = pipeline(Ridge(alpha=0)).fit(X, y)
    best_pruned = best(pruned, 'r2')
    plot_model = pruning_factory(float(best_pruned))(X, y).fit(X, y)
    return dict(depths=depths, pruned=pruned, ridge=ridge, lasso=lasso,
                best_depth=best(depths, 'r2'), best_pruned=best_pruned, best_ridge=best_ridge,
                full_coefficients=fit.named_steps['model'].coef_.tolist(),
                full_ols_coefficients=unregularized.named_steps['model'].coef_.tolist(),
                full_pruned_alpha=plot_model.named_steps['model'].ccp_alpha,
                naive=evaluate(X, y, cv, pipeline(DummyRegressor(strategy='mean'), False), 'reg')), plot_model
