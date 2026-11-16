"""Task A: fixed-fold SVM scans; all scores come from decision_function."""

from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC

from common import SEED, best, evaluate, pipeline

C_VALUES = [0.01, 0.1, 1, 10, 100]
GAMMA_VALUES = ['scale', 0.01, 0.1, 1, 10]


def svm(kernel, C=1, gamma='scale', scale=True):
    return pipeline(SVC(kernel=kernel, C=C, gamma=gamma, random_state=SEED), scale=scale)


def run(X, y, cv):
    linear, rbf = {}, {}
    for C in C_VALUES:
        key = str(C)
        linear[key] = evaluate(X, y, cv, svm('linear', C), 'cls')
        for gamma in GAMMA_VALUES:
            rbf[f'{C}/{gamma}'] = evaluate(X, y, cv, svm('rbf', C, gamma), 'cls')
    return dict(linear=linear, rbf=rbf, best_linear=best(linear, 'auc'), best_rbf=best(rbf, 'auc'),
                naive=evaluate(X, y, cv, pipeline(DummyClassifier(strategy='most_frequent'), False), 'cls'))
