"""Protocol checks independent of the experimental table-building code."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import numpy as np
from markdown_it import MarkdownIt
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

from main import verify_baselines
from common import CLS_METRICS, REG_METRICS, ROOT, evaluate, find_data, load_data, pipeline
from regress import pruning_factory


def all_evaluations(obj):
    if isinstance(obj, dict):
        if 'pred' in obj and 'folds' in obj and 'mean' in obj:
            yield obj
        else:
            for value in obj.values():
                yield from all_evaluations(value)


def rank_auc(y, score):
    """Mann–Whitney interpretation, without sklearn's ROC implementation."""
    pos = score[y == 1][:, None]
    neg = score[y == 0][None, :]
    return float(np.mean((pos > neg) + 0.5*(pos == neg)))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.cv = load_data(find_data())
        cls.y = cls.df['num'].to_numpy(float)
        cls.binary = (cls.y > 0).astype(int)
        cls.summary = json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))

    def test_fixed_partition_and_label_exclusion(self):
        combined = np.concatenate([test for _,test in self.cv])
        np.testing.assert_array_equal(np.sort(combined), np.arange(303))
        self.assertNotIn('num', self.summary['data']['features'])
        self.assertEqual(self.df.isna().sum().sum(), 6)
        for train,test in self.cv:
            self.assertEqual(len(set(train)&set(test)), 0)
            self.assertEqual(len(train)+len(test), 303)

    def test_baseline_alignment_has_all_required_metrics(self):
        rows = self.summary['baseline']
        cls, reg = self.summary['classification'], self.summary['regression']
        expected = {
            'cleveland/cls/SVM (linear)': cls['linear']['1']['mean'],
            'cleveland/cls/SVM (RBF)': cls['rbf']['1/scale']['mean'],
            'cleveland/reg/Ridge (alpha=1)': reg['ridge']['1']['mean'],
            'cleveland/reg/Lasso (alpha=0.01)': reg['lasso']['0.01']['mean'],
            'cleveland/reg/Regression Tree (d=3)': reg['depths']['3']['mean'],
        }
        pairs = [(model, metric) for model in expected
                 for metric in (CLS_METRICS if '/cls/' in model else REG_METRICS)]
        self.assertCountEqual([(row['model'], row['metric']) for row in rows], pairs)
        reference = json.loads((ROOT/'results/baseline.json').read_text(encoding='utf-8'))
        mine = json.loads((ROOT/'results/mine.json').read_text(encoding='utf-8'))
        self.assertEqual(set(mine), set(expected))
        for row in rows:
            model, metric = row['model'], row['metric']
            self.assertEqual(row['mine'], expected[model][metric])
            self.assertEqual(row['mine'], mine[model][metric])
            self.assertEqual(row['reference'], reference[model][metric])
            self.assertAlmostEqual(row['difference'], row['mine']-row['reference'], places=12)
            self.assertLessEqual(abs(row['difference']), 0.01)

    def test_official_baseline_under_non_utf8_parent(self):
        with TemporaryDirectory() as tmp, patch('main.ROOT', Path(tmp)), patch.dict(os.environ, PYTHONIOENCODING='gbk'):
            rows = verify_baselines(find_data(), self.summary['classification'], self.summary['regression'])
            self.assertEqual(rows, self.summary['baseline'])
            log = (Path(tmp)/'results/baseline-verify.txt').read_text(encoding='utf-8')
            self.assertIn('全部在容差内', log)

    def test_feature_ablation_keeps_numeric_gamma_on_both_feature_sets(self):
        fixed = self.summary['ablations']['fixed_gamma']
        X = self.df.drop(columns='num')
        gamma = 1 / X.shape[1]
        self.assertEqual(fixed['gamma'], gamma)
        for train, test in self.cv:
            for key, columns in [('full', X), ('removed', X.drop(columns=['ca', 'thal']))]:
                imputer, scaler = SimpleImputer(strategy='median'), StandardScaler()
                train_x = scaler.fit_transform(imputer.fit_transform(columns.iloc[train]))
                test_x = scaler.transform(imputer.transform(columns.iloc[test]))
                if key == 'full':
                    self.assertAlmostEqual(1 / (train_x.shape[1] * train_x.var()), gamma)
                model = SVC(C=1, kernel='rbf', gamma=gamma).fit(train_x, self.binary[train])
                np.testing.assert_allclose(np.asarray(fixed[key]['score'])[test], model.decision_function(test_x),
                                           rtol=0, atol=1e-12)

    def test_saved_predictions_recompute_all_fold_metrics(self):
        count = 0
        for result in all_evaluations(self.summary):
            count += 1
            pred = np.asarray(result['pred'])
            self.assertTrue(np.isfinite(pred).all())
            self.assertEqual(len(pred), 303)
            if 'score' in result:
                score = np.asarray(result['score'])
                auc = [rank_auc(self.binary[test], score[test]) for _,test in self.cv]
                self.assertAlmostEqual(float(np.mean(auc)), result['mean']['auc'], places=12)
                np.testing.assert_array_equal(confusion_matrix(self.binary,pred),result['confusion'])
                for (_,test),record in zip(self.cv,result['folds']):
                    tn,fp,fn,tp = confusion_matrix(self.binary[test],pred[test]).ravel()
                    self.assertAlmostEqual(record['accuracy'], (tp+tn)/len(test), places=12)
                    self.assertAlmostEqual(record['precision'], tp/(tp+fp) if tp+fp else 0, places=12)
                    self.assertAlmostEqual(record['recall'], tp/(tp+fn), places=12)
                    self.assertAlmostEqual(record['f1'], 2*tp/(2*tp+fp+fn), places=12)
            else:
                fold_mse=[]
                for (_,test),record in zip(self.cv,result['folds']):
                    self.assertAlmostEqual(record['r2'],r2_score(self.y[test],pred[test]),places=12)
                    self.assertAlmostEqual(record['mae'],mean_absolute_error(self.y[test],pred[test]),places=12)
                    fold_mse.append(mean_squared_error(self.y[test],pred[test]))
                self.assertAlmostEqual(result['mean']['rmse'], np.sqrt(np.mean(fold_mse)), places=12)
        self.assertGreaterEqual(count, 70)

    def test_continuous_auc_changes_default_kernel_ordering(self):
        c = self.summary['classification']
        lin,rbf = c['linear']['1']['mean'],c['rbf']['1/scale']['mean']
        self.assertLess(lin['hard_auc'],rbf['hard_auc'])
        self.assertGreater(lin['auc'],rbf['auc'])

    def test_mean_dummy_and_collapsed_lasso_use_training_mean(self):
        r = self.summary['regression']
        dummy = np.asarray(r['naive']['pred'])
        for train,test in self.cv:
            np.testing.assert_allclose(dummy[test],self.y[train].mean(),rtol=0,atol=1e-14)
        np.testing.assert_allclose(dummy,r['lasso']['1']['pred'],rtol=0,atol=1e-14)
        self.assertLess(r['naive']['mean']['r2'],0)

    def test_preprocessing_fit_uses_only_training_rows(self):
        # Deliberately separated scales make any whole-dataset fitting detectable.
        X=np.array([[0.,np.nan],[1.,2.],[2.,4.],[3.,6.],
                    [1000.,np.nan],[2000.,20.],[3000.,40.],[4000.,60.]])
        y=np.arange(8,dtype=float)
        folds=[(np.arange(4),np.arange(4,8)),(np.arange(4,8),np.arange(4))]
        fitted=[]
        def factory(X_train,y_train):
            p=pipeline(DecisionTreeRegressor(max_depth=1,random_state=42))
            fitted.append(p)
            return p
        evaluate(X,y,folds,None,'reg',factory=factory)
        for (train,_),p in zip(folds,fitted):
            med=np.nanmedian(X[train],axis=0)
            np.testing.assert_array_equal(p.named_steps['impute'].statistics_,med)
            imputed=np.where(np.isnan(X[train]),med,X[train])
            np.testing.assert_allclose(p.named_steps['scale'].mean_,imputed.mean(axis=0))

    def test_pruning_path_never_sees_validation_rows(self):
        X=self.df.drop(columns='num').to_numpy(float)
        observed=[]
        original=DecisionTreeRegressor.cost_complexity_pruning_path
        def spy(model,X_train,y_train,**kwargs):
            observed.append((X_train.copy(),y_train.copy()))
            return original(model,X_train,y_train,**kwargs)
        with patch.object(DecisionTreeRegressor,'cost_complexity_pruning_path',spy):
            evaluate(X,self.y,self.cv,None,'reg',factory=pruning_factory(.85))
        self.assertEqual(len(observed),5)
        for (X_seen,y_seen),(train,_) in zip(observed,self.cv):
            np.testing.assert_array_equal(y_seen,self.y[train])
            np.testing.assert_array_equal(X_seen[:,0],X[train,0])

    def test_regression_classifier_uses_continuous_oof_predictions(self):
        s=self.summary
        for name,res in [('ridge',s['regression']['ridge'][s['regression']['best_ridge']]),
                         ('tree',s['regression']['depths'][s['regression']['best_depth']])]:
            pred=np.asarray(res['pred'])
            auc=float(np.mean([rank_auc(self.binary[test],pred[test]) for _,test in self.cv]))
            for threshold,row in s['ablations']['transfer'][name].items():
                self.assertAlmostEqual(auc,row['auc'],places=12)
                acc=float(np.mean([np.mean((pred[test]>float(threshold))==self.binary[test]) for _,test in self.cv]))
                self.assertAlmostEqual(acc,row['accuracy'],places=12)

    def test_random_split_controls_recompute_all_metrics(self):
        X = self.df.drop(columns='num').to_numpy(float)
        for control, stratify in [('random_splits', self.binary), ('plain_splits', None)]:
            rows = self.summary['ablations'][control]
            self.assertEqual([row['seed'] for row in rows], list(range(10)))
            for row in rows:
                train, test = train_test_split(np.arange(len(self.y)), test_size=0.2,
                                               stratify=stratify, random_state=row['seed'])
                # Fit independently of the experiment's tree/pipeline/metric helpers.
                imputer = SimpleImputer(strategy='median')
                model = DecisionTreeRegressor(max_depth=3, random_state=42)
                model.fit(imputer.fit_transform(X[train]), self.y[train])
                pred = model.predict(imputer.transform(X[test]))
                mse = mean_squared_error(self.y[test], pred)
                expected = dict(r2=r2_score(self.y[test], pred),
                                mae=mean_absolute_error(self.y[test], pred),
                                mse=mse, rmse=np.sqrt(mse))
                self.assertEqual(set(row), {'seed', *expected})
                for metric, value in expected.items():
                    with self.subTest(control=control, seed=row['seed'], metric=metric):
                        self.assertAlmostEqual(row[metric], value, places=12)

    def test_tree_seed_controls_recompute_all_saved_metrics(self):
        X = self.df.drop(columns='num').to_numpy(float)
        rows = self.summary['ablations']['tree_seeds']
        self.assertCountEqual([(row['seed'], row['depth']) for row in rows],
                              [(seed, depth) for seed in range(10) for depth in [3, 4, 5]])
        for row in rows:
            self.assertEqual(set(row), {'seed', 'depth', 'r2', 'mae'})
            fold_r2, fold_mae = [], []
            for train, test in self.cv:
                imputer = SimpleImputer(strategy='median')
                model = DecisionTreeRegressor(max_depth=row['depth'], random_state=row['seed'])
                model.fit(imputer.fit_transform(X[train]), self.y[train])
                pred = model.predict(imputer.transform(X[test]))
                fold_r2.append(r2_score(self.y[test], pred))
                fold_mae.append(mean_absolute_error(self.y[test], pred))
            for metric, value in [('r2', np.mean(fold_r2)), ('mae', np.mean(fold_mae))]:
                with self.subTest(seed=row['seed'], depth=row['depth'], metric=metric):
                    self.assertAlmostEqual(row[metric], value, places=12)

    def test_handout_convention_recomputes_metrics_and_distinguishes_rounding(self):
        s = self.summary
        a, c, r = s['ablations'], s['classification'], s['regression']
        # Tree seed 42 at depth 3/5 must equal the main depth scan: same folds, same model.
        rows = {(x['item'], x['tree_seed']): x for x in a['handout']}
        for depth in ['3', '5']:
            self.assertAlmostEqual(rows[(f'Tree depth={depth} / R2', 42)]['fold_mean'], r['depths'][depth]['mean']['r2'], places=12)
            pred = np.asarray(r['depths'][depth]['pred'])
            self.assertAlmostEqual(rows[(f'Tree depth={depth} / R2', 42)]['pooled'], r2_score(self.y, pred), places=12)
        # Pooled AUC is one ranking over all 303 out-of-fold scores, not a fold average.
        for name, result in [('SVM linear C=1', c['linear']['1']), ('SVM RBF C=1', c['rbf']['1/scale'])]:
            row = rows[(name+' / AUC', None)]
            self.assertAlmostEqual(row['pooled'], rank_auc(self.binary, np.asarray(result['score'])), places=12)
            self.assertEqual(row['fold_mean'], result['mean']['auc'])
        # Closeness within 0.001 does not imply agreement at three decimal places.
        rounding_mismatches = []
        for (item, seed), row in rows.items():
            if seed in (None, 0):
                self.assertLessEqual(abs(row['pooled']-row['handout']), 0.001, item)
                if f"{row['pooled']:.3f}" != f"{row['handout']:.3f}":
                    rounding_mismatches.append(item)
        self.assertCountEqual(rounding_mismatches,
                              ['SVM linear C=1 / AUC', 'SVM RBF C=1 / AUC'])

    def test_commonmark_links_bom_and_answer_length(self):
        parser=MarkdownIt('commonmark').enable('table')
        for path in ROOT.rglob('*.md'):
            self.assertTrue(path.read_bytes().startswith(b'\xef\xbb\xbf'),str(path))
            text=path.read_text(encoding='utf-8-sig')
            tokens=parser.parse(text)
            for token in tokens:
                for child in token.children or []:
                    if child.type=='text':
                        self.assertNotIn('**',child.content, f'Unparsed bold in {path}')
                    if child.type in ['link_open','image']:
                        link=child.attrGet('href' if child.type=='link_open' else 'src')
                        parsed=urlsplit(link)
                        if not parsed.scheme and parsed.path:
                            self.assertTrue((path.parent/unquote(parsed.path)).exists(),f'{path}: {link}')
        answers=(ROOT/'analysis.md').read_text(encoding='utf-8-sig').split('\n## ')[1:]
        self.assertEqual(len(answers),3)
        for answer in answers:
            # The handout asks for 5-8 sentences per answer.
            self.assertTrue(5 <= answer.count('。') <= 8, answer[:20])


if __name__ == '__main__':
    unittest.main()
