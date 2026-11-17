"""Build all report tables from saved experiment records, never copied reference numbers."""

import numpy as np

from common import CLS_METRICS, FEATURES, REG_METRICS, ROOT, write_md


def f(value):
    return f'{value:.4f}' if isinstance(value, (float, np.floating)) else str(value)


def table(headers, rows):
    def row(values):
        return '| ' + ' | '.join(f(v).replace('|', '/') for v in values) + ' |'
    return '\n'.join([row(headers), row(['---']*len(headers))] + [row(r) for r in rows])


def scan_table(records, parameter, metrics):
    return table([parameter]+metrics, [[k]+[v['mean'][m] for m in metrics] for k, v in records.items()])


def render_report(s, tree_pipe):
    c, r, a = s['classification'], s['regression'], s['ablations']
    required_baseline = [x for x in s['baseline'] if x['model'] != 'cleveland/reg/Lasso (alpha=0.01)']
    lin, rbf = c['linear'][c['best_linear']], c['rbf'][c['best_rbf']]
    ridge, depth, post = r['ridge'][r['best_ridge']], r['depths'][r['best_depth']], r['pruned'][r['best_pruned']]
    lm, km, rm = lin['mean'], rbf['mean'], ridge['mean']
    sections = {}
    sections['baseline'] = table(['方法', '指标', '官方基线', '本实现', '差值'],
        [[x['model'].replace('cleveland/', ''), x['metric'], x['reference'], x['mine'], f"{x['difference']:+.8f}"]
         for x in s['baseline']])
    cls_rows = []
    for name, bp, op, base, selected in [
        ('SVM linear', 'C=1', 'C='+c['best_linear'], c['linear']['1'], lin),
        ('SVM RBF', 'C=1; gamma=scale', 'C/gamma='+c['best_rbf'], c['rbf']['1/scale'], rbf),
        ('多数类', '训练折多数类', '不调参', c['naive'], c['naive']),
    ]:
        cls_rows.append([name, bp, op]+[f"{base['mean'][m]:.4f} → {selected['mean'][m]:.4f}" for m in CLS_METRICS])
    sections['classification'] = table(['模型', '基线（固定超参）', '我的最优（扫描后）']+CLS_METRICS, cls_rows)
    reg_rows = []
    for name, bp, op, base, selected in [
        ('Ridge', 'alpha=1', 'alpha='+r['best_ridge'], r['ridge']['1'], ridge),
        ('Tree 预剪枝', 'depth=3', 'depth='+r['best_depth'], r['depths']['3'], depth),
        ('Tree 后剪枝', '完整树 alpha=0', '路径分位 q='+r['best_pruned'], r['pruned']['0'], post),
        ('训练均值', '训练折均值', '不调参', r['naive'], r['naive']),
    ]:
        reg_rows.append([name, bp, op]+[f"{base['mean'][m]:.4f} → {selected['mean'][m]:.4f}" for m in REG_METRICS])
    sections['regression'] = table(['模型', '基线（固定超参）', '我的最优（扫描后）']+REG_METRICS, reg_rows)
    sections['linear_scan'] = scan_table(c['linear'], 'C', CLS_METRICS+['train_auc'])
    sections['rbf_scan'] = scan_table(c['rbf'], 'C/gamma', CLS_METRICS+['train_auc'])
    class_rows = []
    for name, result in [('linear 最优',lin), ('RBF 最优',rbf), ('多数类',c['naive'])]:
        m = result['mean']
        for label, prefix in [('正例', ''), ('负例','negative_')]:
            class_rows.append([name, label, m['accuracy']]+[m[prefix+k] for k in ['precision','recall','f1','auc']])
    sections['per_class'] = table(['模型','类别','accuracy（共同）','precision','recall','F1','AUC'], class_rows)
    sections['clinical'] = table(['模型','sensitivity','specificity','AUC 折间 SD','F1 折间 SD'],
        [[name,v['mean']['sensitivity'],v['mean']['specificity'],v['sd']['auc'],v['sd']['f1']]
         for name,v in [('linear 最优',lin), ('RBF 最优',rbf)]])
    sections['depth_scan'] = scan_table(r['depths'], 'max_depth', REG_METRICS+
                                      ['train_r2','depth','leaves','leaf_samples_mean','leaf_samples_min','singleton_fraction'])
    sections['pruning'] = table(['路径分位 q','alpha 最小–最大','R²','MAE','RMSE','训练 R²','平均深度','平均叶数'],
        [[q,f"{min(z['ccp_alpha'] for z in v['folds']):.5f}–{max(z['ccp_alpha'] for z in v['folds']):.5f}"]+
         [v['mean'][m] for m in ['r2','mae','rmse','train_r2','depth','leaves']] for q,v in r['pruned'].items()])
    sections['ridge_scan'] = scan_table(r['ridge'], 'alpha', REG_METRICS+['train_r2'])
    coeff = np.asarray(ridge['fold_coefficients'])
    lasso_coeff = np.asarray(r['lasso']['0.1']['fold_coefficients'])
    lin_coeff = np.asarray(lin['fold_coefficients'])
    sections['coefficients'] = table(['特征','alpha=0 全表系数','最优 alpha 全表系数','岭折间 SD','Lasso(0.1) 非零折数/5','线性 SVM 平均绝对系数'],
        [[name,r['full_ols_coefficients'][i],r['full_coefficients'][i],float(coeff[:,i].std()),
          int((lasso_coeff[:,i] != 0).sum()),float(np.abs(lin_coeff[:,i]).mean())] for i,name in enumerate(FEATURES)])
    sections['lasso'] = table(['alpha','R²','MAE','RMSE','每折非零系数个数'],
        [[k]+[v['mean'][m] for m in REG_METRICS]+[str(np.count_nonzero(v['fold_coefficients'],axis=1).tolist())]
         for k,v in r['lasso'].items()])
    full = dict(linear_fixed=c['linear']['1'], rbf_fixed=c['rbf']['1/scale'], tree_fixed=r['depths']['3'],
                ridge_fixed=r['ridge']['1'], linear_selected=lin, rbf_selected=rbf, tree_selected=depth, ridge_selected=ridge)
    fixed_gamma = a['fixed_gamma']
    feature_rows = []
    for name, reduced in a['removed'].items():
        metric = 'auc' if name.startswith(('linear', 'rbf')) else 'r2'
        before, after = full[name]['mean'][metric], reduced['mean'][metric]
        label = 'rbf_fixed (gamma=scale)' if name == 'rbf_fixed' else name
        feature_rows.append([label, 'AUC' if metric == 'auc' else 'R²', before, after, after-before])
    before, after = (fixed_gamma[k]['mean']['auc'] for k in ('full', 'removed'))
    feature_rows.append([f"RBF C=1, gamma={fixed_gamma['gamma']:.6f}（固定数值）", 'AUC', before, after, after-before])
    sections['features'] = table(['模型/设置','主指标','完整 13 列','去除 ca、thal','差值（去除−完整）'], feature_rows)
    single_rows = [('完整 13 列', r['depths']['3'], r['ridge']['1'])]
    single_rows += [(f'只去除 {name}', v['tree'], v['ridge']) for name, v in a['removed_single'].items()]
    single_rows += [('去除 ca、thal', a['removed']['tree_fixed'], a['removed']['ridge_fixed'])]
    sections['features_single'] = table(['设置','深度 3 树 R²','树平均叶数','树单样本叶占比','岭 alpha=1 R²'],
        [[name, tr['mean']['r2'], tr['mean']['leaves'], tr['mean']['singleton_fraction'], rg['mean']['r2']]
         for name, tr, rg in single_rows])
    scale_rows = []
    for kernel in ['linear','rbf']:
        for key,v in a['raw'][kernel].items():
            scaled = c['linear'][key] if kernel=='linear' else c['rbf'][key+'/scale']
            scale_rows.append([kernel,key,scaled['mean']['auc'],v['mean']['auc'],
                               scaled['mean']['train_auc'],v['mean']['train_auc']])
    sections['scaling'] = table(['核','C','标准化验证 AUC','未标准化验证 AUC','标准化训练 AUC','未标准化训练 AUC'],scale_rows)
    sections['splits'] = table(['80/20 随机种子','分层 R²','分层 MAE','分层 RMSE','不分层 R²','不分层 MAE','不分层 RMSE'],
        [[v['seed']]+[v[k] for k in REG_METRICS]+[p[k] for k in REG_METRICS]
         for v,p in zip(a['random_splits'],a['plain_splits'])])
    split_r2 = np.array([v['r2'] for v in a['random_splits']])
    plain_r2 = np.array([v['r2'] for v in a['plain_splits']])
    sections['split_summary'] = table(['评估协议','最小 R²','最大 R²','R² 标准差（ddof=0）','平均 R²'],[
        ['10 次分层 80/20',float(split_r2.min()),float(split_r2.max()),float(split_r2.std()),float(split_r2.mean())],
        ['10 次不分层 80/20',float(plain_r2.min()),float(plain_r2.max()),float(plain_r2.std()),float(plain_r2.mean())],
        ['课程固定五折',min(z['r2'] for z in r['depths']['3']['folds']),max(z['r2'] for z in r['depths']['3']['folds']),
         r['depths']['3']['sd']['r2'],r['depths']['3']['mean']['r2']]])
    seed_depths = sorted({v['depth'] for v in a['tree_seeds']})
    by_seed = {}
    for v in a['tree_seeds']:
        by_seed.setdefault(v['seed'], {})[v['depth']] = v
    seed_best = {seed: max(seed_depths, key=lambda d: rows[d]['r2']) for seed, rows in by_seed.items()}
    sections['tree_seeds'] = table(['树种子']+[f'深度 {d} R²' for d in seed_depths]+[f'深度 {d} MAE' for d in seed_depths]+['R² 最高的深度'],
        [[seed]+[rows[d]['r2'] for d in seed_depths]+[rows[d]['mae'] for d in seed_depths]+[seed_best[seed]]
         for seed, rows in by_seed.items()])
    seed_r2 = {d: np.array([rows[d]['r2'] for rows in by_seed.values()]) for d in seed_depths}
    sections['handout'] = table(['对象 / 指标','树种子','讲义示例','拼全表口径','折均值口径','拼全表 − 讲义'],
        [[x['item'], '—' if x['tree_seed'] is None else x['tree_seed'], f"{x['handout']:.3f}", x['pooled'], x['fold_mean'],
          f"{x['pooled']-x['handout']:+.4f}"] for x in a['handout']])
    handout_match = [x for x in a['handout'] if x['tree_seed'] in (None, 0)]
    handout_gap = max(abs(x['pooled']-x['handout']) for x in handout_match)
    handout_rounded_matches = sum(f"{x['pooled']:.3f}" == f"{x['handout']:.3f}" for x in handout_match)
    handout_auc = [x for x in handout_match if x['item'].endswith('/ AUC')]
    handout_fold_gap = max(abs(x['fold_mean']-x['handout']) for x in a['handout'] if x['tree_seed'] in (None, 42))
    sections['capacity'] = scan_table(a['polynomial'],'二次特征岭 alpha',REG_METRICS+['train_r2'])
    sections['transfer'] = table(['模型','阈值（预测值 > t）','连续分数 AUC','accuracy','F1','sensitivity','specificity'],
        [[name,t]+[v[m] for m in ['auc','accuracy','f1','sensitivity','specificity']]
         for name,values in a['transfer'].items() for t,v in values.items()]+
        [[name,'SVM 默认 0']+[v['mean'][m] for m in ['auc','accuracy','f1','sensitivity','specificity']]
         for name,v in [('linear 最优',lin),('RBF 最优',rbf)]])
    ranked = {f'Tree depth={k}':v for k,v in r['depths'].items()}
    ranked.update({f'Ridge alpha={k}':v for k,v in r['ridge'].items()})
    ranked.update({f'Post q={k}':v for k,v in r['pruned'].items()})
    by_r2 = sorted(ranked,key=lambda k:-ranked[k]['mean']['r2'])
    by_mae = sorted(ranked,key=lambda k:ranked[k]['mean']['mae'])
    sections['rankings'] = table(['排序','按 R² 递减','R²','按 MAE 递增','MAE'],
        [[i+1,k,ranked[k]['mean']['r2'],by_mae[i],ranked[by_mae[i]]['mean']['mae']] for i,k in enumerate(by_r2)])
    sections['errors'] = table(['树深','R²','MAE','误差 > 1 的人数','平方误差占比','绝对误差占比','1−R² 中误差 > 1 的部分','1−R² 中其余部分','最坏行号（0 起）','最大误差'],
        [[k,r['depths'][k]['mean']['r2'],r['depths'][k]['mean']['mae']]+
         [r['depths'][k]['large_errors'][m] for m in ['count','squared_share','absolute_share','large_part','small_part','worst_row','max_error']]
         for k in ['3','4','5','None']])
    units = ['岁','0/1','1–4 类别','mm Hg','mg/dl','0/1','0–2 类别','bpm','0/1','ST 压低幅度','1–3 类别','支数','3/6/7 类别']
    sections['data'] = table(['特征','单位/编码','观测最小值','观测最大值','缺失单元格'],
        [[name,unit]+s['data']['ranges'][name]+[s['data']['missing'][name]] for name,unit in zip(FEATURES,units)])
    sections['folds'] = table(['折（0 起）','测试样本','正例数','正例比例'],
        [[x['fold'],x['n'],x['positives'],x['positives']/x['n']] for x in s['data']['folds']])
    top = s['data']['correlations'][:5]
    sections['correlation_pairs'] = table(['特征 1','特征 2','Pearson r'],[[x['a'],x['b'],x['r']] for x in top])
    tree = tree_pipe.named_steps['model'].tree_
    nodes = [(0, '根节点'),(int(tree.children_left[0]),'根节点左支'),(int(tree.children_right[0]),'根节点右支')]
    sections['tree_nodes'] = table(['位置','分裂条件（左支）','节点人数','节点平均等级'],
        [[label, f'{FEATURES[tree.feature[i]]} <= {tree.threshold[i]:.4f}' if tree.feature[i]>=0 else '叶节点',
          int(tree.n_node_samples[i]),float(tree.value[i].ravel()[0])] for i,label in nodes if i>=0])
    sections['fold_metrics'] = table(['模型','折','样本量','主指标','MAE 或 F1'],
        [[name,z['fold'],z['n_test'],z[m],z[secondary]]
         for name,v,m,secondary in [('SVM linear',lin,'auc','f1'),('SVM RBF',rbf,'auc','f1'),
                                     ('Ridge',ridge,'r2','mae'),('Tree pre',depth,'r2','mae'),('Tree post',post,'r2','mae')]
         for z in v['folds']])
    for key,text in sections.items():
        write_md(ROOT/f'results/{key}.md',text)
    write_md(ROOT/'results/tables.md', '# 全部实验表\n\n'+'\n\n'.join('## '+key+'\n\n'+text for key,text in sections.items()))

    def t(name):
        return sections[name]

    d3, d4, unlimited = r['depths']['3'],r['depths']['4'],r['depths']['None']
    huge = c['rbf']['1/10']['mean']
    poly = a['polynomial'][a['best_polynomial']]['mean']
    transferred = a['transfer']['ridge']
    lin_span = max(v['mean']['auc'] for v in c['linear'].values())-min(v['mean']['auc'] for v in c['linear'].values())
    rbf_span = max(v['mean']['auc'] for k,v in c['rbf'].items() if k.endswith('/scale'))-min(v['mean']['auc'] for k,v in c['rbf'].items() if k.endswith('/scale'))
    c_keys = list(c['linear'])
    endpoints = [c['linear'][k] for k in (c_keys[0], c_keys[-1])]
    weight_norms = [np.linalg.norm(v['fold_coefficients'], axis=1).mean() for v in endpoints]
    changed_labels = np.count_nonzero(np.asarray(endpoints[0]['pred']) != endpoints[1]['pred'])
    scaled_rbf_c = max(c_keys, key=lambda k: c['rbf'][k+'/scale']['mean']['auc'])
    raw_rbf = a['raw']['rbf']
    raw_rbf_edge = ('后者落在网格上边界，未标准化 RBF 的验证 AUC 随 C 单调上升，需要比标准化时大得多的 C'
                    if a['raw_best']['rbf'] == c_keys[-1] else '后者位于网格内部')
    fold_rates = [x['positives']/x['n'] for x in s['data']['folds']]
    ridge_flat = [r['ridge'][k]['mean']['r2'] for k in r['ridge'] if float(k) <= 100]
    root_gap = float(tree.value[tree.children_right[0]].ravel()[0]-tree.value[tree.children_left[0]].ravel()[0])
    d3_wins = sum(1 for d in seed_best.values() if d == 3)
    seed_exceptions = '；'.join(f"种子 {seed} 下深度 {d} 最高（{by_seed[seed][d]['r2']:.4f}，深度 3 为 {by_seed[seed][3]['r2']:.4f}）"
                               for seed, d in seed_best.items() if d != 3)
    le3, le4 = d3['large_errors'], d4['large_errors']
    lin_fold_wins = sum(x['auc'] > z['auc'] for x, z in zip(lin['folds'], rbf['folds']))
    single = a['removed_single']
    tree_removed = a['removed']['tree_fixed']['mean']
    d5_r2 = r['depths']['5']['mean']['r2']
    pre_fold, post_fold = max(zip(depth['folds'], post['folds']), key=lambda pair: pair[1]['r2'] - pair[0]['r2'])
    lasso_nonzero = (lasso_coeff != 0).sum(axis=0)
    lasso_unstable = '、'.join(f'`{FEATURES[i]}`' for i in range(len(FEATURES)) if 0 < lasso_nonzero[i] < 5)
    tree_transfer_auc = a['transfer']['tree']['0.5']['auc']
    discussions = [
        f"线性核在 C={c['best_linear']} 时的 AUC 为 {lm['auc']:.4f}、F1 为 {lm['f1']:.4f}，RBF 在 C/gamma={c['best_rbf']} 时分别为 {km['auc']:.4f} 和 {km['f1']:.4f}，按五折平均 AUC 我选线性核。"
        f"两者 AUC 只差 {lm['auc']-km['auc']:.4f}，线性核只在 5 折中的 {lin_fold_wins} 折 AUC 更高，RBF 的平均 F1 还略高一点，两者表现接近，线性核已经能给出与 RBF 接近的排序。"
        f"RBF 在 C=1、gamma=10 时训练 AUC 为 {huge['train_auc']:.4f}、验证 AUC 为 {huge['auc']:.4f}，两者相差 {huge['train_auc']-huge['auc']:.4f}。"
        r"这是因为 $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$ 在较大 $\gamma$ 下仅保留极近点间的相似性，局部支持难以覆盖新样本。"
        f"该设置下硬标签 AUC 只有 {huge['hard_auc']:.4f}，默认阈值把所有样本判成了同一类。"
        f"从默认 RBF 调到扫描最优，AUC 提高 {km['auc']-c['rbf']['1/scale']['mean']['auc']:.4f}；把默认线性核直接换成默认 RBF 则变化 {c['rbf']['1/scale']['mean']['auc']-c['linear']['1']['mean']['auc']:+.4f}，此次调参比换成更复杂的核有效。"
        "这些比较都在同一固定五折上完成，没有独立测试集，数值略偏乐观。",
        f"两条任务线在本次实验中大体一致：线性 SVM 的 AUC {lm['auc']:.4f} 略高于 RBF 的 {km['auc']:.4f}，岭回归的 R² {rm['r2']:.4f} 也高于最优预剪枝树的 {depth['mean']['r2']:.4f}。"
        f"二次特征将岭回归验证 R² 降到 {poly['r2']:.4f}，而该模型训练 R² 为 {poly['train_r2']:.4f}，增加容量没有带来收益。"
        f"这说明在 {s['data']['n']} 例的小样本上，主要的预测信息可以由简单的加性关系捕捉。"
        f"去掉 ca、thal 后，固定数值 gamma 的 RBF 分类 AUC 从 {fixed_gamma['full']['mean']['auc']:.4f} 降到 {fixed_gamma['removed']['mean']['auc']:.4f}；回归这边，岭回归的 R² 也从 {r['ridge']['1']['mean']['r2']:.4f} 降到 {a['removed']['ridge_fixed']['mean']['r2']:.4f}，但深度 3 的树从 {d3['mean']['r2']:.4f} 升到 {a['removed']['tree_fixed']['mean']['r2']:.4f}。"
        "同样是删去两项检查，分类器和岭回归的表现都下降，两种回归模型的变化方向不同，单靠任务类型解释不了这个差别。"
        "accuracy 与 R² 衡量的对象不同，数值大小不能用来比较两个任务的难度。"
        f"若改为五分类，四级只有 {s['data']['labels']['4']} 例，而且损失不再区分错一级和错三级；回归保留了等级距离。",
        f"最优岭回归的折外预测作为连续分数时 AUC 为 {transferred['0.5']['auc']:.4f}，接近线性 SVM 的 {lm['auc']:.4f}，也高于 RBF 的 {km['auc']:.4f}。"
        f"若以 0.5 为阈值，岭回归 accuracy/F1 只有 {transferred['0.5']['accuracy']:.4f}/{transferred['0.5']['f1']:.4f}，而线性 SVM 为 {lm['accuracy']:.4f}/{lm['f1']:.4f}，所以固定该阈值时回归模型的离散决策较差。"
        f"阈值升到 1.0 后，岭回归 accuracy/F1 变为 {transferred['1.0']['accuracy']:.4f}/{transferred['1.0']['f1']:.4f}，结论与 0.5 时不同，而连续 AUC 不变。"
        f"阈值从 0.3 升至 1.0 时，召回率由 {transferred['0.3']['sensitivity']:.4f} 降到 {transferred['1.0']['sensitivity']:.4f}，特异性由 {transferred['0.3']['specificity']:.4f} 升到 {transferred['1.0']['specificity']:.4f}，阈值越高漏诊越多、多余的检查越少。"
        "所以按排序能力回归不逊于分类器，按固定阈值的表现则取决于阈值选在哪里。"
        "回归训练时没有用二值标签，但目标 num 本身包含了是否大于零的信息。"
        "它的局限是输出没有概率含义，合适的阈值要另外找，这里的阈值是在同一批折外预测上试出来的。",
    ]
    analysis = '# Assignment 4：三题讨论\n\n数字来自 `results/summary.json`。\n\n'+'\n\n'.join(
        f'## {i+1}. {name}\n\n{text}' for i,(name,text) in enumerate(zip(
            ['线性核与 RBF 核，哪个更好？','两条任务线的结论是否一致？','回归模型能否用作分类器？'],discussions)))
    write_md(ROOT/'analysis.md',analysis)

    report = rf'''# 医学数据的分类与回归：同一张表上的两种提问

BME1322 · Assignment 4 · 实验日期：2026-11-11；2026-11-15 补充 C=100、不分层划分、树种子和讲义口径四项对照；2026-11-17 补充单列消融、固定核宽度对照和 1−R² 的误差分解

## 1. 主要结果

在课程规定的固定五折上，线性 SVM 的扫描最优 AUC 为 {lm['auc']:.4f}，RBF 为 {km['auc']:.4f}；岭回归的最优 R² 为 {rm['r2']:.4f}，预剪枝回归树为 {depth['mean']['r2']:.4f}。岭回归比回归树好得多；两种核的 AUC 只差 {lm['auc']-km['auc']:.4f}，我按五折平均 AUC 选线性核，两者表现接近。去掉 `ca`、`thal` 两列后，SVM 和岭回归变差，深度 3 的回归树变好，同一组特征对不同模型的作用方向不一样。

这里的“最优”指给定网格、同一五折上的验证均值最优。课程要求使用固定划分，所以没有另设测试集；在同一五折上选参数和比较模型会带来选择偏差，差距很小的两个模型我视为持平。

分类主指标是连续分数 AUC，回归主指标是 R²，同分时取扫描顺序中的第一个参数。回归直接预测 0–4 等级，不截断也不取整，与基线脚本一致；这相当于假设相邻等级等距。

## 2. 数据与流程

使用课程提供的 Cleveland 子集，共 {s['data']['n']} 人、13 个特征，0–4 级分别为 {'、'.join(str(s['data']['labels'][str(i)]) for i in range(5))} 例，正例 139 人，占 {139/303:.4f}。分类目标为 $y_A=\mathbb{{1}}(\mathrm{{num}}\gt 0)$，回归目标为 $y_B=\mathrm{{num}}$。`num` 是造影分级，`ca` 是显影血管支数，两者是不同的量；`thal` 是灌注检查结果。[1,2]

按课程设定，分类对应是否进一步检查的二值决策，需要权衡漏诊与额外检查的代价；回归则保留 0–4 的等级信息，评价时看预测等级离真实等级有多远。13 个特征里包含 `ca`、`thal` 这类额外检查的结果，第 6.1 节单独考察去掉它们的影响。[1,2]

若改成普通五分类，四级仅有 {s['data']['labels']['4']} 例，稀有类别难以稳定训练和评估；普通多分类损失也不区分“相邻等级判错”与“跨多个等级判错”。回归把等级差当作数值距离，保留了顺序信息。

{t('data')}

缺失仅见于 `ca` 的 4 个单元格和 `thal` 的 2 个单元格。为与课程基线一致，保留原始数值编码，这些列用训练折中位数填补，SVM 和岭回归随后标准化，树不标准化。`cp`、`thal` 等类别型特征因此被当作数值处理。所有需要拟合的预处理都放在 `Pipeline` 内，只在训练折上拟合。

![标签分布和最大心率关系](figures/data.png)

我从这组数据中读出的是：零级占多数，四级仅 13 人，这些重症样本一旦预测偏差大，对平方损失的影响很大。各等级的最大心率分布重叠很多，单靠这一个特征分不开等级。

{t('folds')}

我从这张表里读出的是：各折正例比例在 {min(fold_rates):.4f}–{max(fold_rates):.4f} 之间，与全表的 {139/303:.4f} 接近，各折的类别构成基本相同。五个测试折合起来覆盖全部 303 行且无重复。随机种子统一为 42，只有随机划分消融和第 6.5 节的树种子对照使用 0–9。分类 AUC 用 `decision_function` 的连续分数逐折计算再平均。混淆矩阵汇总五折的预测，由它算出的比率与五折均值略有差异。

与参考脚本一致，accuracy、precision、recall、F1、AUC、R²、MAE 均为折均值；RMSE 使用 $\sqrt{{\frac15\sum_k\mathrm{{MSE}}_k}}$，即先平均各折 MSE 再开方。完整逐折预测、系数及指标在 [`results/summary.json`](results/summary.json)，逐折核心指标见 [`results/fold_metrics.md`](results/fold_metrics.md)。

## 3. 复现核对

`common.py` 自己实现了按折训练与评估。`main.py` 把固定参数的结果保存为 `results/mine.json`，再调用官方 `baselines.py --verify` 比对。四个必做模型共 {len(required_baseline)} 项差值均不超过 0.01，最大绝对差值为 {max(abs(x['difference']) for x in required_baseline):.8f}，在官方 JSON 六位小数的舍入范围内。

第 5.3 节的 Lasso 对照（alpha=0.01）也纳入核对，合计 {len(s['baseline'])} 项指标全部在容差内，最大绝对差值为 {max(abs(x['difference']) for x in s['baseline']):.8f}。Lasso 我用了 `tol=1e-8, max_iter=20000`，官方脚本用默认求解设置，所以它的差值比其他模型略大。

{t('baseline')}

我从这张表里读出的是：固定超参数下我的流程与课程脚本一致，后面的变化可以归因于扫描或消融。讲义正文的示例数字与脚本输出不同，例如线性核 AUC 讲义写约 0.905，脚本和我的实现都是 {c['linear']['1']['mean']['auc']:.4f}。第 6.5 节检验了一种解释：把五折预测拼成全表后只算一次指标，树种子取 0；这样 {handout_rounded_matches} 个回归示例按三位小数吻合，两项分类 AUC 接近讲义值。按讲义第 2.4 节，对齐以脚本输出为准，本报告用脚本的折均值口径。

## 4. 分类实验

### 4.1 分类总表

下表每个指标单元格均为“基线 → 扫描最优”，超参数分别列明。

{t('classification')}

我从这张表里读出的是：RBF 调参有改善，但按 AUC 仍略低于线性核；多数类参考的 AUC 是 0.5。最优线性与 RBF 的 AUC 折间标准差分别为 {lin['sd']['auc']:.4f}、{rbf['sd']['auc']:.4f}，远大于两者的均值差 {lm['auc']-km['auc']:.4f}。

### 4.2 扫描与过拟合

线性核扫描 {len(c_keys)} 个 C（{'、'.join(c_keys)}），RBF 扫描同样的 C 与 {len(c['rbf'])//len(c_keys)} 个 gamma，包括 `scale`，共 {len(c['rbf'])} 组。

{t('linear_scan')}

我在线性核的 {len(c_keys)} 个 C 中选 {c['best_linear']}，它的验证 AUC 最高（{lm['auc']:.4f}）。从 C={c_keys[0]} 到 {c_keys[-1]}，标准化特征上的权重范数（五折平均）从 {weight_norms[0]:.4f} 变到 {weight_norms[1]:.4f}，{s['data']['n']} 个折外预测中有 {changed_labels} 个改变了类别。C 改变了决策边界，但验证 AUC 在这个网格内的极差只有 {lin_span:.4f}。

{t('rbf_scan')}

RBF 网格里，我选 C/gamma={c['best_rbf']}：验证 AUC 最高（{km['auc']:.4f}），比训练 AUC {km['train_auc']:.4f} 低 {km['train_auc']-km['auc']:.4f}。固定 C=1，把 gamma 提高到 1 和 10，训练 AUC 都到了 1.0000，验证 AUC 分别降到 {c['rbf']['1/1']['mean']['auc']:.4f} 和 {huge['auc']:.4f}，与课件第 15 页描述的过拟合一致。[3]

![RBF 验证与训练 AUC 网格](figures/rbf_grid.png)

RBF 对 C 更敏感。固定 `gamma=scale` 后，验证 AUC 的极差为 {rbf_span:.4f}；C 从 10 增到 100，训练 AUC 从 {c['rbf']['10/scale']['mean']['train_auc']:.4f} 升至 {c['rbf']['100/scale']['mean']['train_auc']:.4f}，验证 AUC 从 {c['rbf']['10/scale']['mean']['auc']:.4f} 降至 {c['rbf']['100/scale']['mean']['auc']:.4f}。[4]

SVM 原始目标包含 $\frac12\lVert w\rVert^2+C\sum_i\xi_i$。增大 $C$ 会提高松弛损失的代价，并放宽对偶约束 $0\leq\alpha_i\leq C$ 的上界，让个别样本对边界产生更强影响；C 越小，对越界样本越宽容。讲义第 8 页“C 越小，越不能容忍样本越界”与这个方向相反，我按目标函数的方向解释扫描结果。线性核的 C 从 0.01 增到 100，验证 AUC 没有提高，为个别样本让步更多并没有换来更好的泛化。[1,3,4]

RBF 的 $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$ 随 gamma 增大变得更局部：训练点能被很好地区分，但新点与所有训练点的相似度都很小。C=1、gamma=10 时硬标签 AUC 为 {huge['hard_auc']:.4f}，默认阈值下所有样本被判为同一类。

### 4.3 逐类指标与医学含义

{t('per_class')}

我从这张表里读出的是：两个最优 SVM 的负类召回率（{lm['negative_recall']:.4f}、{km['negative_recall']:.4f}）都高于正类召回率（{lm['recall']:.4f}、{km['recall']:.4f}），默认阈值下漏掉病人比误报健康人更常见。二分类的 accuracy 对两类相同，所以两行列出同一个值；负类 AUC 用反号分数计算，与正类相同。

{t('clinical')}

我从这张表里读出的是：两核敏感性相同，特异性只差 {abs(km['specificity']-lm['specificity']):.4f}；F1 的折间标准差（{lin['sd']['f1']:.4f}、{rbf['sd']['f1']:.4f}）是 AUC（{lin['sd']['auc']:.4f}、{rbf['sd']['auc']:.4f}）的两倍多，依赖阈值的指标在各折之间波动更大。

![两个最优 SVM 的折外混淆矩阵](figures/confusion.png)

图中以真实类别为行、预测类别为列，类别顺序均为 0、1。线性核的真阴性、假阳性、假阴性、真阳性分别为 {lin['confusion'][0][0]}、{lin['confusion'][0][1]}、{lin['confusion'][1][0]}、{lin['confusion'][1][1]} 例，RBF 分别为 {rbf['confusion'][0][0]}、{rbf['confusion'][0][1]}、{rbf['confusion'][1][0]}、{rbf['confusion'][1][1]} 例。敏感性是正类召回率 $TP/(TP+FN)$，特异性是负类召回率 $TN/(TN+FP)$，精确率则是预测阳性中的真阳性比例 $TP/(TP+FP)$。

默认 C=1 时，线性核硬标签/连续分数 AUC 为 {c['linear']['1']['mean']['hard_auc']:.4f}/{c['linear']['1']['mean']['auc']:.4f}，RBF 为 {c['rbf']['1/scale']['mean']['hard_auc']:.4f}/{c['rbf']['1/scale']['mean']['auc']:.4f}。硬标签口径下两核的排序反了过来；硬标签 AUC 等于该阈值下敏感性与特异性的平均，丢掉了阈值以外的排序信息。

## 5. 回归实验

### 5.1 回归总表与均值基线

{t('regression')}

我从这张表里读出的是：岭回归优于这两种树的复杂度控制，最优岭相对训练均值基线的 R² 提高 {rm['r2']-r['naive']['mean']['r2']:.4f}，MAE 减少 {r['naive']['mean']['mae']-rm['mae']:.4f}。深度 3 在深度网格里已是最优，所以预剪枝一行的基线与最优相同。

训练均值模型的测试 R² 为 {r['naive']['mean']['r2']:.4f}，略低于零。 $R^2=1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y_{{test}})^2$ 的分母以测试折均值为中心，训练折均值与它有出入，常数预测的误差平方和就比分母大一点。讲义和官方脚本的参考行写的是零；我按折训练 `DummyRegressor` 得到实际值。

### 5.2 预剪枝与后剪枝

{t('depth_scan')}

我从这张表里读出的是：验证 R² 在深度 {r['best_depth']} 最高，之后下降；训练 R² 随深度一直升到 {unlimited['mean']['train_r2']:.4f}。表中深度、叶数和叶内样本量均为五折训练树的平均，`singleton_fraction` 是单样本叶占叶节点总数的比例。树在每个深度的验证 R² 都低于岭回归的 {rm['r2']:.4f}，深度超过 4 以后差得更多。原因在叶内样本数：深度 3 时每个叶平均有 {d3['mean']['leaf_samples_mean']:.2f} 个训练样本，不限深度时只有 {unlimited['mean']['leaf_samples_mean']:.2f} 个，{unlimited['mean']['singleton_fraction']:.0%} 的叶只有 1 个样本。回归树用叶内均值作预测，叶里只有两三个病例时，这个均值基本是在记个别病例的标签，换到测试折就不准，验证 R² 降到 {unlimited['mean']['r2']:.4f}。

{t('pruning')}

后剪枝 q={r['best_pruned']} 时，平均叶数从完整树的 {unlimited['mean']['leaves']:.1f} 降到 {post['mean']['leaves']:.1f}，验证 R² 从 {unlimited['mean']['r2']:.4f} 升到 {post['mean']['r2']:.4f}。预剪枝在树生长时限制深度，后剪枝则先长出完整树，再自下而上裁去子树。

剪枝候选来自 `cost_complexity_pruning_path`，每折只用自己的训练行和标签生成路径。预先给定路径位置 $q$，用 `round(q*(路径长度−1))` 取该折的 `ccp_alpha`；上表给出五折实际 alpha 的范围，同一个 q 在各折对应的 alpha 数值不同。如果先用全表标签生成路径，候选本身就用到了测试标签。

![树的预剪枝与后剪枝扫描](figures/tree_scan.png)

按五折平均 R²，我选深度 {r['best_depth']} 的预剪枝树（{depth['mean']['r2']:.4f}）。但在折 {pre_fold['fold']}（编号从 0 起）上，后剪枝的 R² 是 {post_fold['r2']:.4f}，高于预剪枝的 {pre_fold['r2']:.4f}。课件第 20 页提出，限制深度可能错过后续分裂的增益。本次比较给出的是整棵树的表现；要判断哪一处分裂剪早了，还要在同一批验证样本上比较保留和截断该子树时的误差。[3]

![后剪枝树的全表描述性拟合](figures/pruned_tree.png)

{t('tree_nodes')}

我从这张表里读出的是：前两层只用到 `thal`、`ca`、`oldpeak` 三个特征，根节点两侧的平均等级相差 {root_gap:.4f}。图是用选定的 q 在全表上重新拟合的，实际 alpha={tree_pipe.named_steps['model'].ccp_alpha:.6f}，只用来看结构，性能数值都来自折外预测。分裂条件的左支表示该特征不高于阈值，`value` 是节点内的平均 num。

前两层里，根节点 `thal <= 4.5` 将正常灌注编码 3 与异常编码 6/7 分开，两侧平均等级分别为 {float(tree.value[tree.children_left[0]].ravel()[0]):.4f} 与 {float(tree.value[tree.children_right[0]].ravel()[0]):.4f}。正常灌注分支随后以 `ca <= 0.5` 区分 0 与至少 1 条显影血管；异常灌注分支以 `oldpeak <= 0.7` 区分较低与较高的运动后 ST 压低。树在根部就用到了额外检查的结果。

### 5.3 岭回归、系数与稀疏性

{t('ridge_scan')}

alpha 从 0 到 100 时，验证 R² 只在 {min(ridge_flat):.4f}–{max(ridge_flat):.4f} 之间变化，到 1000 才降到 {r['ridge']['1000']['mean']['r2']:.4f}。我选的 alpha={r['best_ridge']} 比不加惩罚只提高 {rm['r2']-r['ridge']['0']['mean']['r2']:.4f}，在这 13 个特征上收益很小。

{t('coefficients')}

在标准化后的特征中，岭回归全表系数绝对值最大的是 `{FEATURES[int(np.argmax(np.abs(r['full_coefficients'])))]}`；表中“岭折间 SD”来自五次训练。控制其他特征后，`oldpeak` 的正系数和 `thalach` 的负系数表示，ST 压低越大、运动心率越低，预测等级越高。

`thal` 的正系数表示，按这里的数值编码，较大的编码对应较高的预测等级。6 和 7 分别指固定缺损和可逆缺损，两者的编码顺序不能当作临床严重程度排序。线性 SVM 的权重也集中在 `thal`、`ca`、`cp` 等列，两条任务线用到了相近的特征。

课件将正则强度记为 $\lambda$，代码使用 `alpha`。对 Ridge 的平方误差和目标二者可直接对应；scikit-learn 的 Lasso 则在平方损失前带有 $1/(2n)$，因此同一个 alpha 数值在两种模型里的惩罚强度不同。

![岭回归扫描和系数](figures/ridge.png)

为检验课件第 27–28 页关于系数的论断，另做 Lasso 对照。[3]

{t('lasso')}

我从这张表里读出的是：在这组 alpha 上，岭回归没有产生精确为零的系数，Lasso 则会。课件说“岭系数永不为零”，更准确的说法是 $L_2$ 惩罚通常不会主动产生稀疏解，而 $L_1$ 的非光滑几何可以导致精确零。Lasso alpha=1 时五折全部系数为零，R² 为 {r['lasso']['1']['mean']['r2']:.4f}，与训练均值模型相同。

{t('correlation_pairs')}

我从这张表里读出的是：最强的一组 Pearson 相关为 {top[0]['a']} 与 {top[0]['b']}，r={top[0]['r']:.4f}，属于中等相关，没有几乎重复的特征。课件说岭回归适合特征高度相关的情形，这份数据用不上这个优势，与 alpha 扫描几乎是平的相符。Lasso 在 alpha=0.1 时各折选中的特征略有不同，只在部分折里非零的是 {lasso_unstable}，它的岭系数本来就小；课件说的“相关特征中随机留下一个”在这份相关性不强的数据上没有出现。

![特征相关矩阵](figures/correlations.png)

### 5.4 指标逆序与大误差

{t('errors')}

我从这张表里读出的是：深度 3 与 4 给出一处逆序：R² 分别为 {d3['mean']['r2']:.4f}/{d4['mean']['r2']:.4f}，MAE 为 {d3['mean']['mae']:.4f}/{d4['mean']['mae']:.4f}。深度 3 的平方误差更小，深度 4 的平均绝对误差更小。对深度 3，误差大于 1 的 {d3['large_errors']['count']} 个病例贡献了 {d3['large_errors']['squared_share']:.2%} 的平方误差，在绝对误差里只占 {d3['large_errors']['absolute_share']:.2%}，R² 主要由这部分病例决定。但逆序并不来自这部分：按逐折口径把 $1-R^2$ 拆成两块，从深度 3 到 4，误差大于 1 的病例那一块从 {le3['large_part']:.4f} 降到 {le4['large_part']:.4f}，其余病例那一块从 {le3['small_part']:.4f} 升到 {le4['small_part']:.4f}。两组病例按各自模型的误差划分。后一项增加的 {le4['small_part']-le3['small_part']:.4f} 超过前一项减少的 {le3['large_part']-le4['large_part']:.4f}，所以 R² 更低，而 MAE 仍是深度 4 更小。讲义举的例子是深度 3 和 5；在种子 42 和折均值口径下这两个深度没有逆序，第 6.5 节用拼全表、树种子 0 的口径复现了讲义这组数字。

我以 R² 为主指标，理由是把 4 级病人估成 0 级比估错一级严重得多，平方误差对这种大偏差罚得更重。只看深度网格，按 MAE 最优的树变为深度 {min(r['depths'], key=lambda k:r['depths'][k]['mean']['mae'])}；在主实验的岭回归与回归树候选里，按 R² 最优为 {by_r2[0]}，按 MAE 最优为 {by_mae[0]}。指标逆序改变了树之间的排序，没有改变这组候选中的最优模型。完整两套排序见 [`results/rankings.md`](results/rankings.md)。第 5.3 节的 Lasso 对照不在这套排序里，它在 alpha=0.01 时 R² 为 {r['lasso']['0.01']['mean']['r2']:.4f}、MAE 为 {r['lasso']['0.01']['mean']['mae']:.4f}，比最优岭回归的 R² 高 {round(r['lasso']['0.01']['mean']['r2'],4)-round(ranked[by_r2[0]]['mean']['r2'],4):.4f}、MAE 低 {round(ranked[by_mae[0]]['mean']['mae'],4)-round(r['lasso']['0.01']['mean']['mae'],4):.4f}，差距很小，我视为持平。

## 6. 四项消融与对照

### 6.1 去除检查后才能获得的特征

{t('features')}

删去 `ca`、`thal` 后，默认 RBF 的 AUC 从 {c['rbf']['1/scale']['mean']['auc']:.4f} 降到 {a['removed']['rbf_fixed']['mean']['auc']:.4f}。这一行保持的是 `gamma=scale` 规则：每个训练折的各列经标准化后方差都为 1，有效 gamma 从 1/13 变成 1/11，核宽度也随之改变。把 C 固定为 1、gamma 固定为完整特征时的 1/13 后，AUC 从 {fixed_gamma['full']['mean']['auc']:.4f} 降到 {fixed_gamma['removed']['mean']['auc']:.4f}。可见即使核宽度不变，删去这两列仍会降低分类的排序表现。

同样删去两列，固定岭回归的 R² 从 {r['ridge']['1']['mean']['r2']:.4f} 降到 {a['removed']['ridge_fixed']['mean']['r2']:.4f}，深度 3 的树则从 {d3['mean']['r2']:.4f} 升到 {a['removed']['tree_fixed']['mean']['r2']:.4f}。

为了看是哪一列在起作用，我对深度 3 的树和 alpha=1 的岭回归补做了单列消融，折和超参数都不变。

{t('features_single')}

我从这张表里读出的是：岭回归每去掉一列都变差。树对两列的反应方向相反：只去掉 `ca`，R² 降到 {single['ca']['tree']['mean']['r2']:.4f}；只去掉 `thal`，R² 升到 {single['thal']['tree']['mean']['r2']:.4f}，比两列都去掉时还高。在这四组对照里，删去 `thal` 会提高树的 R²，删去 `ca` 会降低树的 R²。我原先猜测是这两列让叶子变小、树过拟合，表里的数字不支持：四种设置的平均叶数都是 {d3['mean']['leaves']:.0f}，去掉两列后单样本叶的占比从 {d3['mean']['singleton_fraction']:.1%} 升到 {tree_removed['singleton_fraction']:.1%}，R² 仍然更高。`thal` 为什么拖累深度 3 的树，我没有逐节点验证，一个待查的可能是它在浅层占掉了分裂位置。

预测任务该不该用这两列，要看模型用在什么时候。`ca` 来自造影，如果模型的用途是决定要不要做造影，就不该用它；`thal` 来自核素灌注检查，做过这项检查的病人才有。全特征成绩适合与课程基线比较，去掉两列后的成绩更接近造影前初筛的情形。

### 6.2 标准化与 C 漂移

{t('scaling')}

我从这张表里读出的是：线性核的最优 C 从标准化时的 {c['best_linear']} 漂移到未标准化时的 {a['raw_best']['linear']}；RBF 在采用 `gamma=scale` 规则的 C 扫描中，标准化最优 C 为 {scaled_rbf_c}，未标准化最优为 {a['raw_best']['rbf']}，{raw_rbf_edge}。RBF 未标准化的最高 AUC 为 {raw_rbf[a['raw_best']['rbf']]['mean']['auc']:.4f}，仍低于标准化后的 {c['rbf'][scaled_rbf_c+'/scale']['mean']['auc']:.4f}。

![标准化对 C 扫描的影响](figures/scaling.png)

SVM 的内积、欧氏距离与权重惩罚都受各列量纲影响；`gamma=scale` 只调整一个全局尺度，代替不了逐特征标准化。决策树按单列阈值分裂，单调的尺度变换不改变样本排序和可选分割，所以树不需要标准化。

### 6.3 单次划分的不稳定性

采用同一深度 3、同一树种子 42，仅改变 80/20 划分种子 0–9。讲义没有规定是否分层，这里两种都做：一组按二值标签分层，一组完全随机。各次测试集均为 61 人，指标是该次测试集值。

{t('splits')}

完全随机划分时，仅把种子从 {a['plain_splits'][int(plain_r2.argmax())]['seed']} 换成 {a['plain_splits'][int(plain_r2.argmin())]['seed']}，测试 R² 就从 {plain_r2.max():.4f} 降到 {plain_r2.min():.4f}。

{t('split_summary')}

汇总 10 次划分，分层时 R² 就在 {split_r2.min():.4f}–{split_r2.max():.4f} 之间变化，标准差为 {split_r2.std():.4f}；不分层时范围扩大到 {plain_r2.min():.4f}–{plain_r2.max():.4f}，标准差为 {plain_r2.std():.4f}，最差的一次还不如常数预测。固定五折均值为 {d3['mean']['r2']:.4f}，其五个单折也在 {min(z['r2'] for z in d3['folds']):.4f}–{max(z['r2'] for z in d3['folds']):.4f} 之间。分层只控制了有无病变的比例，没有控制 0–4 各等级的构成，所以波动减小了但没有消除。单次 80/20 划分的结果波动这么大，不足以给模型排名。

### 6.4 二次特征与容量

`PolynomialFeatures(2, include_bias=False)` 从 13 列生成 104 列，流程为折内填补、原特征标准化、多项式展开、展开列再标准化、岭回归。104 是生成的列数，其中二值变量的平方与原列线性相关，实际独立的列更少。

{t('capacity')}

我从这张表里读出的是：在更强的正则化网格中，二次模型最优 alpha={a['best_polynomial']}，R² 为 {poly['r2']:.4f}，仍低于一次岭的 {rm['r2']:.4f}，训练 R² 为 {poly['train_r2']:.4f}。在这份数据上增加容量是有害的，和树越深越差是同一类问题：样本只有 {s['data']['n']} 个，多出来的容量拟合的是训练折里的噪声。

![划分敏感性与二次特征](figures/controls.png)

### 6.5 补充对照：树种子与讲义示例数字的口径

这一节在四项必做之外，考察两个问题：树的随机种子对结论的影响，以及讲义示例数字的来源。

第一，固定五折不变，只把回归树自身的 `random_state` 从 0 换到 9。scikit-learn 在多个候选分裂的增益相同时按随机顺序取其一，所以同一份数据、同一深度也可能长出不同的树。

{t('tree_seeds')}

我从这张表里读出的是：深度 3 的 R² 在 {seed_r2[3].min():.4f}–{seed_r2[3].max():.4f} 之间，深度 5 在 {seed_r2[5].min():.4f}–{seed_r2[5].max():.4f} 之间，越深的树对种子越敏感。在比较的三个深度中，深度 3 在 10 个种子里有 {d3_wins} 次取得最高 R²；{seed_exceptions}。第 5 节“深度 3 最优”在多数种子下成立，不是每个种子都成立。种子影响的主要是具体数值：深度 5 的 R² 可以相差 {seed_r2[5].max()-seed_r2[5].min():.4f}，第 5.4 节的逆序发生在哪两个深度之间也随种子改变。树不如岭回归的结论不变，表中最高的 R² 只有 {max(v.max() for v in seed_r2.values()):.4f}，远低于岭回归的 {rm['r2']:.4f}。

第二，讲义正文的示例数字与课程脚本的输出不一致。讲义第 2.2 节提到可以用 `cross_val_predict` 拼出全表预测，于是检验这样一个口径：把五折的折外预测拼成 303 行后只算一次指标，树种子取 0。

{t('handout')}

我从这张表里读出的是：在这个口径下（树种子为 0 或不涉及树的各行），{len(handout_match)} 个数字与讲义示例的差值都不超过 {handout_gap:.4f}，而折均值口径（树种子 42）最多相差 {handout_fold_gap:.4f}。其中 {handout_rounded_matches} 个回归示例按三位小数吻合；两项分类 AUC 分别为 {handout_auc[0]['pooled']:.7f}、{handout_auc[1]['pooled']:.7f}，按三位小数是 {handout_auc[0]['pooled']:.3f}、{handout_auc[1]['pooled']:.3f}，与讲义的 {handout_auc[0]['handout']:.3f}、{handout_auc[1]['handout']:.3f} 差在末位。汇总方式和树种子能解释大部分差异；这是由数字吻合作出的推断，没有向课程方确认。拼全表计算 AUC 时会把不同折模型的分数放在一起排序，折均值只在各折内排序；按讲义第 2.4 节，对齐以脚本输出为准，主结果用折均值。

## 7. 讨论题

### 7.1 线性核与 RBF 核

{discussions[0]}

### 7.2 两条任务线的一致性

{discussions[1]}

### 7.3 回归作为分类器

{t('transfer')}

我从这张表里读出的是：岭回归作为连续分数的 AUC 与两种 SVM 接近，而它的 accuracy 和 F1 随阈值从 0.3 到 1.0 变化很大；树的 AUC 为 {tree_transfer_auc:.4f}，比岭回归低 {transferred['0.5']['auc']-tree_transfer_auc:.4f}。

{discussions[2]}

三题另存于 [`analysis.md`](analysis.md)，内容与本节相同。

## 8. 实验日志

1. **RBF 核没有比线性核好**。我原以为非线性核至少不会更差。默认线性/RBF 的连续 AUC 为 {c['linear']['1']['mean']['auc']:.4f}/{c['rbf']['1/scale']['mean']['auc']:.4f}，按硬标签算则是 {c['linear']['1']['mean']['hard_auc']:.4f}/{c['rbf']['1/scale']['mean']['hard_auc']:.4f}，排序相反。假设是硬标签把排序指标变成了阈值指标。验证：在同一批预测上分别计算两种 AUC，并用正负样本成对比较的公式另算了一遍连续 AUC，两者一致。
2. **去掉两列特征后回归树变好**。固定树 R² 从 {d3['mean']['r2']:.4f} 升到 {a['removed']['tree_fixed']['mean']['r2']:.4f}，固定岭从 {r['ridge']['1']['mean']['r2']:.4f} 降到 {a['removed']['ridge_fixed']['mean']['r2']:.4f}。假设是这两列让贪心分裂在小叶上过拟合，抵消了它们带来的信息。验证：单列消融里只去掉 `ca` 树降到 {single['ca']['tree']['mean']['r2']:.4f}，只去掉 `thal` 升到 {single['thal']['tree']['mean']['r2']:.4f}；去掉两列后单样本叶占比从 {d3['mean']['singleton_fraction']:.1%} 升到 {tree_removed['singleton_fraction']:.1%}。这些叶子统计不支持原先的假设。删去 `thal` 后树的 R² 提高，具体原因还没有逐节点验证。
3. **R² 高的树 MAE 更差**。深度 3/4 的 R² 为 {d3['mean']['r2']:.4f}/{d4['mean']['r2']:.4f}，MAE 为 {d3['mean']['mae']:.4f}/{d4['mean']['mae']:.4f}。假设是平方损失给少数大误差更高的权重，大误差改变了排序。验证：从保存的折外预测把逐折的 1−R² 按误差是否大于 1 拆开，深度 4 在大误差上的那一块比深度 3 小 {le3['large_part']-le4['large_part']:.4f}，在其余误差上的那一块大 {le4['small_part']-le3['small_part']:.4f}。逆序来自后者，原假设不成立，见第 5.4 节。
4. **常数参考线的测试 R² 为负**。实际值 {r['naive']['mean']['r2']:.4f} 与讲义的零不同。假设是测试折与训练折的均值不一致。验证：逐折用训练均值预测并重算测试 R²；系数全为零的 Lasso 得到同一结果。
5. **只换树的随机种子，结果就变了**。固定五折下，深度 5 的 R² 在种子 42 时为 {d5_r2:.4f}，种子 0 时为 {by_seed[0][5]['r2']:.4f}；深度 3 最优在 10 个种子中出现 {d3_wins} 次。我原本以为数据和划分确定后树是唯一的。假设是增益相同的候选分裂被随机取其一，浅层的不同选择会改变整棵子树。验证：第 6.5 节的种子扫描确认了波动；要确认原因是并列分裂，还需逐节点比较分裂增益。
6. **讲义示例数字与课程脚本对不上**。线性核 AUC 讲义写 0.905，脚本和我的实现都是 {c['linear']['1']['mean']['auc']:.4f}。假设是汇总口径不同。验证：把折外预测拼成全表再算一次指标，得到 {a['handout'][0]['pooled']:.4f}；配合树种子 0，{handout_rounded_matches} 个回归示例按三位小数吻合，见第 6.5 节。

## 9. 复现方式与局限

推荐 Python {s['environment']['python']}，精确依赖版本见 `requirements.txt`。在 `assignment4/` 目录下执行：

```text
python -m pip install -r requirements.txt
python main.py --data-dir ../../assignment4-data
python -m unittest -v test_experiments.py
```

`classify.py`、`regress.py`、`ablations.py` 分别实现分类、回归、消融，`common.py` 负责协议，`figures.py` 与 `reporting.py` 生成所有表、图、报告和三题简答。不传 `--data-dir` 时，程序会在仓库旁和作业目录旁查找 `assignment4-data/`。`--render-only` 跳过五折扫描，从已保存的指标重建图表和文档；为画树结构图，会用全部数据重新计算剪枝路径并拟合一棵描述性树。

原始 CSV、固定划分和官方脚本放在仓库外的 `assignment4-data/`，它们的 SHA-256 记录在 `results/summary.json`。所有表和图都由 `main.py` 生成；图中用英文标签，避免不同系统的中文字体差异。

最容易出错的两步是 AUC 的口径和预处理的位置：用 `predict` 的硬标签算 AUC，或者先在全表上标准化再分折，程序都不会报错。这两处我用测试来查，一项测试用正负样本成对比较的公式重算连续分数 AUC，另一项检查填补和标准化的统计量只来自训练折。

局限：没有独立的外部验证集；数据来自单中心的历史队列，高等级样本少；类别特征按数值处理，回归假设等级等距。如果再做一个实验，我会在新的独立数据上固定参数与阈值，检验去掉造影信息后筛查性能还剩多少。

## 10. AI 使用声明

使用的工具：OpenAI Codex、Claude Code、Antigravity。

用于哪些环节：Codex 用于阅读作业要求和参考脚本、编写实验代码、运行与调试、生成图表和报告初稿、核对指标，也用于修复中文 Windows 下的基线输出编码、补做固定核宽度对照、增加编码与核宽度两项回归测试，并复核报告解释。Claude Code 用于 2026-11-15 的独立复跑审查，并补充了 C=100、不分层划分、树种子和讲义口径四项对照及相应的文字和测试；2026-11-17 又按复查意见补做了单列消融和 1−R² 的误差分解，并改了相应文字。Antigravity 用于 2026-11-16 的核验：执行复现命令、解释报告和图表的核对点、整理我的核验记录。代码和报告初稿由 AI 生成，实验数字全部来自本机运行。

AI 出错的例子：初版代码保存结果时没有处理 NumPy `int64`，训练结束后报 `TypeError: Object of type int64 is not JSON serializable`，改为显式转换 NumPy 标量后重跑通过。另一处是 AI 把第 6.5 节的结论写成该口径下讲义数字“都能得到”，复核时发现两项分类 AUC 按三位小数是 {handout_auc[0]['pooled']:.3f}、{handout_auc[1]['pooled']:.3f}，与讲义的 {handout_auc[0]['handout']:.3f}、{handout_auc[1]['handout']:.3f} 差在末位，于是改成现在的说法，并补了逐项重算指标的测试。第三处是 AI 起草的两段机制解释与数据对不上：第 5.4 节把指标逆序归因于少数大误差，第 6.1 节把去掉两列后树变好归因于小叶过拟合；复查时用保存的预测和单列消融检验，两个解释都不成立，已按检验结果改写。这几处都是在调试和工具复核中发现的，我没有先于工具发现 AI 的错误，所以下面说明我是如何验证代码和数字的。

我运行 `test_experiments.py`，14 项测试通过；对照 `results/baseline-verify.txt`、`results/baseline.json`、`results/mine.json`，确认 {len(s['baseline'])} 项基线差值都在 0.01 以内，最大为 {max(abs(row['difference']) for row in s['baseline']):.2e}；对照 `results/summary.json` 和生成表核对了报告里的关键数字；看了 `common.py` 中只在训练折上拟合的调用位置；逐张检查了 9 张图的坐标方向、参数范围和趋势与正文一致。测试覆盖折的覆盖与隔离、按折预处理、连续分数 AUC 的独立计算、由保存的预测重算指标，以及分层与不分层各 10 次划分和 30 组树种子组合的重新拟合。

## 参考资料

1. 课程作业说明：《医学数据的分类与回归：同一张表上的两种提问（Assignment 4）》，2026-11-11，重点为 §2.4、§4.2–4.6、§7–8。
2. 课程提供的 `assignment4-data/README.md`、`splits.json`、`baselines.py`；数据来源为 [UCI Heart Disease, dataset 45](https://archive.ics.uci.edu/dataset/45/heart+disease)，Detrano 等，1988，课程注明 CC BY 4.0。我的实现沿用其固定划分、参数、预处理和指标口径。
3. 第 12 章课件 `ch-12.pdf`，第 10、15、20、27、28 页。
4. scikit-learn {s['environment']['packages']['scikit-learn']}：[SVC 文档](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)、[Ridge 文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)、[Lasso 文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)、[树剪枝文档](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html)。
5. 与 OpenAI Codex、Claude Code、Antigravity 的对话，用途见第 10 节。
'''
    write_md(ROOT/'report.md', report)
