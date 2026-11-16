"""Static, reproducible figures; English labels avoid host-specific CJK fonts."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import plot_tree

from classify import C_VALUES, GAMMA_VALUES
from common import FEATURES, ROOT


def save(fig, name):
    path = ROOT/'figures'
    path.mkdir(exist_ok=True)
    fig.savefig(path/f'{name}.png', dpi=170, bbox_inches='tight')
    plt.close(fig)


def render_figures(df, result, tree_pipe):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.constrained_layout.use': True})
    cls, reg, ab = result['classification'], result['regression'], result['ablations']
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    counts = df['num'].value_counts().sort_index()
    ax[0].bar(counts.index, counts.values, color='#397899')
    for x, y in counts.items():
        ax[0].text(x, y+2, str(y), ha='center')
    ax[0].set(xlabel='Angiographic grade (num)', ylabel='Patients', title='Label distribution', ylim=(0, 185))
    ax[1].boxplot([df.loc[df.num == i, 'thalach'] for i in range(5)], tick_labels=list(range(5)))
    ax[1].set(xlabel='Angiographic grade (num)', ylabel='Maximum heart rate (bpm)', title='Exercise response by grade')
    save(fig, 'data')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, field, title in zip(axes, ['auc', 'train_auc'], ['Validation AUC', 'Training AUC']):
        matrix = np.array([[cls['rbf'][f'{c}/{g}']['mean'][field] for g in GAMMA_VALUES] for c in C_VALUES])
        im = ax.imshow(matrix, vmin=0.5, vmax=1, cmap='YlGnBu', aspect='auto')
        ax.set_xticks(range(len(GAMMA_VALUES)), GAMMA_VALUES)
        ax.set_yticks(range(len(C_VALUES)), C_VALUES)
        ax.set(xlabel=r'$\gamma$', ylabel=r'$C$', title=title+' (five-fold mean)')
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f'{v:.3f}', ha='center', va='center', color='white' if v>0.85 else 'black', fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8)
    save(fig, 'rbf_grid')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, kernel in zip(axes, ['linear', 'rbf']):
        scaled = cls[kernel] if kernel == 'linear' else {str(c): cls['rbf'][f'{c}/scale'] for c in C_VALUES}
        for name, records, style in [('scaled', scaled, '-'), ('unscaled', ab['raw'][kernel], '--')]:
            ax.semilogx(C_VALUES, [records[str(c)]['mean']['auc'] for c in C_VALUES], style+'o', label=name+' validation')
            ax.semilogx(C_VALUES, [records[str(c)]['mean']['train_auc'] for c in C_VALUES], style, alpha=0.45, label=name+' train')
        ax.set(xlabel=r'$C$', ylabel='AUC', title=kernel+' SVM'+(' (gamma=scale)' if kernel=='rbf' else ''), ylim=(0.5, 1.02))
        ax.legend(fontsize=8)
    save(fig, 'scaling')

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for field, label in [('r2', 'Validation'), ('train_r2', 'Training')]:
        ax[0].plot(range(len(reg['depths'])), [v['mean'][field] for v in reg['depths'].values()], 'o-', label=label)
        ax[1].plot([float(q) for q in reg['pruned']], [v['mean'][field] for v in reg['pruned'].values()], 'o-', label=label)
    ax[0].set_xticks(range(len(reg['depths'])), list(reg['depths']))
    ax[0].set(xlabel='Maximum depth', ylabel=r'$R^2$', title='Pre-pruning')
    ax[1].set(xlabel='Training-path quantile q', ylabel=r'$R^2$', title='Post-pruning (fold-local alpha)')
    for a in ax:
        a.axhline(reg['naive']['mean']['r2'], color='gray', linestyle=':', label='Training-mean dummy')
        a.legend(fontsize=8)
    save(fig, 'tree_scan')

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    names = list(reg['ridge'])
    x = range(len(names))
    ax[0].plot(x, [reg['ridge'][k]['mean']['r2'] for k in names], 'o-', label='Validation')
    ax[0].plot(x, [reg['ridge'][k]['mean']['train_r2'] for k in names], 'o-', label='Training')
    ax[0].set_xticks(list(x), names)
    ax[0].set(xlabel=r'Ridge $\alpha$', ylabel=r'$R^2$', title='Regularization sweep')
    ax[0].legend()
    yy = np.arange(len(FEATURES))
    ax[1].barh(yy-.17, reg['full_ols_coefficients'], height=.34, label='alpha=0', color='#94bbc4')
    ax[1].barh(yy+.17, reg['full_coefficients'], height=.34, label='selected alpha='+reg['best_ridge'], color='#254e70')
    ax[1].set_yticks(yy, FEATURES)
    ax[1].set(xlabel='Coefficient per standardized feature', title='Full-data descriptive refit')
    ax[1].legend(fontsize=8)
    save(fig, 'ridge')

    fig, ax = plt.subplots(figsize=(7.5, 6))
    corr = df[FEATURES].corr()
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=55, ha='right')
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title('Pairwise Pearson correlation (descriptive only)')
    fig.colorbar(im, ax=ax, shrink=.8)
    save(fig, 'correlations')

    model = tree_pipe.named_steps['model']
    fig, ax = plt.subplots(figsize=(max(12, model.get_n_leaves()*1.5), max(5, model.get_depth()*1.7)))
    plot_tree(model, feature_names=FEATURES, filled=True, rounded=True, precision=2, fontsize=9, ax=ax)
    ax.set_title(f'Descriptive full-data refit: q={reg["best_pruned"]}, alpha={model.ccp_alpha:.5f}')
    save(fig, 'pruned_tree')

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
    for ax, kernel, key in zip(axes, ['linear', 'rbf'], [cls['best_linear'], cls['best_rbf']]):
        matrix = np.array(cls[kernel][key]['confusion'])
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=164)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, str(v), ha='center', va='center', color='white' if v>90 else 'black', fontsize=16)
        ax.set_xticks([0,1], ['Negative','Positive'])
        ax.set_yticks([0,1], ['Negative','Positive'])
        ax.set(xlabel='Predicted', ylabel='Actual', title=kernel+' SVM: selected, 303 OOF rows')
    save(fig, 'confusion')

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    seeds = ab['random_splits']
    ax[0].plot([r['seed'] for r in seeds], [r['r2'] for r in seeds], 'o-', label='Stratified 80/20')
    ax[0].plot([r['seed'] for r in ab['plain_splits']], [r['r2'] for r in ab['plain_splits']], 's--',
               color='#7a9a3a', label='Unstratified 80/20')
    ax[0].axhline(reg['depths']['3']['mean']['r2'], color='#b64f3a', linestyle='--', label='Fixed five-fold mean')
    ax[0].set(xlabel='80/20 split seed', ylabel=r'Test $R^2$', title='Depth-3 tree split sensitivity')
    ax[0].legend(fontsize=8)
    keys = list(ab['polynomial'])
    for field, label in [('r2','Validation'), ('train_r2','Training')]:
        ax[1].semilogx([float(k) for k in keys], [ab['polynomial'][k]['mean'][field] for k in keys], 'o-', label=label)
    ax[1].axhline(reg['ridge'][reg['best_ridge']]['mean']['r2'], color='gray', linestyle=':', label='Linear ridge selected')
    ax[1].set(xlabel=r'Polynomial ridge $\alpha$', ylabel=r'$R^2$', title='Degree 2: 104 generated columns')
    ax[1].legend(fontsize=8)
    save(fig, 'controls')
