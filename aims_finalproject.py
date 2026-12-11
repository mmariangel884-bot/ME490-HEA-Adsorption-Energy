"""ME 490/555 End-Term Project: OH* adsorption energy on IrPdPtRhRu high-entropy alloys.

Research question: does adding neighbour information (binding site -> + surface
neighbours -> + subsurface neighbours) improve ML predictions of OH* adsorption
energy, and does random forest improve on ridge regression?

Data: fingerprint and published train/test split of Batchelor et al., Joule (2019),
doi:10.1016/j.joule.2018.12.015, downloaded from KatlaDB. The original study used
linear regression and composition optimization; this project instead compares nested
feature sets and two models.

How to run
    1. Put OH_train.csv and OH_test.csv in a folder called data/ next to this file.
    2. pip install -r requirements.txt
    3. python oh_adsorption_ml.py      (about 1 minute; all outputs go to results/)
Every number and figure in the report is printed or saved by this script.
"""
# %% Task A: Setup and data preparation
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_validate, learning_curve
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42
DFT = 0.1
els = ['Pt', 'Pd', 'Ir', 'Rh', 'Ru']
zones = ['site', 'surf', 'sub']
features = [f'{z}_{e}' for z in zones for e in els]
train = pd.read_csv(ROOT/'data/OH_train.csv', header=None, names=features+['E'])
test = pd.read_csv(ROOT/'data/OH_test.csv', header=None, names=features+['E'])
for name, df in [('train', train), ('test', test)]:
    print(name, df.shape, 'missing:', df.isna().sum().sum())
    assert np.isfinite(df.to_numpy()).all()
    x = df[features].to_numpy()
    assert (x >= 0).all() and (x == np.floor(x)).all()
    for z, total in zip(zones, [1, 6, 3]):
        assert (df[[f'{z}_{e}' for e in els]].sum(axis=1) == total).all()
    df['site_element'] = df[features[:5]].idxmax(axis=1).str.replace('site_', '')
# Report the actual sample counts rather than requiring the published counts.
print("Training samples:", len(train))
print("Testing samples:", len(test))
if len(train) != 877:
    print(f"Warning: found {len(train)} training samples; published count is 877.")
if len(test) != 76:
    print(f"Warning: found {len(test)} test samples; published count is 76.")
# The discrepancy should be documented; do not add or remove rows to match it.
assert train[features + ['E']].shape[1] == 16
assert test[features + ['E']].shape[1] == 16
X_train, X_test = train[features], test[features]
y_train, y_test = train.E, test.E
print(train[features+['E']].describe().round(3))
# Same full-fingerprint groups and folds for every model and feature set.
groups = train.groupby(features).ngroup()
cv = list(GroupKFold(n_splits=5).split(X_train, y_train, groups))

# %% Task B: Exploratory analysis
print(train.groupby('site_element').E.agg(['count','mean','std']))
# Share of energy variance explained by the binding-site element alone
site_resid = train.E - train.groupby('site_element').E.transform('mean')
print('Variance explained by site element alone:', round(1 - site_resid.var(ddof=0)/train.E.var(ddof=0), 4))
fig, ax = plt.subplots(1, 2, figsize=(10,4))
ax[0].hist(y_train, bins=25, edgecolor='white')
ax[0].set(xlabel='OH* adsorption energy (eV)', ylabel='Count')
# Same element order as the report table (Pt, Pd, Ir, Rh, Ru)
ax[1].boxplot([train.loc[train.site_element==e, 'E'] for e in els])
ax[1].set_xticks(range(1, 6), els)
ax[1].set(xlabel='Binding-site element', ylabel='OH* adsorption energy (eV)', title='Energy by site')
fig.suptitle('Training data'); fig.tight_layout(); fig.savefig(OUT/'energy_distribution.png')
plt.close(fig)
dup = train[train.duplicated(features, keep=False)]
g = dup.groupby(features).E
dof = len(dup)-g.ngroups
noise = np.nan
if dof > 0:
    sigma = np.sqrt(((dup.E-g.transform('mean'))**2).sum()/dof)
    noise = sigma*np.sqrt(2/np.pi)
print('Duplicate rows:', len(dup), 'Estimated fingerprint MAE floor:', noise)

# %% Task C: Feature sets and models
sets = {'A': features[:5], 'B': features[:10], 'C': features}
# Pt is determined by the other counts. Drop it for Ridge interpretation.
# RF receives all counts; both models receive equivalent physical information.
models = {
    'Ridge': (Pipeline([('scaler', StandardScaler()), ('ridge', Ridge())]),
              {'ridge__alpha': np.logspace(-4,3,15)}),
    'RF': (RandomForestRegressor(n_estimators=150, random_state=SEED),
           {'max_depth':[3, 6, 12, None], 'min_samples_leaf':[1,5,10],
            'max_features':[0.6,1.0]})}
scoring = {'MAE':'neg_mean_absolute_error', 'RMSE':'neg_root_mean_squared_error', 'R2':'r2'}
fitted, rows, grids = {}, [], []

# %% Task D: Hyperparameter selection on training data only
for fs, cols in sets.items():
    for name, (model, grid) in models.items():
        used = [c for c in cols if not c.endswith('_Pt')] if name == 'Ridge' else cols
        gs = GridSearchCV(model, grid, cv=cv, scoring=scoring, refit='MAE', return_train_score=True)
        gs.fit(X_train[used], y_train)
        i = gs.best_index_
        r = gs.cv_results_
        rows.append({'set':fs, 'model':name, 'inputs':len(used), 'best_params':str(gs.best_params_),
                     'CV_MAE':-r['mean_test_MAE'][i], 'CV_MAE_sd':r['std_test_MAE'][i],
                     'CV_RMSE':-r['mean_test_RMSE'][i], 'CV_R2':r['mean_test_R2'][i],
                     'CV_train_MAE':-r['mean_train_MAE'][i]})
        fitted[fs,name] = (gs.best_estimator_, used)
        table = pd.DataFrame(r); table['set']=fs; table['model']=name; grids.append(table)
        print(fs, name, gs.best_params_, -gs.best_score_)
# Baseline predicts the training mean regardless of inputs.
dummy = DummyRegressor(strategy='mean')
s = cross_validate(dummy, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True)
rows.append({'set':'baseline','model':'Dummy','inputs':0,'best_params':'mean',
             'CV_MAE':-s['test_MAE'].mean(),'CV_MAE_sd':s['test_MAE'].std(),
             'CV_RMSE':-s['test_RMSE'].mean(),'CV_R2':s['test_R2'].mean(),
             'CV_train_MAE':-s['train_MAE'].mean()})
fitted['baseline','Dummy'] = (dummy.fit(X_train,y_train),features)
results = pd.DataFrame(rows)
results['CV_MAE_pct_DFT'] = 100*results.CV_MAE/DFT
print('Selected by CV:', results.loc[results.CV_MAE.idxmin(), ['set','model']].to_dict())
pd.concat(grids, ignore_index=True).to_csv(OUT/'grid_search.csv',index=False)
# CV scores are tuning scores, not independent estimates after selection.

# %% Task E: Learning curves (training data only)
fig, ax = plt.subplots(figsize=(7,4))
for name in models:
    model, used = fitted['C',name]
    n, tr, va = learning_curve(model, X_train[used], y_train, cv=cv,
        train_sizes=np.linspace(.2,1,5), scoring='neg_mean_absolute_error', shuffle=True, random_state=SEED)
    print(f'{name} learning curve: n = {[int(k) for k in n]}, validation MAE = {np.round(-va.mean(axis=1), 4).tolist()}, '
          f'training MAE = {np.round(-tr.mean(axis=1), 4).tolist()}')
    line, = ax.plot(n,-va.mean(axis=1),'o-',label=name+' validation')
    ax.plot(n,-tr.mean(axis=1),'--',color=line.get_color(),label=name+' training')
ax.axhline(DFT,ls=':',color='gray',label='DFT reference')
ax.set(xlabel='Training samples',ylabel='MAE (eV)'); ax.legend(); fig.tight_layout()
fig.savefig(OUT/'learning_curves.png'); plt.close(fig)

# %% Task F: Final test evaluation (no tuning after this point)
predictions = {}
for i, row in results.iterrows():
    key = (row['set'],row['model']); model, used = fitted[key]
    pred = model.predict(X_test[used]); predictions[key] = pred
    for label, y, p in [('train',y_train,model.predict(X_train[used])),('test',y_test,pred)]:
        results.loc[i,label+'_MAE'] = mean_absolute_error(y,p)
        results.loc[i,label+'_RMSE'] = np.sqrt(mean_squared_error(y,p))
        results.loc[i,label+'_R2'] = r2_score(y,p)
    errors = np.abs(y_test.to_numpy()-pred)
    results.loc[i,'test_MAE_SE'] = errors.std(ddof=1)/np.sqrt(len(errors))
results['test_MAE_pct_DFT'] = 100*results.test_MAE/DFT
results.to_csv(OUT/'results.csv',index=False)
print(results.round(4).to_string(index=False))
# Paired differences: positive means adding information / RF improves MAE.
comparisons = []
for name in models:
    comparisons.extend([(('A',name),('B',name)),(('B',name),('C',name))])
comparisons.extend([((fs,'Ridge'),(fs,'RF')) for fs in sets])
paired = []
for a,b in comparisons:
    d = np.abs(y_test-predictions[a])-np.abs(y_test-predictions[b])
    paired.append({'first':str(a),'second':str(b),'MAE_improvement':d.mean(),'SE':d.std(ddof=1)/np.sqrt(len(d))})
paired = pd.DataFrame(paired); paired['ratio_to_SE'] = paired.MAE_improvement/paired.SE
paired.to_csv(OUT/'paired_comparisons.csv',index=False)
print('Paired test comparisons (positive = second configuration better):')
print(paired.round(5).to_string(index=False))
# Main figure: nested feature study.
fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax, metric, err in zip(axes,['CV_MAE','test_MAE'],['CV_MAE_sd','test_MAE_SE']):
    for name in models:
        d = results[results.model==name].set_index('set').loc[list(sets)]
        ax.errorbar(range(3),d[metric],yerr=d[err],fmt='o-',capsize=3,label=name)
    ax.axhline(DFT,color='gray',ls=':',label='DFT reference')
    if np.isfinite(noise): ax.axhline(noise,color='gray',ls='--',label='Estimated noise floor')
    ax.set_xticks(range(3),['Site','+ Surface','+ Subsurface']); ax.legend(fontsize=8)
    ax.set_ylim(0, 0.11)  # start at 0 so differences are not visually exaggerated
axes[0].set(title='Grouped CV (fold SD)',ylabel='MAE (eV)'); axes[1].set(title='Held-out test (1 SE)')
fig.tight_layout(); fig.savefig(OUT/'nested_feature_study.png'); plt.close(fig)
fig, axes = plt.subplots(1,2,figsize=(9,4))
for ax,name in zip(axes,models):
    p=predictions['C',name]; lo=min(y_test.min(),p.min()); hi=max(y_test.max(),p.max())
    ax.plot([lo,hi],[lo,hi],'k--'); ax.scatter(y_test,p,alpha=.7)
    ax.text(0.05, 0.92, f'Test MAE = {np.abs(y_test-p).mean():.4f} eV', transform=ax.transAxes)
    ax.set(xlabel='DFT energy (eV)',ylabel='Predicted energy (eV)',title=name)
fig.tight_layout(); fig.savefig(OUT/'parity.png'); plt.close(fig)

# %% Task G: Interpretation and limitations
ridge, used = fitted['C','Ridge']
coef = pd.Series(ridge['ridge'].coef_/ridge['scaler'].scale_,index=used)
coef.to_csv(OUT/'ridge_coefficients.csv',header=['eV_per_atom_replacing_Pt'])
print('Ridge (set C) coefficients, eV per atom replacing Pt:'); print(coef.round(4).to_string())
ax=coef.plot.bar(figsize=(9,4)); ax.set_ylabel('eV per atom replacing Pt'); plt.tight_layout()
plt.savefig(OUT/'ridge_coefficients.png'); plt.close()
# Shuffle all five columns of a zone together to preserve its atom count.
importance=[]
for name in models:
    model, used=fitted['C',name]; base=mean_absolute_error(y_test,predictions['C',name])
    rng=np.random.default_rng(SEED)
    for z in zones:
        cols=[f'{z}_{e}' for e in els]; increases=[]
        for _ in range(20):
            xp=X_test.copy(); xp[cols]=X_test[cols].to_numpy()[rng.permutation(len(xp))]
            increases.append(mean_absolute_error(y_test,model.predict(xp[used]))-base)
        importance.append({'model':name,'zone':z,'MAE_increase':np.mean(increases),'sd':np.std(increases)})
imp=pd.DataFrame(importance); imp.to_csv(OUT/'zone_importance.csv',index=False)
print('Grouped permutation importance on the test set (increase in MAE, eV):'); print(imp.round(4).to_string(index=False))
ax=imp.pivot(index='zone',columns='model',values='MAE_increase').reindex(zones).plot.bar(rot=0)
ax.set_ylabel('Increase in MAE (eV)'); plt.tight_layout(); plt.savefig(OUT/'zone_importance.png'); plt.close()
# Describe distribution shift only; do not use it to change models after testing.
surf=features[5:10]
for label,df in [('train',train),('test',test)]:
    print(label,'fraction with odd surface counts:',(df[surf]%2==1).any(axis=1).mean())
seen=set(map(tuple,X_train.to_numpy()))
print('Test fingerprints present in train:',sum(tuple(x) in seen for x in X_test.to_numpy()))
print('Outputs:',OUT)