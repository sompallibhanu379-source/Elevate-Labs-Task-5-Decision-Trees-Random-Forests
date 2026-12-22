"""Elevate Labs Task 5. Run with python train.py from an extracted copy."""
from pathlib import Path
import shutil
import subprocess
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_graphviz, plot_tree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

root = Path(__file__).resolve().parent
seed = 42
raw = pd.read_csv(root / 'heart.csv')
data = raw.drop_duplicates()
X, y = data.drop(columns='target'), data.target
assert raw.shape == (1025, 14) and X.shape == (302, 13)
assert not X.duplicated().any() and not data.isna().any().any()
assert set(y) == {0, 1}
print('Original, repeated, distinct:', len(raw), len(raw)-len(data), len(data))
train, test, yt, ys = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
print('Training and test rows:', len(train), len(test))

def model(estimator):
    # Learn nominal categories within each fold. Preserve all codes as recorded.
    encoder = ColumnTransformer([('codes', OneHotEncoder(handle_unknown='ignore'),
                                  ['cp', 'restecg', 'slope', 'thal'])],
                                remainder='passthrough', verbose_feature_names_out=False)
    return make_pipeline(encoder, estimator)

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
def assess(name, pipeline):
    scores = cross_validate(pipeline, train, yt, cv=folds, scoring='accuracy',
                            return_train_score=True)
    validation = scores['test_score']
    return dict(model=name, train_mean=scores['train_score'].mean(),
                cv_mean=validation.mean(), cv_sd=validation.std(),
                **{f'fold_{i+1}': v for i,v in enumerate(validation)})

# Choose a depth using training folds only. Ties favor the shallower tree.
depths = [1,2,3,4,5,6,8,10,None]
trees = {d: model(DecisionTreeClassifier(max_depth=d, random_state=seed)) for d in depths}
rows = [assess(f'Depth {d}' if d else 'Unlimited', trees[d]) for d in depths]
best = depths[max(range(len(rows)), key=lambda i: rows[i]['cv_mean'])]
forest = model(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1))
rows.append(assess('Random forest', forest))
cv = pd.DataFrame(rows)
cv.to_csv(root/'validation.csv', index=False)
print(cv.iloc[:,:4].round(4).to_string(index=False))
print('Selected depth:', best)

outputs = pd.DataFrame({'actual': ys})
stats = []
for name, pipe in [('Unlimited',trees[None]), ('Selected', trees[best]), ('Forest',forest)]:
    pipe.fit(train, yt)
    pred = pipe.predict(test)
    outputs[name] = pred
    tn,fp,fn,tp = confusion_matrix(ys,pred,labels=[0,1]).ravel()
    stats.append(dict(model=name,train_accuracy=pipe.score(train,yt),
                      test_accuracy=accuracy_score(ys,pred),TN=tn,FP=fp,FN=fn,TP=tp))
outputs.to_csv(root/'predictions.csv', index_label='original_row')
metrics = pd.DataFrame(stats)
metrics.to_csv(root/'metrics.csv', index=False)
print(metrics.to_string(index=False))

encoder, tree = trees[best].steps[0][1], trees[best].steps[1][1]
names = list(encoder.get_feature_names_out())
export_graphviz(tree, out_file=str(root/'tree.dot'), feature_names=names,
                class_names=['0','1'], filled=True, rounded=True, precision=2)
if shutil.which('dot'):
    subprocess.run(['dot','-Tsvg','tree.dot','-o','tree.svg'],cwd=root,check=True)
else:
    print('Install Graphviz to regenerate tree.svg. The PNG preview works without it.')
fig, ax = plt.subplots(figsize=(14,6),layout='constrained')
plot_tree(tree,feature_names=names,class_names=['0','1'],max_depth=2,
          filled=True,rounded=True,fontsize=9,ax=ax)
ax.set_title(f'Selected decision tree  /  depth {tree.get_depth()}  •  first three levels', fontsize=15)
fig.savefig(root/'tree.png',dpi=135)
plt.close(fig)

# Shuffle each original column after evaluation. No feature selection follows.
result = permutation_importance(forest,test,ys,scoring='accuracy',n_repeats=40,random_state=seed)
importance = pd.DataFrame(dict(feature=X.columns,mean_drop=result.importances_mean,
                               sd=result.importances_std)).sort_values('mean_drop',ascending=False)
importance.to_csv(root/'importance.csv',index=False)
print(importance.head().to_string(index=False))
fig,(a,b) = plt.subplots(1,2,figsize=(12,5),layout='constrained')
sweep = cv.iloc[:-1]
for col,label,color in [('train_mean','Training','#106E68'),('cv_mean','Validation','#BF4E24')]:
    a.plot(range(len(depths)),sweep[col]*100,'o-',color=color,label=label)
a.set_xticks(range(len(depths)),[str(d or 'Full') for d in depths])
a.set(title='Decision tree depth and accuracy',ylabel='Mean accuracy (%)',xlabel='Maximum depth')
a.legend()
top = importance.iloc[:8].iloc[::-1]
b.barh(top.feature,top.mean_drop*100,color='#106E68')
b.set(title='Random forest permutation importance',xlabel='Mean test accuracy drop (percentage points)')
for ax in (a,b):
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
fig.savefig(root/'comparison.png',dpi=150)
plt.close(fig)

# Secondary regression exercise using only the same CSV. Exclude diagnosis.
reg_rows = []
for name, est in [('Tree',DecisionTreeRegressor(max_depth=3,random_state=seed)),
                  ('Forest',RandomForestRegressor(n_estimators=300,random_state=seed))]:
    reg = model(est).fit(train.drop(columns='thalach'),train.thalach)
    forecast = reg.predict(test.drop(columns='thalach'))
    reg_rows.append(dict(model=name,MAE=mean_absolute_error(test.thalach,forecast),
                         R2=r2_score(test.thalach,forecast)))
pd.DataFrame(reg_rows).to_csv(root/'regression.csv',index=False)
print('Secondary regression for thalach:',reg_rows)
