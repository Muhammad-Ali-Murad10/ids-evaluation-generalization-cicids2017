#!/usr/bin/env python3
"""Run the CIC-IDS2017 evaluation experiments on Kaggle (CPU).

Input: eight CIC-IDS2017 WorkingHours pcap CSV files in IDS_INPUT_ROOT
Output: metrics, metadata and prediction scores in IDS_OUTPUT_DIR
This study evaluates a single model under different data distributions.
"""


# %% Evaluating IDS Generalization on CIC-IDS2017
import os, gc, json, time, math, platform, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, classification_report, confusion_matrix
from IPython.display import display, FileLink

SEED = 42
BOOSTING_ROUNDS = 50  # fixed budget shared across experimental protocols
TEST_FRACTION = 0.20
NUM_THREADS = min(4, os.cpu_count() or 2)
OUTPUT = Path(os.environ.get('IDS_OUTPUT_DIR', '/kaggle/working/ids_evaluation_results'))
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT/'scores').mkdir(parents=True, exist_ok=True)
SAVE_EVENT_SCORES = True    # independent audit of metrics; scores can be excluded from GitHub
HASH_INPUT_FILES = False   # optional SHA-256 input-file provenance (extra I/O)

print('Python:', sys.version.split()[0], '| pandas:', pd.__version__, '| LightGBM:', lgb.__version__, '| sklearn:', sklearn.__version__)
print('Available RAM (roughly):')
try:
    import psutil
    print(round(psutil.virtual_memory().total/1024**3, 1), 'GiB')
except ImportError:
    print('Unknown')
print('CPU threads used:', NUM_THREADS, '| Output:', OUTPUT)


# %% 1. Locate CIC-IDS2017 source CSV files
INPUT_ROOT = Path(os.environ.get('IDS_INPUT_ROOT', '/kaggle/input'))
if not INPUT_ROOT.exists():
    raise FileNotFoundError('Kaggle input folder not found. Run on Kaggle with dataset attached.')

files = sorted([p for p in INPUT_ROOT.rglob('*.csv')
                if 'workinghours' in p.name.lower() and 'pcap' in p.name.lower()])
if len(files) != 8:
    print('Detected candidates:', *(str(f) for f in files), sep='\n - ')
    raise RuntimeError(f'Expected exactly 8 CIC-IDS2017 WorkingHours pcap CSVs, found {len(files)}. Attach the correct Kaggle dataset and remove duplicate dataset inputs.')

DAY_NAMES = ('Monday','Tuesday','Wednesday','Thursday','Friday')
def day_from_filename(filename):
    matches = [d for d in DAY_NAMES if d.lower() in filename.lower()]
    if len(matches) != 1:
        raise ValueError(f'Cannot identify unique day for {filename}')
    return matches[0]

source_files = [{'name':p.name, 'path':str(p), 'bytes':p.stat().st_size, 'day':day_from_filename(p.name)} for p in files]
print('Found verified set of',len(files),'CSV filenames:')
for item in source_files:
    print(f"  {item['day']:10s}  {item['name']}  ({item['bytes']/1024**2:.0f} MiB)")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path,'rb') as fd:
        for block in iter(lambda: fd.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()
if HASH_INPUT_FILES:
    for item in source_files:
        item['sha256'] = sha256_file(item['path'])


# %% 2. Construct a consistent dataset
parts=[]
raw_feature_names = None
for info in source_files:
    src = Path(info['path'])
    chunk = pd.read_csv(src, low_memory=False)
    chunk.columns = chunk.columns.str.replace('\ufeff','',regex=False).str.strip()
    if chunk.columns.duplicated().any():
        raise ValueError(f'Duplicate feature names after whitespace normalization: {src.name}')
    if 'Label' not in chunk.columns:
        raise ValueError(f'Missing Label in {src.name}')
    current = sorted(c for c in chunk.columns if c != 'Label')
    if raw_feature_names is None:
        raw_feature_names = current
    elif raw_feature_names != current:
        raise ValueError(f'CSV feature-column mismatch in {src.name}; do not silently align incompatible files')

    labels = chunk.pop('Label').astype('string').str.strip().fillna('UNKNOWN').astype(str)
    # Keep exact attack names; do not collapse categories or arbitrarily relabel them.
    if (labels == 'UNKNOWN').any():
        raise ValueError(f'Unknown/missing labels in {src.name}')
    for col in chunk.columns:
        # CIC-IDS2017 ML CSVs are numeric apart from Label.
        chunk[col] = pd.to_numeric(chunk[col], errors='coerce').astype('float32')
    chunk = chunk.replace([np.inf,-np.inf], np.nan)
    chunk['Attack_Type'] = labels.to_numpy()
    chunk['Day'] = info['day']
    info['rows'] = int(len(chunk))
    parts.append(chunk)
    del labels
    gc.collect()

raw = pd.concat(parts, ignore_index=True)
del parts, chunk
feature_cols = sorted(c for c in raw.columns if c not in ('Attack_Type','Day'))
if len(feature_cols) != 78:
    raise ValueError(f'Expected 78 flow features as in the paper; found {len(feature_cols)}. Check dataset schema before continuing.')

# Use a feature-only stable fingerprint; no labels, sources or days enter the hash.
raw['_group'] = pd.util.hash_pandas_object(raw[feature_cols], index=False).to_numpy(dtype=np.uint64)
raw['_binary'] = (raw['Attack_Type'] != 'BENIGN').astype('int8')
N = len(raw)
print('Rows:',f'{N:,}','| Flow features:',len(feature_cols),'| Unique exact-feature groups:',f'{raw._group.nunique():,}')
print('Missing feature entries:', f"{int(raw[feature_cols].isna().sum().sum()):,}")
print('Duplicates by feature representation:',f'{N-raw._group.nunique():,}')
if N != 2_830_743:
    print('WARNING: row count differs from 2,830,743 reported in original paper; confirm provenance.')
print('\nClass counts:')
display(raw['Attack_Type'].value_counts().to_frame('events'))
print('\nDays x benign/attack counts:')
display(pd.crosstab(raw['Day'],raw['_binary']).rename(columns={0:'benign',1:'attack'}))

pd.DataFrame({'class':raw['Attack_Type'].value_counts().index,'n':raw['Attack_Type'].value_counts().values}).to_csv(OUTPUT/'class_counts.csv',index=False)
pd.crosstab(raw['Day'],raw['Attack_Type']).to_csv(OUTPUT/'day_attack_counts.csv')


# %% 3. Common model and evaluation helpers
train_params = {
    'objective':'binary', 'metric':'None', 'learning_rate':0.10,
    'num_leaves':31, 'max_bin':127, 'min_data_in_leaf':30,
    'device_type':'cpu', 'num_threads':NUM_THREADS,
    'seed':SEED, 'feature_fraction_seed':SEED, 'bagging_seed':SEED,
    'data_random_seed':SEED, 'deterministic':True, 'force_col_wise':True,
    'verbosity':-1,
}

def impute_from_train(train_idx,test_idx,features):
    train_x = raw.iloc[train_idx][features].copy()
    test_x = raw.iloc[test_idx][features].copy()
    med = train_x.median(numeric_only=True).fillna(0.0)
    train_x = train_x.fillna(med).fillna(0.0)
    test_x = test_x.fillna(med).fillna(0.0)
    if train_x.isna().values.any() or test_x.isna().values.any():
        raise ValueError('Unexpected NaNs after train-only imputation')
    return train_x, test_x, med

def binary_experiment(name, train_idx, test_idx, features, round_count=BOOSTING_ROUNDS):
    start=time.time()
    ytr = raw.iloc[train_idx]['_binary'].to_numpy(dtype=np.int8)
    yte = raw.iloc[test_idx]['_binary'].to_numpy(dtype=np.int8)
    if np.unique(ytr).size!=2 or np.unique(yte).size!=2:
        raise ValueError(f'{name}: binary ROC-AUC impossible because a train/test split contains only one label')
    xtr, xte, med = impute_from_train(train_idx, test_idx, features)
    # No validation/test data is fed to training.
    data = lgb.Dataset(xtr,label=ytr,feature_name=list(features),free_raw_data=True)
    model = lgb.train(train_params, data, num_boost_round=round_count)
    scores = model.predict(xte, num_threads=NUM_THREADS)
    result = {
        'protocol':name, 'roc_auc':float(roc_auc_score(yte,scores)),
        'average_precision':float(average_precision_score(yte,scores)),
        'n_train':int(len(train_idx)), 'n_test':int(len(test_idx)),
        'n_train_attack':int(ytr.sum()),'n_test_attack':int(yte.sum()),
        'test_attack_prevalence':float(yte.mean()),
        'n_features':len(features),'rounds':round_count,
        'runtime_seconds':round(time.time()-start,2),
        'model': 'LightGBM binary CPU with train-only median imputation',
    }
    if SAVE_EVENT_SCORES:
        np.savez_compressed(OUTPUT/'scores'/f'{name}.npz',labels=yte,scores=np.asarray(scores,dtype=np.float32))
    del data,model,xtr,xte,med,ytr,yte,scores
    gc.collect()
    return result

def exact_overlap_count(train_idx,test_idx):
    left=raw.iloc[train_idx]['_group'].to_numpy(dtype=np.uint64)
    right=raw.iloc[test_idx]['_group'].to_numpy(dtype=np.uint64)
    return int(np.isin(right,np.unique(left)).sum())

def drop_training_overlap(train_idx,test_idx):
    # Test never contains the same feature fingerprint as an included training record.
    test_groups = np.unique(raw.iloc[test_idx]['_group'].to_numpy(dtype=np.uint64))
    train_groups = raw.iloc[train_idx]['_group'].to_numpy(dtype=np.uint64)
    keep = ~np.isin(train_groups,test_groups)
    return train_idx[keep],int((~keep).sum())

def write_json(path,payload):
    with open(path,'w',encoding='utf-8') as fd:
        json.dump(payload,fd,indent=2,ensure_ascii=False)


# %% 4. Random group-disjoint split and feature ablation
all_idx=np.arange(N,dtype=np.int64)
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=SEED)
random_train_idx,random_test_idx = next(splitter.split(all_idx,groups=raw['_group'].to_numpy(dtype=np.uint64)))
assert exact_overlap_count(random_train_idx,random_test_idx)==0
print('Random group split: train',len(random_train_idx),'test',len(random_test_idx))

baseline = binary_experiment('random_split',random_train_idx,random_test_idx,feature_cols)
print('Random split:',baseline)
write_json(OUTPUT/'random_split.json',baseline)

ablate_cols=['Destination Port','Init_Win_bytes_forward']
missing=[f for f in ablate_cols if f not in feature_cols]
if missing:
    raise ValueError('Missing specified paper ablation feature(s): '+', '.join(missing))
ablated_features=[f for f in feature_cols if f not in ablate_cols]
ablation=binary_experiment('feature_ablation',random_train_idx,random_test_idx,ablated_features)
ablation['removed_features']=ablate_cols
ablation['uses_same_split_as_random_baseline']=True
write_json(OUTPUT/'feature_ablation.json',ablation)
print('Feature ablation:',ablation)


# %% 5. Cross-day comparison
tr_days=['Monday','Tuesday','Wednesday']
te_days=['Thursday','Friday']
train_day_idx=np.flatnonzero(raw['Day'].isin(tr_days).to_numpy())
test_day_idx=np.flatnonzero(raw['Day'].isin(te_days).to_numpy())
train_g=raw.iloc[train_day_idx]['_group'].to_numpy(dtype=np.uint64)
test_g=raw.iloc[test_day_idx]['_group'].to_numpy(dtype=np.uint64)
test_keep=~np.isin(test_g,np.unique(train_g))
removed_cross_day=int((~test_keep).sum())
test_day_idx=test_day_idx[test_keep]
assert exact_overlap_count(train_day_idx,test_day_idx)==0
cross_day=binary_experiment('cross_day',train_day_idx,test_day_idx,feature_cols)
cross_day.update({'train_days':tr_days,'test_days':te_days,'identical_test_rows_removed':removed_cross_day,
                  'interpretation':'composite day + attack-family distribution shift, not isolated temporal drift'})
write_json(OUTPUT/'cross_day.json',cross_day)
print('Cross-day:',cross_day)
print('Test rows removed because exact features appeared during earlier days:',removed_cross_day)

train_attack_types=set(raw.iloc[train_day_idx]['Attack_Type'].unique())-{'BENIGN'}
test_attack_types=set(raw.iloc[test_day_idx]['Attack_Type'].unique())-{'BENIGN'}
overlap_types=sorted(train_attack_types & test_attack_types)
print('Attack families in both periods:',overlap_types)
if not overlap_types:
    print('WARNING: no attack classes overlap train/test periods. Cross-day AUC is strongly confounded by unseen-attack composition.')


# %% 6. Leave-one-attack-out evaluation
benign_idx=np.flatnonzero((raw['_binary'].to_numpy()==0))
benign_groups=raw.iloc[benign_idx]['_group'].to_numpy(dtype=np.uint64)
benign_local=np.arange(len(benign_idx))
ben_split=GroupShuffleSplit(n_splits=1,test_size=TEST_FRACTION,random_state=SEED)
ben_train_local,ben_test_local=next(ben_split.split(benign_local,groups=benign_groups))
ben_train_idx=benign_idx[ben_train_local]
ben_test_idx=benign_idx[ben_test_local]
assert exact_overlap_count(ben_train_idx,ben_test_idx)==0
print('Held-out benign groups: training',len(ben_train_idx),'testing',len(ben_test_idx))

attack_names=sorted(a for a in raw['Attack_Type'].unique() if a!='BENIGN')
attack_labels=raw['Attack_Type'].to_numpy()
loao_results=[]
for step,attack in enumerate(attack_names,1):
    print(f'[{step}/{len(attack_names)}] Holding out {attack} ...',flush=True)
    attack_idx=np.flatnonzero(attack_labels==attack)
    other_attacks_idx=np.flatnonzero((raw['_binary'].to_numpy()==1) & (attack_labels!=attack))
    train_idx=np.concatenate((ben_train_idx,other_attacks_idx))
    test_idx=np.concatenate((ben_test_idx,attack_idx))
    train_idx,drop_count=drop_training_overlap(train_idx,test_idx)
    assert exact_overlap_count(train_idx,test_idx)==0
    res=binary_experiment(f'loao_{step:02d}',train_idx,test_idx,feature_cols)
    res.update({'held_out_attack':attack,'n_held_out_attack':len(attack_idx),
                'n_held_out_benign':len(ben_test_idx),'removed_training_rows_for_overlap':drop_count})
    loao_results.append(res)
    pd.DataFrame(loao_results).to_csv(OUTPUT/'leave_one_attack_out.csv',index=False)
    print('  AUC:',round(res['roc_auc'],5),'| attack samples:',len(attack_idx),'| overlap exclusions:',drop_count,flush=True)
    del attack_idx,other_attacks_idx,train_idx,test_idx
    gc.collect()

print('Completed leave-one-attack-out:')
display(pd.DataFrame(loao_results)[['held_out_attack','n_held_out_attack','roc_auc','average_precision']])


# %% 7. Multiclass classification
counts=raw['Attack_Type'].value_counts()
valid=set(counts[counts>100].index)
mc_idx=np.flatnonzero(raw['Attack_Type'].isin(valid).to_numpy())
mc_groups=raw.iloc[mc_idx]['_group'].to_numpy(dtype=np.uint64)
mc_labels=raw.iloc[mc_idx]['Attack_Type'].to_numpy()
classes=sorted(valid)
classes_set=set(classes)
mc_train_idx=mc_test_idx=None
for attempt in range(15):
    gs=GroupShuffleSplit(n_splits=1,test_size=TEST_FRACTION,random_state=SEED+attempt)
    tr_local,te_local=next(gs.split(np.arange(len(mc_idx)),groups=mc_groups))
    if set(mc_labels[tr_local])==classes_set and set(mc_labels[te_local])==classes_set:
        mc_train_idx,mc_test_idx=mc_idx[tr_local],mc_idx[te_local]
        break
if mc_train_idx is None:
    raise RuntimeError('Could not obtain a group-disjoint multiclass split containing every retained class in both partitions.')
assert exact_overlap_count(mc_train_idx,mc_test_idx)==0
label_ids={name:j for j,name in enumerate(classes)}
ytr=np.array([label_ids[v] for v in raw.iloc[mc_train_idx]['Attack_Type']],dtype=np.int32)
yte=np.array([label_ids[v] for v in raw.iloc[mc_test_idx]['Attack_Type']],dtype=np.int32)
xtr,xte,med=impute_from_train(mc_train_idx,mc_test_idx,feature_cols)

mc_params=dict(train_params)
mc_params.update({'objective':'multiclass','num_class':len(classes),'metric':'None',
                  'min_data_in_leaf':200,'min_gain_to_split':0.1})
start=time.time()
mc_model=lgb.train(mc_params,lgb.Dataset(xtr,label=ytr,feature_name=feature_cols),num_boost_round=BOOSTING_ROUNDS)
prob=mc_model.predict(xte,num_threads=NUM_THREADS)
if prob.shape[1]!=len(classes):
    raise AssertionError(f'Multi output has {prob.shape[1]} columns, expected {len(classes)}')
pred=np.argmax(prob,axis=1)
report=classification_report(yte,pred,labels=list(range(len(classes))),
                             target_names=classes,zero_division=0,output_dict=True)
summary={'protocol':'multiclass','classes':classes,'num_class':len(classes),
         'n_train':len(mc_train_idx),'n_test':len(mc_test_idx),'removed_classes':sorted(set(counts.index)-valid),
         'accuracy':float(accuracy_score(yte,pred)),
         'macro_f1':float(f1_score(yte,pred,labels=list(range(len(classes))),average='macro',zero_division=0)),
         'weighted_f1':float(f1_score(yte,pred,average='weighted',zero_division=0)),
         'rounds':BOOSTING_ROUNDS,'runtime_seconds':round(time.time()-start,2)}
write_json(OUTPUT/'multiclass.json',summary)
pd.DataFrame(report).T.to_csv(OUTPUT/'multiclass_classification_report.csv')
pd.DataFrame(confusion_matrix(yte,pred,labels=list(range(len(classes)))),index=classes,columns=classes).to_csv(OUTPUT/'multiclass_confusion_matrix.csv')
if SAVE_EVENT_SCORES:
    np.savez_compressed(OUTPUT/'scores'/'multiclass_predictions.npz',labels=yte,predicted=pred)
print('Multiclass:',{k:v for k,v in summary.items() if k!='classes'})
display(pd.DataFrame(report).T)
del xtr,xte,med,mc_model,prob,pred,ytr,yte,mc_train_idx,mc_test_idx
_ = gc.collect()


# %% 8. Export results and provenance
results=[baseline,ablation,cross_day]
results.extend(loao_results)
pd.DataFrame(results).to_csv(OUTPUT/'all_binary_experiments.csv',index=False)
meta={
    'experiment':'CIC-IDS2017 evaluation under changing data distributions',
    'status':'single-seed empirical benchmark; refer to the recorded metrics and limitations',
    'dataset':'CIC-IDS2017 Kaggle mirror chethuhn/network-intrusion-dataset',
    'dataset_files':source_files,
    'n_original_rows':N, 'n_features':len(feature_cols),'feature_names':feature_cols,
    'feature_only_unique_fingerprints':int(raw['_group'].nunique()),
    'preprocessing':'infinity->missing before split; medians fit separately on train only',
    'exact_duplicate_policy':'group-disjoint random and benign holdouts; disjoint cross-day/test using fingerprints',
    'random_seed':SEED,'boosting_rounds':BOOSTING_ROUNDS,
    'lightgbm_params_binary':train_params,
    'cross_day_caveat':'Attack types differ across days; not an isolated temporal drift estimate',
    'environment':{'python':sys.version,'platform':platform.platform(),
                   'numpy':np.__version__,'pandas':pd.__version__,
                   'lightgbm':lgb.__version__,'scikit_learn':sklearn.__version__},
}
write_json(OUTPUT/'run_metadata.json',meta)

lines=['# IDS evaluation — results summary','',
       '**Single experimental run. All metrics are conditional on the described data splits and sampling policy.**','',
       '| Protocol | ROC-AUC | Average precision | Train N | Test N |',
       '|---|---:|---:|---:|---:|']
for item in (baseline,ablation,cross_day):
    lines.append(f"| {item['protocol']} | {item['roc_auc']:.6f} | {item['average_precision']:.6f} | {item['n_train']:,} | {item['n_test']:,} |")
lines+=['','## Unseen attack families','',
        '| Held-out attack | Samples | ROC-AUC |','|---|---:|---:|']
for item in loao_results:
    lines.append(f"| {item['held_out_attack']} | {item['n_held_out_attack']:,} | {item['roc_auc']:.6f} |")
lines+=['',f"**Multiclass:** {len(classes)} classes; accuracy {summary['accuracy']:.4f}; macro F1 {summary['macro_f1']:.4f}.",
        '', '## Interpretation / limitations',
        '- Training-only median imputation; exact duplicate groups excluded across splits.',
        '- The random split uses exact-feature groups and is not a conventional row-wise random split.',
        '- Cross-day evaluation changes both capture day and attack-family support; causal temporal-drift claims are not warranted.',
        '- Leave-one-attack-out uses disjoint benign train/test groups, and its test attack proportions differ by category.',
        '- Rare attacks can have very small sample sizes; report support and uncertainty.',
        '- Multiclass evaluation excludes labels with 100 or fewer records; 12 classes remain in this dataset.',
        '- Single seed; additional seeds and confidence intervals are needed for stronger generalization claims.',
        '', '**Interpretation:** measured discrimination varies with protocol; cross-day behavior is confounded by attack-type composition.']
(OUTPUT/'RESULTS_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('All five experiment groups finished. Files:')
for p in sorted(OUTPUT.iterdir()):
    print(p.name, f'{p.stat().st_size/1024**2:.2f} MiB' if p.is_file() else '(directory)')


# %% 9. Export the run for inspection
from zipfile import ZipFile, ZIP_DEFLATED
zip_file=OUTPUT.parent/'IDS_Evaluation_Results.zip'
with ZipFile(zip_file,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(OUTPUT.rglob('*')):
        if p.is_file():
            z.write(p,arcname=p.relative_to(OUTPUT).as_posix())
with ZipFile(zip_file) as z:
    bad=z.testzip()
    if bad:
        raise RuntimeError('ZIP archive failed integrity check: '+bad)
print(f'ZIP ready: {zip_file} ({zip_file.stat().st_size/1024**2:.2f} MiB)')
display(FileLink(str(zip_file)))

