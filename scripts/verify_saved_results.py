#!/usr/bin/env python3
"""Recompute published IDS metrics from the preserved per-event predictions.

This checks scores and reported metrics, not the original dataset itself.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
rows = pd.read_csv(RESULTS/'all_binary_experiments.csv')
tol = 1e-6
for _, row in rows.iterrows():
    name = row['protocol']
    file = RESULTS/'scores'/f'{name}.npz'
    if not file.exists():
        raise FileNotFoundError(f'Missing prediction evidence: {file}')
    with np.load(file) as arrays:
        y = arrays['labels']
        score = arrays['scores']
    if len(y)!=int(row['n_test']) or len(score)!=len(y):
        raise AssertionError(f'{name}: test event-count mismatch')
    roc = roc_auc_score(y, score)
    ap = average_precision_score(y, score)
    if abs(roc - float(row['roc_auc'])) > tol or abs(ap - float(row['average_precision'])) > tol:
        raise AssertionError(f'{name}: stored metrics differ (roc={roc}, ap={ap})')
    print(f'OK: {name:17s} ROC-AUC {roc:.6f}  AP {ap:.6f}  N {len(y):,}')

mc = json.loads((RESULTS/'multiclass.json').read_text())
with np.load(RESULTS/'scores'/'multiclass_predictions.npz') as arrays:
    y=arrays['labels']
    pred=arrays['predicted']
if len(y)!=int(mc['n_test']):
    raise AssertionError('Multiclass test count mismatch')
acc=accuracy_score(y,pred)
macro=f1_score(y,pred,average='macro',labels=list(range(mc['num_class'])),zero_division=0)
if abs(acc-float(mc['accuracy']))>tol or abs(macro-float(mc['macro_f1']))>tol:
    raise AssertionError('Multiclass metric mismatch')
print(f'OK: 12-class evaluation  accuracy={acc:.6f} macro-F1={macro:.6f} N={len(y):,}')
print(f'SUCCESS: {len(rows)} binary experiments and multiclass scores agree with saved metrics.')
