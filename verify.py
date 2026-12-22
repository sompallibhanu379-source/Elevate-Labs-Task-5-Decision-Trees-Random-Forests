"""Check the exported results with Python's standard library."""
import csv
from pathlib import Path
from statistics import mean
from math import isclose
from xml.etree import ElementTree

def read(name):
    with Path(__file__).with_name(name).open(newline='') as stream:
        return list(csv.DictReader(stream))

raw = read('heart.csv')
distinct = {}
for i, row in enumerate(raw):
    distinct.setdefault(tuple(row.values()), i)
assert len(raw) == 1025 and len(distinct) == 302
pred = read('predictions.csv')
assert len(pred) == len({r['original_row'] for r in pred}) == 61
for r in pred:
    i = int(r['original_row'])
    assert i in distinct.values() and r['actual'] == raw[i]['target']
for m in read('metrics.csv'):
    pairs = [(p['actual'], p[m['model']]) for p in pred]
    counts = [pairs.count((x,y)) for x in '01' for y in '01']
    assert counts == [int(m[key]) for key in ('TN','FP','FN','TP')]
    assert isclose((counts[0]+counts[3])/61, float(m['test_accuracy']))
folds = read('validation.csv')
for r in folds:
    assert isclose(mean(float(r[f'fold_{i}']) for i in range(1,6)),float(r['cv_mean']))
assert len(read('importance.csv')) == 13 and len(read('regression.csv')) == 2
assert ElementTree.parse(Path(__file__).with_name('tree.svg')).getroot().tag.endswith('svg')
print('Verified data counts, predictions, confusion matrices, accuracies, CV means and output files.')
