"""Verify Accel-Sim correlation exports, retaining zero-reference absolute errors.

Run from the unpacked artifact root. Only standard Python 3 is required.
The name column in official raw CSVs contains unquoted commas. Parse the
three numeric fields from the right, then strip the correlator's annotations.
"""
from pathlib import Path
import csv
import json
from statistics import mean

ROOT = Path(__file__).resolve().parent
RATES = {'occupancy', 'l2-write-hitrate', 'l2-read-hitrate'}


def read(folder, kind):
    path = ROOT / folder
    data = {}
    for p in sorted(path.glob('*.' + kind + '.raw.csv')):
        key = p.name.split('.')[0]
        assert key not in data, p
        data[key] = d = {}
        for line in p.read_text().splitlines()[2:]:
            if not line.strip():
                continue
            label, hw, sim, _ = line.rsplit(',', 3)
            label = label.split(' (Err=')[0]
            assert label not in d, (p, label)
            d[label] = float(hw), float(sim)
    assert data, folder
    return data


def summary(folder):
    report = json.loads((ROOT / folder / 'summary.json').read_text())
    assert not report['errors'] and len(report['configs']) == 1, folder
    cfg = next(iter(report['configs'].values()))
    assert not cfg['kernel_mismatch'] and not cfg['no_hw_reference'], folder
    assert cfg['hw_device'] == 'NVIDIA GeForce RTX 4090'
    return cfg['stats']


def csv_out(file, header, rows):
    with (ROOT / file).open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def percentage(delta, ref):
    return round(delta * 100 / ref, 6) if ref else ''


def exact(rows, n, key):
    assert len(rows) == n, (key, len(rows), n)
    mismatch = {i: v for i, v in rows.items() if v[0] != v[1]}
    assert not mismatch, (key, list(mismatch.items())[:5])
    print(key, n, 'exact, including zero references')


def check_probes():
    cases = []
    for folder, metric, n in [
            ('edge', 'l2-read-misses', 20),
            ('probe_normal', 'l1-store-tag-misses', 24),
            ('probe_line', 'l1-store-tag-misses', 24),
            ('probe_store', 'l1-store-tag-misses', 21),
            ('probe_mixed', 'l1-store-tag-misses', 32)]:
        rows = read(folder, 'kernel')[metric]
        exact(rows, n, folder)
        cases.extend([folder, k, metric, h, s] for k, (h, s) in rows.items())
    csv_out('probe-results.csv', ['probe', 'launch', 'metric', 'hardware', 'simulator'], cases)


def compare(kind, model, tagged):
    stages = ['baseline', 'memset', 'sectors']
    old = [read(f, kind) for f in stages]
    base = read(model, kind)
    repeat = read(model + '_repeat', kind)
    aux = read(tagged, kind)
    other = read(tagged + '_repeat', kind)
    stats = summary(model)
    stats.update(summary(tagged))
    summary(model + '_repeat')
    more = summary(tagged + '_repeat')
    assert set(base) <= set(repeat)
    for stock, instrumented in [(base, aux), (repeat, other)]:
        assert set(instrumented) == set(stock) | {'l1-store-tag-misses', 'l1-store-tag-hits'}
        for metric in stock:
            assert stock[metric] == instrumented[metric], ('instrumentation changed results', metric)
    extra = set(other) - set(aux)
    for m in sorted(extra):
        aux[m] = other[m]
        stats[m] = more[m]
    print(kind, 'all', len(base), 'original plots preserved across both builds')
    totals, rows = [], []
    for metric, pairs in aux.items():
        second = other[metric]
        assert set(pairs) == set(second), (metric, 'repeat')
        if metric in ('l2-read-misses','l1readaccess','l1writeaccess'):
            count = 193 if kind == 'kernel' else 10
            exact(pairs, count, metric)
            exact(second, count, metric + ' repeat')
        errors, refs, sims, repeats = [], [], [], []
        for name, (hw, sim) in pairs.items():
            hw2, sim2 = second[name]
            assert sim == sim2, (metric, name)
            prev = [d.get(metric, {}).get(name, (None, ''))[1] for d in old]
            rows.append([name.split('-rodinia-')[0], name, metric, 'repeat only' if metric in extra else 'primary', hw, hw2 if metric not in extra else '', *prev, sim,
                         round(sim-hw, 5), round(abs(sim-hw), 5), percentage(sim-hw, hw),
                         percentage(sim-hw2, hw2) if metric not in extra else ''])
            errors.append(abs(sim-hw))
            refs.append(hw)
            sims.append(sim)
            repeats.append(hw2)
        aggregate = mean if metric in RATES else sum
        s, h, r = map(aggregate, (sims, refs, repeats))
        totals.append([metric, len(pairs), 'mean (%)' if metric in RATES else 'sum',
                       'repeat only' if metric in extra else 'primary', round(h, 4), round(r, 4) if metric not in extra else '', round(s, 4), round(s-h, 4),
                       percentage(s-h, h), percentage(s-r, r) if metric not in extra else '', errors.count(0),
                       sum(x == 0 and y != 0 for x, y in pairs.values()),
                       round(sum(errors), 4), percentage(sum(errors), sum(refs)),
                       stats[metric]['mean_abs_err_pct'], stats[metric]['correl']])
    csv_out('launches.csv' if kind == 'kernel' else 'comparison.csv',
            ['app','identifier','metric','hw_source','hardware','hw_repeat',*stages,'final',
             'delta','absolute_delta','error_pct','repeat_error_pct'], rows)
    csv_out(kind + '-summary.csv', ['metric','n','aggregation','hw_source','hw','repeat','sim',
            'delta','pooled_error_pct','repeat_error_pct','exact','false_positive_at_zero',
            'sum_absolute_delta','weighted_absolute_error_pct','official_kernel_MAPE_pct',
            'official_kernel_Pearson_r'], totals)



def controls():
    # Never use the correlator's relative error for a zero reference.
    new = read('instrumented', 'kernel')
    old = read('width_control', 'kernel')
    rows = []
    for key in ('l1readaccess','l1-read-misses','l2-read-transactions','l2-read-misses','warp-inst'):
        assert len(old[key]) == 4
        for label,(h,before) in old[key].items():
            ref,after = new[key][label]
            assert h == ref
            if key != 'warp-inst':
                assert h == after
            rows.append([key,label,h,before,after])
    csv_out('signed-width-control.csv',['metric','identifier','hw','old_parser','new_parser'],rows)
    print('Same-trace NN control verified across four launches')
    before = read('paired_init','kernel')['l2-read-misses']
    after = read('memset','kernel')['l2-read-misses']
    keys = [k for k in before if k.startswith('streamcluster-')]
    assert len(keys) == 130 and all(before[k][0] == after[k][0] for k in keys)
    totals = [sum(abs(d[k][0]-d[k][1]) for k in keys) for d in (before,after)]
    assert totals == [637,0], totals
    print('Same-trace Streamcluster absolute errors',totals)
    a,b = [(ROOT / f).read_text().splitlines() for f in ('AmpBefore.csv','AmpAfter.csv')]
    assert len(a) == len(b)
    ignore = ('Accel-Sim-build','GPGPU-Sim-build','gpgpu_simulation_time',
              'gpgpu_simulation_rate','gpgpu_silicon_slowdown')
    for i,(x,y) in enumerate(zip(a,b)):
        if x != y:
            assert x.startswith('RTX3070-SASS,') and a[i-2].startswith(ignore), i
    print('RTX3070-SASS compatibility check passed excluding metadata and host runtime')

if __name__ == '__main__':
    controls()
    check_probes()
    for kind in ('kernel','app'):
        compare(kind, 'stock', 'instrumented')
