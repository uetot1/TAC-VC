"""Recompute the thesis tracking BD-rate tables from the final 378-row tracking CSV selection."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from dcvc_rt.src.utils import bd_rate as bd

METHODS = ('JM19.0', 'HM16.25', 'SVC', 'DCVC-RT', 'VNVC', 'TAC-VC')
SEQS = ('0002', '0006', '0007', '0008', '0010', '0013', '0014', '0016', '0018')
METRICS = ('HOTA', 'IDF1')


def calculate(source):
    groups = collections.defaultdict(list)
    keys = set()
    with source.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['role'] != 'tracking':
                continue
            sequence = row['sequence'].split('_')[-1]
            method = row['method']
            key = (sequence, method, row['QP_or_rate_point'])
            expected_rate = 'Estimated BPP' if method == 'SVC' else 'Actual BPP'
            if sequence not in SEQS or method not in (*METHODS, 'VTM17.0') or key in keys:
                raise ValueError(f'Unexpected or duplicate tracking point: {key}')
            if row['rate_used'] != expected_rate:
                raise ValueError(f'Wrong BPP definition for {key}')
            keys.add(key)
            rate = float(row['BPP_used'])
            quality = {metric: float(row[f'{metric}_percent']) for metric in METRICS}
            if not math.isfinite(rate) or rate <= 0 or not all(0 <= q <= 100 for q in quality.values()):
                raise ValueError(f'Invalid rate or tracking metric for {key}')
            groups[sequence, method].append({'rate': rate, **quality})
    if len(groups) != 63 or any(len(points) != 6 for points in groups.values()):
        raise ValueError('Expected nine sequences, seven codecs and six tracking points per curve')

    values = {metric: {} for metric in METRICS}
    for metric in METRICS:
        for sequence in SEQS:
            values[metric][sequence] = {}
            anchor_rate, anchor_quality = pareto_curve(groups[sequence, 'VTM17.0'], metric)
            for method in METHODS:
                rate, quality = pareto_curve(groups[sequence, method], metric)
                values[metric][sequence][method] = verify_bd_rate(anchor_rate, anchor_quality, rate, quality)
    means = {
        metric: {method: statistics.mean(values[metric][seq][method] for seq in SEQS) for method in METHODS}
        for metric in METRICS
    }
    return values, means


def pareto_curve(points, metric):
    points = sorted(points, key=lambda point: point['rate'])
    rates, qualities = bd.pareto_front([p['rate'] for p in points], [p[metric] for p in points])
    if len(rates) != 6:
        raise ValueError(f'Expected six Pareto points for {metric}')
    return rates, qualities


def verify_bd_rate(anchor_rate, anchor_quality, rate, quality):
    low = max(anchor_quality.min(), quality.min())
    high = min(anchor_quality.max(), quality.max())
    if high <= low:
        raise ValueError('The curves have no overlapping quality interval')
    result = bd.compute_bd_rate(anchor_rate, anchor_quality, rate, quality)
    anchor = PchipInterpolator(anchor_quality, np.log(anchor_rate))
    candidate = PchipInterpolator(quality, np.log(rate))
    knots = sorted({q for q in (*anchor_quality, *quality) if low < q < high})
    integral = quad(lambda q: float(candidate(q) - anchor(q)), low, high, epsabs=1e-9, points=knots)[0]
    independent = 100 * np.expm1(integral / (high - low))
    fractional = bd.compute_bd_rate(anchor_rate, anchor_quality / 100, rate, quality / 100)
    if abs(result - independent) >= 1e-6 or abs(result - fractional) >= 1e-8:
        raise ValueError('BD-rate verification disagrees with the shared implementation')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    arguments = parser.parse_args()
    values, means = calculate(arguments.csv)
    with arguments.out.open('x', encoding='utf8') as stream:
        json.dump({'BD_rate': values, 'mean': means}, stream, indent=2, allow_nan=False)
