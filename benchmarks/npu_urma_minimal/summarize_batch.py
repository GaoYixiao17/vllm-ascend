#!/usr/bin/env python3
"""Validate complete batch logs and export raw samples and percentile summaries."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize(paths, output):
    rows, summaries = [], []
    for path in paths:
        text = path.read_text()
        if 'FAIL ' in text or 'CLIENT_CLEANUP stop_qp rc=0' not in text:
            raise ValueError(f'{path}: failed or incomplete run')
        samples = []
        for line in text.splitlines():
            if not line.startswith('BATCH '):
                continue
            row = dict(item.split('=', 1) for item in line.split()[1:])
            row = {key: (value if key == 'op' else float(value) if key == 'host_us' else int(value))
                   for key, value in row.items()}
            if any(row[k] != v for k, v in dict(n=4096, completed=4096, stage=3, status=0, substatus=0).items()):
                raise ValueError(f'{path}: invalid completion {row}')
            row['log'] = path.name
            rows.append(row)
            samples.append(row)
        for op in ('READ', 'WRITE'):
            selected = [r for r in samples if r['op'] == op and not r['warmup']]
            if not selected or f'PASS BATCH {op} n=4096 repeats={len(selected)} warmup=3 payload_and_guards_verified' not in text:
                raise ValueError(f'{path}: missing verification for {op}')
            if [r['iteration'] for r in selected] != list(range(3, 3 + len(selected))):
                raise ValueError(f'{path}: missing iteration')
            values = [r['host_us'] for r in selected]
            median = statistics.median(values)
            summaries.append(dict(log=path.name, op=op, window=selected[0]['window'], aivs=selected[0].get('aivs',1), samples=len(values),
                                  p50_us=median, p95_us=percentile(values, .95), min_us=min(values), max_us=max(values),
                                  mean_us=statistics.mean(values), miops=4096/median, payload_GB_s=4096*576/median/1000))
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('samples', rows), ('summary', summaries)]:
        with (output / f'{name}.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.logs, args.output)
