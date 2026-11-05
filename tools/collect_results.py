"""Collect GLCNet evaluation results from one or more directories into ranked and averaged tables.

Reads the JSONL rows of `eval_results.jsonl` (each run's result row, written by train.py at the end of
training, plus any standalone eval.py rows) and `epochs_eval.jsonl` (train.py's per-epoch inline evaluation),
found by walking every given path. Any number of paths is accepted -- a single run dir, a cell, a whole
experiment group, or a mix.

Two views are produced:
  * ranking  -- one row per run (its best evaluation by the ranking metric), sorted best first
  * summary  -- one row per cell: mean +- std (ddof=1) over that cell's runs, so a repeated
                experiment reports a spread instead of a single lucky number

Rows with status != 'ok' never enter the statistics: eval.py records a failed evaluation as
mAP=0 so checkpoint selection keeps working, and silently averaging those zeros would corrupt
every number downstream. They are counted and reported separately.

Usage:
  python tools/collect_results.py ckpts/                                   # this repo's runs
  python tools/collect_results.py ../exps/exps_now/<group>                 # a whole group
  python tools/collect_results.py cellA cellB --metric top1 --format latex
  python tools/collect_results.py ckpts/ --source train --out /tmp/curve.md
"""
import argparse
import json
import os
import statistics
import sys

LOG_FILES = {'eval': 'eval_results.jsonl', 'train': 'epochs_eval.jsonl'}
METRICS = ['mAP', 'top1', 'top5', 'top10', 'det_recall', 'det_ap']
# Fields that define the evaluation protocol: rows differing in any of them are NOT comparable
# (e.g. a use_gt upper-bound run would silently win a group's "best" slot).
PROTOCOL_KEYS = ('cbgm', 'use_gt', 'gallery_size', 'task')


def load_records(roots, source):
    """Walk every root and return all rows from the requested log file(s)."""
    wanted = set(LOG_FILES.values()) if source == 'both' else {LOG_FILES[source]}
    records, files = [], []
    for root in roots:
        if os.path.isfile(root):
            paths = [root]
        else:
            paths = [os.path.join(d, f)
                     for d, _, fs in os.walk(root) for f in fs if f in wanted]
        for path in sorted(paths):
            files.append(path)
            with open(path) as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f'[collect] skipping {path}:{line_no}: {e}', file=sys.stderr)
    return records, files


def best_per_run(records, metric, group_key):
    """Best row per (group, run_dir), keyed so repeated runs of one cell stay separable."""
    best = {}
    for r in records:
        if r.get('status') != 'ok' or r.get(metric) is None:
            continue
        key = (r.get(group_key) or '?', r.get('run_dir') or '?')
        if key not in best or r[metric] > best[key][metric]:
            best[key] = r
    return best


def summarize(best, metric):
    """mean +- std over the runs of each group; std is None for a single run (ddof=1)."""
    by_group = {}
    for (group, _run), row in best.items():
        by_group.setdefault(group, []).append(row)
    summary = []
    for group, rows in sorted(by_group.items()):
        values = [r[metric] for r in rows]
        summary.append({
            'group': group,
            'n_runs': len(values),
            'mean': statistics.mean(values),
            'std': statistics.stdev(values) if len(values) > 1 else None,
        })
    return sorted(summary, key=lambda s: s['mean'], reverse=True)


def protocol_warnings(records, group_key):
    """One warning per group whose ok-rows mix protocol-defining fields (not comparable)."""
    by_group = {}
    for r in records:
        if r.get('status') != 'ok':
            continue
        by_group.setdefault(r.get(group_key) or '?', []).append(r)
    warnings = []
    for group, rows in sorted(by_group.items()):
        mixed = {}
        for key in PROTOCOL_KEYS:
            values = sorted({repr(r.get(key)) for r in rows})
            if len(values) > 1:
                mixed[key] = values
        if mixed:
            details = '; '.join(f'{k}={v}' for k, v in sorted(mixed.items()))
            warnings.append(f"group '{group}' mixes evaluation protocols ({details}) — "
                            f"its best/mean numbers compare rows that are not comparable.")
    return warnings


def _fmt(value, pct=True):
    if value is None:
        return '-'
    return f'{value * 100:.2f}' if pct else f'{value:.4f}'


def render_markdown(best, summary, metric, group_key, skipped, warnings=()):
    out = [f'# GLCNet results (ranking metric: {metric}, values in %)', '']
    out += [f'## Summary by {group_key} (mean +- std over runs, ddof=1)', '',
            f'| rank | {group_key} | runs | {metric} mean | std |',
            '|---|---|---|---|---|']
    for i, s in enumerate(summary, 1):
        std = '-' if s['std'] is None else f"{s['std'] * 100:.2f}"
        out.append(f"| {i} | {s['group']} | {s['n_runs']} | {_fmt(s['mean'])} | {std} |")

    out += ['', '## Per-run best evaluation', '',
            '| ' + ' | '.join([group_key, 'method', 'epoch', 'cbgm'] + METRICS + ['ckpt']) + ' |',
            '|' + '---|' * (5 + len(METRICS))]
    for row in sorted(best.values(), key=lambda r: r[metric], reverse=True):
        cells = [str(row.get(group_key) or '-'), str(row.get('method') or '-'),
                 str(row.get('epoch') if row.get('epoch') is not None else '-'),
                 'Y' if row.get('cbgm') else 'N']
        cells += [_fmt(row.get(m)) for m in METRICS]
        cells.append(os.path.basename(row.get('ckpt') or row.get('run_dir') or '-'))
        out.append('| ' + ' | '.join(cells) + ' |')

    if skipped:
        out += ['', f'> {skipped} row(s) with status != "ok" were excluded from all statistics.']
    for warning in warnings:
        out += ['', f'> WARNING: {warning}']
    return '\n'.join(out)


def render_latex(best, metric):
    """LaTeX-ish '&' rows, matching the sibling project's table convention."""
    header = ['Cell', 'Method', 'Epoch'] + METRICS
    lines = ['& ' + ' & '.join(header) + ' &']
    for row in sorted(best.values(), key=lambda r: r[metric], reverse=True):
        cells = [str(row.get('cell') or '-'), str(row.get('method') or '-'),
                 str(row.get('epoch') if row.get('epoch') is not None else '-')]
        cells += [_fmt(row.get(m)) for m in METRICS]
        lines.append('& ' + ' & '.join(cells) + ' &')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='+', help='Any number of dirs (or jsonl files) to scan.')
    parser.add_argument('--source', choices=['eval', 'train', 'both'], default='eval',
                        help="'eval' = eval_results.jsonl (each run's result row from train.py + standalone eval.py rows), "
                             "'train' = per-epoch inline evals.")
    parser.add_argument('--metric', default='mAP', choices=METRICS, help='Ranking metric.')
    parser.add_argument('--group-by', default='cell', choices=['cell', 'method', 'task'],
                        help='What repeated runs are averaged over.')
    parser.add_argument('--format', default='md', choices=['md', 'latex', 'both'])
    parser.add_argument('--out', default='', help='Write to this file instead of stdout.')
    args = parser.parse_args()

    records, files = load_records(args.roots, args.source)
    if not files:
        sys.exit(f'No {" or ".join(sorted(set(LOG_FILES.values())))} found under: {", ".join(args.roots)}')
    skipped = sum(1 for r in records if r.get('status') != 'ok')

    best = best_per_run(records, args.metric, args.group_by)
    if not best:
        sys.exit(f'Found {len(records)} row(s) in {len(files)} file(s) but none usable '
                 f'(status ok + non-null {args.metric}).')
    summary = summarize(best, args.metric)
    warnings = protocol_warnings(records, args.group_by)
    for warning in warnings:
        print(f'[collect] WARNING: {warning}', file=sys.stderr)

    parts = []
    if args.format in ('md', 'both'):
        parts.append(render_markdown(best, summary, args.metric, args.group_by, skipped, warnings))
    if args.format in ('latex', 'both'):
        parts.append(render_latex(best, args.metric))
    text = '\n\n'.join(parts)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')
        print(f'Wrote {args.out} ({len(records)} rows from {len(files)} file(s)).')
    else:
        print(text)
        print(f'\n[collect] {len(records)} rows from {len(files)} file(s); '
              f'{len(best)} run(s) ranked; {skipped} excluded.', file=sys.stderr)


if __name__ == '__main__':
    main()
