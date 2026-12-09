"""Train one-factor sensitivity conditions and select by mean validation MAE."""

import argparse
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--sweep', default='configs/sensitivity.json')
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--factor', required=True)
    parser.add_argument('--variant', choices=['cica', 'uniform'], default='cica')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    spec = json.loads(Path(args.sweep).read_text(encoding='utf-8'))
    selection = spec.get('selection', 'validation_mae')
    if selection != 'validation_mae':
        parser.error('Sweep selection must use validation_mae')
    factors = spec['one_factor_at_a_time'] | spec.get('additional_training_conditions', {})
    values = factors.get(args.factor)
    if not values:
        parser.error(f'No candidates for sensitivity factor {args.factor!r}')
    seeds = spec['seeds']
    output = Path(args.output)
    summary_path = output / 'sweep_summary.json'
    if summary_path.exists():
        raise FileExistsError(f'Sweep summary already exists at {summary_path}')

    candidates = []
    for value in values:
        run = output / f'{args.factor}_{value}'
        subprocess.run([
            sys.executable, '-m', 'cica', 'train',
            '--config', args.config, '--data', args.data, '--output', str(run),
            '--device', args.device, '--variant', args.variant,
            '--seeds', *map(str, seeds), '--set', args.factor + '=' + json.dumps(value),
        ], check=True)
        validation_mae = {
            str(seed): json.loads((run / f'seed_{seed}' / 'validation_metrics.json')
                                  .read_text(encoding='utf-8'))['mae']
            for seed in seeds
        }
        candidates.append(dict(value=value, run=run.name,
                               validation_mae_by_seed=validation_mae,
                               mean_validation_mae=fmean(validation_mae.values())))

    best = min(candidates, key=lambda row: row['mean_validation_mae'])
    summary = dict(factor=args.factor, variant=args.variant, seeds=seeds,
                   selection=selection, selected_value=best['value'], candidates=candidates)
    with summary_path.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Selected {args.factor}={best['value']} by mean validation MAE "
          f"({best['mean_validation_mae']:.6f})")


if __name__ == '__main__':
    main()
