import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import run_sweep


class SweepTests(unittest.TestCase):
    def test_ranks_candidates_by_validation_mae_and_passes_variant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / 'sweep.json'
            output = root / 'runs'
            spec.write_text(json.dumps({
                'selection': 'validation_mae',
                'seeds': [11, 23],
                'one_factor_at_a_time': {'model.eta': [0.0, 1.0]},
            }), encoding='utf-8')
            validation = {0.0: (0.4, 0.8), 1.0: (0.5, 0.6)}

            def train(command, *, check):
                self.assertTrue(check)
                self.assertEqual(command[command.index('--variant') + 1], 'uniform')
                run = Path(command[command.index('--output') + 1])
                factor = json.loads(command[-1].split('=', 1)[1])
                for seed, mae in zip((11, 23), validation[factor]):
                    seed_dir = run / f'seed_{seed}'
                    seed_dir.mkdir(parents=True)
                    (seed_dir / 'validation_metrics.json').write_text(
                        json.dumps({'mae': mae}), encoding='utf-8')
                    (seed_dir / 'test_metrics.json').write_text(
                        json.dumps({'mae': 0.1 if factor == 0.0 else 1.0}), encoding='utf-8')

            args = ['run_sweep.py', '--sweep', str(spec), '--config', 'config.json',
                    '--data', 'data', '--output', str(output), '--factor', 'model.eta',
                    '--variant', 'uniform']
            with patch('sys.argv', args), patch.object(run_sweep.subprocess, 'run', side_effect=train):
                run_sweep.main()

            report = json.loads((output / 'sweep_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(report['selected_value'], 1.0)
            self.assertEqual(report['seeds'], [11, 23])
            self.assertEqual(report['candidates'][1]['validation_mae_by_seed'],
                             {'11': 0.5, '23': 0.6})
            self.assertAlmostEqual(report['candidates'][1]['mean_validation_mae'], 0.55)
