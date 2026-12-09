import csv
import json
import unittest
from decimal import Decimal
from pathlib import Path

from cica.data import COUNTS
from cica.metrics import metrics as benchmark_metrics
from evaluate_predictions import metrics as paired_metrics


class ResultTests(unittest.TestCase):
    def test_paired_metrics_match_training_and_support_empty_strata(self):
        labels = [-3, -0.5, 0, 1.5, 2.5]
        predictions = [-4, 0, 0.5, 2.5, 3.5]
        self.assertEqual(paired_metrics(labels, predictions), benchmark_metrics(labels, predictions))
        self.assertEqual(paired_metrics(labels, predictions)['acc7_correct'], 4)

        empty = paired_metrics([], [])
        self.assertEqual(empty['n_all'], 0)
        self.assertEqual(empty['acc7_correct'], 0)
        self.assertIsNone(empty['acc7'])

    def test_released_cica_acc7_is_attainable_on_the_full_test_split(self):
        root = Path(__file__).resolve().parents[1]
        with (root / 'results' / 'benchmark_results.csv').open(newline='', encoding='utf-8') as stream:
            rows = [row for row in csv.DictReader(stream) if row['model'] == 'CICA']

        self.assertCountEqual([row['dataset'] for row in rows], COUNTS.keys())
        for row in rows:
            dataset = row['dataset']
            with self.subTest(dataset=dataset):
                if not row['acc7']:
                    continue
                config = root / 'configs' / f'{dataset.lower()}.json'
                seeds = json.loads(config.read_text(encoding='utf-8'))['seeds']
                total = len(seeds) * COUNTS[dataset][2]
                published = Decimal(row['acc7'])
                correct = (published * total / 100).to_integral_value()
                attainable = (100 * correct / total).quantize(published)
                self.assertEqual(attainable, published)
