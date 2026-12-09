# CICA-Net

**Conflict-Informed Consensus Arbitration Network for multimodal sentiment analysis**

CICA-Net predicts utterance-level sentiment from language, visual behaviour and acoustic prosody. When the streams disagree, the model uses a reliability estimate for each utterance and modality to control how much that modality influences the prediction. During training, reliable disagreements also receive greater reconstruction priority.

[Architecture](docs/architecture.md) · [Experiment guide](docs/experiments.md) · [Data format](docs/data.md) · [Results](results/)

## How it works

```mermaid
flowchart LR
    A["Language, vision and audio"] --> B["Encode and split into shared and private states"]
    B --> C["Shared states: agreement graph"]
    B --> D["Private states: conflict and reliability"]
    C --> E["Consensus representation"]
    E --> D
    E --> F["Gated fusion"]
    D -->|"Inference weights"| F
    F --> G["Sentiment score and auxiliary polarity"]
    B --> H["Training: omit one modality and recompute fusion"]
    H --> I["Reconstruct the held-out encoding"]
    D -. "Full-view reconstruction weights" .-> I
```

- **Consensus path.** A graph of shared states estimates the sentiment evidence supported across the observed streams.
- **Private path.** Each modality contributes its own representation. Its reliability score uses relational conflict, predictive entropy and divergence from the consensus distribution.
- **Prediction and reconstruction.** At inference, the scoring rule penalises conflict in proportion to estimated unreliability. During training, the reconstruction rule increases priority for conflicts supported by reliable private predictions. The decoder recomputes fusion with the target stream held out, and the reconstruction loss uses weights from the complete input.

The inference utility is `r - tau * (1 - r) * C`. The reconstruction utility is `r * (1 + eta * C)`. The two utilities use separate softmax temperatures, and reconstruction weights have a positive floor. See the [equation-to-code map](docs/architecture.md) for the exact formulas, reductions and gradient conventions.

## Reported benchmarks

The manuscript evaluates CICA-Net on separate in-domain CMU-MOSI and CMU-MOSEI splits. The paired control is trained separately with the same data, seeds and settings, with equal scalar weight on each observed modality.

| Dataset | Variant | MAE ↓ | Weighted F1 (%) ↑ |
| --- | --- | ---: | ---: |
| CMU-MOSI | Matched uniform weights | 0.706 | 86.74 |
| CMU-MOSI | **CICA-Net** | **0.684 ± 0.006** | **88.17 ± 0.23** |
| CMU-MOSEI | Matched uniform weights | 0.511 | 85.42 |
| CMU-MOSEI | **CICA-Net** | **0.487 ± 0.003** | **86.81 ± 0.12** |

The table reports means over five seeds, with sample standard deviations where available. CICA-Net improves weighted F1 by 1.43 points on MOSI and 1.39 on MOSEI in this matched comparison. The [benchmark CSV](results/benchmark_results.csv) preserves the evaluation protocol used by each published baseline.

On CMU-MOSI, CICA-Net records weighted F1 of 86.1% and 84.0% at nominal random drop rates of 30% and 50%, respectively. The masking rule always retains at least one stream. The complete [missing-modality results](results/missing_modalities.csv) include single-stream removal and text-only evaluation.

## Installation and quick start

Use Python 3.10–3.12 and a PyTorch build suitable for your hardware. The `bert` extra provides the dependencies for the BERT-backed benchmark configurations.

```bash
git clone https://github.com/Vivian-Link/CICA-main.git
cd CICA-main
python -m pip install -e ".[bert]"
```

Run the complete training and checkpoint-prediction path on a small generated fixture:

```bash
python tools/make_smoke_data.py --output data/smoke
python -m cica train --config configs/smoke.json --data data/smoke --output runs/smoke --device cpu
python -m cica predict --checkpoint runs/smoke/seed_11/best.pt --data data/smoke --output runs/smoke_predictions.csv --device cpu
```

This fixture is labelled `SMOKE_TEST`. Benchmark training uses the dataset-specific configurations and prepared MOSI or MOSEI inputs.

## Train on CMU-MOSI or CMU-MOSEI

| Dataset | Train | Validation | Test | Resources |
| --- | ---: | ---: | ---: | --- |
| CMU-MOSI | 1,284 | 229 | 686 | [Dataset](https://multicomp.cs.cmu.edu/resources/cmu-mosi-dataset/) · [SDK definition](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/tree/main/mmsdk/mmdatasdk/dataset/standard_datasets/CMU_MOSI) |
| CMU-MOSEI | 16,326 | 1,871 | 4,659 | [Dataset](https://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) · [SDK definition](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/tree/main/mmsdk/mmdatasdk/dataset/standard_datasets/CMU_MOSEI) |

Prepare `metadata.json`, `train.npz`, `validation.npz` and `test.npz` using the [packed format](docs/data.md). Use a trusted local feature release with the correct sample identifiers and labels. For an MMSA-format pickle:

```bash
python tools/prepare_mmsa.py --input /path/to/mosi.pkl --output data/mosi --dataset MOSI --text-mode bert --trust-pickle
```

The released configurations use BERT-base for language, pre-extracted visual and acoustic features, and seeds 11, 23, 37, 51 and 71. Use `configs/mosei.json` and the prepared MOSEI directory for the second benchmark.

```bash
python -m cica train --config configs/mosi.json --data data/mosi --output runs/mosi/cica
python -m cica train --config configs/mosi.json --data data/mosi --output runs/mosi/uniform --variant uniform
```

Each run records the resolved settings and input hashes. It exports the lowest-validation-MAE checkpoint, prediction records, per-seed metrics and an aggregate mean and sample standard deviation. For an offline BERT run, point the configuration to a local BERT checkpoint.

## Evaluate and inspect

Evaluate a saved checkpoint on the complete input, with a stream removed, or with random masking. Each command uses the existing model weights.

```bash
python -m cica predict --checkpoint runs/mosi/cica/seed_11/best.pt --data data/mosi --output runs/mosi/full.csv
python -m cica predict --checkpoint runs/mosi/cica/seed_11/best.pt --data data/mosi --output runs/mosi/drop_audio.csv --drop A
python -m cica predict --checkpoint runs/mosi/cica/seed_11/best.pt --data data/mosi --output runs/mosi/random_50.csv --missing-rate 0.5
```

| Task | Entry point | Output |
| --- | --- | --- |
| Match predictions with the uniform control | [Merge exports and run the paired evaluator](docs/experiments.md#paired-evaluation) | Paired seed results, conflict/reliability strata, calibration and allocation diagnostics |
| Sweep one setting | `python tools/run_sweep.py --config configs/mosi.json --data data/mosi --output runs/mosi/sweep --factor loss.lambda_rec` | Per-candidate runs and `sweep_summary.json`, selected by mean validation MAE |
| Inspect parameter counts | [Run the checkpoint count tool](docs/architecture.md#parameter-accounting) | Total, trainable, backbone and per-module counts |

Binary Acc-2 and weighted F1 exclude neutral labels. MAE, Pearson correlation and Acc-7 use the complete evaluated split. Acc-7 clips scores to `[-3, 3]` and rounds to the nearest integer with ties to even. The exports record both the number correct and the number evaluated. The released table omits the CICA-Net MOSI Acc-7 cell.

## Repository guide

| Path | Contents |
| --- | --- |
| [`src/cica/`](src/cica/) | Model, objective, metrics, data pipeline and training/prediction commands |
| [`configs/`](configs/) | MOSI, MOSEI, sensitivity and software-test settings |
| [`results/`](results/) | Manuscript benchmark, matched-control, ablation and missingness tables |
| [`tools/`](tools/) | Data conversion, sensitivity runs, export merging and parameter tools |
| [`tests/`](tests/) | Numerical, masking, checkpoint and evaluation checks |

The public code runs the full model, matched uniform control, missing-modality evaluation and configured sensitivity sweeps. The historical component and objective ablation release includes the aggregate CSVs. The original standalone run configurations for all of those ablations are unavailable in this repository.

Use `CICANet` from `cica.model` in Python. The original `CICA` import, `python -m cica` command, checkpoint parameter names and dataset export identifiers remain compatible. The short label **CICA** appears in existing figures and CSV files.

Run the software checks with `python -m unittest discover -s tests -v`. GitHub Actions runs the same suite on pushes and pull requests.
