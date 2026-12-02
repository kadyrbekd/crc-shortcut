# CRC-Shortcut

**CNN versus Vision Transformer for colorectal cancer tissue classification across
two cohorts — and how much of the accuracy is real.**

Data Mining and Decision Support · Nazarbayev University · Dauren Kadyrbek

---

## The claim

Models on the NCT-CRC-HE benchmark report >99% accuracy. Ignatov and Malivenko
(ECCV-W 2024) showed that an RGB **colour histogram alone** exceeds 82% on the
same task, and three RGB intensity features exceed 50%. So a large share of that
reported accuracy may be measuring colour normalisation and JPEG artefacts rather
than cell morphology.

This project does not just report accuracy. It reports:

1. **External-cohort** performance (patient-disjoint) as the headline number.
2. **Cross-dataset transfer** between two independently collected cohorts.
3. The **generalisation gap** — internal validation minus external.
4. A **retention ratio** — how much accuracy survives when colour is removed.

All of it against a **colour-only floor**, so every deep number is read relative
to what colour alone already buys.

---

## Two datasets, one label space

| | Dataset A | Dataset B |
|---|---|---|
| Name | NCT-CRC-HE | CRC-5000 |
| Source | Kather et al. **2018**, Zenodo [1214456](https://zenodo.org/records/1214456) | Kather et al. **2016**, Zenodo [53169](https://zenodo.org/records/53169) |
| Size | 100,000 train patches + 7,180 external | 5,000 tiles |
| Patients | 86 train / 50 external (disjoint) | separate cohort |
| Patch | 224×224 px @ 0.5 µm/px | 150×150 px @ 0.495 µm/px |
| Classes | 9 | 8 |
| Licence | CC BY 4.0 | CC BY 4.0 |

Same tissue types, **different cohorts, years, preparation and scanning** — the
"similar yet different" pair the evaluation needs.

Seven classes map one-to-one and form the shared label space used everywhere:

```
ADI  BACK  DEB  LYM  NORM  STR  TUM
```

NCT's `MUC` and `MUS` and CRC-5000's `COMPLEX` have no clean counterpart and are
dropped (see `src/labels.py`).

## Two model families

Requirement: a CNN **and** a Transformer on image data.

| Role | Model | Family | Params |
|---|---|---|---|
| Baseline | ResNet-18 | CNN | 11.2 M |
| Target | ViT-Small/16 (DeiT-S) | Transformer | 21.7 M |

Both ImageNet-pretrained from `timm`, both the small variant of their family,
both trained through the identical loop with an **identical search budget** —
otherwise the comparison measures tuning effort, not architecture.

A Mamba arm (`vmamba_tiny`) is stubbed in `src/models.py`; it needs a CUDA build
of the selective-scan kernel and is not required.

---

## Quick start

### 1. Prove it runs — no download, under two minutes

```bash
pip install -r requirements.txt
make smoke
```

This generates small synthetic cohorts (with a deliberate per-class colour bias,
so the shortcut is present and measurable), then runs train → evaluate →
ablations → colour control → report. **The numbers are meaningless; what it
proves is that every stage executes.**

### 2. The real thing

```bash
make data        # download + extract both cohorts (several GB)
make search      # budget-matched Optuna search, both models
make train-all   # both models x 3 seeds
make eval-all    # external + cross-dataset + shortcut ablations
make colour      # the colour-only floor
make report      # tables + figures into results/report/
```

On Colab, run `notebooks/colab_quickstart.ipynb` and mount Drive first — stage
the archives into Drive once rather than re-downloading each session.

---

## What each stage produces

| Command | Output |
|---|---|
| `src.download` | `data/raw/…` + `data/checksums.txt` (SHA-256, pins the data version) |
| `src.search` | `results/search_<model>.json` — best params, all trials |
| `src.train` | `runs/<tag>/best.pt`, `train_result.json` |
| `src.evaluate` | `results/<tag>.json` — per-cohort metrics, gaps, retention, efficiency |
| `src.colour_control` | `results/colour_control.json` — the shortcut floor |
| `src.report` | `results/report/tables.txt`, confusion matrices, `retention.png` |

---

## Are the numbers real? — provenance

A reviewer cannot tell by looking whether a number in a figure came from a run or
was typed in. So:

**`src/figures.py` contains no experimental numeric literals.** Every figure reads
a JSON written by a run. If the source is absent the figure is **skipped with a
printed reason** — there is no code path that plots an assumed value.

Every figure carries its own attribution, printed on the image:

```
source: benchmark.json · sha256 465fb36a831d   |   drawn 2026-11-26T10:59:30+00:00   |   timings measured on CPU
```

`results/figures/PROVENANCE.md` lists every figure against its sources with full
hashes. Audit at any time:

```bash
make verify          # re-hashes every source; non-zero exit if anything drifted
```

If a source JSON is edited after a figure was drawn, `verify` reports `CHANGED`
and names the figure. Re-running `make figures` is the only way to clear it.

### What is measured versus what needs a training run

| Quantity | Status | Produced by |
|---|---|---|
| Parameters, MACs, activation memory | **measured, hardware-independent** | `make bench` |
| Inference latency, throughput, train-step time | **measured**, device recorded | `make bench` |
| macro-F1, balanced accuracy, confusion matrices | needs the datasets + a GPU run | `make train-all eval-all` |
| Generalisation gap, cross-dataset gap | needs the above | `make eval-all` |
| Retention ratios | needs the above | `make eval-all` |
| Colour-only floor | needs cohort A | `make colour` |

The first two rows need **no dataset at all** — run `make bench` anywhere and the
hardware-independent columns reproduce exactly.

### Measured efficiency (this machine)

Reproduce with `make bench`. Parameters, MACs and activation memory are identical
on any machine; the timing column is CPU, 2 threads, batch 8, 224x224.

| Model | Params | Forward MACs | Peak activation | Latency |
|---|---|---|---|---|
| ResNet-18 | 11.18 M | 1,824 M | 34.3 MB | 20.5 ms/img |
| ViT-Small/16 | 21.67 M | 4,241 M | 112.5 MB | 44.0 ms/img |
| **ViT / ResNet** | **1.94x** | **2.33x** | **3.28x** | **2.15x** |

---

## Leakage control

Patches cut from the same slide are near-duplicates. A random split puts copies
of the same tissue on both sides and inflates validation accuracy.

- NCT filenames encode the source slide; `src/data.py` groups on it and splits by
  **group, never by sample**.
- `CRC-VAL-HE-7K` comes from **50 different patients** and is touched once per model.
- Internal validation is reported only as a *leakage-inflated reference* — never
  as the result.

---

## Reproducibility

- Fixed seeds `{0, 1, 2}`, deterministic cuDNN (`src/seed.py`), seeded DataLoader workers.
- Every run config is a YAML file in `configs/`, copied into the result JSON.
- SHA-256 checksums of both source archives in `data/checksums.txt`.
- `make smoke` is the regression test; `pytest tests/` runs the unit tests.

Before submission, pin exact versions:

```bash
pip freeze > requirements.lock
```

---

## Not a diagnostic device

Outputs are pathologist-in-the-loop triage with an abstention threshold chosen on
validation data. The data comes from two German centres with one scanning
pipeline, so results do not transfer automatically to other laboratories, stains
or populations. Internal-split accuracy must never be quoted as clinical
performance.

---

## References

1. A. Ignatov and G. Malivenko, "NCT-CRC-HE: not all histopathological datasets
   are equally useful," *ECCV 2024 Workshops*, pp. 300–317. arXiv:2409.11546.
2. J. N. Kather, N. Halama, A. Marx, "100,000 histological images of human
   colorectal cancer and healthy tissue," Zenodo, 2018. doi:10.5281/zenodo.1214456.
3. J. N. Kather et al., "Multi-class texture analysis in colorectal cancer
   histology," *Scientific Reports* 6:27988, 2016. doi:10.5281/zenodo.53169.
