# Provenance of every figure and number

Every figure below was drawn by `src/figures.py` directly from the listed
JSON file(s). The figure code contains no numeric literals: if a source is
missing the figure is skipped rather than drawn from assumed values.

Verify with:

```bash
python -m src.provenance --verify
```

It re-hashes every source and flags any figure whose inputs changed since
it was drawn.

## `macro_f1_by_cohort.png`

Macro-F1 for each model on every evaluated cohort, read from the `cohorts.*.metrics.macro_f1` field of each evaluation JSON. Bars are the mean over seeds; error bars are the sample standard deviation.

- **Note:** Internal validation is shown for comparison only — it is leakage-inflated by construction and is not the result.
- **Drawn (UTC):** 2026-12-02T18:27:56+00:00
- **Sources:**
  - `resnet18_crc5000_seed0.json` — sha256 `715d403c1d006b2aa12a4b0ff05702827581583ebed3a3f94b4bbbf29abf138b` (6,319 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed1.json` — sha256 `ff29a68650efd393abf05bbb3cb0187cb9c46fb6bcb99873fa5e3a1f9b79718f` (6,412 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed2.json` — sha256 `f0b7306e84e791778e00c4f05ef5ea6c1f5e155c6c7af61e22084146ef280f73` (6,330 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed0.json` — sha256 `32145a66877727e17a0d78fa7e7297363848cfd68db57deeb7f44adea71b62cb` (6,343 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed1.json` — sha256 `065bbabbed6576bc7fd8c0eef521678ba90e4d3504a4778dfd784744bbd5a495` (6,449 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed2.json` — sha256 `e77e631f9cd54694ab751d4ae194ab3faca8ec465ed845113a72871d81b6f924` (6,340 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)

## `generalisation_gap.png`

Internal-validation macro-F1 minus held-out-cohort macro-F1, in percentage points, from the `gaps` field of each evaluation JSON.

- **Drawn (UTC):** 2026-12-02T18:27:56+00:00
- **Sources:**
  - `resnet18_crc5000_seed0.json` — sha256 `715d403c1d006b2aa12a4b0ff05702827581583ebed3a3f94b4bbbf29abf138b` (6,319 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed1.json` — sha256 `ff29a68650efd393abf05bbb3cb0187cb9c46fb6bcb99873fa5e3a1f9b79718f` (6,412 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed2.json` — sha256 `f0b7306e84e791778e00c4f05ef5ea6c1f5e155c6c7af61e22084146ef280f73` (6,330 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed0.json` — sha256 `32145a66877727e17a0d78fa7e7297363848cfd68db57deeb7f44adea71b62cb` (6,343 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed1.json` — sha256 `065bbabbed6576bc7fd8c0eef521678ba90e4d3504a4778dfd784744bbd5a495` (6,449 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed2.json` — sha256 `e77e631f9cd54694ab751d4ae194ab3faca8ec465ed845113a72871d81b6f924` (6,340 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)

## `retention.png`

Perturbed macro-F1 divided by clean macro-F1 on the same cohort, from the `shortcut.*.retention_ratio` field. Bars are the mean over seeds, error bars the sample standard deviation. A low bar means the model was relying on colour rather than morphology.

- **Drawn (UTC):** 2026-12-02T18:27:56+00:00
- **Sources:**
  - `resnet18_crc5000_seed0.json` — sha256 `715d403c1d006b2aa12a4b0ff05702827581583ebed3a3f94b4bbbf29abf138b` (6,319 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed1.json` — sha256 `ff29a68650efd393abf05bbb3cb0187cb9c46fb6bcb99873fa5e3a1f9b79718f` (6,412 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed2.json` — sha256 `f0b7306e84e791778e00c4f05ef5ea6c1f5e155c6c7af61e22084146ef280f73` (6,330 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed0.json` — sha256 `32145a66877727e17a0d78fa7e7297363848cfd68db57deeb7f44adea71b62cb` (6,343 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed1.json` — sha256 `065bbabbed6576bc7fd8c0eef521678ba90e4d3504a4778dfd784744bbd5a495` (6,449 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed2.json` — sha256 `e77e631f9cd54694ab751d4ae194ab3faca8ec465ed845113a72871d81b6f924` (6,340 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_crc5000_seed0_internal_val.png`

Row-normalised confusion matrix for resnet18 on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_crc5000_seed0.json` — sha256 `715d403c1d006b2aa12a4b0ff05702827581583ebed3a3f94b4bbbf29abf138b` (6,319 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_crc5000_seed0_cross_A.png`

Row-normalised confusion matrix for resnet18 on cohort `cross_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_crc5000_seed0.json` — sha256 `715d403c1d006b2aa12a4b0ff05702827581583ebed3a3f94b4bbbf29abf138b` (6,319 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_crc5000_seed1_internal_val.png`

Row-normalised confusion matrix for resnet18 on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_crc5000_seed1.json` — sha256 `ff29a68650efd393abf05bbb3cb0187cb9c46fb6bcb99873fa5e3a1f9b79718f` (6,412 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_crc5000_seed1_cross_A.png`

Row-normalised confusion matrix for resnet18 on cohort `cross_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_crc5000_seed1.json` — sha256 `ff29a68650efd393abf05bbb3cb0187cb9c46fb6bcb99873fa5e3a1f9b79718f` (6,412 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_crc5000_seed2_internal_val.png`

Row-normalised confusion matrix for resnet18 on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_crc5000_seed2.json` — sha256 `f0b7306e84e791778e00c4f05ef5ea6c1f5e155c6c7af61e22084146ef280f73` (6,330 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_crc5000_seed2_cross_A.png`

Row-normalised confusion matrix for resnet18 on cohort `cross_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_crc5000_seed2.json` — sha256 `f0b7306e84e791778e00c4f05ef5ea6c1f5e155c6c7af61e22084146ef280f73` (6,330 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed0_internal_val.png`

Row-normalised confusion matrix for resnet18 on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed0_external_A.png`

Row-normalised confusion matrix for resnet18 on cohort `external_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:57+00:00
- **Sources:**
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed0_cross_B.png`

Row-normalised confusion matrix for resnet18 on cohort `cross_B`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed1_internal_val.png`

Row-normalised confusion matrix for resnet18 on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed1_external_A.png`

Row-normalised confusion matrix for resnet18 on cohort `external_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed1_cross_B.png`

Row-normalised confusion matrix for resnet18 on cohort `cross_B`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed2_internal_val.png`

Row-normalised confusion matrix for resnet18 on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed2_external_A.png`

Row-normalised confusion matrix for resnet18 on cohort `external_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_resnet18_nct_seed2_cross_B.png`

Row-normalised confusion matrix for resnet18 on cohort `cross_B`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_crc5000_seed0_internal_val.png`

Row-normalised confusion matrix for vit_small on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `vit_small_crc5000_seed0.json` — sha256 `32145a66877727e17a0d78fa7e7297363848cfd68db57deeb7f44adea71b62cb` (6,343 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_crc5000_seed0_cross_A.png`

Row-normalised confusion matrix for vit_small on cohort `cross_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `vit_small_crc5000_seed0.json` — sha256 `32145a66877727e17a0d78fa7e7297363848cfd68db57deeb7f44adea71b62cb` (6,343 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_crc5000_seed1_internal_val.png`

Row-normalised confusion matrix for vit_small on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:58+00:00
- **Sources:**
  - `vit_small_crc5000_seed1.json` — sha256 `065bbabbed6576bc7fd8c0eef521678ba90e4d3504a4778dfd784744bbd5a495` (6,449 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_crc5000_seed1_cross_A.png`

Row-normalised confusion matrix for vit_small on cohort `cross_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_crc5000_seed1.json` — sha256 `065bbabbed6576bc7fd8c0eef521678ba90e4d3504a4778dfd784744bbd5a495` (6,449 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_crc5000_seed2_internal_val.png`

Row-normalised confusion matrix for vit_small on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_crc5000_seed2.json` — sha256 `e77e631f9cd54694ab751d4ae194ab3faca8ec465ed845113a72871d81b6f924` (6,340 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_crc5000_seed2_cross_A.png`

Row-normalised confusion matrix for vit_small on cohort `cross_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_crc5000_seed2.json` — sha256 `e77e631f9cd54694ab751d4ae194ab3faca8ec465ed845113a72871d81b6f924` (6,340 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed0_internal_val.png`

Row-normalised confusion matrix for vit_small on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed0_external_A.png`

Row-normalised confusion matrix for vit_small on cohort `external_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed0_cross_B.png`

Row-normalised confusion matrix for vit_small on cohort `cross_B`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed1_internal_val.png`

Row-normalised confusion matrix for vit_small on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed1_external_A.png`

Row-normalised confusion matrix for vit_small on cohort `external_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed1_cross_B.png`

Row-normalised confusion matrix for vit_small on cohort `cross_B`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed2_internal_val.png`

Row-normalised confusion matrix for vit_small on cohort `internal_val`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:27:59+00:00
- **Sources:**
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed2_external_A.png`

Row-normalised confusion matrix for vit_small on cohort `external_A`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:28:00+00:00
- **Sources:**
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)

## `confusion_vit_small_nct_seed2_cross_B.png`

Row-normalised confusion matrix for vit_small on cohort `cross_B`, from the `confusion` field. Rows are the true class, columns the prediction.

- **Drawn (UTC):** 2026-12-02T18:28:00+00:00
- **Sources:**
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)

## `colour_floor.png`

Macro-F1 of a random forest fitted on RGB histograms alone, beside each deep model, on the same cohorts. Deep bars are the mean over seeds with the sample standard deviation as error bars. The grey bar is the floor every other bar has to be read against.

- **Drawn (UTC):** 2026-12-02T18:28:00+00:00
- **Sources:**
  - `colour_control.json` — sha256 `7e073bc5a467cd8de878aaa278b2ff42d4c4004a9aaac6a20d436aa14278acd7` (8,316 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed0.json` — sha256 `715d403c1d006b2aa12a4b0ff05702827581583ebed3a3f94b4bbbf29abf138b` (6,319 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed1.json` — sha256 `ff29a68650efd393abf05bbb3cb0187cb9c46fb6bcb99873fa5e3a1f9b79718f` (6,412 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_crc5000_seed2.json` — sha256 `f0b7306e84e791778e00c4f05ef5ea6c1f5e155c6c7af61e22084146ef280f73` (6,330 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed0.json` — sha256 `179d5163e843fd2fc4a1144e2cd30281c2f02b861fa27b0eac4cbf9f8f773439` (9,019 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed1.json` — sha256 `abad4a6bd3e7509d4c107bb6b3bbed73633188f5113c1d8de93abe4205357d6b` (9,012 bytes, modified 2026-12-02T18:27:56+00:00)
  - `resnet18_nct_seed2.json` — sha256 `a53cace5fdf897aed653265662ab4e7e76cf0792b26c2e95d8dc4d51309caf53` (9,009 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed0.json` — sha256 `32145a66877727e17a0d78fa7e7297363848cfd68db57deeb7f44adea71b62cb` (6,343 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed1.json` — sha256 `065bbabbed6576bc7fd8c0eef521678ba90e4d3504a4778dfd784744bbd5a495` (6,449 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_crc5000_seed2.json` — sha256 `e77e631f9cd54694ab751d4ae194ab3faca8ec465ed845113a72871d81b6f924` (6,340 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed0.json` — sha256 `73a8fed45389464ac845a779e23166f4b686704356f7910ae040aa9f68f1f6e2` (8,989 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed1.json` — sha256 `c2546fa455dd05651e175b966b9427abbe3fe45c3c0bbe0086765bfeb2bbdceb` (9,143 bytes, modified 2026-12-02T18:27:56+00:00)
  - `vit_small_nct_seed2.json` — sha256 `b1a7b936f7650ed7113e22a8b1a85e9762ae576890a08f2e7816d1446c7cd7ad` (9,060 bytes, modified 2026-12-02T18:27:56+00:00)
