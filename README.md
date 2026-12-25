# CarVision — Role 3: The Price Model (CarPriceNet)

تصميم وتدريب النموذج المرجعي — موديل السعر، بنسختيه.

This role owns the price side of the project: one network, `CarPriceNet`, trained
twice. The **metadata-only arm is the baseline** — what the specifications alone
are worth. The **image arm is the extension** — the same network plus a
from-scratch CNN tower. Comparing the two is the project's central experiment, and
the comparison is decided here, not in the report.

---

## ملخص سريع

- الموديل: `CarPriceNet` — embeddings للخمس حقول الفئوية + السنة والعداد كأرقام قياسية، ومخرج واحد هو `log(price)` قياسي.
- **الـbaseline (تابيلر لوحده):** `use_image=False`، **72,039 parameter**، `best_tabular.pth` **295 KB**، validation MAPE **20.1026%**.
- **الامتداد (صورة + تابيلر):** `use_image=True`، **481,479 parameter**، `best_image.pth` **1.86 MB**، validation MAPE **20.7558%**.
- النتيجة: الصورة **مضافتش** للسعر — الفرق 0.66 نقطة لصالح التابيلر. مفيش test MAE/MAPE للنموذج خالص.
- الـcheckpoint اتدرب على جدول 57 ماركة/244 موديل، والجدول اللي في الأركايف 18 ماركة/191 موديل — يعني النموذج بيشتغل من الـcheckpoints ومش بيتدرّب تاني من هنا.

---

## 1. Who owns this part

| Owns | Does not own |
|---|---|
| `CarPriceNet` — both arms, one class, one trainer | the brand classifier (role 4) |
| `src/training/train_price.py` and the `--no-image` flag | the transforms and label cleaning inside `common.py` (role 2) |
| both checkpoints: `best_tabular.pth` and `best_image.pth` | the justification of each hyper-parameter (role 5) |
| the split procedure inside the trainer (80/10/10 by `listing_id`) | the split files themselves (role 1) |
| the arm-versus-arm comparison | the interpretation of it in the report (roles 6 and 8) |

The baseline exists so that "the image did not help" is a measurement rather than
an opinion. Two arms, one network, one procedure, one difference.

## 2. What is in this repository

| File | What it is |
|---|---|
| `README.md` | this document |
| `RELATION.md` | how the price model connects to the other seven roles |
| `PUSH.md` | how to publish this repository |
| `src/training/train_price.py` | the trainer for both arms — 113 lines; `--no-image` selects the baseline |
| `src/core/common.py` | `CarPriceNet`, `clean()`, `transform()`, `CATS`, `NUMS`, `SIZE` — 41 lines |
| `src/core/paths.py` | path resolution, so the trainer runs from any directory |
| `datasets/price_labels/manifest_reconstructed.csv` | 8,669 label rows, 896 listings — the table the trainer reads by default |
| `requirements.txt` | pinned dependencies |

No checkpoint and no image is committed. Section 12 says how to get them.

## 3. The network, once, for both arms

```
brand, model, transmission, fuel, colour  ->  5 embedding tables
                                              dim = min(32, n//2 + 1)
year, mileage_km (standardised)           ->  2 numbers
                        concat -> Linear(tab, 256) -> ReLU -> Dropout(0.2)
                               -> Linear(256, 128) -> ReLU                 [128]

if use_image:
  photo 160x160 -> Conv32 -> Conv64 -> Conv128 -> Conv256 -> GAP -> Flatten
                -> Linear(256, 64) -> ReLU -> Dropout(0.4)                [64]
  concat([128], [64]) = 192

head: Linear(192 or 128, 64) -> ReLU -> Linear(64, 1) -> scalar
```

| | baseline | extension |
|---|---|---|
| `use_image` | `False` | `True` |
| parameters | **72,039** | **481,479** |
| checkpoint | `best_tabular.pth`, 295 KB | `best_image.pth`, 1.86 MB |
| validation MAPE | **20.1026 %** | **20.7558 %** |

Target and loss, identical in both arms:

```python
y = (log(price_egp) − ym) / ys       # ym, ys fitted on the training split
loss = SmoothL1Loss(prediction, y)   # Huber
```

Prices run 265,000–18,200,000 EGP. Learning `log(price)` makes the error relative,
and Huber keeps a handful of very expensive cars from dominating the gradient.

## 4. Arm A — the baseline (metadata only)

**What it is:** price from brand, model, transmission, fuel, colour, year and
mileage. No photograph at all.

**Why it is the baseline:** those seven fields are most of what a human appraiser
asks for. If a network can learn them, the image has to earn its place against a
real competitor rather than against nothing.

**What it scores:** 20.1026 % validation MAPE with 72,039 parameters. It is the
stronger of the two arms.

## 5. Arm B — the extension (image + metadata)

**What it adds:** four Conv-BN-ReLU-MaxPool blocks (32, 64, 128, 256 channels),
`AdaptiveAvgPool2d(1)`, `Linear(256→64)`, `Dropout(0.4)`, concatenated with the
128-dimensional metadata vector before the head.

**Why from scratch and not pretrained:** the point of this arm is a controlled
comparison. A pretrained tower would import ImageNet features into one side of the
experiment and confound the difference being measured. The brand classifier (role
4) has no such constraint and does use pretrained weights.

**What it scores:** 20.7558 % validation MAPE with 481,479 parameters.

**The verdict, stated once:** the image tower did not beat the metadata. 0.66
percentage points worse, on the same split, with the same preprocessing. Whether
that gap is statistically meaningful cannot be determined — neither run saved
per-car predictions or residuals. The defensible sentence is: *the photograph did
not demonstrably help, and the metadata already carries most of the signal.*

## 6. How it is trained

```python
ids = np.random.RandomState(42).permutation(df.listing_id.unique())
parts = [ids[:int(.8*n)], ids[int(.8*n):int(.9*n)], ids[int(.9*n):]]
```

80/10/10 **by listing**, so every photograph of one car lands in one split. On the
shipped table: 716 / 90 / 90 listings and 6,886 / 894 / 889 rows.

| Setting | Value |
|---|---|
| optimiser | `AdamW(lr=1e-3, weight_decay=1e-2)` |
| scheduler | `ReduceLROnPlateau(factor=0.5, patience=2)` on validation MAPE |
| batch | 32 |
| epochs | up to 40; stop after 7 without improvement |
| selection | lowest validation MAPE — the best epoch is saved, not the last |
| categorical masking | 3 % of indices set to 0 per batch, teaching the "unknown" slot |
| seed | `torch.manual_seed(42)` |

Role 5 owns the argument for these values; this repository only states them.

## 7. How to run

```bash
pip install -r requirements.txt

# the baseline — needs no photographs at all
python src/training/train_price.py --no-image

# the extension — needs the 8,669 photographs
python src/training/train_price.py --root datasets/price_labels
```

The image-existence check sits inside `if use_image:`, so the baseline trains from
the CSV alone. That is the one arm that runs on a machine with no dataset.

The extension stops honestly when the photographs are absent:

```
صور موجودة: 0 من 8669
مفيش صور، راجع --root
```

It counts what it has, prints the count, and exits rather than training on nothing.

## 8. What it writes

| Output | Contents |
|---|---|
| `models/best_tabular.pth` / `best_image.pth` | `state, sizes, use_image, vocab, stats, ym, ys, val_mape, models` |
| `results/price_test_metrics.csv` | `arm, checkpoint, epochs_run, test_mae_egp, test_mape_pct, val_mape_pct` |

The checkpoint carries the vocabulary, the standardisation statistics and the
log-price constants, so inference cannot drift from training: `app.py` rebuilds the
network from `sizes` and `use_image` and needs nothing else.

## 9. The numbers, measured, and the table they came from

| Figure | Value | How it was obtained |
|---|---|---|
| baseline parameters | **72,039** | checkpoint loaded with `strict=True`, parameters counted |
| extension parameters | **481,479** | same |
| `best_tabular.pth` size | **295 KB** (302,427 bytes) | the file |
| `best_image.pth` size | **1.86 MB** (1,953,077 bytes) | the file |
| baseline validation MAPE | **20.1026 %** | `val_mape` = 20.102590… in the checkpoint |
| extension validation MAPE | **20.7558 %** | `val_mape` = 20.755809… |
| vocabulary | 57 brands / 244 models / 2 transmissions / 5 fuels / 19 colours | `vocab` in both checkpoints |
| log-price constants | `ym` 14.353063, `ys` 0.829128 | both checkpoints, identical |
| numeric statistics | year 2020.8754 ± 5.1137, mileage 82,730.7 ± 70,729.7 | both checkpoints, identical |
| test MAE / MAPE | **do not exist** | printed by the original run, written nowhere |

### The label table behind the checkpoints is not in the archive

This is the most important thing to understand about this role, and it is measured
rather than assumed.

The shipped table (`manifest_reconstructed.csv`, 8,669 rows, 896 listings)
contains **18 brands and 191 distinct model strings**, with 2 transmissions, 3
fuels, 19 colours. Rebuilding the trainer's own split on it gives a vocabulary of
18 / 179 / 2 / 3 / 19, `ym` 14.407185, `ys` 0.755232, year 2020.9874 ± 4.7774,
mileage 83,743.3 ± 77,542.9.

The checkpoints carry **57 brands, 244 models, 2 transmissions, 5 fuels, 19
colours**, `ym` 14.353063, `ys` 0.829128, year 2020.8754 ± 5.1137, mileage
82,730.7 ± 70,729.7.

Five of those numbers disagree, and the brand vocabulary disagrees by a factor of
three. The conclusion is unavoidable: the price checkpoints were trained on a
larger manifest that is **not** in the archive, and the 8,669 rows that survive are
a reconstruction covering only the brands that also have photographs.

What follows, and how to say it:

- **The price model runs from its checkpoints, and only from them.** It can neither
  be retrained nor re-evaluated from this archive.
- **The code path is reproducible; the weights are not.** A one-epoch run of this
  trainer on the shipped table builds a baseline of **63,021 parameters**, not
  72,039, because the embeddings are sized from the vocabulary. Do not present a
  fresh run as the project's baseline: it is a different, smaller model.
- **The reported metrics belong to a training run whose data is absent.** 20.7558 %
  and 20.1026 % are validation MAPE values stored inside the checkpoints. They are
  the artifacts of record.

## 10. Concepts you must be able to explain

- why a metadata-only arm is the right baseline for a project that also uses images
- embeddings versus one-hot, and what `min(32, n//2 + 1)` does to small classes
- why index 0 is reserved, and what the 3 % masking teaches the network
- why the target is `log(price)` and then standardised again
- Huber loss: where it is quadratic and where it becomes linear
- late fusion by concatenation, and why it makes the ablation honest
- why the statistics are fitted on the training split only (leakage)
- why selection is on validation MAPE rather than training loss
- what `strict=True` proves when a checkpoint is loaded

## 11. Questions you will probably be asked

**Q: Describe the price model in one breath.**
Two towers. Metadata: five embeddings concatenated with two standardised numbers,
through 256 → 128 with dropout. Image: four Conv-BN-ReLU-MaxPool blocks to 256
channels, global average pool, 256 → 64. Concatenate 128 + 64 = 192, then 64 → 1.
The scalar is de-standardised and exponentiated back to EGP.

**Q: Why two arms?**
To measure whether the photograph adds anything once the specifications are known.
Without the baseline, that question has no answer.

**Q: Does the image help?**
No. 20.76 % against 20.10 % validation MAPE on the same split. The image arm is
also 6.7× larger: 481,479 parameters against 72,039.

**Q: Why from-scratch weights for the price model and pretrained for the brand
classifier?**
Because the price model is running a controlled comparison and the brand model is
not. Pretrained features would confound the arm-to-arm difference; the brand
classifier has no such constraint and benefits from ImageNet.

**Q: Where are image and metadata combined?**
At the very end, by concatenation, just before the head. Nothing is combined
earlier, which is why removing the tower leaves the same head with 128 inputs.

**Q: What is the test error?**
It does not exist. The original run printed test MAE and MAPE and saved nothing,
and the photographs needed to recompute them are absent. Only the two validation
MAPE values survive, inside the checkpoints.

**Q: Can you retrain it?**
Not the archived model. The pipeline runs on the shipped table, but that table has
18 brands and 191 model strings while the checkpoints have 57 and 244, so a fresh
run produces a different, smaller network (63,021 parameters). The archived
checkpoints are the artifacts of record.

**Q: Is the comparison statistically valid?**
It is valid as a controlled comparison — same split, same preprocessing, identical
constants to full precision. It is not a significance test: neither run saved
per-car predictions or residuals, so no paired test is possible.

## 12. What is not in this repository, and how to obtain it

| Missing | Why | How |
|---|---|---|
| `best_tabular.pth` (295 KB), `best_image.pth` (1.86 MB) | trained weights are never committed | the project's model release, or the lead's copy |
| the 8,669 price photographs | about 400 MB, and absent from the original archive too | they do not exist anywhere in the project |
| the 57-brand manifest the checkpoints were trained on | not in the archive | not recoverable from what was delivered |

## 13. Known limitations

1. **No test metrics.** Only validation MAPE exists, for either arm.
2. **The archived checkpoints cannot be reproduced** (section 9).
3. **The image tower does not pay for itself** — 0.66 points worse with 6.7× the
   parameters.
4. **No per-car predictions or residuals**, so no significance test is possible.
5. **The split is re-derived from CSV row order**, so a different file order gives
   a different 80/10/10 partition with the same seed.
6. **Prices are asking prices** from listings, not achieved sale prices.

## 14. Future work

- Restore the 8,669 photographs and save per-car predictions for both arms, so the
  comparison can be tested rather than described.
- Persist test MAE and MAPE (the code path writes the file; the archived run
  predates it).
- Recover the original manifest so the 57-brand model can be reproduced.
- Try a pretrained tower as a separate, clearly-labelled experiment — no longer the
  same ablation.

## 15. How to publish this repository

See `PUSH.md`. The repository name is `carvision-role-3-baseline-model`.
