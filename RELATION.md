# How this part relates to the other seven

## Where it sits

```
role 2 (preprocessing)  →  [ THIS REPOSITORY ]  →  role 6 (metrics)
                            the price model,           |
                            two arms                   v
                                           20.1026 % / 20.7558 % validation MAPE
                                    │
                                    └── brand input ← role 4 (brand classifier)
```

## What it depends on

- **Role 1** for the price label table. This repository ships
  `datasets/price_labels/manifest_reconstructed.csv` (8,669 rows), which is what the
  trainer reads by default.
- **Role 2** for `clean()` and `transform()` inside `src/core/common.py`. The
  baseline arm never calls `transform()`, because it never opens an image.
- **Role 4** for one of its inputs: the brand. The classifier's output is offered
  to the price model, and the user can correct it before the price is computed.

## What depends on it

- **Role 6** quotes both validation MAPE values side by side and owns the
  interpretation.
- **Role 7** serves the checkpoints: `best_image.pth` by default, `best_tabular.pth`
  when `MODEL` points at it. The app rebuilds the network from `sizes` and
  `use_image`, so either arm can be served by the same code.
- **Role 8** writes up the project's central negative result, which comes from the
  comparison between the two arms inside this repository.

## Boundaries

- **With role 4.** They own the brand classifier; you own the price model. The
  brand is the only thing that crosses. The arm-to-arm comparison — metadata versus
  metadata plus image — is internal to this role and must not be attributed to the
  brand model's owner.
- **With role 5.** You wrote the trainer; they own the argument for the settings in
  it. "Why weight decay 1e-2?" is their question, and the honest answer is that it
  is a chosen value with no sweep behind it.
- **With role 6.** You produce numbers on validation. They decide what they mean and
  whether they can be compared with anything.

## The gap to state, not hide

Two things, both measured rather than assumed:

1. The price model's **test** MAE and MAPE do not exist. The training script prints
   them and writes nothing; the photographs needed to recompute them are absent.
2. The checkpoints were trained on a **57-brand / 244-model** label table that is
   not in the archive; the shipped table has 18 brands and 191 model strings. So
   the model runs from its weights and cannot be retrained or re-evaluated here.

The only recorded figures for either arm are the validation MAPE values stored
inside the checkpoints: **20.1026 %** (metadata only) and **20.7558 %** (with the
image). Anything else would be invented.
