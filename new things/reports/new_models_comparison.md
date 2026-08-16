# Custom CNN v2 & DenseNet121 vs baselines

Evaluated on the same held-out 20% validation split (5510 images), `shuffle=False`.

| Model | Input | Accuracy | ROC-AUC | F1 (macro) | ECE |
|---|---|---|---|---|---|
| Custom CNN v1 (baseline, 64px) | 64px | 94.83% | 0.9804 | 0.9483 | 0.0166 |
| Custom CNN v1 retrained (64px) | 64px | 94.85% | 0.9865 | 0.9484 | 0.0195 |
| Custom CNN v2 (residual+SE, from scratch, 64px) | 64px | 95.64% | 0.9874 | 0.9564 | 0.0122 |
| DenseNet121 (full fine-tune, 96px) | 96px | 95.77% | 0.9912 | 0.9577 | 0.0114 |

## Confusion matrices

Rows = true class, columns = predicted. Order: ['Parasitized', 'Uninfected']

**Custom CNN v1 (baseline, 64px)**

```
[2570, 185]
[100, 2655]
```

**Custom CNN v1 retrained (64px)**

```
[2566, 189]
[95, 2660]
```

**Custom CNN v2 (residual+SE, from scratch, 64px)**

```
[2601, 154]
[86, 2669]
```

**DenseNet121 (full fine-tune, 96px)**

```
[2615, 140]
[93, 2662]
```

