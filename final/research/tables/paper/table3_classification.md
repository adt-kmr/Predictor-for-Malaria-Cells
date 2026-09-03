<!-- Classification results on the held-out test set (5,510 images, 2,755 per class), at the default 0.5 cutoff with 4-view TTA. Every row is measured under the identical 72/8/20 protocol: early stopping, checkpoint selection, the decision threshold and the ensemble weight are all fitted on the inner-validation split, and the test set was scored once. Precision and sensitivity are for the Parasitized class. -->

| Model | Acc. | Prec. | Sens. | F1 | AUC | Params |
|---|---|---|---|---|---|---|
| CNN v1 | 94.85% | 0.9682 | 92.74% | 0.9484 | 0.9865 | 160 K |
| CNN v2 | 95.25% | 0.9639 | 94.01% | 0.9524 | 0.9871 | 1.35 M |
| DenseNet121 | 95.75% | 0.9865 | 92.78% | 0.9575 | 0.9955 | 7.30 M |
| Ensemble | 95.97% | 0.9858 | 93.28% | 0.9597 | 0.9948 | 8.65 M |
