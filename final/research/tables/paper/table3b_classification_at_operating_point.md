<!-- The same models at their accuracy-optimal thresholds, fitted on inner-validation. Intervals are percentile bootstrap over 2,000 resamples of the test set; gaps smaller than about one point are not resolvable at this sample size. -->

| Model | Thr. | Acc. | 95% CI | AUC | Sens. | Spec. | Missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| CNN v1 | 0.400 | 94.85% | [94.23, 95.44] | 0.9865 | 91.94% | 97.75% | 222 | 62 |
| CNN v2 | 0.580 | 95.32% | [94.74, 95.88] | 0.9871 | 94.63% | 96.01% | 148 | 110 |
| DenseNet121 | 0.520 | 95.83% | [95.28, 96.37] | 0.9955 | 92.96% | 98.69% | 194 | 36 |
| Ensemble | 0.550 | 96.13% | [95.57, 96.62] | 0.9948 | 93.76% | 98.51% | 172 | 41 |
