<!-- What the uncertainty signal buys, per model. `Errors caught' is the share of all the model's test-set mistakes that land in the flagged population. Error-detection AUC is threshold-free: it is the AUC of ranking test images by sigma^2 alone to separate correct from incorrect predictions, and is the strongest single piece of evidence that epistemic uncertainty tracks error. -->

| Model | Flagged | Errors caught | Enrichment | Error-det. AUC | Pearson r | ECE | MC-avg acc. |
|---|---|---|---|---|---|---|---|
| CNN v1 | 11.96% | 59.6% | 5.0x | 0.893 | 0.299 | 0.0104 | 94.97% |
| CNN v2 | 11.49% | 59.7% | 5.2x | 0.884 | 0.374 | 0.0067 | 95.32% |
| DenseNet121 | 11.81% | 75.9% | 6.4x | 0.939 | 0.408 | 0.0216 | 95.63% |
