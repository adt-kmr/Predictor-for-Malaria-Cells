<!-- Exact McNemar tests over the discordant predictions of each model pair on the held-out test set. The exact binomial is used rather than the chi-square approximation because the discordant counts are small. This is the test that decides which accuracy gaps in Table~\reftab:classification are real. -->

| Model A | Model B | A wins | B wins | p | Significant |
|---|---|---|---|---|---|
| CNN v1 | Ensemble | 51 | 113 | 0.0000 | yes |
| CNN v1 | DenseNet121 | 76 | 126 | 0.0005 | yes |
| CNN v2 | Ensemble | 57 | 97 | 0.0016 | yes |
| CNN v1 | CNN v2 | 38 | 60 | 0.0334 | yes |
| CNN v2 | DenseNet121 | 84 | 112 | 0.0535 | no |
| DenseNet121 | Ensemble | 15 | 27 | 0.0884 | no |
