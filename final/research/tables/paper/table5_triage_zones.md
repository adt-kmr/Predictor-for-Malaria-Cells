<!-- Three-zone triage on the held-out test set. Both thresholds are quantiles of the inner-validation sigma^2 distribution set by a review budget (the most uncertain 10% of cases go to a human, the worst 3% to expert microscopy), so zone accuracy is a measured outcome rather than a fitted target. The zones degrade monotonically for every model. -->

| Model | Zone | Count | % of test | Accuracy | Mean sigma^2 | % of errors |
|---|---|---|---|---|---|---|
| CNN v1 | GREEN | 4851 | 88.04% | 97.69% | 4.88e-04 | 40.4% |
|  | YELLOW | 467 | 8.48% | 75.59% | 1.16e-02 | 41.2% |
|  | RED | 192 | 3.48% | 73.44% | 4.11e-02 | 18.4% |
| CNN v2 | GREEN | 4877 | 88.51% | 97.87% | 2.56e-04 | 40.3% |
|  | YELLOW | 363 | 6.59% | 82.64% | 4.24e-03 | 24.4% |
|  | RED | 270 | 4.90% | 66.30% | 1.20e-02 | 35.3% |
| DenseNet121 | GREEN | 4859 | 88.19% | 98.81% | 1.36e-05 | 24.1% |
|  | YELLOW | 404 | 7.33% | 80.45% | 1.47e-03 | 32.8% |
|  | RED | 247 | 4.48% | 57.89% | 6.22e-03 | 43.2% |
