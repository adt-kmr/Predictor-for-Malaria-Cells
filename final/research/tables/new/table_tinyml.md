<!-- TFLite conversion at three precisions, each scored on the full held-out test set rather than a sample -- a claim about a half-point accuracy drop cannot be made on a subset. The int8 calibration set is drawn from the training split only, so the deployed artifact never sees test data. -->

| Model | Precision | Size (MB) | vs fp32 | Accuracy | delta pts | ms/img |
|---|---|---|---|---|---|---|
| CNN v1 | float32 | 0.645 | 1.0x | 94.94% | -0.00 | 2.32 |
|  | float16 | 0.328 | 2.0x | 94.94% | -0.00 | 0.67 |
|  | int8 | 0.184 | 3.5x | 93.96% | -0.98 | 1.92 |
| CNN v2 | float32 | 5.407 | 1.0x | 95.23% | -0.00 | 0.95 |
|  | float16 | 2.719 | 2.0x | 95.25% | +0.02 | 0.99 |
|  | int8 | 1.435 | 3.8x | 95.19% | -0.04 | 0.79 |
| DenseNet121 | float32 | 28.953 | 1.0x | 95.64% | -0.00 | 4.62 |
|  | float16 | 14.569 | 2.0x | 95.66% | +0.02 | 4.20 |
|  | int8 | 7.622 | 3.8x | 86.42% | -9.22 | 3.07 |
