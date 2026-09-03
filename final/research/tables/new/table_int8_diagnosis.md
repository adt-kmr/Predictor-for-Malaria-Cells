<!-- Diagnosis of DenseNet121's full-integer quantization loss. Increasing the calibration set makes it worse, and quantizing weights alone is lossless at the same file size, so the loss comes entirely from quantizing activations -- which is what DenseNet's concatenated feature maps make hard, since one scale and zero-point per tensor must span channels drawn from many depths. CNN v2 is included as a control. -->

| Model | Variant | Size (MB) | Accuracy | delta pts | Agreement with float |
|---|---|---|---|---|---|
| DenseNet121 | int8 full calib200 | 7.622 | 86.77% | -8.87 | 89.85% |
| DenseNet121 | int8 full calib1000 | 7.622 | 80.76% | -14.88 | 83.85% |
| DenseNet121 | int8 full calib2000 | 7.622 | 82.21% | -13.43 | 85.30% |
| DenseNet121 | dynamic int8 weights | 7.679 | 95.64% | -0.00 | 99.82% |
| DenseNet121 | int8 float fallback | 7.622 | 81.31% | -14.34 | 84.43% |
| CNN v2 | int8 full calib200 | 1.435 | 95.19% | -0.04 | 99.82% |
| CNN v2 | int8 full calib1000 | 1.435 | 95.17% | -0.05 | 99.87% |
| CNN v2 | int8 full calib2000 | 1.435 | 95.14% | -0.09 | 99.84% |
| CNN v2 | dynamic int8 weights | 1.409 | 95.23% | -0.00 | 100.00% |
| CNN v2 | int8 float fallback | 1.435 | 95.21% | -0.02 | 99.80% |
