| Model | Description | Params | Input | Preprocessing | Grad-CAM target |
|---|---|---|---|---|---|
| CNN v1 | Custom CNN v1 | 160,193 | 64x64 | rescale | conv_3 16x16x128 |
| CNN v2 | Custom CNN v2 (residual + SE) | 1,351,837 | 64x64 | rescale | stage4_se_scale 8x8x256 |
| DenseNet121 | DenseNet121 (full fine-tune) | 7,300,161 | 96x96 | densenet | relu 3x3x1024 |
| Ensemble | weighted average | -- | -- | CNN v2 + DenseNet121 (0.25, 0.75) | -- |
