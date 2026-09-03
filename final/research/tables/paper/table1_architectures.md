<!-- The architectures compared. `Dropout' counts the Dropout layers live in the inference graph, which is what MC Dropout samples. The Grad-CAM map size is the resolution ceiling on every heatmap that model can produce. -->

| Model | Params | Input | Preprocessing | Layers | Dropout | Grad-CAM target | Map size |
|---|---|---|---|---|---|---|---|
| CNN v1 | 160,193 | 64x64 | rescale | 19 | 5 | conv_3 | 16x16x128 |
| CNN v2 | 1,351,837 | 64x64 | rescale | 72 | 6 | stage4_se_scale | 8x8x256 |
| DenseNet121 | 7,300,161 | 96x96 | densenet | 432 | 2 | relu | 3x3x1024 |
