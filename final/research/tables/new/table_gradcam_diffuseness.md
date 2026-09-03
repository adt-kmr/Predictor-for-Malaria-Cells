<!-- Grad-CAM attribution diffuseness (normalised entropy; 1.0 is a perfectly flat heatmap), comparing correct against incorrect predictions WITHIN each predicted class, on 25 images per outcome category. The control is what makes the comparison meaningful: Grad-CAM explains the predicted class, and evidence for `uninfected' is spread over the whole cell while evidence for `parasitized' is localised, so an uncontrolled comparison measures which class was predicted rather than whether the prediction was correct. p is a two-sided Mann-Whitney U test. -->

| Model | Predicted class | Correct | Wrong | p | Direction |
|---|---|---|---|---|---|
| CNN v1 | Parasitized | 0.738 (n=34) | 0.701 (n=23) | 0.5747 | wrong MORE concentrated |
|  | Uninfected | 0.717 (n=33) | 0.641 (n=34) | 0.2030 | wrong MORE concentrated |
| CNN v2 | Parasitized | 0.698 (n=37) | 0.487 (n=26) | 0.0001 | wrong MORE concentrated |
|  | Uninfected | 0.959 (n=31) | 0.924 (n=31) | 0.0000 | wrong MORE concentrated |
| DenseNet121 | Parasitized | 0.873 (n=36) | 0.775 (n=28) | 0.0007 | wrong MORE concentrated |
|  | Uninfected | 0.947 (n=29) | 0.920 (n=32) | 0.1240 | wrong MORE concentrated |
