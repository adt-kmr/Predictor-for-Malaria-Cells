<!-- Cross-method attribution agreement, as the intersection over union of each method's evidence region, defined as its highest-attribution 20% of pixels. Equal-size regions make the null well defined: two independent regions of that size overlap with expected IoU 0.111, which is the value every entry should be read against. All three methods explain the model's predicted class. The Grad-CAM map column is a caveat rather than a detail -- a 3x3 final feature map cannot localise anything smaller than a third of the cell. -->

| Model | Grad-CAM map | GC--SHAP | GC--LIME | LIME--SHAP | GC--SHAP rho |
|---|---|---|---|---|---|
| CNN v1 | 16x16 | 0.159 | 0.285 | 0.158 | 0.102 |
| CNN v2 | 8x8 | 0.148 | 0.249 | 0.143 | 0.062 |
| DenseNet121 | 3x3 | 0.163 | 0.189 | 0.175 | 0.112 |
