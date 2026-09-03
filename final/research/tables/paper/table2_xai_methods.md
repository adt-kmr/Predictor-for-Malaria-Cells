<!-- The three explainability methods and what each contributes. The cost column is measured on DenseNet121 at 96px on CPU and is the reason the deployed interface runs Grad-CAM on every read and offers LIME and SHAP on demand. -->

| Method | Type | Insight level | Best for | Cost (s/image) |
|---|---|---|---|---|
| Grad-CAM | Gradient-based | Regions (feature-map resolution) | CNN-specific localisation | \sim0.6 |
| LIME | Model-agnostic | Superpixel segments | Any classifier, no gradients needed | \sim10 |
| SHAP | Game-theoretic | Pixel-level Shapley values | Fine-grained attribution | \sim6 |
