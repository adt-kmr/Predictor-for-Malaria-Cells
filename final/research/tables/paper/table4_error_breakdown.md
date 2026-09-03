<!-- Error breakdown on the held-out test set at three operating points: the default 0.5 cutoff, each model's accuracy-optimal threshold, and each model's 98%-sensitivity screening threshold. A missed infection is a parasitized cell reported as uninfected and is the clinically expensive error; accuracy prices the two identically, which is why they are counted separately. Columns group as thr=0.5 / accuracy-tuned / screening. -->

| Model | Missed | False | Total | Missed | False | Total | Missed | False | Total |
|---|---|---|---|---|---|---|---|---|---|
| CNN v1 | 200 | 84 | 284 | 222 | 62 | 284 | 95 | 308 | 403 |
| CNN v2 | 165 | 97 | 262 | 148 | 110 | 258 | 93 | 305 | 398 |
| DenseNet121 | 199 | 35 | 234 | 194 | 36 | 230 | 118 | 72 | 190 |
| Ensemble | 185 | 37 | 222 | 172 | 41 | 213 | 91 | 94 | 185 |
