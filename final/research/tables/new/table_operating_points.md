<!-- Operating points for Ensemble, every threshold fitted on inner-validation and then applied once to the test set. Tuning for accuracy can produce a clinical regression -- accuracy improves while missed infections rise -- because an accuracy objective prices a missed infection and a false alarm identically, and in screening they are not. -->

| Operating point | Thr. | Accuracy | Sens. | Spec. | Missed | False alarms |
|---|---|---|---|---|---|---|
| default 0.5 | 0.500 | 95.97% | 93.28% | 98.66% | 185 | 37 |
| accuracy-optimal | 0.550 | 96.13% | 93.76% | 98.51% | 172 | 41 |
| sens. target 95.0% | 0.271 | 94.79% | 90.31% | 99.27% | 267 | 20 |
| sens. target 97.0% | 0.521 | 96.06% | 93.47% | 98.66% | 180 | 37 |
| sens. target 98.0% | 0.783 | 96.64% | 96.70% | 96.59% | 91 | 94 |
| sens. target 99.0% | 0.922 | 95.12% | 98.37% | 91.87% | 45 | 224 |
| sens. target 99.5% | 0.979 | 91.63% | 99.38% | 83.88% | 17 | 444 |
