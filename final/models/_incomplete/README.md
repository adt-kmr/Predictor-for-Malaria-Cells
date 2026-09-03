# Incomplete artifacts — not part of the comparison

`resnet50_aug_PARTIAL.keras` is a mid-training ModelCheckpoint from an interrupted
`train_resnet50.py` run, stopped by request partway through stage 2 (full fine-tune).

It is kept out of `final/models/` deliberately. Everything in the pipeline discovers
models by presence in that directory, so leaving a partial checkpoint there would put an
under-trained network into the paper's comparison table under the same heading as four
fully-trained ones.

For the record of where it got to: after the two-epoch frozen warm-up (88.11% inner-val)
it reached **96.73% inner-val accuracy and 0.9924 inner-val AUC after the first full
fine-tune epoch**, against 81.3% for the best pre-existing ResNet50 in the repository.
That is already enough to show the earlier ResNet50 numbers were limited by preprocessing
rather than by the architecture — the old runs fed `rescale=1/255` to an ImageNet backbone
that expects `resnet50.preprocess_input` — but one fine-tune epoch is not a finished run
and should not be reported as one.

To finish it later: `.\run.ps1 -Script train_resnet50.py` retrains from scratch (~4 h on
CPU) and writes `models/resnet50_aug.keras`. Every downstream step picks the model up
automatically from there; no other file needs editing.
