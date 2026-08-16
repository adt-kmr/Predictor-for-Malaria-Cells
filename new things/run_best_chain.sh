#!/usr/bin/env bash
cd "d:/Malaria Project/Predictor-for-Malaria-Cells" || exit 1
python -u "new things/train_aug.py" cnn_v2 > "new things/train_cnn_v2_aug_log.txt" 2>&1
echo "CHAIN: cnn_v2 aug exit=$?"
python -u "new things/train_aug.py" densenet > "new things/train_densenet_aug_log.txt" 2>&1
echo "CHAIN: densenet aug exit=$?"
python -u "new things/build_best_model.py" > "new things/build_best_model_log.txt" 2>&1
echo "CHAIN: build_best exit=$?"
