#!/usr/bin/env bash
# Chain the remaining runs so no CPU time is lost waiting between them:
#   CNN v2 (already running) -> DenseNet121 -> evaluation of all four models.
cd "d:/Malaria Project/Predictor-for-Malaria-Cells" || exit 1
CNN_LOG="new things/train_custom_cnn_v2_log.txt"

# Wait for CNN v2 to print its final marker. Bail out if the log goes stale for 25
# minutes (epochs are ~5 min), so a crash does not leave this spinning forever.
while true; do
  if grep -q "\[done\] history->" "$CNN_LOG"; then break; fi
  now=$(date +%s); mt=$(stat -c %Y "$CNN_LOG")
  if [ $((now - mt)) -gt 1500 ]; then
    echo "CHAIN ABORT: CNN v2 log idle for >25 min, assuming it died"
    exit 1
  fi
  sleep 30
done
echo "CHAIN: CNN v2 finished -> starting DenseNet121"

python -u "new things/train_densenet121.py" > "new things/train_densenet121_log.txt" 2>&1
echo "CHAIN: DenseNet121 exit=$?"

python -u "new things/evaluate_new_models.py" > "new things/evaluate_log.txt" 2>&1
echo "CHAIN: evaluation exit=$?"
