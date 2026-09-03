# Runtime for the retraining scripts.
#
# Why a container at all: Windows Smart App Control blocks TensorFlow's unsigned
# extension modules on the host machine (CodeIntegrity event 3077 on
# _pywrap_python_op_gen.pyd). The policy applies to Windows binaries only, so the same
# TensorFlow build runs fine as Linux code inside a container. The alternative -- turning
# Smart App Control off -- is irreversible on Windows 11 without reinstalling the OS.
#
# Built on python:3.11-slim rather than tensorflow/tensorflow because Docker Hub has no
# 2.17.1 image (it stops at 2.17.0), and 2.17.1 is the version every existing model in
# this repo was trained and serialised under. A different TensorFlow/Keras pair changes
# .h5 loading behaviour and can reorder flow_from_directory, which would silently break
# comparability with the numbers this run is meant to sit next to. Python 3.11 matches
# the host interpreter. tensorflow-cpu, not tensorflow: there is no GPU on this machine,
# and it avoids ~2 GB of unused CUDA libraries.
FROM python:3.11-slim

# Versions pinned rather than floated, for the same reproducibility reason. numpy is held
# at 1.26.4 to match the host environment the earlier runs used; TensorFlow 2.17 accepts
# either numpy 1.x or 2.0, and the two differ in casting rules.
RUN pip install --no-cache-dir \
        "tensorflow-cpu==2.17.1" \
        "keras==3.4.1" \
        "numpy==1.26.4" \
        "pandas==2.2.2" \
        "scikit-learn==1.5.1" \
        "pillow==10.4.0" \
        "scipy==1.14.0"

# Pillow decodes the .png cells for ImageDataGenerator; scipy is only used for the exact
# binomial McNemar test in evaluate_cnn_v1.py.

WORKDIR /work/retrain_new_split
