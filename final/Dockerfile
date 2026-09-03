# Runtime for the `final/` paper pipeline.
#
# Same base and same pinned TensorFlow/Keras/numpy as retrain_new_split/Dockerfile, for
# the same two reasons: Windows Smart App Control blocks TensorFlow's unsigned extension
# modules on the host (CodeIntegrity 3077), and every model in this repo was serialised
# under TF 2.17.1 / Keras 3.4.1 -- a different pair changes .h5 loading behaviour and can
# reorder flow_from_dataframe, which would silently break comparability with the numbers
# these scripts are meant to reproduce.
#
# Keras is pinned to 3.15.0 rather than the 3.4.1 that shipped with TF 2.17.1. The two
# augmented models in this comparison (best_cnn_v2_aug.h5, best_densenet_aug.h5) were
# serialised on the host under Keras 3.15, and their layer configs carry initializer
# arguments 3.4.1 rejects outright -- `GlorotUniform.__init__() got an unexpected keyword
# argument 'input_axes'`. Reading is the direction that has to work here, and 3.15 reads
# both those files and the 3.4.1-written cnn_v1.keras, so it is the pin that loads every
# model in the comparison. TensorFlow stays at 2.17.1: Keras 3 is decoupled from it, and
# 2.17's tf.lite converter is the one this pipeline's quantization step is written against.
#
# What is added on top of that image is the plotting and XAI stack the paper needs:
# matplotlib/seaborn for every figure, shap + lime + scikit-image for the two
# model-agnostic explainers, and a headless OpenCV for Grad-CAM overlay compositing
# (the non-headless wheel pulls in GTK/X11 that a slim container does not have).
FROM python:3.11-slim

# libgomp1 is required by scikit-learn's OpenMP kernels; libglib2.0-0 by opencv-headless.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        "tensorflow-cpu==2.17.1" \
        "keras==3.15.0" \
        "numpy==1.26.4" \
        "pandas==2.2.2" \
        "scikit-learn==1.5.1" \
        "pillow==10.4.0" \
        "scipy==1.14.0" \
        "matplotlib==3.9.2" \
        "seaborn==0.13.2" \
        "scikit-image==0.24.0" \
        "opencv-python-headless==4.10.0.84" \
        "lime==0.2.0.1" \
        "shap==0.46.0" \
        "tqdm==4.66.5" \
        "gradio==6.26.0" \
        "gradio-client==2.6.1" \
        "fastapi==0.141.1" \
        "uvicorn==0.52.4" \
        "python-multipart==0.0.32"

# gradio / fastapi / uvicorn are here so the SAME image serves the app that produced
# the results. Serving from a different environment than the analysis is how the
# deployment drifted from the paper in the first place; one image removes the gap.
# python-multipart is required by FastAPI for file uploads and is not pulled in by it.
# gradio is pinned at 6.x, and the version matters. 4.44 imports HfFolder from
# huggingface_hub, which newer hub releases removed. 5.9 gets past that but ships
# gradio-client 1.5, whose JSON-schema walker recurses into `additionalProperties`
# without checking whether it is a bool -- and pydantic 2.13 emits exactly that, so
# schema generation raises TypeError, the startup probe fails, and launch() reports
# the misleading `localhost is not accessible'. Both failures happen at run time after
# a perfectly clean build, which is why the pair is pinned rather than floated.

# Matplotlib must not try to open a display, and must not spend the first 30 seconds of
# every run rebuilding its font cache into a read-only home.
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl \
    PYTHONUNBUFFERED=1

WORKDIR /work/final
