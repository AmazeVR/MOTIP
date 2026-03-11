FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# Install system deps + Python 3.11 (3.12 not available via deadsnakes on jammy)
RUN apt-get update && apt-get install -y \
    software-properties-common wget git ffmpeg libsm6 libxext6 \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.11 python3.11-dev python3.11-venv python3.11-distutils \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && wget https://bootstrap.pypa.io/get-pip.py && python3 get-pip.py && rm get-pip.py

# PyTorch 2.4 + CUDA 12.1
RUN pip3 install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Python dependencies
RUN pip3 install pyyaml tqdm matplotlib scipy pandas accelerate einops opencv-python pillow
# ReID dependencies (gdown for weight download)
RUN pip3 install yacs termcolor tabulate gdown

# Build Deformable Attention
ADD models/ops /workspace/motip/models/ops
WORKDIR /workspace/motip/models/ops
RUN FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="9.0" python3 setup.py build install

# Copy full repo
ADD . /workspace/motip
WORKDIR /workspace/motip

ARG UID
ARG GID
ARG UNAME
RUN groupadd -g $GID -o $UNAME && useradd -m -u $UID -g $GID -o -s /bin/bash $UNAME
USER $UNAME
