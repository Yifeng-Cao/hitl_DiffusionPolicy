# diffusion_policy + LIBERO training environment
# CUDA 12.1 + PyTorch 2.1.2 + MuJoCo 2.3.7 + LIBERO
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# ── Stage 1: System dependencies ──────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # MuJoCo headless rendering
    libosmesa6-dev \
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libglfw3 \
    libglfw3-dev \
    libglew-dev \
    patchelf \
    # HDF5 / media
    libhdf5-dev \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswscale-dev \
    # SDL2 (for some gym envs)
    libsdl2-dev \
    libsdl2-image-dev \
    libsdl2-mixer-dev \
    libsdl2-ttf-dev \
    # Build tools
    cmake \
    build-essential \
    git \
    wget \
    curl \
    unzip \
    ca-certificates \
    # Python build deps
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Miniconda + Python 3.10 ──────────────────────────────────────────
ENV CONDA_DIR=/opt/conda
ENV PATH=${CONDA_DIR}/bin:${PATH}

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p ${CONDA_DIR} && \
    rm /tmp/miniconda.sh && \
    conda clean -afy

RUN conda create -n robodiff python=3.10 -y && \
    conda clean -afy

# Activate robodiff env for all subsequent RUN commands
SHELL ["/opt/conda/bin/conda", "run", "-n", "robodiff", "/bin/bash", "-c"]

# ── Stage 3: PyTorch 2.1.2 + CUDA 12.1 ───────────────────────────────────────
RUN pip install --no-cache-dir \
    torch==2.1.2 \
    torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu121

# ── Stage 4: Core Python dependencies ────────────────────────────────────────
# gym==0.21.0 requires older pip/setuptools/wheel
RUN pip install --no-cache-dir \
    "pip<24.1" \
    "setuptools<67" \
    "wheel<0.40"

RUN pip install --no-cache-dir \
    numpy==1.23.3 \
    scipy==1.9.1 \
    "opencv-python==4.6.0.66" \
    zarr==2.12.0 \
    numcodecs==0.10.2 \
    h5py==3.7.0 \
    hydra-core==1.2.0 \
    einops==0.4.1 \
    tqdm==4.64.1 \
    dill==0.3.5.1 \
    scikit-image==0.19.3 \
    scikit-video==1.1.11 \
    pymunk==6.2.1 \
    wandb==0.13.3 \
    threadpoolctl==3.1.0 \
    shapely==1.8.4 \
    cython==0.29.32 \
    imageio==2.22.0 \
    imageio-ffmpeg==0.4.7 \
    termcolor==2.0.1 \
    tensorboard==2.10.1 \
    tensorboardX==2.5.1 \
    psutil==5.9.2 \
    click==8.0.4 \
    boto3==1.24.96 \
    accelerate==0.13.2 \
    datasets==2.6.1 \
    diffusers==0.11.1 \
    matplotlib==3.6.1 \
    numba==0.56.4 \
    cffi==1.15.1 \
    pytorchvideo==0.1.5

RUN pip install --no-cache-dir gym==0.21.0

RUN pip install --no-cache-dir \
    "ray[default,tune]==2.2.0" \
    pygame==2.1.2

# pybullet-svl may not be on PyPI; fall back to pybullet if unavailable
RUN pip install --no-cache-dir pybullet-svl==3.1.6.4 || \
    pip install --no-cache-dir pybullet

# ── Stage 5: MuJoCo + Robosuite + Robomimic ──────────────────────────────────
RUN pip install --no-cache-dir mujoco==2.3.7

RUN pip install --no-cache-dir robosuite==1.4.1

# Install robomimic without deps to avoid EGL probe at install time
RUN pip install --no-cache-dir robomimic==0.2.0 --no-deps

RUN pip install --no-cache-dir dm-control==1.0.9

# ── Stage 6: LIBERO ───────────────────────────────────────────────────────────
# LIBERO depends on robosuite; pin to avoid downgrading robosuite
RUN pip install --no-cache-dir libero

# ── Stage 7: diffusion_policy ─────────────────────────────────────────────────
WORKDIR /workspace
COPY . /workspace/diffusion_policy
RUN pip install --no-cache-dir -e /workspace/diffusion_policy

# ── Environment variables ─────────────────────────────────────────────────────
# Headless MuJoCo rendering via OSMesa (no display required)
ENV MUJOCO_GL=osmesa
ENV PYOPENGL_PLATFORM=osmesa
# Suppress display requirement
ENV DISPLAY=:0

# Activate robodiff env by default
ENV PATH=/opt/conda/envs/robodiff/bin:${PATH}
ENV CONDA_DEFAULT_ENV=robodiff

WORKDIR /workspace/diffusion_policy
CMD ["/bin/bash"]
