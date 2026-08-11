# Base: PyTorch 2.9.1 + CUDA 12.6
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6-dev \
    libgl1-mesa-glx \
    libglfw3 \
    libglew-dev \
    patchelf \
    git \
    wget \
    curl \
    unzip \
    vim \
    build-essential \
    gfortran \
    libspnav-dev \
    pkg-config \
    libhdf5-dev \
    libsdl2-dev \
    libsdl2-image-dev \
    libsdl2-mixer-dev \
    libsdl2-ttf-dev \
    libopengl0 \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswscale-dev \
    && rm -rf /var/lib/apt/lists/*

ENV MUJOCO_GL=osmesa

# Core scientific stack — versions with Python 3.11 wheels
RUN pip install --no-cache-dir \
    "numpy>=1.23,<1.25" \
    "scipy>=1.10,<1.12" \
    "numba>=0.57,<0.60" \
    opencv-python==4.6.0.66 \
    "zarr>=2.12,<2.14" \
    "numcodecs>=0.11,<0.13" \
    "h5py>=3.8,<3.10" \
    einops==0.4.1 \
    tqdm==4.64.1 \
    dill==0.3.5.1 \
    "scikit-image>=0.20,<0.22" \
    "shapely>=1.8,<2.0" \
    imageio==2.22.0 \
    imageio-ffmpeg==0.4.7 \
    termcolor==2.0.1 \
    psutil==5.9.2 \
    click==8.0.4 \
    threadpoolctl==3.1.0 \
    pymunk==6.2.1

# Hydra config system
RUN pip install --no-cache-dir \
    hydra-core==1.2.0 \
    omegaconf==2.2.3

# Training utilities
RUN pip install --no-cache-dir \
    wandb==0.13.3 \
    tensorboard==2.10.1 \
    tensorboardX==2.5.1 \
    accelerate==0.13.2

# Diffusers: lock to original version to avoid EMAModel/training_utils API breakage
RUN pip install --no-cache-dir \
    diffusers==0.11.1 \
    transformers==4.25.1

# Gym 0.21.0: requires pip<24.1 + setuptools<67 + wheel<0.40 to bypass invalid metadata
RUN pip install --no-cache-dir "pip<24.1" "setuptools<67" "wheel<0.40" \
    && pip install --no-cache-dir gym==0.21.0 \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

# Pygame: use newer version with prebuilt Python 3.11 wheel
RUN pip install --no-cache-dir "pygame>=2.5,<3.0"

# MuJoCo: use DeepMind's new mujoco package (free-mujoco-py only supports Python <3.11)
RUN pip install --no-cache-dir \
    mujoco==2.3.7 \
    pyopengl==3.1.7

# Robotics simulators
# pybullet-svl omitted: only needed for Block Pushing env, incompatible with Python 3.11
# robomimic installed with --no-deps to skip egl_probe (needs EGL libs, we use OSMesa)
RUN pip install --no-cache-dir robomimic==0.2.0 --no-deps \
    && pip install --no-cache-dir \
        "numpy>=1.23,<1.25" \
        h5py \
        imageio \
        imageio-ffmpeg \
        tqdm \
        termcolor \
        "tensorboard>=2.10" \
        "tensorboardX>=2.5" \
        "psutil>=5.9" \
        "scipy>=1.10" \
        "numba>=0.57" \
        "scikit-image>=0.20" \
        "torch" \
        "torchvision"

# Robosuite: use official version compatible with new mujoco
# (cheng-chi fork requires mujoco_py which is Python <3.11 only)
RUN pip install --no-cache-dir robosuite==1.4.1

# Video / image codecs
# av upgraded from 10.0.0: needs FFmpeg dev libs for source build, use newer wheel version
RUN pip install --no-cache-dir \
    scikit-video==1.1.11 \
    "av>=10.0,<14.0" \
    pytorchvideo==0.1.5 \
    imagecodecs==2022.9.26

# dm-control (for Kitchen env)
RUN pip install --no-cache-dir dm-control==1.0.9

# R3M visual encoder
RUN pip install --no-cache-dir \
    "r3m @ https://github.com/facebookresearch/r3m/archive/b2334e726887fa0206962d7984c69c5fb09cceab.tar.gz"

# Install diffusion_policy package
COPY . /workspace/diffusion_policy
WORKDIR /workspace/diffusion_policy
RUN pip install --no-cache-dir -e .

# Install LIBERO
RUN pip install --no-cache-dir libero

WORKDIR /workspace
CMD ["bash"]
