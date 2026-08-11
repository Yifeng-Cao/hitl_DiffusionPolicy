# Diffusion Policy Docker 环境

## 环境说明

基于原始 Diffusion Policy 的 conda 环境构建，支持：
- **训练**：Diffusion Policy 模型训练
- **仿真评估**：LIBERO / robosuite / Push-T 等环境
- **Headless 渲染**：MuJoCo OSMesa 无头渲染（适合服务器）

### 技术栈
- Base: `nvidia/cuda:11.8.0-devel-ubuntu20.04`
- Python: 3.9
- PyTorch: 1.12.1 + CUDA 11.6
- MuJoCo: free-mujoco-py 2.1.6
- Robosuite: 定制版（支持 DP）
- LIBERO: 最新版

---

## 快速开始

### 1. 构建镜像

```bash
cd <path-to-repo>
bash docker_build.sh
```

构建时间约 15-20 分钟（主要是 conda 环境安装）。

### 2. 启动容器

```bash
bash docker_run.sh
```

容器内默认激活 `robodiff` conda 环境，工作目录为 `/workspace/diffusion_policy`。

### 3. 验证安装

进入容器后：

```bash
# 验证 Python 包
python -c "import diffusion_policy; import libero; import robosuite; print('All imports OK')"

# 验证 MuJoCo 渲染
python -c "import mujoco_py; print('MuJoCo OK')"

# 验证 GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## 使用示例

### 训练 Push-T 任务

```bash
# 下载数据
mkdir -p data && cd data
wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
unzip pusht.zip && rm pusht.zip && cd ..

# 下载配置
wget -O image_pusht_diffusion_policy_cnn.yaml \
  https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/config.yaml

# 训练
python train.py \
  --config-dir=. \
  --config-name=image_pusht_diffusion_policy_cnn.yaml \
  training.seed=42 \
  training.device=cuda:0
```

### 评估 checkpoint

```bash
python eval.py \
  --checkpoint data/checkpoints/latest.ckpt \
  --output_dir data/eval_output \
  --device cuda:0
```

### LIBERO 任务

```bash
# 示例：加载 LIBERO 环境
python -c "
import libero
from libero.libero import get_libero_path
print(f'LIBERO path: {get_libero_path()}')
"
```

---

## 目录挂载

`docker_run.sh` 默认挂载：
- `<path-to-repo>` → `/workspace/diffusion_policy`（代码）
- `<path-to-repo>/data` → `/workspace/diffusion_policy/data`（数据）

修改挂载路径：编辑 `docker_run.sh` 中的 `DATA_DIR` 和 `WORKSPACE_DIR`。

---

## 环境变量

- `MUJOCO_GL=osmesa`：Headless 渲染模式（已默认设置）
- `WANDB_API_KEY`：W&B 日志（可选，通过宿主机环境变量传入）

---

## 常见问题

### 1. MuJoCo 渲染报错

确保容器启动时设置了 `MUJOCO_GL=osmesa`（`docker_run.sh` 已包含）。

### 2. GPU 不可用

检查宿主机 NVIDIA Driver 和 `nvidia-docker` 是否正常：
```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu20.04 nvidia-smi
```

### 3. Conda 环境未激活

容器默认激活 `robodiff` 环境。如果手动进入容器，需要：
```bash
conda activate robodiff
```

---

## 自定义修改

### 添加新依赖

1. 修改 `conda_environment.yaml`（conda 包）或在 Dockerfile 中添加 `pip install`
2. 重新构建：`bash docker_build.sh`

### 更换 PyTorch 版本

修改 `conda_environment.yaml` 中的 `pytorch` 和 `cudatoolkit` 版本，注意与 base 镜像的 CUDA 版本匹配。

---

## 技术细节

### 为什么用 CUDA 11.8 而不是 11.6？

- 原始 DP 用 `cudatoolkit=11.6`，但 NVIDIA 官方镜像 11.6 较难获取
- CUDA 11.8 向后兼容 11.6 编译的 PyTorch
- 宿主机 Driver 550 + CUDA 12.4 完全支持 CUDA 11.8 容器

### Conda vs Docker 原生 pip

保留 conda 环境是为了最大程度复现原始依赖关系，避免 pip 解析冲突。

---

## 参考

- [Diffusion Policy 官方文档](https://diffusion-policy.cs.columbia.edu/)
- [LIBERO 文档](https://libero-project.github.io/)
- [Robosuite 文档](https://robosuite.ai/)
