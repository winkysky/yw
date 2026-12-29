# 手动打包 Docker 镜像

先开一个 CUDA 容器，进去装库、解压已有的 Conda 环境。调通后退出，用 `docker commit` 存成镜像，再用 `docker save` 打包带走。

## 1. 在原机器上打包 Conda 环境

把 `myenv` 换成自己的环境名。两台机器的系统和 CPU 架构要匹配，比如都是 Linux x86_64。

```bash
conda activate myenv
python -c 'import torch; print(torch.__version__, torch.version.cuda)'

# 如果没有 conda-pack，先执行 python -m pip install conda-pack
conda-pack -p "$CONDA_PREFIX" --dest-prefix /opt/env -o env.tar.gz
```

`/opt/env` 是容器里放环境的位置。打包时已经改好了路径，解压后不用再跑 `conda-unpack`。如果换台机器做镜像，把 `env.tar.gz` 拷过去就行。

## 2. 在宿主机上开一个容器

下面按 `torch.version.cuda` 输出 `12.8` 举例。其他版本去 [NVIDIA CUDA 镜像列表](https://hub.docker.com/r/nvidia/cuda/tags) 找对应的标签。要用 `nvcc` 编译 CUDA 算子，就把 `runtime` 换成 `devel`。

宿主机需要装好 NVIDIA 驱动和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)，能用 `docker run --gpus all` 即可。通常不用再给宿主机装一套 CUDA。

在 `env.tar.gz` 所在目录执行。**这次别加 `--rm`，退出后还要用这个容器做镜像。**

```bash
base=nvidia/cuda:12.8.1-runtime-ubuntu22.04
docker pull "$base"
docker run -it --name env_tmp --gpus all \
  -v "$PWD/env.tar.gz:/tmp/env.tar.gz:ro" "$base" bash
```

## 3. 进容器装依赖

```bash
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 ffmpeg

mkdir -p /opt/env
tar -xzf /tmp/env.tar.gz -C /opt/env
source /opt/env/bin/activate

command -v python
python -c 'import cv2, torch; print(cv2.__version__, torch.ones(1, device="cuda"))'
```

Python 路径应该是 `/opt/env/bin/python`。上面装的 `libgl1` 和 `libglib2.0-0` 就是 `import cv2` 时经常缺的两个库，分别提供 `libGL.so.1` 和 `libgthread-2.0.so.0`。

还有别的依赖就在这个容器里补。确认能跑后，写个启动脚本，让以后每次启动容器都自动激活环境。

```bash
cat > /usr/local/bin/start-env <<'EOF'
#!/bin/bash
source /opt/env/bin/activate || exit 1
exec "$@"
EOF
chmod +x /usr/local/bin/start-env

# 以后用 docker exec -it 容器名 bash 进去时也自动激活
echo 'source /opt/env/bin/activate' >> /root/.bashrc
exit
```

## 4. 回到宿主机，保存镜像并打包

```bash
docker commit \
  --change 'ENTRYPOINT ["/usr/local/bin/start-env"]' \
  --change 'CMD ["/bin/bash"]' \
  env_tmp myenv:1.0

# 用新镜像起一次，确认不用手动激活就能找到 /opt/env/bin/python
docker run --rm myenv:1.0 python -c 'import sys, cv2; print(sys.executable)'

set -o pipefail
docker save myenv:1.0 | gzip -1 > myenv-1.0.tar.gz
```

**要拷走的是 `myenv-1.0.tar.gz`。** `docker commit` 只保存容器里的改动，挂载进来的文件不会打包。这里解压出来的 `/opt/env` 会保留，挂载的 `/tmp/env.tar.gz` 不会占第二份空间。

如果漏装了库，先留着原路径下的 `env.tar.gz`，执行 `docker start -ai env_tmp` 回去补。退出后重新执行上面的 `commit` 和 `save`。

## 5. 到另一台机器上用

目标机也要配好 Docker、NVIDIA 驱动和 Container Toolkit。把镜像包拷过去，先加载镜像，看看容器能不能读到显卡。

```bash
docker load -i myenv-1.0.tar.gz
docker run --rm --gpus all myenv:1.0 python -c 'import cv2, torch; print(torch.cuda.get_device_name(0))'
```

再切到自己的项目目录，把代码挂到容器的 `/workspace`。进去就能直接用 `python`。

```bash
docker run --rm -it --gpus all --shm-size=8g \
  -v "$PWD:/workspace" -w /workspace myenv:1.0
```
