# Installation guide

These steps were tested on Ubuntu 22.04 with an NVIDIA RTX 4050 Laptop GPU, CARLA 0.9.16, Python 3.10 and PyTorch 2.3.0 (CUDA 12.1).

## 1. NVIDIA driver

```bash
nvidia-smi
```

The output should list your GPU and a driver version of 535 or newer. If the command is missing, install the recommended driver and reboot:

```bash
sudo ubuntu-drivers autoinstall
sudo reboot
```

## 2. Vulkan (CARLA renders with Vulkan)

```bash
sudo apt update
sudo apt install -y libvulkan1 vulkan-tools mesa-vulkan-drivers
vulkaninfo --summary | head -20
```

## 3. CARLA 0.9.16

1. Download `CARLA_0.9.16.tar.gz` (about 15 GB) from https://github.com/carla-simulator/carla/releases.
2. Extract it to `~/Carla`. The scripts look there by default. To use another folder, set `CARLA_ROOT` or pass `--carla-root`.

```bash
mkdir -p ~/Carla
tar -xzf ~/Downloads/CARLA_0.9.16.tar.gz -C ~/Carla
ls ~/Carla/CarlaUE4.sh ~/Carla/PythonAPI/carla/dist/
```

Start it once to check that it runs. A window showing Town10 should open.

```bash
cd ~/Carla
./CarlaUE4.sh -vulkan -quality-level=Medium -carla-rpc-port=2000
```

> **Use Medium (or Epic) quality.** `-quality-level=Low` crashed CARLA 0.9.16 on the laptop used for the paper.

Close CARLA with `Ctrl-C` in its terminal, or with `pkill -f CarlaUE4`.

## 4. Conda environment

Install Anaconda or Miniconda if you don't have it, then:

```bash
cd ~/reinforcement-learning-1          # the cloned repository
source ~/anaconda3/etc/profile.d/conda.sh
conda env create -f environment.yml
conda activate diffusioncarla
```

`environment.yml` installs Python 3.10, PyTorch 2.3.0 with CUDA 12.1, and everything in `requirements.txt`.

If you prefer to set the environment up by hand:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda create -n diffusioncarla python=3.10 -y
conda activate diffusioncarla
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 5. CARLA Python client and this package

The CARLA 0.9.16 client is not published on PyPI. Install the wheel included with the simulator:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
ls ~/Carla/PythonAPI/carla/dist/                      # pick the cp310 wheel
pip install ~/Carla/PythonAPI/carla/dist/carla-0.9.16-cp310-*.whl
pip install -e .
```

## 6. Check the installation

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python -c "import carla, torch; print('carla', carla.__file__); print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q tests                             # 22 passed, no simulator needed
```

Then, with CARLA running in another terminal:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/check_env.py --episodes 3
```

`check_env.py` drives three episodes on random routes with a scripted controller (pure pursuit on the route plus speed tracking). For each episode it prints the route, how the episode ended, the route completion and the summed reward terms. It also prints observation checks and the simulator's steps per second. The controller should finish most routes. If that works, go on to [TRAINING.md](TRAINING.md).
