# dissertation


## Windows Setup (GPU training)
run `.venv\Scripts\Activate.ps1` before running scripts

Install the CUDA build of PyTorch: `pip install -r requirements-gpu.txt`

To activate training with the GPU run `python training.py`


## Raspberry Pi Setup (CPU inference)
Requires a 64-bit OS (`uname -m` should print `aarch64`).

run `source venv/bin/activate`

Install the CPU-only build of PyTorch: `pip install --no-cache-dir -r requirements-cpu.txt`

Do not install `requirements-gpu.txt` on the Pi: it pulls several GB of CUDA libraries the Pi cannot use.
