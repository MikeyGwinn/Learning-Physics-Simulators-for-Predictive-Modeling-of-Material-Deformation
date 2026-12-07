## Data format

This is the expected directory format for the dataset, where the names in angle brackets correspond to the key in `config.yaml`:

```text
<data_dir>/
└── <scenario>/
    ├── train/
    │   └── scene_name_1/
    │       ├── 0/
    │       │   └── params_coarse.npz
    │       ├── 1/
    │       │   └── params_coarse.npz
    │       └── 2/
    │           └── params_coarse.npz
    └── test/
        └── scene_name_2/
            └── …
```

Note `scene_name` can be anything, but the files inside should have the folders `0`, `1`, `2`, ..., and the `.npz` files specifically named `params_coarse.npz`. Both `train/` and `test/` should have at least one scene.

Each `params_coarse.npz` file only needs `means3D`, which is basically the point cloud for each frame. It can either have the shape of `(1, N, 2)` or `(1, N, 3)` with the z-coordinate being 0. `N` is the number of points in the point cloud. Its type should be `float32`.

## Doing a training run on the HPC servers

1. Run the following to activate the virtual environment:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

   - To be changed to conda environment possibly.

2. Run:

   ```bash
   pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

   - This took 12G storage, so make sure you have enough space.
   - Idk if the first pip install is actually necessary, it’s just on the README of the original repository.

3. Request a newer GPU node (`el9` in the `dgxh` partition) using the command:

   ```bash
   srun -p dgxh --constraint=el9 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash
   ```

   - Use `--constraint='el9&vram80g'` if you need more memory.

4. Train the model using:

   ```bash
   WANDB_MODE=disabled OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
   python -u -m tools.train --config_path configs/config.yaml
   ```

## Metrics

After the training run finishes, you'll find a file called `metrics.jsonl` inside the directory `<output_dir/deformation/>`. This stores 6 keys:

| Field | Meaning | 
| --- | --- | 
| `epoch` | The epoch number on which these metrics were collected. | 
| `dynamics loss` | Average (Huber) training loss across batches. | 
| `training seconds` | Seconds spent training in this epoch. |
| `samples_per_second` | Training dataset samples processed per second. |
| `peak_gpu_gib` | Maximum GPU memory occupied by PyTorch tensors over the epoch in GiB.  |
| `max_gradient_norm` | The largest gradient norm observed among the epoch's batches |
| `position_mae` | Mean absolute error in `x` and `y` when evaluated on the test scenes.|
| `trajectories` | Number of valid scenes in the test folder. |

## Viewing the recordings comparing predicted and ground truth point clouds:

3DPWM uses RerunSDK for logging and visualizing the point cloud data. In `<output_dir>/epoch_<epoch_num>/` is a file called `test_<trajectory>.rrd`, which stores a recording comparing predicted and ground truth point clouds. To view this recording, follow the steps below:

1. Since you can't view the Rerun's webpage on the HPC server, use port fowarding to allow your local browser to reach stuff on the HPC server:
   ```
   ssh -L 9090:localhost:9090 -L 9876:localhost:9876 <ONID>@submit.hpc.engr.oregonstate.edu
   ```

2. Run `source .venv/bin/activate` to activate the virtual environment.

3. Once you're on the HPC server, run this command to start Rerun:
   ```
   rerun --web-viewer /<output_dir>/epoch_<epoch_num>/test_<trajectory>.rrd
   ```

4. Open the provided URL.

