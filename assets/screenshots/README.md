# Screenshots

Put simulator screenshots in this folder. The main README links here. The suggested files are:

| File | What to capture | How |
|---|---|---|
| `carla_training.png` | the CARLA window during a training run | Start a run, wait until traffic is on (after about 25% of the budget), then press `PrtSc` and choose the window. |
| `live_viewer.png` | the live training dashboard | Run `python tools/live_viewer.py --runs runs --follow chase` while training. |
| `tensorboard.png` | training curves | Run `tensorboard --logdir runs` and open http://localhost:6006. |
| `check_env.png` | the terminal output of the environment check | Run `python tools/check_env.py --episodes 3`. |

Once the images are in this folder, list them in the "Simulator screenshots" section of the main README, for example:

```markdown
<img src="assets/screenshots/carla_training.png" width="800" alt="CARLA during training">
```
