# AudioCharacter
Official Github repository for <b>Audio-aided Character control for Inertial Measurement Tracking</b> (Eurographics 2025 Short Paper)

[[Paper]](https://diglib.eg.org/items/a509f8ca-9ae6-4131-a3ca-cadccc351887)
[[Project page]](https://hojunjang17.github.io/AudioCharacter/)

<p align="center"><image src="docs/assets/teaser_for_web.jpg" width="100%"></p>

## Installation
This code is based on [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym). Please install it and create a conda environment following its instructions. We assume that the name of the conda environment is `audio_character`. Then, run the following script.
```bash
conda activate audio_character
cd AudioCharacter
pip install -e .
bash setup_conda_env_extra.sh
```
The code was tested on Ubuntu 20.04 with Python 3.8, PyTorch 2.0.0 (CUDA 11.7), and an RTX 4090. If Isaac Gym cannot find `libpython3.8.so`, run `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib`.

## Prerequisites
### Imitation policy pretrained weights
The pretrained weights of the imitation policy are on [Google Drive](https://drive.google.com/file/d/17IioYBwFNVmv1Aadf9qyC6NwepBHUC5l/view?usp=drive_link). Extract the archive into `isaacgymenvs/pretrained`, so that the weights are at `isaacgymenvs/pretrained/lafan_imitation/nn/discrete_lafan_imitation.pth`. They are used both to prepare the dataset and to train the high-level policy.

### Assets to download
We do not redistribute the LaFAN1 motions, the sound recordings, or anything processed from them. Please download them from the original sources.

| Asset | Where to get it | License |
|---|---|---|
| LaFAN1 motions | [`lafan1.zip`](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/lafan1/lafan1.zip) of the [official repository](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| Footstep and noise recordings | [Pixabay sound effects](https://pixabay.com/sound-effects/) | [Pixabay Content License](https://pixabay.com/service/license-summary/) |

<details><summary><strong>List of the Pixabay recordings used in the paper</strong></summary>

The number at the end of each name is the Pixabay ID. Other recordings work as well, as long as the individual steps are clearly separated.

Footsteps (17), to place in `assets/audio/raw_footsteps`:
- 2-heels-and-a-wheel-case-27099
- boat-footsteps-soft-25341
- footsteps_3-69539
- footsteps-75638
- footsteps_boots_gritty_ground_gravel-6028
- footsteps-cowboy-boots-in-empty-warehouse-27416
- footsteps-in-a-hallway-47842
- footsteps-in-snow-67221
- footsteps-in-squeaky-shoes-68843
- footsteps-lino-90221
- footsteps-over-wooden-bridge-104423
- footsteps-with-highheels-32102
- heavy-footsteps-walking-35722
- squeaky-shoe-31257
- stone-steps-6748
- walk-wet-86710
- walking-on-a-wooden-floor-14743

Background noise (5), to place in `assets/audio/raw_noise`:
- air-vent-1-27167
- an-oscillating-fan-23785
- brown-noise-by-digitalspa-170337
- heavy-rain-white-noise-159772
- white-noise-171891

</details>

## Audio-motion paired dataset
The dataset is built in three steps. The whole process takes a few minutes on a single GPU.

### 1. Retarget LaFAN1 to the humanoid
```bash
python preprocessing/retarget_lafan1.py --bvh_dir PATH/TO/EXTRACTED/lafan1
```
This reads the original `.bvh` files of the walk, run, and sprint sequences and writes the retargeted motions to `assets/motions/LaFAN1_Loco`. Subject 5 is used for testing and the other subjects for training.

### 2. Simulate the motions
The imitation policy tracks the retargeted motions in simulation, which gives physically plausible motions with foot contact forces. Clips in which the policy loses track of the reference are left out.
```bash
cd isaacgymenvs
python train.py headless=True test=True task=LafanImitation train=imitation/LafanDiscreteDistill quant_type=simple code_num=8192 data_extraction=True episode_length=300 motion_dataset=LaFAN1_Loco/train num_envs=2048 checkpoint=pretrained/lafan_imitation/nn/discrete_lafan_imitation.pth
python train.py headless=True test=True task=LafanImitation train=imitation/LafanDiscreteDistill quant_type=simple code_num=8192 data_extraction=True episode_length=300 motion_dataset=LaFAN1_Loco/test num_envs=256 checkpoint=pretrained/lafan_imitation/nn/discrete_lafan_imitation.pth
cd ..
```
The clips are written to `assets/motions/Lafan1Locomotion_v1/{train,test}`. The commands give about 1,980 training and 170 test clips of 10 seconds, as in the paper. The number of clips is set by `num_envs`.

### 3. Synthesize the footstep audio
```bash
python preprocessing/split_footsteps.py
python preprocessing/synthesize_footsteps.py --motion_dir assets/motions/Lafan1Locomotion_v1/train
python preprocessing/synthesize_footsteps.py --motion_dir assets/motions/Lafan1Locomotion_v1/test
```
The first command splits the recordings into single steps. The second places a step sound at every foot contact, with louder sounds for larger contact forces, and adds background noise. The clips and the sounds are sampled randomly, so the result has the same statistics as the dataset of the paper but is not identical to it.

The final layout is:
```text
assets/
  audio/{raw_footsteps,raw_noise,footsteps}/
  motions/
    LaFAN1_Loco/{train,test}/*.npy
    Lafan1Locomotion_v1/{train,test}/
      root.npy, dof_pos.npy, ..., contact_info.npy
      audio_files/audio_w_noise/0000.mp3, ...
```

## Training
All commands below run in the `isaacgymenvs` directory. We provide the code to train the audio-aided high-level policy. To train the imitation policy yourself, please refer to `Imitation - Discrete` of [Hybrid Latent Prior](https://github.com/jinseokbae/hybrid_latent_prior/tree/main?tab=readme-ov-file#stage-1-imitation-learning).
```bash
# head-mounted IMU + audio (onset strength) observation
python train.py headless=True task=SimpleAudio train=tasks/LafanTrackLatentDiscretePPO pretrained=pretrained/lafan_imitation imitation_rew_style=lower_body_dof_speed imitation_reset_style=imu_error prev_audio_steps=0 next_audio_steps=30 audio_feat_dim=1 audio_feat_type=onset next_track_steps=30 observe_head=True add_imu_noise=True experiment=audio_aided_character_control

# head-mounted IMU only observation
python train.py headless=True task=SimpleAudio train=tasks/LafanTrackLatentDiscretePPO pretrained=pretrained/lafan_imitation imitation_rew_style=lower_body_dof_speed imitation_reset_style=imu_error prev_audio_steps=0 next_audio_steps=30 audio_feat_dim=0 audio_feat_type=onset next_track_steps=30 observe_head=True add_imu_noise=True experiment=character_control_without_audio
```
Training uses 8,192 environments by default and needs about 19 GB of GPU memory. Use `num_envs` to change it. Checkpoints are saved to `isaacgymenvs/runs`.

## Evaluation
Add the following arguments to the training command for evaluation.
We calculate the joint errors only on lower-body parts to focus on locomotion footsteps rather than upper-body movements. `STEP-DIST` is printed in frames (30 fps).
```bash
test=True eval_metric=True checkpoint=PATH/TO/TRAINED/HIGH/LEVEL/POLICY.pth
```

## Visualization
Change `headless=True` to `headless=False` to open the Isaac Gym viewer and add the following arguments to the training command to visualize a trained agent.
```bash
test=True num_envs=1 checkpoint=PATH/TO/TRAINED/HIGH/LEVEL/POLICY.pth
# enable plot to visualize contact & reward graphs
enable_plot=True
# white mode for white backgrounds
white_mode=True
```

## License
Our own code is released under the [MIT License](LICENSE). This repository also contains code from the following projects, under their own licenses:
- [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) and poselib by NVIDIA, [BSD 3-Clause License](third_party/IsaacGymEnvs_LICENSE.txt)
- [Hybrid Latent Prior](https://github.com/jinseokbae/hybrid_latent_prior), [MIT License](third_party/hybrid_latent_prior_LICENSE.txt)
- [SMPLSim](https://github.com/ZhengyiLuo/SMPLSim), [BSD 3-Clause License](third_party/SMPLSim_LICENSE.txt)
- [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch), [MIT License](third_party/vector_quantize_pytorch_LICENSE.txt)

The datasets and recordings above are subject to their own licenses.

## BibTex
```bibtex
@inproceedings{10.2312:egs.20251045,
  booktitle = {Eurographics 2025 - Short Papers},
  editor = {Ceylan, Duygu and Li, Tzu-Mao},
  title = {{Audio-aided Character Control for Inertial Measurement Tracking}},
  author = {Jang, Hojun and Bae, Jinseok and Kim, Young Min},
  year = {2025},
  publisher = {The Eurographics Association},
  ISSN = {1017-4656},
  ISBN = {978-3-03868-268-4},
  DOI = {10.2312/egs.20251045}
}
```