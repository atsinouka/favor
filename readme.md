# FAVOR: Robust Audio-Visual 4D Face Reconstruction Under Occlusion

Official PyTorch implementation of the [WACV 2027](https://wacv.thecvf.com/) paper FAVOR: Robust Audio-Visual 4D Face Reconstruction Under Occlusion.

Angeliki Tsinouka, George Retsinas, Petros Maragos, Panagiotis P. Filntisis

**Paper:** arXiv link coming soon | **[Models](https://huggingface.co/atsinouka/favor)** | **FAVOR-bench:** link coming soon

<p align="center">
  <img src="assets/favor_teaser.png" alt="FAVOR reconstructs facial geometry under real-world occlusions" width="100%">
</p>

<p align="center">
  <em>FAVOR reconstructs 4D facial geometry from monocular talking-head videos under real-world occlusions.</em>
</p>

---

This repository provides:

- A framework for 4D face reconstruction under occlusions, including training and inference.
- Resources for two benchmark evaluation: [FAVOR-bench](https://huggingface.co/datasets/atsinouka/FAVOR-bench), containing talking-face videos with real physical occlusions and corresponding per-frame 3D reference meshes; and code for generating VOCASET-occl by adding realistic synthetic occlusions to [VOCASET](https://voca.is.tue.mpg.de/).

## Installation

FAVOR is a standalone repository. All source modules needed for the demo and training are included here; cloning the SMIRK repository is unnecessary. Model weights and licensed assets are obtained separately using the installer and the asset instructions below. Training datasets must be prepared on the machine used for training.

Use Python 3.9, PyTorch 2.0.1, and CUDA 11.7 on Linux. The requirements pin NumPy 1.26.4 and MediaPipe 0.10.21; the original MediaPipe 0.10.10 pin is no longer available from the package index used for installation.

```bash
git clone https://github.com/atsinouka/favor.git
cd favor

conda create -n favor python=3.9
conda activate favor
python -m pip install --upgrade "pip<26" "setuptools<81" wheel
# Chumpy's legacy setup imports pip, so build it in the active environment.
python -m pip install --no-build-isolation -r requirements.txt

pip install --no-index --no-cache-dir pytorch3d \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu117_pyt201/download.html
conda install -c conda-forge ffmpeg "cudatoolkit=11.7"
python -m pip check
# Use NVIDIA's driver bindings for Numba's Soft-DTW GPU kernels.
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
```

Keep `NUMBA_CUDA_USE_NVIDIA_BINDING=1` in training terminals and Slurm scripts. [Numba supports these NVIDIA bindings](https://numba.readthedocs.io/en/0.60.0/cuda/overview.html#cuda-bindings); its older ctypes bindings can crash when querying a CUDA context with newer drivers. The CUDA 11.7 toolkit supplies Numba's NVVM compiler and libdevice; installing PyTorch's CUDA runtime alone does not supply these. Numba prefers the toolkit in the Conda environment. For a separate toolkit installation, set `CUDA_HOME` to its root before launching Python.

The FAVOR checkpoint loader supports the newer PyTorch weight-normalization parameter names present in the published checkpoint and maps them to the names expected by PyTorch 2.0.1. The stored tensor values are preserved, so no manual checkpoint conversion is required.

Decord 0.6.0's upstream Linux wheel has an internal CPython 3.6 tag despite its `py3` filename. `pip check` can consequently report `decord 0.6.0 is not supported on this platform`; this is an upstream wheel-metadata issue. Video decoding is checked separately during runtime verification. Any other dependency conflicts should be resolved.

Download the required models and assets with:

```bash
bash quick_install.sh
```

The installer requires `wget` and `unzip` in addition to the active Python environment. For a demo-only setup, use `bash quick_install.sh --inference-only`, then run `python utils/check_assets.py --mode demo` before starting inference. FLAME requires your own registered account.

Downloads keep existing nonempty files, stop on failures, and use explicit filenames. A broken local symlink must be repaired or removed before downloading to that path. `FAVOR_HF_REPO` and `FAVOR_HF_REVISION` can select the checkpoint repository and revision; the defaults are `atsinouka/favor` and `main`.

*The above installer downloads:*
- *[FLAME](https://flame.is.tue.mpg.de/) model. This requires registration. If you do not have an account, you can register at [https://flame.is.tue.mpg.de/](https://flame.is.tue.mpg.de/).*
- *The [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) model.*
- *The [wav2vec 2.0](https://arxiv.org/abs/2006.11477) base model used by the encoder.*
- *Training assets, including the [pretrain](https://huggingface.co/atsinouka/favor/blob/main/pretrain.pt) and [FAVOR checkpoint](https://huggingface.co/atsinouka/favor/blob/main/favor.pt), the frozen [SMIRK](https://github.com/georgeretsi/smirk) generator, and [MICA](https://github.com/Zielon/MICA).*

The checkpoint links must be accessible to the person running the installer. Third-party assets retain their upstream terms; download FLAME using your registered account.

| Asset | Required location | Used for | How to obtain it |
| --- | --- | --- | --- |
| FAVOR checkpoint | `pretrained_models/favor.pt` | Demo | FAVOR model repository above |
| Vision-only pretraining checkpoint | `pretrained_models/pretrain.pt` | FAVOR training | FAVOR model repository above |
| FLAME2020 generic model | `assets/FLAME2020/generic_model.pkl` | All modes | Registered FLAME download through the installer |
| MediaPipe Face Landmarker, model version 1 | `assets/face_landmarker.task` | Demo and landmark preprocessing | Installer |
| wav2vec 2.0 base 960h | `assets/wav2vec2/wav2vec2_fairseq_base_ls960_asr_ls960.pth` | Demo and FAVOR training | Installer, from the official torchaudio model URL |
| SMIRK checkpoint | `pretrained_models/SMIRK_em1.pt` | Pretraining and FAVOR training | Installer, from the SMIRK release |
| MICA checkpoint | `assets/mica.tar` | Vision-only pretraining | Installer, subject to MICA's terms |
| Lip-reader weights and configuration | `assets/LRS3_V_WER32.3/model.pth` and `model.json` | FAVOR training | Upstream visual speech recognition release; see Dataset Preparation below |
| VGG16 ImageNet weights | PyTorch's model cache | FAVOR training | Downloaded automatically by torchvision on first use; internet access or a populated cache is required |
| NatOcc image/mask pairs | `datasets/face_occlusion_generation/dataset/` | FAVOR training | Upstream NatOcc data; see Dataset Preparation below |
| Dataset media, landmarks, and split lists | Paths referenced by `datasets/lists/*.json` | Training | Prepare the licensed datasets following Dataset Preparation below |

The repository includes the renderer template, landmark embeddings, eyelid arrays, and FLAME masks. Keep these files in the release. Check local asset availability before running:

```bash
python utils/check_assets.py --mode demo
python utils/check_assets.py --mode pretrain
python utils/check_assets.py --mode train
python utils/check_assets.py --mode train --check-media
```

`--check-media` also checks the first clip of each configured split for the required frame rate and sample rate. It does not scan every clip.

## Inference

Run FAVOR on the example video:

```bash
python demo_video.py \
  --input_path samples/dafoe.mp4 \
  --checkpoint pretrained_models/favor.pt \
  --out_path output
```

## Training

<details>
<summary><strong>Dataset Preparation</strong></summary>


Unified FAVOR training uses [LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/), [MEAD](https://github.com/uniBruce/Mead), and [ViCo](https://vico-challenge.github.io/).

Videos must be sampled at 25 fps and paired with 16 kHz WAV files and precomputed FAN and MediaPipe landmarks. The preprocessing scripts are provided in `datasets/preprocess_scripts/`:

Convert source media before computing landmarks. In particular, raw ViCo clips can be 30 fps; landmark files from the original frame rate must be regenerated for the converted video:

```bash
ffmpeg -i INPUT_VIDEO -vf fps=25 -an -c:v libx264 -pix_fmt yuv420p VIDEO_25FPS.mp4
ffmpeg -i INPUT_VIDEO -vn -ac 1 -ar 16000 AUDIO_16KHZ.wav
```

Then generate the landmarks:

```bash
python datasets/preprocess_scripts/apply_mediapipe_to_dataset.py \
  --root_path PATH_TO_VIDEOS \
  --output_path PATH_TO_MEDIAPIPE_LANDMARKS

python datasets/preprocess_scripts/apply_fan_to_dataset.py \
  --input PATH_TO_VIDEOS \
  --output PATH_TO_FAN_LANDMARKS
```

FAN preprocessing uses the [iBUG face-alignment implementation](https://github.com/hhj1897/face_alignment). Each entry in a dataset list must contain:

```json
{
  "source_path": "PATH_TO_VIDEO.mp4",
  "wav_path": "PATH_TO_AUDIO.wav",
  "fan_landmarks_path": "PATH_TO_FAN_LANDMARKS.npz",
  "mediapipe_landmarks_path": "PATH_TO_MEDIAPIPE_LANDMARKS.npz",
  "subject_id": "SUBJECT_ID",
  "is_video": true,
  "num_frames": 100
}
```

Store split lists as JSON dictionaries, for example `{"train": [...], "val": [...]}`, and update the paths in `configs/config_pretrain.yaml` and `configs/config_train.yaml`.

Synthetic training occlusions use the hand and object assets from [NatOcc](https://github.com/kennyvoo/face-occlusion-generation). Place them under:

```text
datasets/face_occlusion_generation/dataset/
```

The lip-reading supervision requires the pretrained `LRS3_V_WER32.3` model from [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages):

```text
assets/LRS3_V_WER32.3/model.pth
assets/LRS3_V_WER32.3/model.json
```

The [SPECTRE training-data script](https://github.com/filby89/spectre/blob/master/get_training_data.sh) also identifies the upstream `LRS3_V_WER32.3.zip` archive containing both files. Follow the source's applicable terms. FAN preprocessing additionally requires the upstream iBUG face detection and face alignment packages; follow their installation instructions before running `apply_fan_to_dataset.py`.

</details>

### Pretraining

At the pretraining stage, we use only the visual modality for 50 epochs.

```bash
python train.py configs/config_pretrain.yaml train.log_path=logs/pretrain
```

### FAVOR training

The training configuration uses both audio and visual modalities and initializes the pose and shape branches from `pretrain.pt`. These branches remain frozen while the audio-visual expression branch is trained.

```bash
python train.py configs/config_train.yaml train.log_path=logs/train
```

The supplied configurations use these settings:

| Setting | Pretraining | FAVOR training |
| --- | --- | --- |
| Epochs | 50 | 10 |
| Configured learning rate | `1e-3` | `1e-3` |
| Initial encoder learning rate after internal scaling | `0.00025` | `0.00025` |
| Expression regularization weight | `1e-2` | `1e-3` |
| VGG perceptual loss weight | Not used | `0.1` |

Both trainers multiply the configured learning rate by `0.25`. FAVOR's landmark Soft-DTW term is divided by `2000` before applying the overall landmark loss weight of `100`, giving it an effective coefficient of `0.05`. These values describe the current configurations and implementation.

## Verification

Run the checkpoint compatibility tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

These tests check loading both checkpoint naming formats, equivalent predictions, and rejection of missing or unexpected required weights.

Release smoke checks also passed from a clean local Git clone with the documented PyTorch version on an NVIDIA L40S: public model downloads, demo output with audio, pretraining optimizer updates, all three FAVOR modality modes, validation, and checkpoint save/reload. The checks used existing registered FLAME assets, lip-reader weights, prepared MEAD data, and representative NatOcc image/mask pairs. They used small batches and short clips; full 50-epoch training and reproduction of the paper's benchmark results were not rerun as part of these checks.

## Benchmarks

The paper introduces two benchmarks for evaluation:

- **FAVOR-bench:** a dataset recorded in our laboratory, comprising 336 talking-face sequences from 24 participants and containing both clean recordings and recordings with real physical mouth occlusions. The sequences were captured using a multiview setup with one frontal and four side-view RGB-D cameras, with corresponding per-frame 3D reference meshes. A Hugging Face dataset link will be added after release.
- **VOCASET-occl:** frontal-view VOCASET sequences of frontal camera augmented with realistic synthetic hand and microphone occlusions. Every sequence contains a deterministic occlusion applied to 50–100% of its frames, with subtle motion around the occluder's initial position.
  First, download VOCASET and then generate VOCASET-occl from the repository root:

  ```bash
  python datasets/preprocess_scripts/generate_vocaset_occl.py \
    --vocaset-root /path/to/VOCASET \
    --output-dir /path/to/VOCASET-occl
  ```

  For each sequence, the script saves a 25 fps VOCASET-occl video, 16 kHz audio, the corresponding 3D meshes, and metadata in index.json.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{tsinouka2027favor,
  title     = {{FAVOR}: Robust Audio-Visual 4D Face Reconstruction Under Occlusion},
  author    = {Tsinouka, Angeliki and Retsinas, George and Maragos, Petros and Filntisis, Panagiotis P.},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements

FAVOR builds upon [SMIRK](https://github.com/georgeretsi/smirk) and uses components or models from [FLAME](https://flame.is.tue.mpg.de/), [MICA](https://github.com/Zielon/MICA), [wav2vec 2.0](https://github.com/facebookresearch/fairseq/tree/main/examples/wav2vec), [SPECTRE](https://github.com/filby89/spectre), and [MediaPipe](https://github.com/google-ai-edge/mediapipe).

This work was supported by the European Union under Horizon Europe grant No. 101136568 (HERON). We also acknowledge the EuroHPC Joint Undertaking for access to the Leonardo supercomputer at CINECA, Italy.
