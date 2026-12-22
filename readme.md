# FAVOR: Robust Audio-Visual 4D Face Reconstruction Under Occlusion

Official PyTorch implementation of the [WACV 2027](https://wacv.thecvf.com/) paper FAVOR: Robust Audio-Visual 4D Face Reconstruction Under Occlusion.

Angeliki Tsinouka, George Retsinas, Petros Maragos, Panagiotis P. Filntisis

**[Paper](https://arxiv.org/abs/2612.24746)** | **[Models](https://huggingface.co/atsinouka/favor)** | **[FAVOR-bench](https://huggingface.co/datasets/atsinouka/FAVOR-bench)**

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

Use Python 3.9, PyTorch 2.0.1, and CUDA 11.7 on Linux.

```bash
git clone https://github.com/atsinouka/favor.git
cd favor

conda create -n favor python=3.9
conda activate favor
python -m pip install --upgrade "pip<26" "setuptools<81" wheel
python -m pip install --no-build-isolation -r requirements.txt

python -m pip install --no-index --no-cache-dir pytorch3d \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu117_pyt201/download.html
conda install -c conda-forge ffmpeg wget unzip "cudatoolkit=11.7"
```

Download the required models and assets with:

```bash
bash quick_install.sh
```

The installer downloads the FAVOR and pretraining checkpoints, FLAME, MediaPipe, wav2vec 2.0, SMIRK, and MICA. [FLAME](https://flame.is.tue.mpg.de/) requires registration.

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


Unified FAVOR training uses [LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/), [MEAD](https://github.com/uniBruce/Mead), and [ViCo](https://vico-challenge.github.io/). Pretraining uses LRS3, MEAD, and [CelebV-Text](https://celebv-text.github.io/), and both stages validate on CelebV-Text, MEAD, and LRS3.

Prepare 25 fps videos and 16 kHz WAV files, then generate FAN and MediaPipe landmarks:

```bash
python datasets/preprocess_scripts/apply_mediapipe_to_dataset.py \
  --root_path PATH_TO_VIDEOS \
  --output_path PATH_TO_MEDIAPIPE_LANDMARKS

python datasets/preprocess_scripts/apply_fan_to_dataset.py \
  --input PATH_TO_VIDEOS \
  --output PATH_TO_FAN_LANDMARKS
```

FAN preprocessing requires the iBUG face detection and face alignment packages; follow the [upstream installation instructions](https://github.com/hhj1897/face_alignment). Then create the dataset lists. Run the script once per dataset (`lrs3`, `mead`, `celebvtext`, `vico`); the WAV and landmark files must mirror the folder layout of the videos, as produced by the two landmark scripts above:

```bash
python datasets/preprocess_scripts/create_dataset_lists.py --dataset lrs3 \
  --videos PATH_TO_VIDEOS \
  --wavs PATH_TO_WAVS \
  --mediapipe PATH_TO_MEDIAPIPE_LANDMARKS \
  --fan PATH_TO_FAN_LANDMARKS
```

This writes `datasets/lists/lrs3_lists.json` with the train, validation and test splits used in the paper, the paths that `configs/config_pretrain.yaml` and `configs/config_train.yaml` expect. Clips with a missing WAV or landmark file are left out; add `--skip_wrong_fps` to also leave out videos that are not 25 fps.

Synthetic training occlusions use the hand and object occluders of [NatOcc](https://github.com/kennyvoo/face-occlusion-generation). From the [NatOcc Google Drive](https://drive.google.com/drive/folders/15nZETWlGMdcKY6aHbchRsWkUI42KTNs5?usp=sharing), download the 11k Hands masks and the COCO object images and masks; download the hand images from [11k Hands](https://sites.google.com/view/11khands). Place them as follows (each image is paired with the mask of the same name; images without a mask are ignored):

```text
datasets/face_occlusion_generation/dataset/
├── 11k-hands_img/      Hand_0000002.jpg, ...
├── 11k-hands_mask/     Hand_0000002.png, ...
├── object_image_sr/    {object}.jpg
└── object_image_x4/    {object}.png
```

The lip-reading supervision requires the pretrained `LRS3_V_WER32.3` model from [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages). Download [`LRS3_V_WER32.3.zip`](https://drive.google.com/file/d/1yHd4QwC7K_9Ro2OM_hC7pKUT2URPvm_f/view) (linked by the [SPECTRE training-data script](https://github.com/filby89/spectre/blob/master/get_training_data.sh)) and extract it into `assets/` (`unzip LRS3_V_WER32.3.zip -d assets/`), so that these files exist:

```text
assets/LRS3_V_WER32.3/model.pth
assets/LRS3_V_WER32.3/model.json
```

If Google Drive reports too many downloads, try again later or download the file in a browser.

Check that all training assets are in place with:

```bash
python utils/check_assets.py --mode train
```

</details>

### Pretraining

At the pretraining stage, we use only the visual modality for 50 epochs.

```bash
python train.py configs/config_pretrain.yaml train.log_path=logs/pretrain
```

### FAVOR training

The training configuration uses both audio and visual modalities and initializes the pose and shape branches from `pretrain.pt`. These branches remain frozen while the audio-visual expression branch is trained.

```bash
NUMBA_CUDA_USE_NVIDIA_BINDING=1 python train.py configs/config_train.yaml train.log_path=logs/train
```

## Benchmarks

The paper introduces two benchmarks for evaluation:

- **FAVOR-bench:** a dataset recorded in our laboratory, comprising 336 talking-face sequences from 24 participants and containing both clean recordings and recordings with real physical mouth occlusions. The sequences were captured using a multiview setup with one frontal and four side-view RGB-D cameras, with corresponding per-frame 3D reference meshes. Available on [Hugging Face](https://huggingface.co/datasets/atsinouka/FAVOR-bench).
- **VOCASET-occl:** frontal-view VOCASET sequences of frontal camera augmented with realistic synthetic hand and microphone occlusions. Every sequence contains a deterministic occlusion applied to 50–100% of its frames, with subtle motion around the occluder's initial position.
  First, download the VOCASET image sequences, registered meshes, and audio, and arrange them in one folder per subject, with each sentence's audio next to its folder and its frontal images (camera `26_C`) and meshes together inside it:

  ```text
  VOCASET/
  └── FaceTalk_170725_00137_TA/
      ├── sentence01.wav
      └── sentence01/
          ├── sentence01.000001.26_C.jpg
          ├── sentence01.000001.ply
          └── ...
  ```

  Then generate VOCASET-occl from the repository root (add `--max-sentences-per-subject 1` for a quick first try):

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
