
<img src="assets/logo.png" alt="Qwen-Drive" width="420">
</p>

<h3 align="center">An Initial Step towards a Vision-Language Foundation Model for Autonomous Driving</h3>

<p align="center">
  Qwen Team &nbsp;&middot;&nbsp; Huazhong University of Science and Technology
</p>

<p align="center">
  📑 <a href="https://arxiv.org/abs/2609.00111">Technical Report</a> &nbsp;|&nbsp;
  📖 <a href="https://qwen.ai/research">Blog</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/Qwen/Qwen-Drive-1.0-4B">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://modelscope.cn/models/Qwen/Qwen-Drive-1.0-4B">ModelScope</a>
</p>

<p align="center">
  <img src="assets/intro.png" alt="Qwen-Drive-1.0 performance overview" width="80%">
</p>

Welcome to the GitHub repository of Qwen-Drive-1.0. Here you can find official information about
Qwen-Drive, and post your questions (Issues).

## Introduction

Qwen-Drive-1.0 retains the architecture of the pretrained Qwen3.5 vision-language model and
integrates **3D perception**, **visual question answering**, and **motion planning** within a
unified framework. The natively multimodal Qwen3.5-4B serves as the shared VLM, with two
external modules attached:

- A **BEV Perception Head** jointly performs 3D object detection, semantic occupancy
  prediction, and BEV map segmentation. It serves as a probe of the 3D information accessible
  from the shared representations and provides an explicit, inspectable interface to 3D scene
  structure.
- A **Planning Expert** conditions on shared VLM representations to generate future ego
  trajectories.
- The original VLM's LLM Decoder remains unchanged, and can handle both General VQA and Driving VQA tasks.

We propose a staged training strategy that integrates perception, language, and planning objectives. By combining driving-specific supervision with general-purpose vision-language data, the model achieves specialized driving competence while retaining broad visual understanding and instruction-following capabilities. This approach is supported by a unified data pipeline that: (1) maps heterogeneous perception annotations into a shared label space; (2) re-annotates driving VQA responses to ensure format and factual consistency; and (3) standardizes trajectories from multiple public driving datasets into a unified waypoint representation.

<p align="center">
  <img src="assets/overview.png" alt="Qwen-Drive-1.0 unified architecture" width="100%">
</p>

<p align="center">
  <img src="assets/perception.png" alt="3D perception results" width="49.4%">
  <img src="assets/planning.png" alt="Planning results" width="49.4%">
</p>

## Performance

### Planning

| | SFT | RL |
| --- | --- | --- |
| NAVSIM v1.1 navtest, PDMS | 88.2 (89.3 best-of-6) | **90.7** (91.4 best-of-6) |
| Waymo Open Dataset E2E test, RFS | 7.78 | **7.91** |
| NVIDIA PhysicalAI open-loop, minADE 3 s | **0.34 m** | 0.38 m |

`SFT` is the imitation-trained Planning Expert. `RL` is the same expert after reward
optimization on the benchmark objectives. Both share one VLM. 3D detection, occupancy and
map segmentation results are in [the technical report](#citation), full planning tables in
[docs/evaluation.md](docs/evaluation.md).

### Driving VQA

| | LingoQA | Ego3D RMSE ↓ | VLAD | SURDS | WaymoQA safety | WaymoQA all | CoC all | IH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| InternVL3.5-8B-Instruct | 46.4 | 23.01 | 54.5 | 32.8 | 54.5 | 58.1 | – | 47.5 |
| LLaVA-OV2-8B | 41.2 | 24.97 | 58.7 | 38.6 | 49.7 | 55.2 | 0.6 | 54.0 |
| Qwen3.5-4B | 70.4 | 13.17 | 65.4 | 53.0 | 62.5 | 67.1 | 2.6 | 59.0 |
| Cosmos-Reason1-7B | 45.2 | 26.71 | 33.6 | 8.5 | 39.5 | 43.9 | 3.2 | 30.5 |
| Cosmos-Reason2-8B | 59.6 | 12.62 | 56.4 | 19.5 | 57.7 | 57.9 | 1.7 | 56.0 |
| Cosmos3-nano | 65.0 | 22.41 | 57.7 | 39.7 | 56.9 | 58.4 | 4.0 | 2.0 |
| MiMo-Embodied-7B | 72.0 | 9.85 | 50.3 | 43.1 | 66.5 | 69.6 | – | 61.0 |
| Alpamayo-1.5-10B | 64.0 | 25.31 | 9.1 | 3.1 | 42.6 | 44.4 | 3.4 | 3.0 |
| **Qwen-Drive-1.0-SFT** | **77.8** | **7.78** | **66.5** | **66.1** | **70.7** | **74.5** | **41.3** | **71.0** |

>LingoQA is scored with Qwen-Plus as the judge instead of the official LingoJudge, which we found to score leniently and inconsistently across scenarios. Under the official LingoJudge protocol Qwen-Drive-1.0-SFT obtains a LingoScore of 79.4. `–` marks an invalid or unparsable response.

On driving-scene understanding, Qwen-Drive-1.0 improves markedly over its Qwen3.5-4B base
while keeping general vision-language ability intact. Driving QA and spatial understanding,
with overall causal-reasoning accuracy on PAI-AV Chain-of-Causation (CoC) and an in-house
Chinese urban driving-decision set (IH):

### General VQA and Reasoning:

| | MMBench | MMStar | MMMU | MMMU-Pro std | MMMU-Pro vis | CharXiv | OCRBench | RealWorldQA | SimpleVQA | CountQA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| InternVL3.5-8B-Instruct | 80.0 | 64.1 | 62.0 | 46.4 | 42.3 | 41.7 | 83.2 | 66.9 | 40.8 | 20.9 |
| LLaVA-OV2-8B | 82.7 | 64.9 | 54.7 | 36.3 | 26.0 | 40.1 | 79.3 | 71.8 | 36.7 | 22.6 |
| Qwen3.5-4B | **87.1** | 75.3 | **73.4** | **64.9** | **61.3** | **65.1** | 86.9 | 76.3 | **47.8** | 35.9 |
| Cosmos-Reason1-7B | 80.0 | 63.5 | 54.2 | 38.4 | 35.8 | 39.7 | 85.2 | 67.5 | 45.0 | 18.5 |
| Cosmos-Reason2-8B | 82.8 | 65.3 | 59.1 | 36.1 | 43.5 | 42.5 | **87.0** | 67.5 | 45.3 | 22.3 |
| Cosmos3-nano | 79.6 | 66.7 | 60.9 | 46.4 | 40.8 | 42.1 | 85.2 | 69.7 | 45.0 | 23.6 |
| MiMo-Embodied-7B | – | 22.4 | – | 27.4 | 28.1 | 57.5 | 78.8 | 28.5 | – | 22.6 |
| Alpamayo-1.5-10B | 7.5 | 26.1 | 27.4 | 15.6 | 13.5 | 1.5 | 3.2 | 46.9 | – | 4.7 |
| **Qwen-Drive-1.0-SFT** | 85.5 | **75.9** | 72.7 | 62.7 | 59.7 | 64.4 | 86.4 | **79.0** | 46.1 | 31.7 |

### Spatial Understanding and Grounding:

| | EmbSpatial | ERQA | RefSpatial | Omni3D | ODinW13 |
| --- | --- | --- | --- | --- | --- |
| InternVL3.5-8B-Instruct | 74.2 | 42.0 | – | – | – |
| LLaVA-OV2-8B | 78.4 | 42.3 | – | – | – |
| Qwen3.5-4B | 76.0 | 46.3 | **54.5** | **47.4** | 40.8 |
| Cosmos-Reason1-7B | 68.8 | 38.5 | 0.4 | – | 4.8 |
| Cosmos-Reason2-8B | 77.6 | 43.3 | 51.8 | 32.9 | 40.2 |
| Cosmos3-nano | 77.9 | 41.3 | – | 32.3 | 35.9 |
| MiMo-Embodied-7B | 45.1 | 39.8 | 2.2 | – | – |
| Alpamayo-1.5-10B | 20.6 | 27.5 | – | – | – |
| **Qwen-Drive-1.0-SFT** | **78.9** | **48.5** | 50.8 | 45.8 | **45.9** |

Comparisons are reproduced under one protocol with near-deterministic decoding; see
[the technical report](#citation) for the full setup.

## Models

The model can be downloaded from Hugging Face or ModelScope. Everything ships in one directory. The VLM sits at its root, shared by every task, and each task head in a subfolder beside it.

```
Qwen-Drive-1.0-4B/          9.1 GB  the VLM, which on its own serves the VQA mode
├── planner-sft/            2.1 GB  Planning Expert, imitation-trained
├── planner-rl/             2.1 GB  Planning Expert after reward optimization
└── perception/             0.5 GB  BEV perception head
```

A head is attached when the VLM is loaded:

```python
model = QwenDriveForPlanning.from_pretrained(
    "Qwen-Drive-1.0-4B", planner="Qwen-Drive-1.0-4B/planner-rl", dtype=torch.bfloat16
)
```

`planner-rl` was reward-optimized only on reasoning-conditioned rollouts, so run it in the
reasoning planning mode. `planner-sft` covers both direct and reasoning planning.

## Install

A GPU with 24 GB+ of memory is recommended.

```bash
git clone <repository-url> qwen-drive && cd qwen-drive

# Any Python virtual environment works; conda is shown here
conda create -n qwen-drive python=3.10
conda activate qwen-drive

pip install -e. --no-build-isolation        # or: pip install -r requirements.txt
```

## Quick start

`data/demo/` bundles four WOD-E2E planning scenes with their frames in one Parquet file and
six perception frames, so the commands below need nothing but the weights. The scenes cover
a night intersection whose light turns green, a left turn, a right turn, and a slow-down past
a parked truck.

`scripts/demo.py --plot` writes a summary figure: the camera ring of the scene on the left,
one row per view and one column per timestep, the predicted trajectories against the ground
truth on the right, and the generated reasoning underneath.

```bash
export PYTHONPATH=src
python scripts/demo.py --model Qwen-Drive-1.0-4B --planner Qwen-Drive-1.0-4B/planner-rl \
    --scenes data/demo/planning_scenes.jsonl --image-archive data/demo/frames.parquet \
    --plot demo.png
```

```python
import torch
from qwen_drive import InferenceMode, QwenDriveForPlanning
from qwen_drive.benchmarks import read_scene_file
from qwen_drive.images import ImageArchive

model = QwenDriveForPlanning.from_pretrained(
    "Qwen-Drive-1.0-4B",
    planner="Qwen-Drive-1.0-4B/planner-rl",
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
).to("cuda").eval()

scene = next(
    read_scene_file(
        "data/demo/planning_scenes.jsonl",
        image_archive=ImageArchive.open("data/demo/frames.parquet"),
    )
).scene

result = model.run(InferenceMode.REASONING_PLANNING, scene=scene, num_samples=6)
print(result.reasoning)
print(result.trajectories.shape)   # (6, 50, 3) -> (x, y, heading), 5 s at 10 Hz
```

**[docs/cookbook.md](docs/cookbook.md)** has recipes for VQA, best-of-N planning, benchmark
runs, multi-GPU evaluation, perception inference and visualization.

## Running on Apple Silicon (MPS)

All three modes also run on Apple-silicon Macs through PyTorch's MPS backend. Checked on an
M5 Max (64 GB, macOS 26) with torch 2.13.0 and transformers 5.14.1 in bf16, on the bundled
demo data.

flash-attn, causal-conv1d and flash-linear-attention do not build on macOS, so install the
package without them. Qwen3.5's linear attention then runs on the PyTorch implementation in
transformers.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "torch==2.13.0" torchvision "transformers>=5.14.0,<5.15.0" accelerate safetensors \
    numpy pillow opencv-python matplotlib tqdm pyarrow
pip install -e . --no-deps
```

`scripts/demo.py` requests FlashAttention 2, so use the per-mode scripts with
`--device mps --attn-implementation sdpa`:

```bash
export PYTHONPATH=src
python scripts/run_vqa.py --model Qwen-Drive-1.0-4B --device mps \
    --image data/demo/frames/scene0_3.jpg --question "What should the ego vehicle do next?"

python scripts/run_planning.py --model Qwen-Drive-1.0-4B --planner Qwen-Drive-1.0-4B/planner-rl \
    --scenes data/demo/planning_scenes.jsonl --image-root data/demo \
    --output outputs/planning_demo/predictions.jsonl --mode reasoning_planning --num-samples 6 \
    --device mps --attn-implementation sdpa --num-workers 0

python scripts/run_perception.py --vlm Qwen-Drive-1.0-4B --model Qwen-Drive-1.0-4B/perception \
    --frames data/demo/perception --output outputs/perception_demo \
    --device mps --attn-implementation sdpa
```

| Mode | Wall time on the demo data (one run, model load included) |
| --- | --- |
| VQA, one image | 18 s |
| Reasoning planning, 4 scenes × 6 samples | 30 s (4.9 s per scene) |
| Perception, 6 frames | 65 s (peak MPS allocation about 15 GB) |

Against the demo ground truth the planned trajectories reach an ADE of 0.23–0.56 m, and
75–100% of the predicted boxes lie within 2 m of a labelled object.

## Running the perception head and planner on MLX

`src/qwen_drive_perception_mlx/` and `src/qwen_drive_mlx/` are an [MLX](https://github.com/ml-explore/mlx)
implementation of the perception head (view transform, BEV encoder, detection decoder, occupancy
refiner, map decoder), of the VLM feature taps the head reads, and of the Planning Expert. They load
the released checkpoints unchanged: the module tree and attribute names match the PyTorch classes, so
the tensor keys are the same, and only the convolution weight layout is transposed to MLX's
channel-last order at load time.

The motivation is arithmetic, not tidiness. On an M5 Max the three 3D convolutions of the view
transform (256 channels over a 16 x 200 x 200 voxel volume), which dominate a perception frame,
take 1,584 ms under PyTorch MPS and 487 ms under MLX.

```bash
pip install "mlx>=0.31.2" "mlx-vlm==0.6.0"
export PYTHONPATH=src
```

```python
import mlx.core as mx
from qwen_drive_perception_mlx import load_model, decode_boxes
from qwen_drive_mlx import QwenDriveVLM, load_planner

vlm = QwenDriveVLM("Qwen-Drive-1.0-4B-VLM-mlx-bf16")        # or the 8-bit conversion
heads = load_model("Qwen-Drive-1.0-4B/perception", dtype=mx.bfloat16)
planner = load_planner("Qwen-Drive-1.0-4B", "Qwen-Drive-1.0-4B/planner-rl")
```

`tools/mlx_port/` holds the scripts used to check the port: `capture_ref.py` and `capture_cpu.py`
record per-stage PyTorch reference tensors, `compare_ref.py` walks the MLX stack against them,
`test_ops.py` compares the replacement primitives (grid sampling, multi-scale deformable attention,
voxel pooling, separable interpolation) against PyTorch on random inputs, and `eval_gt.py` /
`eval_planning.py` score both implementations against the bundled demo ground truth.

Measured on an M5 Max (64 GB), mlx 0.31.2, on the demo data:

| | PyTorch MPS bf16 | MLX bf16 | MLX float32 | PyTorch CPU float32 |
| --- | ---: | ---: | ---: | ---: |
| Perception, per frame (6-8 cameras) | 4.46 s | **2.37 s** | 3.32 s | 21.9 s |
| Detection recall / precision at 2 m | 0.677 / 0.597 | 0.672 / 0.581 | 0.683 / 0.636 | 0.683 / 0.636 |
| Occupancy mIoU / map mIoU | 0.359 / 0.688 | 0.357 / 0.687 | 0.360 / 0.688 | 0.360 / 0.688 |

| Planning, 4 demo scenes x 6 samples | PyTorch MPS bf16 | MLX bf16 | MLX, 8-bit VLM |
| --- | ---: | ---: | ---: |
| Direct planning, ADE | 0.383 m | 0.377 m | 0.376 m |
| Reasoning planning, ADE | 0.382 m | 0.387 m | 0.380 m |
| Wall time, direct / reasoning | 4.57 / 5.13 s | 2.12 / 3.64 s | 3.38 / 2.83 s |

Two notes from the cross-checks:

* MLX float32 reproduces PyTorch float32 on every metric above. On this machine, however, MLX runs
  float32 matrix multiplies and convolutions at bfloat16 precision by default (relative error around
  1e-3); `MLX_METAL_GPU_ARCH=apple9` restores exact float32 at roughly 15% lower throughput, and the
  comparison scripts assume it. float16 overflows and is not usable.
* The MPS spatial cross-attention output differs from the same computation on CPU by 1.2e-3 to
  3.0e-3 relative, at every camera count from one to six, while the temporal self-attention in the
  same block agrees to 2e-5. The MLX path matches CPU. The PyTorch reference tensors for the stage
  comparison are therefore captured on CPU, not on MPS.

## Documentation

| Doc | Contents |
| --- | --- |
| [docs/cookbook.md](docs/cookbook.md) | recipes for every inference mode and benchmark |
| [docs/model.md](docs/model.md) | architecture, configuration fields, decoding parameters |
| [docs/data.md](docs/data.md) | scene-file format, obtaining the frames, frame packing |
| [docs/evaluation.md](docs/evaluation.md) | benchmark protocols, metric definitions, result tables |
| [docs/perception.md](docs/perception.md) | perception setup, demo data layout, coordinate conventions |

## Repository layout

```
qwen-drive/
├── src/qwen_drive/             # VQA + planning: model, scenes, benchmarks, metrics
├── src/qwen_drive_perception/  # perception mode (+ CUDA kernels under ops/)
├── scripts/                    # demo, prediction and scoring, visualization
├── data/demo/                  # bundled demo scenes and perception frames
├── data/benchmarks/            # the four benchmark scene files (relative frame paths)
├── assets/                     # figures
└── docs/
```

## Citation

If you find our work helpful, feel free to cite us.

```bibtex
@misc{zhou2026qwendrive10initialstepvisionlanguage,
      title={Qwen-Drive-1.0: An Initial Step towards a Vision-Language Foundation Model for Autonomous Driving}, 
      author={Xin Zhou and Zongchuang Zhao and Zhibo Yang and Mingsheng Li and Humen Zhong and Shuai Bai and Du Chu and Ruizhe Chen and Zhaohai Li and Jun Tang and Qiuyue Wang and Mingkun Yang and Jiazhao Zhang and Dayiheng Liu and Dingkang Liang and Xiang Bai},
      year={2026},
      eprint={2609.00111},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.00111}, 
}
```

## License

Qwen-Drive-1.0 is released under the Apache 2.0 license. Please find more details in the
[LICENSE](LICENSE) file.
