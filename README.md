<div align="center">

<h1>VSREval</h1>

<p><b>Evaluation bench for video super-resolution: eleven metrics, one command, one JSON.</b></p>

<p>
  <a href="https://pypi.org/project/vsreval/"><img src="https://img.shields.io/pypi/v/vsreval?color=blue" alt="PyPI"></a>
  <a href="https://pypi.org/project/vsreval/"><img src="https://img.shields.io/pypi/pyversions/vsreval" alt="Python"></a>
  <a href="https://pepy.tech/project/vsreval"><img src="https://static.pepy.tech/badge/vsreval" alt="Downloads"></a>
  <a href="https://github.com/Shundi-Wu/VSREval/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <a href="https://github.com/Shundi-Wu/VSREval/stargazers"><img src="https://img.shields.io/github/stars/Shundi-Wu/VSREval?style=social&cacheSeconds=3600" alt="Stars"></a>
</p>

<p>
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-metrics">Metrics</a> ·
  <a href="#-inputs-and-outputs">Inputs & Outputs</a> ·
  <a href="#-python-api">Python API</a> ·
  <a href="#-citation">Citation</a> ·
  <a href="#-license">License</a>
</p>

</div>

Scoring a VSR model usually means juggling several repositories: pyiqa for the image metrics, the DOVER and FAST-VQA
code bases for video quality, a FlowNet2/RAFT setup for the warping error, each with its own dependencies, input
conventions and sources of randomness. **VSREval** puts all of them behind a single `pip`-installable command that
reads a folder of videos (or frame folders) and writes one `results.json`.

- 🧩 **One environment.** DOVER, FasterVQA and RAFT are vendored and trimmed; the image metrics come from
  [pyiqa](https://github.com/chaofengc/IQA-PyTorch). Pure PyTorch, no compiled CUDA extensions.
- 📐 **One protocol.** Every input, prediction and ground truth alike, is converted to the same lossless format before
  any metric reads it. A folder of PNG frames and the lossless MP4 saved from it give identical scores.
- 🎯 **Deterministic.** The random fragment crops of DOVER/FasterVQA are seeded and the torchvision anti-aliasing change
  is pinned, so a video gets the same score on every run, every machine, every model.
- 🧾 **Self-describing results.** `results.json` records the protocol version, library versions, what every input file
  was (codec, pixel format, lossless or not) and a warning for each lossy input.

## 🚀 Quick Start

```bash
uv tool install vsreval            # or: pip install vsreval
vsreval weights --download         # DOVER, FasterVQA, RAFT weights → ~/.cache/vsreval/weights (SHA-256 verified)

vsreval eval --pred results/UDM10 --gt datasets/UDM10/GT-Video --out results/UDM10/vsreval
```

```text
samples: 100%|██████████| 10/10
{
  "count": 10,
  "average": {
    "psnr": 28.5, "ssim": 0.85, "lpips": 0.12, "dists": 0.06,
    "musiq": 58.0, "clipiqa": 0.45, "niqe": 4.5, "maniqa": 0.30,
    "dover": 0.80, "fastervqa": 0.80, "ewarp": 1.1
  }
}
```

No ground truth? Full-reference metrics are skipped automatically, or pick the metrics yourself:

```bash
uvx vsreval eval --pred results/UDM10 --metrics dover,fastervqa,ewarp     # runs without installing
```

<details>
<summary>Other ways to install</summary>

```bash
# a clone, with the exact versions of uv.lock (the versions the scores below were produced with)
git clone https://github.com/Shundi-Wu/VSREval && cd VSREval && uv sync
uv run vsreval eval --pred results/UDM10 --gt datasets/UDM10/GT-Video

# the latest, unreleased version
uv tool install git+https://github.com/Shundi-Wu/VSREval
```

The weight cache can be moved with `$VSREVAL_WEIGHTS`. If the uv cache lives on a network drive (NFS), uv can read
freshly written files back empty and installs fail; point `UV_CACHE_DIR` at a local disk.

</details>

<details>
<summary>All options</summary>

| Command | Description |
| --- | --- |
| `vsreval eval` | Score a directory of predictions |
| `vsreval list` | List the available metrics |
| `vsreval weights [--download]` | Show the state of the weight cache, download the missing files |

| `eval` option | Default | Description |
| --- | --- | --- |
| `--pred` | – | Directory of predicted videos or frame directories |
| `--gt` | – | Directory of ground truth, matched to the predictions by name; needed for `psnr ssim lpips dists` |
| `--metrics` | `all` | Comma-separated subset, e.g. `psnr,lpips,dover` |
| `--out` | `vsreval_out` | Output directory |
| `--device` | `cuda` | Device |
| `--force` | – | Recompute metrics whose result file already exists |
| `--limit N` | – | Only the first N samples |

</details>

## 📊 Metrics

| Metric | Type | Scope | ↑ / ↓ | Implementation |
| :-- | :-- | :-- | :-: | :-- |
| `psnr` | full-reference | frame | ↑ | pyiqa |
| `ssim` | full-reference | frame | ↑ | pyiqa |
| `lpips` | full-reference | frame | ↓ | pyiqa |
| `dists` | full-reference | frame | ↓ | pyiqa |
| `musiq` | no-reference | frame | ↑ | pyiqa |
| `clipiqa` | no-reference | frame | ↑ | pyiqa |
| `niqe` | no-reference | frame | ↓ | pyiqa |
| `maniqa` | no-reference | frame | ↑ | pyiqa, KonIQ-10k checkpoint (pyiqa default) |
| `dover` | no-reference | video | ↑ | [DOVER](https://github.com/VQAssessment/DOVER) (Wu et al., ICCV 2023), overall score, `DOVER.pth` |
| `fastervqa` | no-reference | video | ↑ | [FasterVQA](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA) (Wu et al., TPAMI 2023), `FAST_VQA_3D_1_1.pth` |
| `ewarp` | temporal | video | ↓ | E<sub>warp</sub>: [RAFT](https://github.com/princeton-vl/RAFT) warping error with forward-backward occlusion mask, ×1000, after [EvalCrafter](https://github.com/evalcrafter/EvalCrafter) |

Frame metrics are averaged over the frames of a video; every metric is then averaged over the videos.

## 📁 Inputs and Outputs

`--pred` and `--gt` are directories whose entries are **video files** (`.mp4 .mkv .avi .mov`) or **directories of frames**
(`.png .jpg`), matched by name. Prediction and ground truth may mix the two forms; if they differ in size or length, both
are cut to the common centre region and the common number of frames.

```text
results/UDM10/                 datasets/UDM10/GT-Video/
├── archpeople.mp4             ├── archpeople.mkv
├── archwall.mp4               ├── archwall.mkv
├── auditorium/                ├── auditorium.mkv
│   ├── 00000.png              └── ...
│   └── ...
└── ...
```

`--out` receives one `<metric>.json` per metric and `results.json` with everything:

```jsonc
{
  "protocol": "vsreval-v1",
  "versions": { "vsreval": "0.1.1", "torch": "2.8.0", "pyiqa": "0.1.17", ... },
  "count": 10,
  "average":    { "psnr": 28.5, "ssim": 0.85, "lpips": 0.12, ... },
  "per_sample": { "archpeople": { "psnr": 27.9, "ssim": 0.84, ... }, ... },
  "inputs": {
    "archpeople": {
      "pred": { "kind": "video", "codec": "h264", "pix_fmt": "yuv444p", "width": 1272, "height": 720,
                "frames": 32, "lossless": true, "detail": "lossless" },
      "gt":   { "kind": "video", "codec": "h264", "pix_fmt": "gbrp", ... }
    }, ...
  },
  "warnings": []
}
```

Re-running on the same folder is cheap: a metric file is reused when it was computed under the same protocol for the
same set of samples (`--force` recomputes). Converted inputs are cached in `<out>/_videos`.

## 🐍 Python API

```python
import vsreval

results = vsreval.evaluate("results/UDM10", "datasets/UDM10/GT-Video",
                           metrics=["psnr", "lpips", "dover", "ewarp"], out="results/UDM10/vsreval", device="cuda")
print(results["average"])        # {'psnr': 28.5, 'lpips': 0.12, 'dover': 0.80, 'ewarp': 1.1}
```

`evaluate(pred, gt=None, metrics=None, out="vsreval_out", device="cuda", force=False, limit=None)` returns the content of
`results.json` as a dict.

## 📎 Citation

If you use VSREval in your research, please cite:

```bibtex
@misc{vsreval,
  author       = {Shundi Wu},
  title        = {{VSREval}: Evaluation Bench for Video Super-Resolution},
  howpublished = {\url{https://github.com/Shundi-Wu/VSREval}},
  year         = {2026}
}
```

## 💡 Acknowledgements

The image metrics are computed by [pyiqa](https://github.com/chaofengc/IQA-PyTorch). `src/vsreval/_vendor` holds trimmed
copies of [DOVER](https://github.com/VQAssessment/DOVER), [FAST-VQA](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA)
and [RAFT](https://github.com/princeton-vl/RAFT) (as used by [EvalCrafter](https://github.com/evalcrafter/EvalCrafter)); see
[`_vendor/NOTICE.md`](src/vsreval/_vendor/NOTICE.md) for sources, commits and modifications. Weights are downloaded on
first use and verified by SHA-256; they are not part of the repository. We thank the authors for their open-source work.

## 📄 License

The code of this repository outside `src/vsreval/_vendor` is released under the [MIT License](LICENSE). The vendored
DOVER and FAST-VQA code is under the S-Lab License 1.0 (non-commercial) and RAFT under BSD-3-Clause; their licence files
stay next to the code, so using the video metrics is subject to those terms. The model weights have their own licences.
