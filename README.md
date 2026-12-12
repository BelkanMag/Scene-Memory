# Persistent 3D Scene Memory for Embodied Agents

*An experimental RGB-D pipeline for open-vocabulary 3D object mapping, multi-view association, and temporal state tracking in Habitat-Sim.*

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C)
![SAM 2.1 and CLIP](https://img.shields.io/badge/SAM_2.1-CLIP-167D76)
![Habitat-Sim](https://img.shields.io/badge/Simulator-Habitat--Sim-435B85)
[![License MIT](https://img.shields.io/badge/Code-MIT-328253)](LICENSE)

<p align="center">
  <a href="docs/demo/scene-memory-demo.mp4"><img src="docs/demo/teaser.gif" width="800" alt="Apartment RGB-D views build a colored 3D object map. In Castle a can disappears behind a box, reappears, then moves to a new location."></a>
  <br>
  <a href="docs/demo/scene-memory-demo.mp4"><strong>Watch the full demo</strong></a>
  &nbsp; · &nbsp; <a href="#quick-start">Run on CPU</a>
  &nbsp; · &nbsp; <a href="docs/demo/comparison.json">Inspect results</a>
</p>

- **Map and retrieve objects.** Fuse posed RGB-D views into 3D records and rank them with a text query such as `a can`.
- **Compare four fusion modes.** Check whether removing duplicate records also removes a real chair back.
- **Track a changing scene.** Use depth evidence to distinguish a temporarily hidden can from an empty location.

## Overview and system pipeline

A single image can produce several masks for one object. A later view can hide that object altogether. This project explores two questions: **Which fragments should share a 3D record?** **When is there enough evidence to mark the old location empty?** The experiments follow a few annotated objects through two short sequences so that each decision can be traced back to a mask or a depth observation.

> [!NOTE]
> The simulator supplies camera poses. The pipeline does not estimate poses or run SLAM. All comparisons reuse cached perception outputs in controlled Habitat-Sim sequences. The results describe these runs only.

```mermaid
flowchart TD
    A["RGB-D + known pose"] --> B["Sparse VoxelMap indexing"]
    A --> C["SAM 2.1 masks + CLIP region features"]
    B --> D["3D observations"]
    C --> D
    D --> E["Optional single-frame mask filtering"]
    D --> F["Cross-frame association · geometry + appearance"]
    E --> F
    F --> G["ObjectMemory"]
    G --> H["Open-vocabulary text query"]
    G --> I["Temporal state update"]
    G --> J["Optional static 3D merge"]
```

## Key mechanisms

### Object representation and retrieval

SAM 2.1 Hiera Base+ proposes masks. CLIP ViT-B/32 encodes each bounding-box crop. Valid depth pixels inside a mask back-project into world coordinates, giving a point set, occupied voxels, a centroid and an axis-aligned bounding box. The replay uses the sparse grid to index each object's voxels.

Each `ObjectRecord` stores an ID, geometry, the last observed surface, an averaged feature, observation counts, first and last frame indices, confidence, `missing_count` and state. A text query ranks records by CLIP cosine similarity. It searches `PRESENT` records by default and accepts other states explicitly.

### Temporal state machine

| State | When the record enters this state |
| --- | --- |
| `PRESENT` | A new or matched observation sets the count to zero. |
| `NOT_OBSERVED` | No observation matches and the two missing thresholds have not both been met. |
| `MISSING` | At least three verified absences have accumulated since the last match and confidence is at most 0.30. The record remains available. |

For an unmatched record, the system projects its last surface into the current depth image. With at least 50 valid projected pixels, a frame counts as **free-space evidence** if at least 70% of measured depths extend more than 0.10 m beyond the old surface. A nearer occluder or an out-of-view surface supplies no such evidence, so a missed detection alone leaves the count unchanged.

### Four object fusion modes

| Mode | When | Rule |
| --- | --- | --- |
| Off | During replay | Keep ordinary cross-frame association without extra filtering or static merging. |
| Aggressive | Before association | Drop a smaller mask when a larger one covers ≥90% of its pixels **and** ≥85% of its occupied voxels. |
| Single-pass pairs | After replay | Rank pairs by voxel IoU, then cosine. Require IoU ≥0.30 and cosine ≥0.80. Use each record at most once. |
| Multi-merge | After replay | Apply the same thresholds to the original pairs, allow chains, and resolve absorbed IDs to their final record. |

## Experimental observations

`C54` identifies a mask candidate in one frame. Read each ID pair in candidate order. For example, `54 / 54` means both candidates map to record 54 in that replay. `filtered` means the candidate was removed before association.

### Castle · Fusion mode comparison

**Development scene · frames 4–7.** The can has already moved to B. The annotated pairs come from frame 4.

<table>
<tr>
<td width="40%" valign="top"><a href="docs/demo/castle-aggressive.png"><img src="docs/demo/castle-aggressive.png" width="100%" alt="Castle baseline and aggressive filtering projected from frame 4"></a><br><strong>Mask filtering</strong> · The second chair back loses its mask.</td>
<td width="60%" valign="top"><a href="docs/demo/castle-static-merge.png"><img src="docs/demo/castle-static-merge.png" width="100%" alt="Castle baseline, single-pass and multi-merge maps at the same viewpoint"></a><br><strong>Static 3D merge</strong> · Both modes join the can fragments and retain two chair IDs.</td>
</tr>
</table>

| Mode | Records | Can C54 / C123 | Chair backs C81 / C74 |
| --- | ---: | --- | --- |
| Off | 266 | 54 / 123 | 81 / 74 |
| Aggressive | 99 | 20 / filtered | 31 / filtered |
| Single-pass pairs | 196 | **54 / 54** | 81 / 74 |
| Multi-merge | 179 | **54 / 54** | 81 / 66 |

**Fewer records can hide a mistake.** Aggressive filtering reaches 99 records by removing both a redundant can mask and the labeled mask for the second chair back. Both static modes merge the can pair while preserving separate chair backs. In Multi-merge the second chair resolves to ID 66.

### Apartment · Held-out scene check

**Frozen thresholds · frames 1–7.** The camera moves sideways past a skillet and two identical Cheez-It boxes. Candidate pairs refer to frame 1. The skillet ID count covers all its annotations across seven frames.

<table>
<tr>
<td width="40%" valign="top"><a href="docs/demo/apartment-aggressive.png"><img src="docs/demo/apartment-aggressive.png" width="100%" alt="Apartment baseline and aggressive mask filtering"></a><br><strong>Mask filtering</strong> · C10 is removed before matching.</td>
<td width="60%" valign="top"><a href="docs/demo/apartment-static-merge.png"><img src="docs/demo/apartment-static-merge.png" width="100%" alt="Apartment maps for baseline, single-pass pairs and multi-merge"></a><br><strong>Static 3D merge</strong> · A chain links the skillet pair while the two boxes retain separate IDs.</td>
</tr>
</table>

| Mode | Records | Skillet C10 / C28 | All skillet IDs (count) | Boxes C9 / C15 |
| --- | ---: | --- | ---: | --- |
| Off | 72 | 9 / 27 | 6 | 8 / 14 |
| Aggressive | 37 | filtered / 20 | 2 | 6 / 11 |
| Single-pass pairs | 48 | 9 / 27 | 5 | 8 / 14 |
| Multi-merge | 40 | **9 / 9** | 4 | **8 / 14** |

**The order of merges matters.** The single-pass run pairs 9 with 20 first, leaving 27 separate. Multi-merge links 9, 20 and 27 through the same intermediate record. It keeps the two boxes distinct, but four IDs remain across the skillet labels. Right-box fragments C15 and C45 still map to 14 and 41.

<details>
<summary>Apartment baseline · follow all three objects across seven frames</summary>

![Frame-level IDs for the skillet and the two boxes before static merging](docs/demo/apartment-timeline.png)

</details>

### Castle · Dynamic occlusion and relocation

**Eight frames · no extra fusion.** The state and count below follow the original record at A. The last column follows the visible can wherever it appears.

![Eight Castle frames with projected locations, state at A, missing count and current can ID](docs/demo/castle-timeline.png)

| Frame | Event | A observed | Free space at A | A state | `missing_count` | Can ID |
| ---: | --- | :---: | :---: | --- | ---: | ---: |
| 0 | Background | — | — | — | — | — |
| 1 | Can appears at A | Yes | No | `PRESENT` | 0 | 185 |
| 2 | Box occludes A | No | No | `NOT_OBSERVED` | **0** | — |
| 3 | Can visible again | Yes | No | `PRESENT` | 0 | **185** |
| 4 | Can moves to B | No | Yes | `NOT_OBSERVED` | 1 | 206 |
| 5 | A remains clear | No | Yes | `NOT_OBSERVED` | 2 | 206 |
| 6 | Both thresholds met | No | Yes | **`MISSING`** | 3 | 206 |
| 7 | B gets another ID | No | Yes | `MISSING` | 4 | 207 |

**Occlusion is separated from absence.** The can recovers ID 185 when the box moves away. After the can moves to B, three clear views of A mark the old record `MISSING` at frame 6. At B, the can stays in place but its ID changes from 206 to 207 in the last frame.

<details>
<summary>Frozen parameters from configs/week17.json</summary>

| Setting | Value |
| --- | --- |
| Voxel edge length | 0.05 m |
| Association | `feature`, visible IoU disabled |
| Geometric eligibility | Centroid distance <0.50 m **or** observation voxel coverage ≥0.85 |
| Association cosine | ≥0.75 when features are available |
| Static merge | Voxel IoU ≥0.30 **and** cosine ≥0.80 |
| Free-space evidence | Depth difference >0.10 m on ≥70% of at least 50 valid pixels |
| Missing state | Count ≥3 **and** confidence ≤0.30 |

[View the configuration and candidate labels](configs/week17.json)

</details>

## Installation and reproduction

### Prerequisites and sample data

Use Python 3.9+ from the repository root. The first three replays need only NumPy and SciPy. The [sample archive](samples/scene-memory-samples.zip) (18 MB) contains RGB-D frames, poses, annotations, masks and CLIP region features. It includes no model weights or simulator installation.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD"
python -m zipfile -e samples/scene-memory-samples.zip data
```

This creates `data/dynamic_preview/` (Castle) and `data/holdout_preview/` (Apartment). To use another location, extract into a fresh directory and pass its path as `--data-dir` to each replay or export command. Use a fresh directory if you have already modified either cache.

<a id="quick-start"></a>

### Quick start · CPU only

**1. Compare the three static settings in Castle.**

```bash
python scripts/run_castle_merge.py
```

Check `outputs/demo/castle/merge-{off,single,multi}/merge_log.json` for **266 / 196 / 179** records, the can pair **54 / 54** in both merge runs, and distinct chair IDs.

**2. Replay Apartment with the thresholds frozen.**

```bash
python scripts/run_apartment_holdout.py
```

Check `outputs/demo/holdout_comparison/summary.json` for **72 / 48 / 40** records. Multi-merge should report skillet **9 / 9**, boxes **8 / 14** and two remaining IDs on the right box **14 / 41**.

**3. Replay occlusion and relocation.**

```bash
python scripts/run_temporal_regression.py
```

In `outputs/demo/temporal_regression/temporal_regression.json`, verify that frame 2 keeps `missing_count` at 0, frame 3 recovers ID 185, and frame 6 marks location A `MISSING`.

**4. Regenerate the figures, GIF and video.**

```bash
python -m pip install "Pillow>=10.1"
python scripts/export_demo_assets.py --ffmpeg ffmpeg
```

The exporter reruns all four fusion modes and the temporal sequence, then writes [comparison.json](docs/demo/comparison.json), six PNGs, the GIF and the MP4 to `docs/demo/`. Install FFmpeg with `libx264` for video. Omit `--ffmpeg ffmpeg` to skip MP4 encoding, or use `--output-dir outputs/preview` to keep the published figures intact.

<details>
<summary>Optional · Inspect point clouds and SAM candidates</summary>

The candidate list runs headlessly with the CPU dependencies. The other commands require Open3D and a graphical display.

```bash
python scripts/visualize_frame.py --input data/holdout_preview --frame 1 --list-candidates

python -m pip install open3d
python scripts/visualize_frame.py --input data/holdout_preview --frame 1 --rgb-only
python scripts/visualize_frame.py --input data/holdout_preview --frame 1
python scripts/visualize_frame.py --input data/holdout_preview --frame 1 --candidate-id 10
```

The last view isolates a skillet candidate. The candidate viewer overlays observations on the initial background cloud.

</details>

<details>
<summary>Optional · Query with CLIP or rebuild perception caches on CUDA</summary>

Use a separate Python 3.10+ environment with CUDA-enabled [PyTorch and TorchVision](https://pytorch.org/get-started/locally/). Set `PYTHONPATH` as above. Text retrieval needs the OpenAI CLIP ViT-B/32 weights, which CLIP downloads on first use. It reuses the cached image features.

```bash
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/openai/CLIP.git
python scripts/run_castle_merge.py --query "a can" --state PRESENT NOT_OBSERVED
```

This ranks the pre-merge Castle records after frame 7. For new masks, install [SAM 2](https://github.com/facebookresearch/sam2) and download the Hiera Base+ checkpoint.

**Rebuilding overwrites the selected perception cache and may change candidate IDs.** Preserve the original cache and use a fresh copy. Recheck the annotations before comparing a rebuilt cache with the published results.

```bash
# In a Git checkout
git submodule update --init third_party/sam2
# For a standalone archive, use this instead of the line above
# git clone https://github.com/facebookresearch/sam2.git third_party/sam2
python -m pip install -e third_party/sam2
python -m pip install opencv-python
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
  -o third_party/sam2/checkpoints/sam2.1_hiera_base_plus.pt
python -m zipfile -e samples/scene-memory-samples.zip outputs/rebuild
python scripts/visualize_frame.py --input outputs/rebuild/holdout_preview --build-cache
```

</details>

<details>
<summary>Optional · Run the CPU unit tests</summary>

With the dependencies and `PYTHONPATH` above, run the tests from the repository root.

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic depth images, masks and voxel sets to check occlusion, recovery, disappearance and fusion. They run without sample data or model weights.

</details>

## Repository structure

```text
src/scene_memory/    Geometry, voxel indexing, perception, association and memory
configs/week17.json  Frozen settings and labeled checks
scripts/             Replay, export, retrieval and inspection entry points
tests/               Synthetic CPU tests for visibility, tracking and fusion
samples/             Compressed Castle and Apartment previews
docs/demo/           Comparison JSON, figures, looping preview and full demo
```

## Limitations and scope

- **Segmentation.** Split masks and depth-edge noise leave fragments and rough outlines. There is no cross-view point-level cleanup.
- **Fusion.** Aggressive suppression can remove genuine parts. Pair order limits single-pass merging, and a chain can join unrelated records indirectly.
- **Identity.** The memory tracks local evidence. Relocation can change IDs, and swaps between visually identical objects remain untested.
- **Scenes and poses.** The two sequences use simulator ground-truth poses. Real sensor noise and pose estimation errors remain unevaluated here.
- **Runtime.** Static merging runs after replay. The pipeline has no measured real-time throughput target.

## Acknowledgements and license

Built with [SAM 2](https://github.com/facebookresearch/sam2), [OpenAI CLIP](https://github.com/openai/CLIP), [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and [Open3D](https://www.open3d.org/).

The original project code uses the [MIT License](LICENSE). Third-party code, model weights, scenes and object assets retain their own terms. The samples and demo render [AI Habitat Test Scenes](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) with objects from the [YCB benchmarks](https://www.ycbbenchmarks.com/). See [data credits](samples/ATTRIBUTION.md) for sources and modifications.
