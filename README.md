# Persistent 3D Scene Memory for Embodied Agents

*An experimental RGB-D pipeline for open-vocabulary 3D object mapping, multi-view association, and temporal state tracking in Habitat-Sim.*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-EE4C2C)](https://pytorch.org/get-started/locally/)
[![Segmenter SAM 2.1](https://img.shields.io/badge/Segmenter-SAM_2.1-167D76)](https://github.com/facebookresearch/sam2)
[![Encoder CLIP](https://img.shields.io/badge/Encoder-CLIP-6654A3)](https://github.com/openai/CLIP)
[![Habitat-Sim](https://img.shields.io/badge/Simulator-Habitat--Sim-435B85)](https://github.com/facebookresearch/habitat-sim)
[![License MIT](https://img.shields.io/badge/License-MIT-328253)](LICENSE)

We recommend **Ubuntu** for development, either natively or through **WSL** on Windows.

<p align="center">
  <a href="docs/demo/scene-memory-demo.mp4"><img src="docs/demo/teaser.gif" width="800" alt="Apartment RGB-D views build a colored 3D object map. In Castle a can disappears behind a box, reappears, then moves to a new location."></a>
  <br>
  <a href="docs/demo/scene-memory-demo.mp4"><strong>Watch the full demo</strong></a>
  &nbsp; · &nbsp; <a href="#quick-start">Run from cache</a>
  &nbsp; · &nbsp; <a href="docs/demo/comparison.json">Inspect results</a>
</p>

- **Clean 3D object geometry from noisy 2D masks.** Separate the main depth layer from background pixels along mask edges.
- **Compare four fusion modes.** Find out which methods merge duplicate masks while keeping neighboring distinct objects separate.
- **Track changing scenes and query in 3D.** Use free-space evidence to distinguish occlusion from absence, then search the fused map by text.

## Overview and system pipeline

A dozen background pixels can stretch a can's 3D bounding box across an entire room. Those points also shift its centroid and change how much its voxels overlap other observations. This project follows that error through an RGB-D mapping pipeline, from the initial mask to the records that merge, the IDs that persist and the objects a text query retrieves.

> [!NOTE]
> Experiments run on controlled Habitat-Sim sequences using simulator-provided camera poses (no SLAM) and cached perception outputs so that fusion and tracking strategies can be compared under identical inputs.

```mermaid
flowchart TD
    A["RGB-D + known pose"] --> B["Sparse VoxelMap indexing"]
    A --> C["SAM 2.1 masks + CLIP region features"]
    B --> D["3D observations"]
    C --> K["Dominant-depth filtering (depth_gap = 0.5 m)"]
    K --> D
    D --> E["Optional single-frame mask filtering"]
    D --> F["Cross-frame association · geometry + appearance"]
    E --> F
    F --> G["ObjectMemory"]
    G --> H["Open-vocabulary text query"]
    G --> I["Temporal state update"]
    G --> J["Optional static 3D merge"]
    J --> H
```

## Key mechanisms

### Object representation and retrieval

SAM 2.1 Hiera Base+ proposes masks. CLIP ViT-B/32 encodes each bounding-box crop. Valid depth pixels inside a mask back-project into world coordinates, giving a point set, occupied voxels, a centroid and an axis-aligned bounding box. The replay uses the sparse grid to index each object's voxels.

Each `ObjectRecord` stores an ID, geometry, the last observed surface, an averaged feature, observation counts, first and last frame indices, confidence, `missing_count` and state. A text query ranks records by CLIP cosine similarity. It searches `PRESENT` records by default and accepts other states explicitly.

### Dominant-depth filtering

A 2D mask can include distant pixels along an object's silhouette. Before back-projection, [`dominant_depth_indices()`](src/scene_memory/memory/object_proposals.py) sorts valid depths within each mask and splits them wherever consecutive samples differ by more than **0.5 m**. The largest layer must contain at least **70%** of valid samples and at least **50 points** for the observation to survive. With `max_depth = None`, an entire object can be far from the camera and still pass.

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
| Off | During replay | Keep ordinary cross-frame association with no mask suppression or static merging. |
| Aggressive | Before association | Drop a smaller mask when a larger one covers ≥90% of its pixels **and** ≥85% of its occupied voxels. |
| Single-pass pairs | After replay | Rank pairs by voxel IoU, then cosine. Require IoU ≥0.30 and cosine ≥0.80. Use each record at most once. |
| Multi-merge | After replay | Apply the same thresholds to the original pairs, allow chains, and resolve absorbed IDs to their final record. |

## Experimental observations

`C54` identifies a mask candidate in one frame. Read each pair in candidate order. For example, `53 / 53` means both masks map to record 53 in that run. `filtered` marks a candidate dropped before association. Record IDs are local to a replay.

### 1. Upstream geometry · Dominant-depth filtering

[![Castle can in Open3D. A red box spans the room before filtering. The green box fits the can in a close-up after filtering.](docs/demo/castle-depth-filter.png)](docs/demo/castle-depth-filter.png)

The Open3D views show the same can after multi-merge at different scales. The table gives world-axis bounding box dimensions **X × Y × Z in metres** for the record containing each listed candidate.

| Scene and target | No filter | Depth gap 0.5 m |
| --- | --- | --- |
| Castle can · F4 C54 | 5.60 × 1.48 × 15.09 | **0.10 × 0.10 × 0.14** |
| Apartment skillet · F1 C10 | 1.78 × 2.56 × 6.92 | **0.27 × 0.44 × 0.13** |
| Left Cheez-It · F1 C9 | 1.55 × 0.59 × 2.77 | **0.07 × 0.16 × 0.21** |
| Right Cheez-It · F1 C15 | 2.00 × 0.59 × 2.78 | **0.07 × 0.16 × 0.21** |

In Castle frame 4, 605 of C54's 617 points lie at 1.03–1.17 m. Just **12 background points (1.9%)** at 13.90–16.12 m stretch the box to over 15 m along Z.

<details>
<summary>Choosing the depth gap and testing hard distance limits</summary>

Each row varies one setting. Observations count Castle masks that yield a 3D observation across frames 4–7, before association. The right-box check uses Apartment C15 / C45 after multi-merge. A stable B ID means the can keeps one record across Castle frames 4–7 in the dynamic replay.

| Depth gap (m) | Castle observations | Castle records after multi-merge | Right box joined | Stable B ID |
| ---: | ---: | ---: | :---: | :---: |
| Off | 737 | 179 | No | No |
| 0.05 | 629 | 150 | Yes | Yes |
| 0.10 | 693 | 168 | Yes | Yes |
| 0.25 | 709 | 171 | Yes | Yes |
| **0.50** | **719** | **173** | **Yes** | **Yes** |
| 1.00 | 726 | 178 | Yes | Yes |
| 2.00 | 728 | 177 | Yes | Yes |

| Hard cap only (m) | Castle chair backs retained | Skillet Z extent (m) | Right box joined |
| ---: | :---: | ---: | :---: |
| 3 | 0 / 2 | 0.13 | Yes |
| 6 | 1 / 2 | 4.46 | No |
| 8 | 2 / 2 | 6.55 | No |
| 10 | 2 / 2 | 6.92 | No |

Every tested gap from 0.05 to 2.00 m resolved both checks, and **0.50 m** retained 719 of 737 Castle observations compared with 629 at 0.05 m. The hard cap stays off because 3–6 m removes distant chair backs while 8–10 m still admits background points behind the skillet.

</details>

### 2. Static fusion modes · Castle and Apartment

All four modes below use the **0.5 m depth gap**. `Off` disables only nested-mask suppression and static merging.

#### Castle · Frames 4–7

The can is at B. Frame 4 supplies one pair of masks on the can and another pair on adjacent chair backs.

<table>
<tr>
<td width="40%" valign="top"><a href="docs/demo/castle-aggressive.png"><img src="docs/demo/castle-aggressive.png" width="100%" alt="Castle baseline and aggressive filtering projected from frame 4"></a><br><strong>Mask filtering</strong> · The second chair back loses its mask.</td>
<td width="60%" valign="top"><a href="docs/demo/castle-static-merge.png"><img src="docs/demo/castle-static-merge.png" width="100%" alt="Castle baseline, single-pass and multi-merge maps at the same viewpoint"></a><br><strong>Static 3D merge</strong> · Both modes join the can fragments and retain two chair IDs.</td>
</tr>
</table>

| Mode | Records | Can C54 / C123 | Chair backs C81 / C74 |
| --- | ---: | --- | --- |
| Off | 256 | 53 / 120 | 80 / 73 |
| Aggressive | 93 | 21 / filtered | 32 / filtered |
| Single-pass pairs | 189 | **53 / 53** | 80 / 73 |
| Multi-merge | 173 | **53 / 53** | 80 / 65 |

**Fewer records can hide a mistake.** Aggressive filtering removes the redundant can mask and the second chair back's labeled mask. Both static methods join the can fragments and retain distinct chair backs.

#### Apartment · Frames 1–7

The camera moves sideways past a skillet and two identical Cheez-It boxes. Association and merge thresholds stay fixed at the Castle settings. Candidate pairs refer to frame 1, and the skillet ID count covers all seven frames.

<table>
<tr>
<td width="40%" valign="top"><a href="docs/demo/apartment-aggressive.png"><img src="docs/demo/apartment-aggressive.png" width="100%" alt="Apartment baseline and aggressive mask filtering"></a><br><strong>Mask filtering</strong> · C10 is removed before matching.</td>
<td width="60%" valign="top"><a href="docs/demo/apartment-static-merge.png"><img src="docs/demo/apartment-static-merge.png" width="100%" alt="Apartment maps for baseline, single-pass pairs and multi-merge"></a><br><strong>Static 3D merge</strong> · A chain links the skillet pair while the two boxes retain separate IDs.</td>
</tr>
</table>

| Mode | Records | Skillet C10 / C28 | All skillet IDs (count) | Boxes C9 / C15 | Right box C15 / C45 |
| --- | ---: | --- | ---: | --- | --- |
| Off | 71 | 9 / 27 | 5 | 8 / 14 | 14 / 41 |
| Aggressive | 36 | filtered / 20 | 2 | 6 / 11 | 11 / filtered |
| Single-pass pairs | 47 | 9 / 20 | 4 | 8 / 14 | 14 / 41 |
| Multi-merge | 38 | **9 / 9** | 3 | **8 / 14** | **14 / 14** |

The single-pass method joins records 20 (C28) and 27 (C21) first, leaving 9 (C10) separate. Multi-merge links all three, though smaller skillet fragments still give the object three IDs across the sequence.

**What changed upstream?** With the merge thresholds fixed, the right-box pair crossed the **0.30 voxel IoU** threshold while its CLIP cosine stayed at **0.903**. After multi-merge, the two boxes share **zero voxels**, down from one without depth filtering.

| Record pair before static merging | IoU without filtering | IoU with 0.5 m gap |
| --- | ---: | ---: |
| Skillet 9 / 20 | 0.588 | 0.903 |
| Skillet 9 / 27 | 0.503 | 0.901 |
| Skillet 20 / 27 | 0.510 | 0.972 |
| Right box 14 / 41 | 0.154 | **0.333** |

<details>
<summary>Apartment before static merging · follow all three objects across seven frames</summary>

![Frame-level IDs for the skillet and the two boxes before static merging](docs/demo/apartment-timeline.png)

</details>

### 3. Dynamic occlusion and relocation · Castle

**Frames 0–7 · no static merge or mask suppression.** The state and count follow the original can record at A. The last column follows the visible can.

![Eight Castle frames with projected locations, state at A, missing count and visible can ID](docs/demo/castle-timeline.png)

| Frame | Event | A observed | Free space at A | A state | `missing_count` | Can ID |
| ---: | --- | :---: | :---: | --- | ---: | ---: |
| 0 | Background | — | — | — | — | — |
| 1 | Can appears at A | Yes | No | `PRESENT` | 0 | 181 |
| 2 | Box occludes A | No | No | `NOT_OBSERVED` | **0** | — |
| 3 | Can visible again | Yes | No | `PRESENT` | 0 | **181** |
| 4 | Can moves to B | No | Yes | `NOT_OBSERVED` | 1 | **202** |
| 5 | A remains clear | No | Yes | `NOT_OBSERVED` | 2 | 202 |
| 6 | Both thresholds met | No | Yes | **`MISSING`** | 3 | 202 |
| 7 | Can stays at B | No | Yes | `MISSING` | 4 | **202** |

**Why did the ID at B change in the unfiltered run?** At frame 7, candidate C2 included 17 background points over 14 m away. They shifted its centroid far enough for an existing fragment (207) to outscore the main record (206). The table compares C2 with the main record at B immediately before the update.

| F7 association metric | No filter · ID 206 | Depth gap 0.5 m · ID 202 |
| --- | ---: | ---: |
| Centroid distance | 0.220 m | **0.0033 m** |
| Observation voxel coverage | 52.94% | **100%** |
| CLIP cosine | 0.972 | 0.972 |
| Association score | 0.773 | **0.993** |

With the background points removed, ID 202 wins the match and stays stable from F4 through F7. A and B still have separate records, so this sequence tests local tracking after relocation without cross-location re-identification.

### 4. Post-merge open-vocabulary query · Geometry and semantics

[![Open3D top three matches for a skillet in Apartment and a round black lid in Castle. The green boxes mark the skillet and the can.](docs/demo/post-merge-query.png)](docs/demo/post-merge-query.png)

Green, yellow and orange show ranks 1–3 after multi-merge. Each query searches `PRESENT` and `NOT_OBSERVED` records with nested-mask suppression off. The table follows the annotated target across both depth settings.

| Target | Text query | Rank without filtering | Rank with 0.5 m gap | Cosine in both runs |
| --- | --- | ---: | ---: | ---: |
| Apartment skillet | `a skillet` | 1 | **1** | 0.273 |
| Castle can | `a can` | 43 | **40** | 0.236 |
| Castle can | `a round black lid` | 1 | **1** | 0.278 |

Before static merging, two skillet records (20 and 9) occupy the first two slots. Multi-merge leaves just one annotated skillet hit in the top three.

Depth filtering changes the geometry after CLIP encodes each crop. Cached embeddings stay fixed, though a different set of merged observations can change a record's average feature. The can's 32 × 24 pixel crop in F4 mostly shows a dark circular end, which helps explain why a visual description (`a round black lid`) ranks much higher than the object category (`a can`).

<details>
<summary>Frozen parameters from configs/week17.json</summary>

| Setting | Value |
| --- | --- |
| Voxel edge length | 0.05 m |
| `depth_gap_m` | 0.50 m |
| `max_depth_m` | `null` (no hard cap) |
| `min_depth_layer_fraction` | 0.70 |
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

### Quick start · No GPU Required

**1. Compare static merging in Castle.**

```bash
python scripts/run_castle_merge.py
```

Check `outputs/demo/castle/merge-{off,single,multi}/merge_log.json` for **256 / 189 / 173** records. Both merges give can IDs **53 / 53** and keep the chair backs separate.

**2. Replay Apartment with the fusion thresholds frozen.**

```bash
python scripts/run_apartment_holdout.py
```

In `outputs/demo/holdout_comparison/summary.json`, expect **71 / 47 / 38** records. Multi-merge gives skillet **9 / 9**, boxes **8 / 14** and right-box fragments **14 / 14**, with no shared voxels between boxes.

**3. Replay occlusion and relocation.**

```bash
python scripts/run_temporal_regression.py
```

In `outputs/demo/temporal_regression/temporal_regression.json`, F2 keeps `missing_count` at 0, F3 recovers ID 181 and F6 marks A `MISSING`. B keeps ID 202 through F7. Inspect `timeline[7].eligible_matches` for the competing association scores.

**4. Regenerate the figures, GIF and video.**

Install Pillow for both the default and unfiltered exports. For MP4 video, install FFmpeg with `libx264` or omit `--ffmpeg ffmpeg` to skip video encoding.

```bash
python -m pip install "Pillow>=10.1"
python scripts/export_demo_assets.py --ffmpeg ffmpeg
```

The exporter reruns all four fusion modes and the temporal sequence, then writes [comparison.json](docs/demo/comparison.json), six comparison and timeline PNGs, the GIF and the MP4 to `docs/demo/`. The two Open3D figures are separate captures. Use `--output-dir outputs/preview` to keep the published figures intact.

<details>
<summary>Reproduce the unfiltered baseline or vary a depth threshold</summary>

The replay, export, query and candidate inspection commands accept `--depth-gap` and `--max-depth` in metres or `none` to disable either one. Use `--min-depth-layer-fraction` to override the 0.70 cutoff.

```bash
# Write the baseline separately, keeping the default exports intact
python scripts/export_demo_assets.py --depth-gap none --max-depth none --output-dir outputs/no-filter
python scripts/run_temporal_regression.py --depth-gap none --output-dir outputs/no-filter/tracking
python scripts/run_apartment_holdout.py --depth-gap none --output-dir outputs/no-filter/apartment

# Test only a hard cap or change the depth gap
python scripts/run_castle_merge.py --depth-gap none --max-depth 6 --output-dir outputs/cap-6
python scripts/run_castle_merge.py --depth-gap 0.25 --output-dir outputs/gap-025
```

Compare `outputs/no-filter/comparison.json` with [the default export](docs/demo/comparison.json). Each mode includes observation counts and `aabb_extent_xyz_m` for labeled records. The unfiltered replay gives 179 Castle and 40 Apartment records after multi-merge. At B, the tracked ID switches from 206 to 207 in F7.

</details>

**5. Query the map with CLIP (optional).**

Install [PyTorch and TorchVision](https://pytorch.org/get-started/locally/) for your platform. CLIP downloads ViT-B/32 on first use and runs on CPU or CUDA. The query reads cached masks and features without changing the cache or replay logs.

```bash
python -m pip install git+https://github.com/openai/CLIP.git

# Compare the same query before and after static merging
python scripts/query_map.py --scene apartment --merge off   --query "a skillet" --top-k 3 --state PRESENT NOT_OBSERVED
python scripts/query_map.py --scene apartment --merge multi --query "a skillet" --top-k 3 --state PRESENT NOT_OBSERVED

# Include the Castle can at rank 40
python scripts/query_map.py --scene castle --merge multi --query "a can" --top-k 50 --state PRESENT NOT_OBSERVED
```

Add `--vis` on a machine with a graphical display to inspect the ranked voxels and 3D boxes. Each label shows rank, record ID and cosine score. The state filter also accepts `MISSING`. The defaults are Castle, `--merge multi`, `--top-k 3` and `--state PRESENT`.

```bash
python -m pip install "open3d==0.19.0"
python scripts/query_map.py --scene apartment --query "a skillet" --state PRESENT NOT_OBSERVED --vis
python scripts/query_map.py --scene castle --query "a round black lid" --state PRESENT NOT_OBSERVED --vis

# Aggressive mask filtering only, with static merging disabled
python scripts/query_map.py --scene apartment --mask-aggressive --merge off --query "a skillet" --state PRESENT NOT_OBSERVED
```

`--mask-aggressive` drops nested masks before cross-frame association and record creation. The last command applies the 90% pixel and 85% voxel coverage rule after depth filtering and yields 36 Apartment records. Mask suppression is off by default. Combine it with `--merge single` or `--merge multi` to apply a static merge after replay.

<details>
<summary>Optional · Inspect point clouds and SAM candidates</summary>

The candidate list runs headlessly with the CPU dependencies. The other commands require Open3D and a graphical display.

```bash
python scripts/visualize_frame.py --input data/holdout_preview --frame 1 --list-candidates

python -m pip install "open3d==0.19.0"
python scripts/visualize_frame.py --input data/holdout_preview --frame 1 --rgb-only
python scripts/visualize_frame.py --input data/holdout_preview --frame 1
python scripts/visualize_frame.py --input data/holdout_preview --frame 1 --candidate-id 10
```

The last view isolates a skillet candidate. The candidate viewer overlays observations on the initial background cloud.

</details>

<details>
<summary>Optional · Rebuild perception caches on CUDA</summary>

Use Python 3.10+ with CUDA-enabled PyTorch, TorchVision and OpenAI CLIP as above. For new masks, install [SAM 2](https://github.com/facebookresearch/sam2) and download the Hiera Base+ checkpoint.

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
<summary>Optional · Run the unit tests</summary>

With the dependencies and `PYTHONPATH` above, run the tests from the repository root.

```bash
python -m unittest discover -s tests -v
```

The tests check depth settings, mask filtering, occlusion, recovery, disappearance and fusion on synthetic inputs. They run without sample data or model weights.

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

- **Geometry and semantics.** Dominant-depth filtering reduces background leakage at mask edges. Over-segmentation still leaves fragments, and small crops can give CLIP few recognizable cues.
- **Fusion.** Aggressive suppression can remove genuine parts. Pair order limits single-pass merging, and a chain can join unrelated records indirectly.
- **Identity.** The memory tracks local evidence. Relocation can change IDs, and swaps between visually identical objects remain untested.
- **Scenes and poses.** Both sequences use simulator ground-truth poses. The depth settings were compared on these same sequences. Real-world sensor noise and pose estimation errors are not yet evaluated.
- **Runtime.** Static merging runs offline after replay, and the pipeline is not optimized for real-time execution.

## Acknowledgements and license

Built with [SAM 2](https://github.com/facebookresearch/sam2), [OpenAI CLIP](https://github.com/openai/CLIP), [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and [Open3D](https://www.open3d.org/).

The original project code uses the [MIT License](LICENSE). Third-party code, model weights, scenes and object assets retain their own terms. The samples and demo render [AI Habitat Test Scenes](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) with objects from the [YCB benchmarks](https://www.ycbbenchmarks.com/). See [data credits](samples/ATTRIBUTION.md) for sources and modifications.
