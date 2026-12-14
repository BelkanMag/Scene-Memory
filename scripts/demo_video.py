"""Compose the silent walkthrough directly from the cached replays."""

import colorsys
from functools import lru_cache
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from scene_memory.data.frame_io import read_rgbd_frame
from scene_memory.geometry.transforms import invert_transform, transform_points
from scripts.preview_cache import cache_path, load_cached_observations
from scene_memory.mapping.voxel_map import VoxelMap


BG, PANEL, WHITE, DIM = "#091321", "#122339", "#f4f8fd", "#a6bcd2"
MINT, GOLD, RED, BLUE = "#5aebc4", "#ffca77", "#ff8881", "#7abaff"
LANCZOS = Image.Resampling.LANCZOS
FPS = 24


@lru_cache(None)
def face(size, bold):
    for name in ("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold
                 else "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(im, x, y, text, size=26, color=WHITE, bold=False, width=None):
    draw = ImageDraw.Draw(im)
    width = width or (1240 - x)
    while size > 13 and draw.textlength(text, font=face(size, bold)) > width:
        size -= 1
    draw.text((x, y), text, fill=color, font=face(size, bold), anchor="lt")


def page(section, title, caption):
    im = Image.new("RGB", (1280, 720), BG)
    label(im, 44, 30, section.upper(), 20, MINT, True, 885)
    label(im, 44, 68, title, 46, WHITE, True)
    label(im, 44, 132, caption, 26, DIM)
    return im


def photo(frame):
    rgb = Image.fromarray(frame.rgb)
    return ImageEnhance.Brightness(rgb).enhance(1.7 if np.mean(frame.rgb) < 75 else 1.05)


def cut(im, source, crop, dest, rects=()):
    """Fit a crop and optional pixel-space boxes into a fixed panel."""
    x, y, w, h = dest
    tile = source.crop(crop).resize((w, h), LANCZOS)
    draw = ImageDraw.Draw(tile)
    for box, color in rects:
        xy = [(round((u - crop[0]) * w / (crop[2] - crop[0])),
               round((v - crop[1]) * h / (crop[3] - crop[1]))) for u, v in (box[:2], box[2:])]
        draw.rectangle(xy, outline=color, width=3)
    im.paste(tile, (x, y))


def mask_data(sequence, index):
    with np.load(cache_path(sequence, index), allow_pickle=False) as data:
        return {int(k): (b.tolist(), m) for k, b, m in zip(data["candidate_ids"], data["boxes"], data["masks"])}


def cloud(frame, snapshot, voxel_size, angle):
    """Render accumulated voxel centers from a virtual camera orbiting the room."""
    points, colors = [], []
    for oid, keys in snapshot:
        xyz = (np.asarray(keys) + 0.5) * voxel_size
        points.append(xyz)
        rgb = colorsys.hsv_to_rgb((oid * 0.618 + 0.43) % 1, 0.60, 1.0)
        colors.append(np.tile(np.array(rgb) * 255, (len(keys), 1)))
    x, y, z = transform_points(np.concatenate(points), invert_transform(frame.T_wc)).T
    c, s = np.cos(angle), np.sin(angle)
    x, z = c * x - s * (z - 2), s * x + c * (z - 2) + 2.75
    u, v = 297 + 323 * x / z, 218 + 323 * y / z
    keep = (z > 0.1) & (u >= 0) & (u < 594) & (v >= 0) & (v < 432)
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(z[idx])[::-1]]
    layer = Image.new("RGB", (594, 432), "#0e2032")
    draw = ImageDraw.Draw(layer)
    rgb = (np.concatenate(colors) * np.clip(1.15 - z[:, None] / 12, 0.45, 1)).astype("uint8")
    radii = np.clip(voxel_size * 125 / np.maximum(z, 0.1), 1, 6).astype(int)
    for i in idx:
        a, b, r = int(u[i]), int(v[i]), int(radii[i])
        draw.ellipse((a-r, b-r, a+r, b+r), fill=tuple(rgb[i]))
    return layer


def opening(apartment, snapshots, voxel_size):
    counts = spread(5, len(snapshots))
    for i, records in enumerate(snapshots, 1):
        frame = read_rgbd_frame(apartment, i)
        im = page("Scene memory    /    Habitat-Sim", "Persistent 3D Scene Memory",
                  "Open-vocabulary object mapping and temporal tracking from RGB-D and known poses")
        cut(im, photo(frame), (0, 65, 480, 421), (44, 198, 582, 432))
        im.paste(cloud(frame, records, voxel_size, (i-4) * 0.095), (642, 198))
        label(im, 44, 651, f"RGB-D   /   Apartment   ·   F{i}", 24, WHITE, True)
        label(im, 642, 651, f"3D memory   /   {len(records)} records", 24, MINT, True)
        yield im, counts[i - 1]


def depth_comparison(frame, mask, observation, options):
    """Plot frame 4 in the world XZ plane, fitting each measured box to its panel."""
    valid = mask & np.isfinite(frame.depth) & (frame.depth > 0)
    v, u = np.nonzero(valid)
    z = frame.depth[v, u]
    rays = np.column_stack((u, v, np.ones_like(u))) @ np.linalg.inv(frame.K).T
    raw = transform_points(rays * z[:, None], frame.T_wc)
    kept = observation.points_world
    span = [np.ptp(p[:, 2]) for p in (raw, kept)]
    im = page("01    /    Castle    ·    Frame 4    /    C54",
              f"Can box length     {span[0]:.2f} m   →   {span[1]:.2f} m",
              f"Depth filtering removes {len(raw) - len(kept)} of {len(raw)} points. Each top view is scaled to its own box.")
    draw = ImageDraw.Draw(im)
    settings = []
    if options["depth_gap"] is not None:
        settings.append(f"Gap {options['depth_gap']:g} m")
    if options["max_depth"] is not None:
        settings.append(f"Cap {options['max_depth']:g} m")
    for x, points, title, color in [(44, raw, "No filter", RED),
                                    (650, kept, "   ·   ".join(settings), MINT)]:
        draw.rectangle((x, 197, x+586, 613), fill=PANEL)
        label(im, x+24, 221, title, 28, color, True)
        xy = -points[:, [2, 0]]
        extent = np.ptp(xy, axis=0)
        scale = 1 / max(extent[0] / 492, extent[1] / 250, 1e-9)
        xy = (xy - xy.min(axis=0) - extent / 2) * scale + [x+293, 425]
        draw.rectangle([tuple(xy.min(axis=0)), tuple(xy.max(axis=0))], outline=color, width=3)
        for u, v in xy:
            draw.ellipse((u-3, v-3, u+3, v+3), fill=WHITE)
        label(im, x, 642, f"{len(points)} points     /     {extent[0]:.2f} m along Z", 26, color, True)
    return im


def challenge(castle, voxel_size, report):
    frame = read_rgbd_frame(castle, 4)
    masks = mask_data(castle, 4)
    options = report["depth_filter"]
    observations, sources = load_cached_observations(
        frame, cache_path(castle, 4), VoxelMap(voxel_size), **options
    )
    by_id = {s["candidate_id"]: o for s, o in zip(sources, observations)}
    rgb = photo(frame)
    im = page("01    /    Castle    ·    Frame 4", "One can, two masks",
              "SAM 2.1 segments the whole can and part of its surface in the same view.")
    for j, (cid, color) in enumerate([(54, MINT), (123, GOLD)]):
        x = 44 + 604 * j
        box, mask = masks[cid]
        tint = Image.blend(rgb, Image.new("RGB", rgb.size, color), 0.53)
        source = Image.composite(tint, rgb, Image.fromarray(mask))
        cut(im, source, (281, 215, 353, 265), (x, 194, 588, 408), [(box, color)])
        label(im, x, 628, f"C{cid}    /    " + ("Whole can" if j == 0 else "Surface fragment"),
              29, color, True)
    yield im, 4 * FPS
    if options["depth_gap"] is not None or options["max_depth"] is not None:
        yield depth_comparison(frame, masks[54][1], by_id[54], options), 5 * FPS
    can, fragment = report["castle"]["modes"]["off"]["pairs"]["same_can"]["final_ids"]
    im = page("01    /    Castle    ·    Before fusion", "Two masks become two 3D records",
              "Each mask contributes a separate set of occupied voxels. The two sets overlap.")
    cut(im, rgb, (0, 65, 480, 425), (44, 195, 576, 432), [(masks[54][0], MINT)])
    label(im, 44, 646, "RGB input    /    C54 and C123", 24, WHITE, True)
    # Project the 3D samples from both records into the same camera crop.
    view = Image.new("RGB", (584, 432), PANEL)
    draw = ImageDraw.Draw(view)
    for cid, color in [(54, MINT), (123, GOLD)]:
        xyz = transform_points(by_id[cid].points_world, invert_transform(frame.T_wc))
        uv = (xyz @ frame.K.T)[:, :2] / xyz[:, 2:]
        for u, v in uv:
            x, y = 292 + (u - 317)*13, 216 + (v - 240)*13
            draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
    im.paste(view, (652, 195))
    shared = len(by_id[54].voxel_keys & by_id[123].voxel_keys)
    label(im, 676, 578, f"{shared} shared voxels in frame 4", 22, DIM)
    label(im, 699, 646, f"Can ID {can}", 26, MINT, True)
    label(im, 963, 646, f"Fragment ID {fragment}", 26, GOLD, True)
    yield im, round(4.5 * FPS)


def pair(result, name):
    return " / ".join("filtered" if i is None else str(i) for i in result["pairs"][name]["final_ids"])


def fusion(scene, sequence, report, maps):
    castle = scene == "castle"
    modes = report[scene]["modes"]
    durations = ({"off": 4, "aggressive": 4.5, "single": 4, "multi": 3.5}
                 if castle else {"single": 5, "multi": 5.5})
    names = dict(off="Off", aggressive="Aggressive", single="Single-pass pairs", multi="Multi-merge")
    index = 4 if castle else 1
    masks = mask_data(sequence, index)
    original = photo(read_rgbd_frame(sequence, index))
    for mode, seconds in durations.items():
        r = modes[mode]
        lost = mode == "aggressive"
        hue = RED if lost else GOLD if mode == "off" else MINT
        if castle:
            note = {"off": "The same can occupies two records. The chair backs are distinct.",
                    "aggressive": "The filter drops the second chair back along with the extra can mask.",
                    "single": "One pair per record joins the can masks and keeps both chair backs.",
                    "multi": f"Chained merges keep the chair backs separate ({pair(r, 'separate_chair_backs')})."}[mode]
            items = [("Can", "same_can", [54, 123], (264, 219, 370, 261)),
                     ("Chair backs", "separate_chair_backs", [81, 74], (0, 219, 144, 276))]
            section = "02    /    Castle    ·    Frames 4–7"
        else:
            note = ("The first pairing leaves the labeled skillet fragments separate." if mode == "single" else
                    "The skillet fragments merge. The two boxes keep separate IDs.")
            items = [("Skillet", "same_skillet", [10, 28], (56, 196, 418, 340)),
                     ("Cheez-It", "separate_boxes", [9, 15], (323, 209, 477, 270))]
            section = "03    /    Apartment    ·    Held-out scene    /    Frozen thresholds"
        im = page(section, names[mode], note)
        label(im, 920, 69, f"{r['record_count']} records", 40, hue, True)
        if castle:
            cut(im, maps[scene][mode], (0, 53, 480, 429), (44, 187, 550, 431))
            label(im, 44, 647, "3D records projected into frame 4", 22, DIM)
        else:
            cut(im, maps[scene][mode], (0, 106, 480, 382), (44, 187, 550, 316))
        for j, (title, name, ids, crop) in enumerate(items):
            y = 189 + j * 226
            label(im, 626, y, title, 24, WHITE, True)
            label(im, 849, y, pair(r, name), 25, RED if lost and j else hue, True)
            # Show labeled RGB regions independently of the record colors on the left.
            rects = [(masks[cid][0], RED if lost and k else [MINT, GOLD][k]) for k, cid in enumerate(ids)]
            cut(im, original, crop, (626, y+39, 426, 169), rects)
            for k, cid in enumerate(ids):
                color = RED if lost and k else [MINT, GOLD][k]
                label(im, 1080, y+75+k*49, f"C{cid}", 23, color, True)
        if castle:
            footer = {"off": "Duplicate can", "aggressive": "Chair 2 mask dropped"}.get(
                mode, "Can merged, chairs distinct"
            )
        else:
            count = len(r["labeled_instance_ids"]["skillet"])
            footer = f"{count} skillet IDs     /     Right box   {pair(r, 'same_right_box')}"
        label(im, 626, 647, footer, 24, hue, True)
        if castle:
            yield im, round(seconds * FPS)
        else:
            for frame_id, count in enumerate(spread(seconds, 7), 1):
                step = im.copy()
                rgb = photo(read_rgbd_frame(sequence, frame_id))
                cut(step, rgb, (0, 193, 480, 296), (44, 513, 550, 118))
                label(step, 44, 647, f"3D map at F4   /   RGB at F{frame_id}", 22, DIM)
                yield step, count


def temporal(castle, dynamic):
    frames = [read_rgbd_frame(castle, i) for i in range(8)]
    rows = dynamic["timeline"]
    grid = VoxelMap(dynamic["voxel_size_m"])

    def points(i):
        obs, src = load_cached_observations(frames[i], cache_path(castle, i), grid, **dynamic["depth_filter"])
        return next(o.points_world for o, s in zip(obs, src) if s["candidate_id"] == rows[i]["target_candidate_id"])

    surface = points(1)
    seconds = (1.5, 2.5, 3.5, 2.5, 3.5, 2, 3.5, 3)
    ids_b = [row["target_object_id"] for row in rows[4:]]
    stable = len(set(ids_b)) == 1
    titles = ["Before the can appears", "A can appears at A", "A nearer object blocks the view",
              "The can returns to view", "The can moves to B", "A second clear view of A",
              "The can is missing from A", "The can keeps its ID at B" if stable else "The can at B changes ID"]
    notes = ["No can record yet.", "The first observation creates a record.",
             "No free-space evidence. The missing count stays at zero.",
             f"The can matches its original record, ID {rows[1]['target_object_id']}.", "Depth rays now pass through the old surface.",
             "More free-space evidence accumulates.", "The count and confidence thresholds are both met.",
             (f"ID {ids_b[0]} stays at B from frame 4 through frame 7. A and B have separate records."
              if stable else f"At B, the can matches IDs {' → '.join(map(str, ids_b))} across frames 4–7.")]
    for i, row in enumerate(rows):
        frame = frames[i]
        a = row["record_at_a"] or {}
        state = a.get("state", "NO RECORD")
        tone = {"PRESENT": MINT, "NOT_OBSERVED": GOLD, "MISSING": RED}.get(state, DIM)
        im = page(f"04    /    Castle    ·    Occlusion & relocation     /     Frame {i}", titles[i], notes[i])
        boxes = []
        active = []
        if i:
            local = transform_points(surface, invert_transform(frame.T_wc))
            uv = (local @ frame.K.T)[:, :2] / local[:, 2:]
            boxes.append(([*uv.min(axis=0)-3, *uv.max(axis=0)+3], tone))
            active.append((surface, tone))
        if i >= 4:
            boxes.append((mask_data(castle, i)[row["target_candidate_id"]][0], BLUE))
            active.append((points(i), BLUE))
        cut(im, photo(frame), (72, 127, 388, 348), (44, 192, 665, 465), boxes)
        if i:
            for k, (box, color) in enumerate(boxes):
                x = int((box[0]-72)*665/316)+44
                label(im, x, 355, "A" if k == 0 else "B", 24, color, True)
        label(im, 750, 199, "LOCATION A" + (f"    /    ID {a['object_id']}" if a else ""), 22, DIM, True)
        label(im, 750, 239, state, 41, tone, True)
        label(im, 750, 310, f"Missing count     {a.get('missing_count', '–')}", 28, WHITE, True)
        draw = ImageDraw.Draw(im)
        for j in range(4):
            x = 750+j*121
            draw.rounded_rectangle((x, 358, x+112, 369), radius=4,
                                   fill=tone if j < a.get("missing_count", 0) else PANEL)
        label(im, 750, 409, "3D MEMORY    /    TOP VIEW", 20, DIM, True)
        draw.rounded_rectangle((750, 446, 1226, 568), radius=10, fill=PANEL)
        for xyz, color in active:
            cam = transform_points(xyz, invert_transform(frames[1].T_wc))
            for u, v in cam[::2, [0, 2]]:
                x, y = 988 + u*305, 509 - (v-1.1)*305
                if 752 < x < 1224 and 448 < y < 566:
                    draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
        visible = row["target_object_id"]
        msg = "No visible can" if visible is None else f"Visible at {'B' if i >= 4 else 'A'}    /    ID {visible}"
        label(im, 750, 610, msg, 30, BLUE if i >= 4 else WHITE, True)
        for j in range(8):
            draw.rectangle((44+j*150, 690, 44+j*150+140, 695), fill=tone if j == i else PANEL)
        yield im, round(seconds[i] * FPS)


def storyboard(events, rows):
    """Show the visible target and the old location independently in every frame."""
    image = Image.new("RGB", (1536, 836), BG)
    label(image, 28, 24, "Castle    /    Occlusion and relocation", 36, WHITE, True)
    label(image, 28, 78, "The state follows location A. The visible can ID follows the current observation.", 24, DIM)
    for i, ((im, _), row) in enumerate(zip(events, rows)):
        x, y = 28 + (i % 4)*374, 136 + (i // 4)*349
        image.paste(im.crop((44, 192, 709, 657)).resize((356, 249), LANCZOS), (x, y))
        a = row["record_at_a"] or {}
        state = a.get("state", "NO RECORD")
        color = {"PRESENT": MINT, "NOT_OBSERVED": GOLD, "MISSING": RED}.get(state, DIM)
        label(image, x, y+266, f"F{i}    {state}", 24, color, True, 356)
        target = row["target_object_id"]
        visible = f"Visible ID {target}" if target is not None else "No visible can"
        label(image, x, y+303, f"{visible}    /    Missing count {a.get('missing_count', '–')}", 20, DIM, False, 356)
    return image


def end_card():
    im = page("Scene memory    /    Run the demo", "Reproducible from cached features (CPU only)", "")
    for j, (title, path) in enumerate([("Castle fusion", "run_castle_merge"),
                                       ("Apartment holdout", "run_apartment_holdout"),
                                       ("Temporal tracking", "run_temporal_regression")]):
        y = 220 + j*140
        label(im, 44, y, f"0{j+1}", 27, MINT, True)
        label(im, 120, y, title, 30, WHITE, True, 370)
        label(im, 506, y, f"scripts/{path}.py", 28, DIM)
        ImageDraw.Draw(im).line((44, y+64, 1236, y+64), fill=PANEL, width=2)
    return im


def encode(slides, output, ffmpeg):
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-video_size", "1280x720", "-framerate", str(FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for im, count in slides:
            frame = im.tobytes()
            for _ in range(count):
                encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg encoding failed")


def spread(seconds, count):
    """Divide a camera sweep into whole frames without accumulating rounding errors."""
    edges = [round(i * seconds * FPS / count) for i in range(count + 1)]
    return [end - start for start, end in zip(edges, edges[1:])]


def save_teaser(slides, output):
    # GIF delays are in centiseconds. Round cut times to avoid cumulative drift.
    images, delays_ms = [], []
    frames = previous_cut = 0
    for image, count in slides:
        images.append(image.resize((800, 450), LANCZOS).quantize(160, dither=Image.Dither.NONE))
        frames += count
        cut = round(frames * 100 / FPS)
        delays_ms.append(10 * (cut - previous_cut))
        previous_cut = cut
    images[0].save(output, save_all=True, append_images=images[1:], loop=0,
                   duration=delays_ms, optimize=True)


def render(output, ffmpeg, castle, apartment, report, dynamic, maps, snapshots):
    hook = list(opening(apartment, snapshots, dynamic["voxel_size_m"]))
    events = list(temporal(castle, dynamic))
    storyboard(events, dynamic["timeline"]).save(output / "castle-timeline.png")
    # Keep the original selection, skipping the empty Castle background at F0.
    save_teaser(hook + events[1:], output / "teaser.gif")
    if ffmpeg:
        slides = [
            *hook,
            *challenge(castle, dynamic["voxel_size_m"], report),
            *fusion("castle", castle, report, maps),
            *fusion("apartment", apartment, report, maps),
            *events,
            (end_card(), 4 * FPS),
        ]
        encode(slides, output / "scene-memory-demo.mp4", ffmpeg)
