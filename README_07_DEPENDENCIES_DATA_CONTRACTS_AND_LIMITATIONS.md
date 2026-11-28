# 07 — Dependencies, Data Contracts, Reproducibility and Known Limitations

## 1. Files required to reproduce the notebooks

The five notebooks are not completely self-contained. The uploaded files show two additional local dependencies:

### Required source video

The selected video must exist under `data/`, unless you change the path/configuration.

### `aerotrack_utils.py`

Part 1 and Part 7 import this local module. The notebook code calls these APIs:

| Function/class | Called by | Purpose visible from notebook |
|---|---|---|
| `estimate_camera_motion(...)` | Part 1 | Estimates frame camera transforms and returns a transform array plus quality table. |
| `add_world_coordinates(track_log, camera_H)` | Part 1 | Adds `world_x`, `world_y`, `world_h` fields to the tracking log. |
| `JunkConfig()` | Part 7 | Supplies settings for tracklet-quality/junk filtering. |
| `flag_junk_tracklets(track_log, cfg)` | Part 7 | Flags fragments/non-person-like tracklets and produces a reason field. |
| `SpatialConfig(...)` | Part 7 | Supplies motion/spatial-gating parameters. |
| `build_tracklet_motion_table(...)` | Part 7 | Builds representative motion/location metadata for tracklets. |
| `spatial_compatibility(...)` | Part 7 | Tests spatial/time compatibility between tracklets. |
| `fuse_similarity(...)` | Part 7 | Combines appearance score with short-gap spatial evidence. |
| `RevisitLocalizer(...)` | Part 7 | Prepares reference scene frames and produces long-gap revisit evidence. |
| `RevisitLocalizer.bonus(...)` | Part 7 | Converts revisit evidence into a bounded score contribution. |

The **source code of `aerotrack_utils.py` was not among the five uploaded notebooks**. Therefore, this documentation can describe the call sites, inputs/outputs and behavior stated in notebook comments, but not every internal feature detector, threshold, transform formula, descriptor-matching rule or exception path. Include this file in the project archive and inspect it before making detailed claims about those internals in a defense.

### Re-ID module

Part 7 imports:

```python
from reid import ReIDModel
```

It calls `ReIDModel.from_pretrained(...)` and `extract_embeddings_from_paths(...)`. The `reid` module source/package version was not included among the uploaded notebooks. Record the actual module path/version and model checkpoint location when building the final reproducible environment. Do not replace this statement with “torchreid” unless you inspect the imported module and confirm that relationship.

### Model weights

- `yolo26n.pt` is the detector checkpoint loaded by Ultralytics. The notebook expects the weights to exist locally or be downloadable by Ultralytics.
- OSNet weights are loaded through the `reid` module's `from_pretrained` method. Record the resolved checkpoint/version or download cache path for reproducibility.
- `aerotrack_botsort.yaml` is written by Part 1 into the project root from the string in the notebook. You do not need to hand-create it before the first run, provided Part 1 executes successfully.

## 2. Python package dependencies visible in the notebooks

| Package / module | Imported names | Used for |
|---|---|---|
| `ultralytics` | `YOLO` | Detector inference and integrated tracking API. |
| `torch` / PyTorch | `torch` | Model runtime and CUDA device selection. |
| `cv2` / OpenCV | `cv2` | Video I/O, crop extraction, frame registration utilities and image drawing. |
| `numpy` | `np` | Vectors, arrays, feature normalisation, numeric operations. |
| `pandas` | `pd` | Tabular logs, joins, candidate tables and CSV exports. |
| `matplotlib` | `plt` | Dashboards and image/crop previews. |
| `Pillow` | `PIL.Image` | Crop loading and resizing for the interactive review UI. |
| `ipywidgets` | `widgets` | Interactive candidate review controls in Part 10. |
| `IPython` | `display`, `Video`, `HTML`, `clear_output` | Notebook display. |
| Python standard library | `pathlib`, `json`, `time`, `hashlib`, `sqlite3`, `re`, `itertools`, `contextlib`, `io`, `datetime` | Paths, config, timing, hashes, persistent storage, regular expressions, combinations and utility code. |
| local `aerotrack_utils` | `U` | Camera and spatial helper functions described above. |
| local/module `reid` | `ReIDModel` | Pretrained OSNet feature extraction. |

The notebook code uses GPU when `torch.cuda.is_available()` is true. Otherwise, it falls back to CPU. Capture actual runtime information when running; PyTorch, CUDA, driver and package versions are environment-dependent.

## 3. Shared configuration contract

Part 1 writes `outputs/active_video_config.json`. The current implementation records fields including:

- `video_id` and `video_filename`;
- `video_path` and initial `track_log_path`;
- `annotated_video_path`;
- `segment_start_seconds` and `duration_seconds`;
- `source_fps` and `frames_processed`;
- `frame_numbering` (`1-based within the selected segment`);
- `model_name`, `tracker_config`, `confidence_threshold`, `image_size`;
- `camera_motion_path`, `has_world_coordinates`, `min_tracklet_frames`.

After Part 7, the configuration is updated with `raw_track_log_path` and `track_log_path` points to `<video_id>_track_log_clean.csv`. Parts 8–10 read the active `track_log_path`, so they work on the same filtered set of tracklets.

Do not manually change the config between Parts 7, 8, 9 and 10 unless you know which raw/cleaned log each stage should read. Always run Part 1 first when changing the active source video or creating a fresh experiment.

## 4. Data contract between stages

### Part 1 → Part 7

Main log fields:

```text
video_id, frame, time_seconds, track_id, confidence,
x1, y1, x2, y2, world_x, world_y, world_h
```

The first nine are visible in the Part 1 log declaration; the world fields are added by `U.add_world_coordinates`. Part 7 requires frame, tracker ID, confidence and bounding-box coordinates. Spatial reasoning additionally needs the world/camera fields.

### Part 7 → Parts 8/9/10

`global_identity_registry.csv` contains one row per local tracklet and includes Global ID, tracklet key, video ID, local tracker ID, frame/time interval, crop count, best candidate and match status.

`candidate_matches.csv` contains pair endpoints, fused multi-mean score, multi-max score, raw appearance score, spatial bonus/diagnostics, rank, margin, mutual-best flag and initial decision.

`crop_manifest.csv` links each selected crop to the tracklet, source frame/time, confidence, crop size and quality score.

### Part 8 → Part 9

Part 9 prefers `global_identity_registry_with_counts.csv` if it exists; otherwise it can use the Part 7 registry. Part 8 does not provide new embeddings. It contributes the latest registry/count context.

### Part 9 → Part 10

Part 10 reads:

- `consolidated_identity_registry.csv`;
- `candidate_graph_with_new_global_ids.csv`;
- `tracklet_quality_report.csv`;
- the cleaned tracking log;
- Part 7 crop manifest and image files.

## 5. Run order and rerun rules

Recommended clean run:

1. Part 1 — choose the video and process it.
2. Part 7 — filter, crop, embed, compare and write a cleaned log/config pointer.
3. Part 8 — calculate provisional identity counts and dashboard.
4. Part 9 — consolidate candidate clusters and recalculate counts.
5. Part 10 — import Part 9 once into SQLite and manually review.

### If you change the video

Change `VIDEO_FILENAME` in Part 1 and run it again. The notebook constructs:

```python
VIDEO_ID = f"{Path(VIDEO_FILENAME).stem}_v2_imgsz{IMAGE_SIZE}"
```

The ID therefore depends on the filename stem and inference size. It does not encode every other parameter. If you change confidence, tracker YAML values, camera-motion scale or helper logic while keeping the same filename and image size, the same output directory may be reused. Archive the previous output folder or edit `VIDEO_ID` to create a unique experiment name.

### If you change the Part 1 tracking settings

Run Part 1 again, then Parts 7–10. Re-ID and counts from an old tracking log cannot validate new tracker settings.

### If you change Part 7 crop or spatial settings

Run Part 7, then Parts 8–10. This regenerates embeddings/candidate scores and updates the clean log pointer.

### If you change Part 9 merge thresholds

Run Part 9, then Part 10. Part 9 reuses Part 7 candidate similarities; it does not need to regenerate OSNet embeddings unless Part 7 configuration/data also changed.

### If you change manual decisions

Part 10 saves UI actions immediately. Keep the SQLite DB. If starting a completely new identity grouping, use a new database/video ID or back up and deliberately reset the database; do not casually delete the only copy of the review history.

## 6. Output file map

### Part 1 — `outputs/<video_id>/`

- `<video_id>_tracked_botsort.mp4`
- `<video_id>_track_log.csv`
- `<video_id>_tracker_summary.csv`
- `<video_id>_per_frame_metrics.csv`
- `<video_id>_camera_motion.npy`
- `<video_id>_camera_motion_quality.csv`

### Part 7 — `outputs/<video_id>/part7_global_identity/`

- `excluded_tracklets.csv`
- `tracklet_crops/…/*.jpg`
- `crop_manifest.csv`
- `global_identity_registry.csv`
- `candidate_matches.csv`
- `manual_review_queue.csv`
- `<video_id>_global_ids.mp4`
- `global_identity_summary.json`

At video root:

- `<video_id>_track_log_clean.csv`

### Part 8 — `outputs/<video_id>/part8_counting_dashboard/`

- `identity_history.csv`
- `frame_count_timeline.csv`
- `visibility_events.csv`
- `video_count_summary.csv`
- `combined_count_summary.csv`
- `global_identity_registry_with_counts.csv`
- `<video_id>_dashboard.png`
- `<video_id>_counting_dashboard.mp4`
- `counting_experiment_summary.json`

### Part 9 — `outputs/<video_id>/part9_tracklet_consolidation/`

- `consolidated_identity_registry.csv`
- `identity_group_report.csv`
- `merge_events.csv`
- `candidate_graph_with_new_global_ids.csv`
- `manual_merge_decisions.csv`
- `tracklet_quality_report.csv`
- `possible_same_frame_duplicate_boxes.csv`
- `part9_frame_count_timeline.csv`
- `part9_visibility_events.csv`
- `part9_video_count_summary.csv`
- `part9_combined_count_summary.csv`
- `<video_id>_part9_dashboard.png`
- `<video_id>_part9_consolidated.mp4`
- `part9_consolidation_summary.json`

### Part 10 — `outputs/<video_id>/part10_identity_review/`

- `<video_id>_identity_registry_fixed_v3.sqlite`
- `persistent_global_identity_registry.csv`
- `persistent_identity_groups.csv`
- `global_id_aliases.csv`
- `manual_pair_decisions.csv`
- `identity_review_audit_log.csv`
- `manual_review_queue.csv`
- `manual_review_count_timeline.csv`
- `manual_review_count_summary.csv`
- dashboard image(s)
- `part10_review_summary.json`
- optional manual-review annotated video (disabled by default)

## 7. Known design limitations and risks

### 7.1 Appearance domain shift

OSNet's published design is a general person-ReID network. The selected checkpoint name contains `msmt17_combineall`, while the target data are aerial-drone crops. Drone viewpoints, small pixels, body orientation, background and camera height may differ from conventional Re-ID training imagery. A good benchmark result on another dataset does not guarantee performance on this drone video.

### 7.2 Small and low-quality crops

Upscaling a small crop to 128 pixels high helps the input tensor shape, but does not create missing visual detail. The underlying image can remain low resolution and ambiguous.

### 7.3 Tracklets without crop evidence

Part 9 includes tracklets with no usable Re-ID crops. These can remain singleton Global IDs and inflate the provisional count.

### 7.4 Detection errors

A false person detection can create a false tracklet. A missed person can break a track. Re-ID cannot reliably repair a person who is never detected or a false box that crops background.

### 7.5 Camera transform drift and revisit ambiguity

Frame-to-frame transforms can accumulate error. Direct revisit registration reduces long-chain drift but depends on stable features, successful matches and valid geometry. A scene registration is not a person-identity test.

### 7.6 Threshold sensitivity

Part 7 and Part 9 thresholds are heuristic/experimental. Lower thresholds can increase recall while also creating false merges. The only safe calibration is on labelled target-domain examples with a held-out evaluation subset.

### 7.7 Incomplete manual review

If no one has reviewed candidate pairs, the Part 10 registry can still be entirely provisional. A successful Part 10 execution is not evidence that identities have been manually confirmed.

## 8. Reproducibility checklist for a professor

Record these for every experiment:

- source video checksum, duration, resolution and FPS;
- `VIDEO_ID`, segment start and duration;
- Python, Ultralytics, PyTorch, CUDA, OpenCV and OS versions;
- GPU model and device selection;
- YOLO checkpoint and inference size;
- tracker YAML values;
- `aerotrack_utils.py` version/hash;
- `reid` module version/path and OSNet checkpoint;
- crop filters and number of crops per tracklet;
- Part 7/9 thresholds;
- number of raw/clean tracklets, crop-bearing tracklets and candidate pairs;
- number and contents of auto/manual merge events;
- database path and whether it was freshly initialised or reused;
- ground-truth protocol and evaluation metrics, if claiming accuracy.

## 9. Missing source files to include before a complete code handover

The five notebooks import `aerotrack_utils.py` and `reid.ReIDModel`, but those source modules were not included among the five uploaded files used to write these READMEs. They are required for a reproducible source package. A complete submission should include:

1. `aerotrack_utils.py`;
2. the `reid` package/module and instructions/checkpoint for `osnet_x1_0_msmt17_combineall`;
3. the five notebooks;
4. the test video or a legally shareable sample;
5. `requirements.txt` or a captured environment file;
6. README documentation and generated experiment configuration/output summaries.

This is not a claim that the helper modules are absent from the user's local project. It is a statement that they were not part of the five uploaded notebook files inspected for this documentation.
