# 01 — Part 1: Person Detection, BoT-SORT Tracking and Tracking-Log Export

## 1. Purpose

Part 1 is the perception and short-term tracking foundation. It reads one source video, detects people in each frame with YOLO26n, tracks the detections with BoT-SORT, writes an annotated MP4, builds frame-level and track-level CSV files, estimates camera motion, attaches world-coordinate evidence, filters extremely short tracker blips and writes the shared configuration used by Parts 7–10.

Part 1 does **not** decide whether a new local tracker ID is a person already seen much earlier in the video. That is the later Re-ID/consolidation task.

## 2. Libraries and their roles

| Library / component | Use in this notebook |
|---|---|
| Python standard library: `pathlib`, `json`, `time` | Project paths, shared JSON settings and processing-time measurement. |
| Ultralytics `YOLO` | Loads `yolo26n.pt`, predicts person detections and runs the integrated tracker. |
| PyTorch (`torch`) | Runtime framework for the model; checks whether CUDA is available and selects GPU 0 or CPU. |
| OpenCV (`cv2`) | Opens and seeks video frames, reads frame metadata, writes the annotated MP4 and supports image/camera-motion processing. |
| pandas | Builds detection logs, per-frame metrics and per-track summaries. |
| NumPy | Used by the camera-motion helper and numeric coordinate processing. |
| Matplotlib | Displays input and detection preview frames. |
| IPython `Video`, `display` | Shows notebook previews and generated video output. |
| Local `aerotrack_utils.py` | Provides camera-motion estimation and conversion of detections into world-coordinate fields. This support module is imported by the notebook but was not included among the five uploaded notebooks. |
| BoT-SORT YAML configuration | Written by the notebook to `aerotrack_botsort.yaml`; supplies tracker thresholds and options. |

## 3. YOLO26n detector

The notebook loads:

```python
MODEL_NAME = "yolo26n.pt"
model = YOLO(MODEL_NAME)
```

`YOLO26n` is the nano-sized member of Ultralytics' YOLO26 detector family. The model is pretrained; this workflow does not fine-tune it. The notebook filters detections to `PERSON_CLASS_ID = 0`, the COCO `person` class.

Conceptually, a detector processes an image and returns a set of candidate objects. Each returned person detection contains:

- a class label (person);
- a bounding box `(x1, y1, x2, y2)` in image coordinates;
- a confidence score `c` associated with that detection.

A bounding-box width is `x2 - x1`; height is `y2 - y1`; area is their product when coordinates are valid.

A YOLO detector is a learned convolutional neural network family with feature extraction at multiple scales and a prediction head. The notebook uses the Ultralytics high-level API, so its architecture layers are inside `yolo26n.pt` and the installed Ultralytics package rather than defined manually in this notebook.

**Defense distinction:** YOLO detects an object in one frame. It does not independently know that a person in frame 200 is the person in frame 20. That temporal association is done by BoT-SORT.

## 4. Input frame resolution and confidence settings

Current notebook configuration:

```python
IMAGE_SIZE = 1280
CONFIDENCE_THRESHOLD = 0.08
MAX_DETECTIONS_PER_FRAME = 300
```

- `IMAGE_SIZE=1280` is the target inference size passed to Ultralytics. It is not a claim that every source video is exactly 1280×1280. Ultralytics handles input resizing/letterboxing as part of inference.
- `CONFIDENCE_THRESHOLD=0.08` is intentionally low for the tracking pass so detections in the low-score range can be passed to BoT-SORT's low-confidence association stage.
- `MAX_DETECTIONS_PER_FRAME=300` caps the number of detections the call can return/process in one frame.

The one-frame preview uses `conf=0.25`, while the full tracking pass uses `conf=0.08`. This is a deliberate difference in the notebook: preview is a quick visual check; the tracking pass uses the lower threshold needed for recovery of weak detections.

A lower detector threshold can improve recall but also admit more background false positives. The later tracklet quality filters and identity evidence help, but cannot guarantee that every false detection is removed.

## 5. BoT-SORT and the meaning of a local track ID

The tracking call is made once per decoded frame:

```python
result = model.track(
    source=frame,
    persist=True,
    tracker=TRACKER_CONFIG,
    classes=[PERSON_CLASS_ID],
    conf=CONFIDENCE_THRESHOLD,
    imgsz=IMAGE_SIZE,
    max_det=MAX_DETECTIONS_PER_FRAME,
    device=DEVICE,
    verbose=False
)[0]
```

`persist=True` tells Ultralytics to keep tracker state across successive calls/frames in this video. The returned `result.boxes.id` contains local tracker IDs for detections that have been assigned to tracks.

### BoT-SORT concept

BoT-SORT is an online multi-object tracker. It receives detections and associates them to existing track states. Its tracker design uses motion prediction (Kalman-filter-based state estimation), detection/track association, and camera-motion compensation. BoT-SORT can optionally use appearance embeddings internally, but this notebook disables that internal Re-ID mode.

### Exact tracker YAML written by Part 1

```yaml
tracker_type: botsort
track_high_thresh: 0.30
track_low_thresh: 0.08
new_track_thresh: 0.35
track_buffer: 90
match_thresh: 0.90
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.25
with_reid: False
model: auto
```

| Setting | Meaning in this experiment |
|---|---|
| `tracker_type` | Selects BoT-SORT. |
| `track_high_thresh=0.30` | Higher-confidence detections used in the first association stage. |
| `track_low_thresh=0.08` | Lower bound for detections available to the low-score recovery stage. |
| `new_track_thresh=0.35` | Confidence threshold for starting a new track when a detection cannot be associated with an existing one. |
| `track_buffer=90` | Keep a lost track alive for up to 90 frames before removing it. At 30 FPS this is about 3 seconds; actual duration depends on source FPS. |
| `match_thresh=0.90` | Ultralytics' tracker association matching threshold. The current Ultralytics documentation describes higher values as more lenient. |
| `fuse_score=True` | Allows detection confidence to be combined with association distance/cost. |
| `gmc_method=sparseOptFlow` | Sparse optical-flow global-motion compensation helps account for camera movement. |
| `proximity_thresh=0.5` | A BoT-SORT ReID proximity setting. It is not the AeroTrack Part 7 spatial gate. |
| `appearance_thresh=0.25` | A BoT-SORT ReID setting. It is inactive while `with_reid=False`. |
| `with_reid=False` | **Important:** BoT-SORT does not use its own appearance-ReID embeddings in this run. Appearance matching happens later in Part 7 using OSNet. |
| `model=auto` | ReID-model selection setting; it is not engaged as appearance ReID while `with_reid=False`. |

### Why low-score detections matter

The design motivation is related to ByteTrack's key idea: low-confidence boxes can represent real but difficult-to-detect objects. Instead of discarding them immediately, a tracker can attempt to associate them with existing tracks. The detector call must allow those low-score boxes to reach the tracker. If the detector call filters at a value higher than the tracker's low threshold, the tracker cannot use detections that never reach it.

### Why IDs can still switch

The 90-frame buffer is not permanent identity memory. If a detection disappears longer than the buffer, or the association becomes ambiguous, the old local track can be removed and a new one started. That is expected behavior for local tracking, and Part 7–10 are intended to reason across that interruption.

## 6. Camera-motion handling occurs in two distinct places

There are two separate camera-motion mechanisms in this pipeline. Do not conflate them in the defense.

### A. BoT-SORT global motion compensation

The tracker YAML selects `gmc_method: sparseOptFlow`. It compensates for global camera movement within the tracker association procedure. This helps when the drone moves between consecutive frames.

### B. AeroTrack world-coordinate enrichment

After the tracking loop, Part 1 calls:

```python
camera_H, camera_quality = U.estimate_camera_motion(
    VIDEO_PATH,
    VIDEO_START_SECONDS,
    max_frames=frames_processed,
    scale=CAMERA_MOTION_SCALE
)
track_log_df = U.add_world_coordinates(track_log_df, camera_H)
```

The notebook sets `CAMERA_MOTION_SCALE=0.5`, saves the returned transformation sequence to `<video_id>_camera_motion.npy`, and writes a camera-quality CSV. Its comments say the transforms are chained into a coordinate plane anchored to frame 1. It then adds `world_x`, `world_y` and `world_h` to the detection rows; the foot point is used as the ground-contact/location proxy and body height provides a scale reference.

Part 7 consumes these fields as contextual evidence. They are not measured GPS coordinates, geographic coordinates or a true 3D reconstruction. They are image-derived coordinates in a reference plane based on estimated camera transforms. Chained transforms can drift, which is why the notebook warns that the world positions are most trustworthy over shorter gaps.

**Source boundary:** the uploaded Part 1 notebook calls `aerotrack_utils.py`, but that helper source was not part of the uploaded set. The notebook tells us which functions are called and which fields are added; the internal feature detector, transform estimator, quality thresholds and numeric derivation inside the helper must be checked in the actual `aerotrack_utils.py` before a defense makes a more specific claim.

## 7. Short-tracklet blip removal

Part 1 sets:

```python
MIN_TRACKLET_FRAMES = 5
```

It counts the number of distinct frames in which each local `track_id` appears and retains only IDs observed in at least five frames. This removes very short tracker blips from the exported log. It is a heuristic, not proof that every retained track is a real person or that every removed track was a false detection.

Part 7 applies a second, separate heuristic filter using `JunkConfig`; see the Part 7 README.

## 8. Tracking log and frame timing

Each tracked detection produces a row with:

```text
video_id, frame, time_seconds, track_id, confidence,
x1, y1, x2, y2
```

The camera utility then adds world-coordinate fields. `frame` is **1-based within the selected segment**. `time_seconds` is relative to the original video and is calculated by the notebook as:

```python
VIDEO_START_SECONDS + frames_processed / source_fps
```

The tracker summary contains one row per local tracker ID, with first/last frame, first/last time, number of observed frames and mean confidence. The frame summary contains one row per processed frame, with detection count, tracked-detection count and number of observed local IDs.

## 9. Output files

In `outputs/<video_id>/`:

| File | Contents |
|---|---|
| `<video_id>_tracked_botsort.mp4` | Original video with YOLO/BoT-SORT boxes and local track IDs. |
| `<video_id>_track_log.csv` | One row per tracked person detection, plus camera-derived fields. This is the main hand-off to Part 7. |
| `<video_id>_tracker_summary.csv` | One row per local tracker ID. |
| `<video_id>_per_frame_metrics.csv` | One row per processed frame. |
| `<video_id>_camera_motion.npy` | Camera transformation data returned by the local helper. |
| `<video_id>_camera_motion_quality.csv` | Diagnostics returned by the camera-motion helper, including the method and inlier count columns shown in Part 1. |
| `../active_video_config.json` | Shared pointer to this video's paths, segment and settings. |

The active configuration records `video_id`, filename, relative source/log/video paths, segment start and duration, source FPS, frame count, frame-numbering convention, model, tracker path, confidence threshold, image size, camera-motion path, world-coordinate availability and minimum track length.

## 10. What Part 1 does not do

- It does not create permanent person identities.
- It does not compare a person crop against earlier crops.
- It does not calculate a unique-person count across reappearances.
- It does not calculate ground-truth detection precision/recall or MOT IDF1 by itself.
- It does not use BoT-SORT's integrated appearance ReID because `with_reid=False`.

The output to carry forward is the detailed tracking log and the active configuration. Part 7 reads them and performs the next identity step.

## 11. Defense explanation in one minute

> “Part 1 uses a pretrained YOLO26 nano detector to find COCO person instances in every frame. The model is run with a 1280 inference size and a low confidence floor so that low-score detections are still available to BoT-SORT. BoT-SORT performs online association with a Kalman motion model, camera-motion compensation and a 90-frame lost-track buffer. Its built-in ReID is disabled; it produces local tracklet IDs only. After tracking, AeroTrack estimates camera motion and enriches the detection log with reference-plane location and body-scale fields. It exports the video, per-detection log, per-frame metrics, track summary and active configuration. The next stage compares the resulting tracklets for persistent identity.”

## References

- [Ultralytics YOLO26 model documentation](https://docs.ultralytics.com/models/yolo26)
- [Ultralytics tracking mode and tracker configuration](https://docs.ultralytics.com/modes/track)
- [BoT-SORT: Robust Associations Multi-Pedestrian Tracking (Aharon et al., 2022)](https://arxiv.org/abs/2206.14651)
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box (Zhang et al., 2022)](https://arxiv.org/abs/2110.06864)
- [Ultralytics COCO class list](https://docs.ultralytics.com/datasets/detect/coco)
