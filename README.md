# AeroTrack — Single-Video Identity Tracking and Re-Identification

## Documentation and oral-defense study pack

This documentation describes the **five final uploaded notebooks** and the way they cooperate to turn frame-level person detections into provisional, persistent identity groups for one video at a time.

The workflow is:

1. **Part 1 — Detection and Tracking:** YOLO26n detects people and BoT-SORT links detections over adjacent frames into temporary tracklets.
2. **Part 7 — Person Re-Identification:** OSNet extracts appearance embeddings from representative crops. The notebook compares non-overlapping tracklets from the same video, using appearance and camera-aware spatial evidence to propose identity matches.
3. **Part 8 — Counting and Visibility Analytics:** The provisional Global ID registry is joined to the frame-level log to calculate visible, recently active and cumulative provisional identities.
4. **Part 9 — Tracklet Consolidation:** A graph-based procedure rebuilds identity groups using direct mutual-best links, chain extension, average-link consolidation and explicit manual constraints.
5. **Part 10 — Persistent Manual Identity Review:** A human reviews crop pairs and can merge, reject, separate or undo identity assignments. SQLite stores the lasting identity state and audit history.

> **Core distinction:** a BoT-SORT `track_id` is a temporary tracklet label. A `global_id` (`G0001`, `G0002`, …) is AeroTrack's proposed identity label that may group several local tracklets. Neither is proof of a person's real-world identity until the evidence has been checked.

---

## Read the documents in this order

| Document | What it teaches |
|---|---|
| [00 — System architecture and identity lifecycle](README_00_SYSTEM_ARCHITECTURE.md) | The problem, system boundaries, data flow, identity vocabulary and the complete path from frames to Global IDs. |
| [01 — Part 1: Detection and tracking](README_01_PART1_DETECTION_AND_TRACKING.md) | YOLO26n, COCO person class, BoT-SORT, tracker thresholds, camera motion, world coordinates, frame logs and output files. |
| [02 — Part 7: Person Re-ID](README_02_PART7_PERSON_REIDENTIFICATION.md) | Crop selection, OSNet, embeddings, multi-shot aggregation, cosine similarity, spatial gating, revisit localisation, candidate ranking and provisional IDs. |
| [03 — Part 8: Counting and visibility analytics](README_03_PART8_COUNTING_AND_VISIBILITY.md) | Global ID joins, frame-level counts, grace periods, visibility episodes, events, dashboards and interpretation of the count. |
| [04 — Part 9: Graph consolidation](README_04_PART9_GRAPH_CONSOLIDATION.md) | Candidate graph, three merge passes, average-link safeguards, hard negatives, cluster reports and count recalculation. |
| [05 — Part 10: Persistent manual identity review](README_05_PART10_PERSISTENT_IDENTITY_AND_SQLITE.md) | SQLite schema, alias-based merges, manual decisions, splitting, undo, crop review and persistent assignments. |
| [06 — Defense preparation and viva questions](README_06_DEFENSE_PREPARATION.md) | A presentation narrative, equations, likely professor questions, model answers, evaluation plan and honest limitations. |
| [07 — Dependencies, data contracts and limitations](README_07_DEPENDENCIES_DATA_CONTRACTS_AND_LIMITATIONS.md) | Software requirements, hand-off files, CSV schemas, configuration, reproducibility, missing support modules and failure modes. |

## Execution order

Run the five notebooks in this exact order, using the same active-video configuration:

```text
AeroTrack_Fixed_Part1_Detection_Tracking.ipynb
                 ↓
AeroTrack_Fixed_Part7_ReIdentification.ipynb
                 ↓
AeroTrack_Fixed_Part8_Counting_Dashboard.ipynb
                 ↓
AeroTrack_Fixed_Part9_Tracklet_Consolidation.ipynb
                 ↓
AeroTrack_Fixed_Part10_Manual_Identity_Review.ipynb
```

Part 2 fine-tuning, the older Part 3/4 prototypes, evaluation notebooks and cross-video Part 11 are not part of this current single-video workflow.

## What the current notebook versions configure

The documentation is based on the uploaded **Fixed** notebooks, not earlier 640- or 960-pixel experiment versions.

| Stage | Setting in the uploaded notebook |
|---|---|
| Part 1 detector | `yolo26n.pt` (pretrained YOLO26 nano) |
| Part 1 inference size | `IMAGE_SIZE = 1280` |
| Part 1 detector confidence | `CONFIDENCE_THRESHOLD = 0.08` in the tracking pass |
| Part 1 person class | COCO class ID `0` |
| Part 1 tracker | BoT-SORT, custom YAML written by Part 1 |
| Part 1 tracker buffer | `90` frames |
| Part 1 built-in tracker ReID | `with_reid: False` |
| Part 7 appearance model | `osnet_x1_0_msmt17_combineall` through `from reid import ReIDModel` |
| Part 7 automatic proposal threshold | `0.72` fused multi-mean score |
| Part 7 review threshold | `0.65` |
| Part 7 mutual-best margin | `0.015` |
| Part 7 cross-video matching | Disabled |
| Part 8 visibility grace period | `1.0` second |
| Part 9 direct merge threshold | `0.72` |
| Part 9 chain-extension threshold | `0.80` |
| Part 9 cluster minimum / average thresholds | `0.50` floor and `0.62` average |
| Part 9 average-link pass | Enabled |
| Part 10 manual review similarity filter | `0.70` |
| Part 10 annotated video | Disabled by default (`CREATE_ANNOTATED_VIDEO = False`) |

Changing the filename or `IMAGE_SIZE` changes the generated `VIDEO_ID`. With the current code, `drone_video.mov` and `IMAGE_SIZE=1280` produce `drone_video_v2_imgsz1280`. The earlier `drone_video_imgsz960` reports belong to an earlier notebook revision. Do not combine those old reports with outputs from the current fixed notebooks.

## Output directory concept

Part 1 creates a single shared pointer file, `outputs/active_video_config.json`. Later parts read that file to find the selected video and the correct tracking log. Part 7 then writes a cleaned log and changes the active configuration so Parts 8–10 use the same cleaned tracklet set.

```text
AeroTrack/
├── data/
│   └── drone_video.mov
├── aerotrack_utils.py                 # required local helper module
├── aerotrack_botsort.yaml              # written by Part 1 when it runs
├── outputs/
│   ├── active_video_config.json
│   └── <video_id>/
│       ├── <video_id>_track_log.csv
│       ├── <video_id>_track_log_clean.csv
│       ├── part7_global_identity/
│       ├── part8_counting_dashboard/
│       ├── part9_tracklet_consolidation/
│       └── part10_identity_review/
└── notebooks/
    └── the five Part 1/7/8/9/10 notebooks
```

## Important defense statement

AeroTrack is a **two-level identity system**:

- **Short-term tracking:** BoT-SORT links boxes from nearby frames and produces local tracklet IDs.
- **Longer-term identity reasoning:** Part 7–10 compare tracklets and group selected fragments under Global IDs.

The present system produces **provisional identity clusters**, not a certified count of real people. To claim a measured accuracy, the project needs manually annotated ground-truth identities and standard detection, tracking and Re-ID evaluation metrics. See the defense guide for the recommended experiment.
