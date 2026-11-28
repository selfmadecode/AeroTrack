# 00 — AeroTrack System Architecture and Identity Lifecycle

## 1. The research and engineering problem

A camera mounted on a drone can move substantially while people move independently. A person may become small, blurred, partially hidden or leave the camera view. A detector can therefore fail to return a bounding box for a person for several frames. A tracker that relies on detections in adjacent frames may then terminate the old trajectory and create a new track when the person returns.

AeroTrack addresses this in stages:

1. Detect people in each frame.
2. Associate detections over nearby frames into local tracks.
3. Recognise whether two non-overlapping local tracks may belong to the same person.
4. Consolidate compatible fragments into a Global ID.
5. Count distinct Global IDs rather than simply counting local tracker IDs.
6. Allow a human reviewer to correct uncertain identity relationships and keep those corrections.

This is a **single-video-at-a-time** implementation. Part 7 explicitly disables cross-video matching. It nevertheless compares different tracklets within the same recording when their observed frame intervals do not overlap.

## 2. Two separate identity questions

It is essential to distinguish these questions during a defense.

### Question A — Is this detection the same track as the previous frame?

This is the multi-object tracking (MOT) problem. BoT-SORT uses detections, motion prediction, association, and camera-motion compensation to maintain a local `track_id` while a person remains trackable.

### Question B — Is this new tracklet the same physical person as an older tracklet?

This is the person re-identification (Re-ID) problem. Part 7 extracts crops from each tracklet, obtains OSNet feature embeddings, compares their appearance, and combines that evidence with camera-aware location evidence. Part 9 consolidates the graph of candidate tracklet relationships. Part 10 provides manual correction.

A local tracker ID is not designed to be a permanent human identity. It can change. AeroTrack's Global ID is the layer intended to remain stable after a valid re-identification decision.

## 3. End-to-end architecture

```mermaid
flowchart TD
    A[Input video] --> B[YOLO26n person detections]
    B --> C[BoT-SORT frame-to-frame association]
    C --> D[Local tracklets and frame-level CSV]
    D --> E[Camera motion estimation and world-coordinate fields]
    E --> F[Part 7 tracklet quality filtering]
    F --> G[Representative crops]
    G --> H[OSNet embeddings per crop]
    H --> I[Multi-shot tracklet representation]
    I --> J[Appearance similarity]
    E --> K[Short-gap spatial compatibility]
    E --> L[Long-gap scene revisit localisation]
    J --> M[Fused candidate score]
    K --> M
    L --> M
    M --> N[Mutual-best and margin rules]
    N --> O[Part 7 provisional Global IDs]
    O --> P[Part 8 visibility and counting]
    O --> Q[Part 9 candidate graph]
    P --> Q
    Q --> R[Direct / chain / average-link consolidation]
    R --> S[Part 9 consolidated registry]
    S --> T[Part 10 SQLite registry]
    T --> U[Manual SAME / DIFFERENT / UNCERTAIN]
    U --> V[Persistent Global IDs, audit history and revised counts]
```

The figure describes the logical pipeline. Some tasks (for example, Part 1 camera-motion estimation) are run after the detection/tracking loop and enrich the log before export; the diagram places them beside the tracking-log hand-off for readability.

## 4. The identity vocabulary

| Term | Meaning in AeroTrack | What it does not mean |
|---|---|---|
| Frame | One decoded image from the source video. | It is not a person observation by itself. |
| Detection | A predicted person bounding box and detector confidence in one frame. | It is not an identity across time. |
| Local tracker ID / `track_id` | A BoT-SORT identifier assigned to a trajectory/tracklet. | It is not guaranteed to persist after a long gap or tracking failure. |
| Tracklet | The time-bounded set of detections sharing one local tracker ID. | It is not necessarily a complete appearance history of a person. |
| Crop | A rectangular image cut from the original frame using one detection box. | It is not a face image or a guaranteed clean person silhouette. |
| Embedding | A numeric feature vector extracted by OSNet from a crop. | It is not a name, biometric identity record or probability. |
| Candidate pair | Two non-overlapping tracklets considered compatible enough to compare. | It is not a confirmed same-person decision. |
| Global ID / `global_id` | A cluster label assigned to one or more local tracklets. | It is not a verified real-world identity unless reviewed and supported. |
| Alias | In Part 10, an older or merged Global ID that resolves to a canonical Global ID. | It is not a new person. |
| Visibility episode | A continuous run of detections separated from the next run by more than the grace period. | It is not proof that a person physically entered or exited the area. |

A tracklet key is constructed as:

```text
<video_id>::track_<track_id>
```

For example, `drone_video_v2_imgsz1280::track_42` uniquely identifies local tracker ID 42 for that video experiment.

## 5. Why one person can have multiple local tracklets

A local trajectory can be interrupted by:

- confidence dropping below the tracker's usable detection range;
- the person becoming occluded or too small;
- motion blur or a detector miss;
- the drone moving or rotating quickly;
- a long time gap beyond the tracker's retained-track buffer;
- association ambiguity among nearby people;
- an imperfect camera-motion estimate.

When a new detection cannot be associated with the prior track, BoT-SORT can start a new local tracklet. The resulting local IDs may differ even when the physical person is the same.

AeroTrack therefore avoids treating the local ID as the final unit of counting. It uses the tracklet as the unit of longer-term identity comparison.

## 6. Identity lifecycle

Consider one person who appears, disappears behind an obstruction or leaves the field of view, and later returns.

```text
Frame 1–300:  local tracklet T12
Frame 301–900: not observed
Frame 901–1200: local tracklet T57

Part 7: compare T12 ↔ T57
Part 9: apply graph and cluster rules
Part 10: if visually confirmed, merge their Global ID assignments

Correct final label: G0008 | T12 before the gap
                     G0008 | T57 after the gap
```

The temporary suffix changes; the Global ID is the stable logical identity. If the system cannot establish a sufficiently reliable match, it must leave the tracklets separate rather than invent certainty.

## 7. Why the pipeline is staged

- Detection is a prerequisite for tracking: no box means no direct observation to associate.
- Tracking reduces the problem from thousands of individual boxes to a smaller set of tracklets.
- Re-ID compares tracklets rather than running an appearance model on every box in every frame.
- Counting reads identity assignments and detection rows; it does not re-run detection or Re-ID.
- Consolidation audits relationships at cluster level instead of relying only on one pair at a time.
- Manual review provides an explicit mechanism for correcting mistakes and persisting evidence.

The separation also helps diagnose errors. If a person is not detected, investigate Part 1. If a person is consistently detected but gets a new track ID, investigate BoT-SORT. If two valid tracklets are not linked, investigate crop quality, OSNet embeddings, spatial gates and matching rules. If a correct merge is not reflected in the count, investigate registry joins and counting logic.

## 8. What the system currently claims — and what it must not claim

Supported by the notebooks:

- YOLO26n is run on the COCO `person` class.
- BoT-SORT produces local track IDs.
- Part 7 produces OSNet crop embeddings and same-video candidate pairs.
- Camera-aware spatial evidence can be incorporated into candidate scores.
- Parts 7 and 9 create provisional Global ID clusters.
- Part 10 can store manual decisions and persistent identity assignments in SQLite.

Not established merely by running these notebooks:

- a guaranteed exact number of unique people;
- a measured false-merge or missed-match rate;
- that every Global ID represents exactly one physical person;
- that the approach is robust to all drone heights, camera angles, weather or crowd densities;
- that the OSNet model is calibrated for aerial-drone imagery;
- that the spatial helper never drifts or mis-registers scenes.

A defense should use the phrase **“provisional identity grouping”** until a labelled test set establishes a measured identity accuracy.

## 9. Recommended evaluation design

Create a small but carefully labelled ground-truth subset of the video. For every selected frame, mark each visible person with a consistent ground-truth person ID and a bounding box. Include difficult intervals: the drone turning, small/distant people, crossings, occlusions and returns after gaps.

Then evaluate each layer separately:

| Layer | Recommended evaluation |
|---|---|
| Detection | Precision, recall, AP/mAP at stated IoU thresholds; inspect false positives and false negatives. |
| Local tracking | IDF1, ID switches, fragmentation, MOTA and/or HOTA where the ground-truth format supports them. |
| Re-ID candidate generation | Pairwise precision/recall, ROC/PR curves, true-match rank, Recall@K and false-match rate. |
| Global clustering | Cluster purity, pairwise precision/recall, number of false merges and missed merges. |
| Counting | Absolute count error and relative count error against the manually verified number of distinct people. |

These metrics are **recommendations**. The five notebooks do not currently calculate a full ground-truth-based evaluation suite.
