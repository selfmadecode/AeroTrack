# 03 — Part 8: Unique-ID Counting, Visibility Episodes and Dashboard Analytics

## 1. Purpose

Part 8 translates Part 7's provisional identity assignments into time-based counts and events. It does not run YOLO, BoT-SORT or OSNet again. It reads:

- the cleaned frame-level tracking log selected in `active_video_config.json`;
- the Part 7 `global_identity_registry.csv`;
- source-video timing metadata.

It joins each local `tracklet_key` to a provisional Global ID, calculates counts for every frame, identifies visibility episodes, exports history and event CSV files, builds a four-panel dashboard, and optionally writes an annotated counting video.

## 2. Configuration

The current notebook sets:

```python
VISIBILITY_GRACE_SECONDS = 1.0
WRITE_ANNOTATED_VIDEO = True
ANNOTATED_VIDEO_FPS = None  # preserve source FPS
```

The grace period is not a Re-ID threshold. It only defines how long an identity is considered recently observed after its last detection. At source FPS `f`, the grace-frame count is:

\[
 g=\max(1,\operatorname{round}(1.0\cdot f))
\]

At 30 FPS this is approximately 30 frames.

## 3. Registry join

A local tracklet key appears in both the tracking log and the Part 7 registry. Part 8 joins on that key and attaches the `global_id` to every detection row.

If a tracklet is missing from the registry, the notebook assigns it a unique fallback `UNMAPPED` identity instead of silently discarding it or merging it with another unknown tracklet. The summary records how many unmapped tracklets exist.

This ensures that each detection contributes to a count, but it also means the count can include IDs whose identity has not been resolved.

## 4. Three separate counts

Do not confuse these three values. They answer different questions.

### 4.1 Visible people in the exact frame

For each frame `t`, collect the set of distinct Global IDs with at least one detection in that exact frame:

\[
 V_t=\left|\{G_i: G_i\text{ has a detection in frame }t\}\right|
\]

This is a count of Global IDs, not raw boxes. If two tracklets have already been grouped under one Global ID and both appear in the same frame, the set-based count counts that identity once. Part 7 and Part 9 have temporal-overlap safeguards to avoid that situation when merging tracklets in the same video.

### 4.2 Recently active identities

The notebook stores each Global ID's last observed frame. At frame `t`, it is recently active when:

\[
 t-t_{last}(G_i)\le g
\]

The recently active count is:

\[
 A_t=\left|\{G_i:t-t_{last}(G_i)\le g\}\right|
\]

This softens one-frame detector gaps and avoids immediately marking an identity as not visible. It does not create a new detection and does not prove that the person remains in the scene.

### 4.3 Cumulative provisional unique identities

The notebook keeps a set of all Global IDs seen from the start of the selected segment. At each frame:

\[
 C_t=\left|\bigcup_{k\le t}\{G_i\text{ detected in frame }k\}\right|
\]

`C_t` is the cumulative number of distinct provisional IDs encountered so far. It is not an independent estimate of the true number of physical people. If one person is represented by three Global IDs, all three are counted. If two people are incorrectly merged into one Global ID, they are counted once.

## 5. Visibility episodes and event definitions

For each Global ID, Part 8 sorts observed frame numbers and groups them into episodes. If the gap from one observation to the next is greater than the grace-frame threshold, a new episode begins.

The notebook records:

- `first_observed`: the first detected episode of the Global ID in this selected video segment;
- `reappeared`: the start of a later episode after a gap longer than the grace period;
- `became_not_visible`: the frame after the grace interval expires, provided the video continues far enough to observe that transition.

These are **camera-visibility events**. They do not prove physical entry, exit or movement beyond the drone's full geographic coverage. A detector miss, occlusion, blur or camera angle change may also create a visibility gap.

A `reappeared` event is attached to the same Global ID. It is meaningful only to the extent that the upstream registry correctly linked the tracklets.

## 6. Identity history table

`identity_history.csv` groups detections by Global ID and records:

- number of videos in which the ID was seen;
- number of local tracklets grouped under that ID;
- local tracker IDs;
- first and last observation time;
- total detection observations;
- member tracklet keys;
- a scope label (`single_tracklet`, `multi_tracklet_provisional`, or cross-video scope if configured).

In the current single-video configuration, a multi-tracklet Global ID is evidence that the earlier Re-ID/consolidation stage grouped at least two local tracklets. It is still provisional.

## 7. Dashboard interpretation

Each Part 8 dashboard contains:

1. **Visible in exact frame** and **seen within 1 second** over video time.
2. Cumulative provisional Global IDs over time.
3. The most fragmented Global IDs, measured by local tracklet count.
4. Event counts for first-observed, reappeared and became-not-visible.

How to read the graphs:

- A rising cumulative curve means new Global IDs are being observed. It can rise because new physical people enter, but also because existing people have been assigned new Global IDs after tracker fragmentation.
- A high number of Global IDs containing one tracklet may indicate that identity consolidation has not linked many tracklets; it does not prove all these IDs are different people.
- A drop in visible people is an observation/count signal; it may reflect real disappearance or detection failure.
- The one-second active count should usually be at least as large as or equal to the exact visible count, since it includes IDs detected recently. A discrepancy can reveal a data/time bug.

## 8. Outputs

Saved under `outputs/<video_id>/part8_counting_dashboard/`:

| File | Contents |
|---|---|
| `identity_history.csv` | One row per Global ID with tracklets, tracker IDs, times and observations. |
| `frame_count_timeline.csv` | One row per frame with visible, recently active and cumulative provisional ID counts. |
| `visibility_events.csv` | First-observed, reappeared and became-not-visible events. |
| `video_count_summary.csv` | Summary metrics for the active video. |
| `combined_count_summary.csv` | Combined summary schema; for one video it reports that video. |
| `global_identity_registry_with_counts.csv` | Part 7 registry enriched with counting/observation history. |
| `<video_id>_dashboard.png` | Four-panel dashboard. |
| `<video_id>_counting_dashboard.mp4` | Annotated video with current counts and Global ID labels. |
| `counting_experiment_summary.json` | Run summary, counts, settings and output paths. |

## 9. How Part 8 depends on earlier stages

Part 8 trusts the Global ID mapping it receives. It does not know whether a pair of tracklets actually belongs to the same person. Therefore:

- false negatives in Part 7/9 create extra Global IDs and increase cumulative count;
- false positive merges in Part 7/9 reduce the count and can make two people appear as one;
- missed detections in Part 1 reduce visible observations and can create short visibility episodes;
- false person detections can create spurious tracklets and additional IDs.

Part 8 is an analytics/counting layer over an identity hypothesis table, not an identity-verification model.

## 10. Defense explanation in one minute

> “Part 8 attaches the Part 7 Global ID to every detection using the local tracklet key. It then calculates three distinct measures per frame: the number of distinct IDs detected exactly in that frame, the number last seen within a one-second grace window, and the cumulative number of distinct IDs seen since the start of the segment. It groups observations into visibility episodes and emits first-observed, reappeared and became-not-visible events. The dashboard helps diagnose visibility and fragmentation. Because all three counts are based on provisional Global IDs, they inherit the false-match and missed-match errors of the previous stages.”
