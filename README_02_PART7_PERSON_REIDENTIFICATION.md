# 02 — Part 7: OSNet Person Re-Identification and Provisional Global IDs

## 1. Purpose

Part 7 is the first stage that tries to recognise a person after the local tracker ID changes. It takes the active video's detailed tracking log, removes tracklets that the local quality helper flags as fragments or non-person shapes, selects representative person crops, extracts appearance embeddings with OSNet, compares different non-overlapping tracklets from the same video and creates provisional Global ID groups.

It does not train OSNet. It uses a pretrained model via the project's existing `reid` module. It does not perform cross-video matching in this workflow.

## 2. Inputs and shared configuration

Part 1 creates `outputs/active_video_config.json`. Part 7 reads it to locate:

- the active `video_id`;
- the original video path;
- the raw frame-level tracking log;
- the selected segment start time;
- the camera-motion `.npy` file.

Part 7 deliberately starts from the **raw** tracking log when the configuration contains `raw_track_log_path`. This avoids repeatedly filtering an already cleaned log on repeated runs. It writes a new cleaned file and changes the configuration's active `track_log_path` to that cleaned file for Parts 8–10. The original raw log is not overwritten.

The local tracklet key is:

```text
video_id + "::track_" + track_id
```

It is a stable key for a local tracklet within the configured video experiment.

## 3. Required libraries and model components

| Component | Role |
|---|---|
| `reid.ReIDModel` | Project's Re-ID wrapper used to load a pretrained OSNet and extract embeddings from image paths. |
| OSNet `osnet_x1_0_msmt17_combineall` | Appearance feature-extraction model selected in the notebook. |
| PyTorch | Runs the Re-ID neural network on CUDA if available, otherwise CPU. |
| OpenCV | Extracts image crops from source video frames, resizes small crops, reads/writes images and video frames. |
| NumPy | Stores embedding matrices, normalises vectors and calculates dot products. |
| pandas | Joins tracklet metadata, crop manifest, candidate table and identity registry. |
| `aerotrack_utils.py` | Supplies tracklet junk filtering, spatial configuration, motion summaries, spatial compatibility, score fusion and revisit localisation. The helper's source was not among the five uploaded notebooks. |
| Matplotlib / IPython | Displays the crop gallery, contact sheets, annotated video and summary. |

**Important package distinction:** the notebook imports `from reid import ReIDModel`. It does not import `torchreid.FeatureExtractor`. Do not tell an examiner that this particular fixed version is directly calling `torchreid` unless the underlying `reid` module is shown to wrap it and that implementation has been verified.

## 4. Step 1 — Validate and normalise the tracking log

Part 7 requires at least:

```text
frame, track_id, confidence, x1, y1, x2, y2
```

It reads source-video FPS and dimensions using OpenCV. It determines the segment start from the explicit configuration when available; otherwise it checks whether `time_seconds - frame / fps` is consistent. It creates:

- `video_id`;
- `source_order`;
- source video/log paths;
- `fps`;
- `segment_start_seconds`;
- `tracklet_key`.

The consistency check is important because a crop sampled at frame 500 must come from frame 500 of the same segment represented by the CSV. A video/log offset mismatch creates wrong person crops and corrupts all later Re-ID scores.

## 5. Step 2 — Remove likely junk tracklets and create a clean log

The notebook calls:

```python
junk_table = U.flag_junk_tracklets(track_log, cfg=JUNK_CFG)
```

The notebook comments describe these exclusion categories:

- very short, low-confidence fragments;
- unusually wide-and-short shapes (examples in the notebook include benches or bags);
- very large but short observations that may be groups or non-person detections.

When `FILTER_JUNK_TRACKLETS=True`, excluded keys are written to `excluded_tracklets.csv`, filtered rows are written to `<video_id>_track_log_clean.csv`, and `active_video_config.json` is updated so Parts 8–10 read the cleaned file. It stores the original path in `raw_track_log_path`.

This is a **heuristic quality filter**, not a second trained classifier. The exact rules and thresholds are in `aerotrack_utils.py`; the notebook's use of `JunkConfig` does not expose all those internal values. For a defense, describe the categories and cite the helper implementation for exact thresholds only after checking that file.

## 6. Step 3 — Choose representative crops

The current code uses:

```python
MIN_CONFIDENCE = 0.20
MIN_BOX_WIDTH = 8
MIN_BOX_HEIGHT = 18
MIN_TRACK_OBSERVATIONS = 3
MAX_CROPS_PER_TRACKLET = 8
CROP_MARGIN_RATIO = 0.08
MIN_CROP_HEIGHT_FOR_REID = 128
```

The notebook calculates:

\[
 w = x_2-x_1,\qquad h=y_2-y_1,\qquad A=wh
\]

and a heuristic crop quality score:

\[
 q = c\sqrt{A}
\]

where `c` is the detector confidence and `A` is the bounding-box area. This is not a learned quality model; it prefers a combination of higher confidence and larger image area.

Eligible detections are split into temporal bins across the tracklet duration. The clearest/highest-scoring detection in each bin is selected, up to eight crops per tracklet. This spreads the samples over time instead of choosing eight adjacent, nearly identical frames.

The selected crop is cut from the original video frame using the logged coordinates and an 8% margin around the box. If its height is below 128 pixels, the crop is enlarged using OpenCV cubic interpolation. The manifest retains the original crop width and height so the reviewer can see the source crop scale.

**Implementation detail:** the Part 7 introductory markdown says “up to five” crops in one section, but the executable setting is `MAX_CROPS_PER_TRACKLET = 8`. For the current notebook, the code value (eight) is the authoritative setting.

## 7. Step 4 — Build OSNet appearance embeddings

The notebook loads:

```python
REID_MODEL_NAME = "osnet_x1_0_msmt17_combineall"
reid_model = ReIDModel.from_pretrained(
    REID_MODEL_NAME,
    device=REID_DEVICE
)
```

OSNet means Omni-Scale Network. Its original design uses multiple convolutional streams that capture information at different receptive-field scales and an input-dependent aggregation gate to combine those features. For person Re-ID, multi-scale information can represent both local details (for example, footwear or small clothing patterns) and broader appearance (body/clothing configuration).

The wrapper's `extract_embeddings_from_paths` method receives the crop paths in batches (`EMBEDDING_BATCH_SIZE=8`, `num_workers=0`). Each crop produces a feature vector. The notebook expects a two-dimensional matrix, checks that the row count matches the crop count, checks for finite values, converts to `float32`, and L2-normalises each row:

\[
\hat e_i=\frac{e_i}{\max(\|e_i\|_2,\epsilon)}
\]

The notebook documentation describes the model output as a 512-dimensional embedding. The actual shape is printed at runtime; record that printed shape in the defense experiment log rather than assuming every wrapper/checkpoint version returns the same dimension.

## 8. Step 5 — Build a multi-shot representation per tracklet

A tracklet may have several crops from different points in its observed duration. These are called multiple “shots”.

For tracklet `t`, the notebook selects all its crop embeddings, averages them and normalises the result again:

\[
 p_t=\frac{\sum_{i=1}^{m_t}\hat e_{t,i}/m_t}
 {\left\|\sum_{i=1}^{m_t}\hat e_{t,i}/m_t\right\|_2}
\]

`p_t` is the tracklet's multi-shot mean prototype. The motivation is that a mean over several quality-selected views can be more stable than using one randomly selected crop. It can reduce dependence on a single frame's pose, blur or partial occlusion. It can also blur meaningful appearance changes if the samples are poor or mixed; crop inspection remains necessary.

The notebook retains the individual crop vectors as well, because it computes a second score from the maximum similarity among crop pairs.

## 9. Step 6 — Compare tracklets with cosine similarity

The multi-mean appearance score is the dot product of two L2-normalised prototypes:

\[
 s_{app}(a,b)=p_a^Tp_b
\]

This is cosine similarity because the vectors are normalised. It is a similarity score, **not a probability**. A value of 0.9 does not mean “90% probability of the same person”.

The second score, `multi_max_similarity`, is:

\[
 s_{max}(a,b)=\max_{i,j}\hat e_{a,i}^{T}\hat e_{b,j}
\]

This asks whether any single pair of crops is especially similar. It is stored as supporting evidence/diagnostic; the primary ranking field is `multi_mean_similarity`.

## 10. Step 7 — Restrict comparisons to valid tracklet pairs

The fixed Part 7 notebook is configured:

```python
ENABLE_CROSS_VIDEO_MATCHING = False
```

It compares only tracklets from the same active video. It also rejects any pair whose full observed frame intervals overlap. If tracklet A spans frames `[a_first, a_last]` and tracklet B spans `[b_first, b_last]`, a pair is eligible only if:

\[
 a_{last}<b_{first}\quad\text{or}\quad b_{last}<a_{first}
\]

This encodes a useful single-camera constraint: two different tracklets visible during the same time interval cannot both represent the same single physical person, unless the underlying data contain duplicate boxes/tracker corruption. Non-overlap is necessary for reappearance matching but is not sufficient to prove identity.

The time gap is calculated from frame difference and source FPS.

## 11. Step 8 — Camera-aware spatial evidence

Part 7 reads `world_x`, `world_y`, `world_h` and the camera-motion file produced by Part 1. If the required world columns or motion file are missing, the notebook warns and falls back to appearance-only comparison.

The current configuration is:

```python
USE_SPATIAL_GATING = True
USE_REVISIT_LOCALIZATION = True
SPATIAL_CFG = U.SpatialConfig(
    max_bonus=0.10,
    max_speed_heights_per_sec=2.5,
    long_gap_seconds=8.0
)
```

The notebook's v2 notes explain two modes.

### 11.1 Short and medium gaps (up to 8 seconds)

The helper builds a motion table for tracklets and evaluates whether the displacement between observations is physically plausible, using camera motion and body-height-relative speed. The notebook's v2 documentation says this short-gap comparison is performed in the later frame's own image coordinates, in body-height units, using the camera motion between the pair of frames. This avoids comparing `world_h` values in a reference plane where camera tilt can change apparent person scale.

- An impossible movement can cause the pair to be rejected before appearance scoring is ranked.
- A plausible close-in-space-and-time pair can receive a bounded bonus.
- The explicit `max_bonus=0.10` is the short-gap fusion limit passed to `SpatialConfig`.

### 11.2 Long gaps (more than 8 seconds)

Chaining every frame-to-frame homography over a long gap can accumulate drift. The fixed Part 7 notes therefore add a revisit-localisation approach. The helper registers reference frames directly, using SIFT feature/keypoint matching and RANSAC-based geometric estimation according to the notebook documentation. If the scene can be registered and the appearance score meets the helper's revisit precondition, the pair can receive a bounded revisit bonus.

This is **scene-context evidence**, not an independent identity classifier. It can help if the drone returns to a previously observed scene area and the person is still near the same location. It may be less useful if the person has walked to a different position or the scene contains too few stable features.

The code calls:

```python
revisit = U.RevisitLocalizer(...)
revisit.prepare(frames_needed)
evidence = revisit.pair_evidence(...)
spatial_bonus = U.RevisitLocalizer.bonus(...)
```

The exact descriptor matching, RANSAC settings, inlier thresholds and revisit-bonus formula are implemented in the local `aerotrack_utils.py`, which was not included in the uploaded notebook files. Do not quote exact values for those internals without inspecting that source.

### 11.3 The fused score

The candidate table stores:

- `appearance_similarity`: raw OSNet cosine score;
- `spatial_bonus`: contextual addition when available;
- `multi_mean_similarity`: the fused score used by candidate ranking and Part 9 thresholds;
- `world_distance`, `world_allowed`, `spatial_reason`, `revisit_d_rel`: spatial diagnostics.

So, in this fixed version, **`multi_mean_similarity` is not guaranteed to be pure OSNet cosine similarity**. For pairs with applicable spatial evidence, it includes the spatial/revisit contribution. Explain this precisely in the defense.

## 12. Step 9 — Mutual-best, rank and margin logic

For each tracklet, the notebook sorts all compatible partners by fused score. For A, the margin is:

\[
 m_A=s(A,B_1)-s(A,B_2)
\]

where `B1` is A's best candidate and `B2` is its second-best candidate. A corresponding margin is calculated for B.

The settings are:

```python
AUTO_LINK_THRESHOLD = 0.72
REVIEW_THRESHOLD = 0.65
MIN_SIMILARITY_MARGIN = 0.015
```

A pair becomes `high_similarity_proposal` only when all conditions hold:

1. fused multi-mean score is at least 0.72;
2. A ranks B first;
3. B ranks A first (mutual-best);
4. both best-versus-second-best margins are finite and at least 0.015.

A pair at or above 0.65 that does not pass the automatic rule is still marked `review_required`. A pair below 0.65 is `low_similarity` and is not included in the review queue generated by Part 7.

Why mutual-best? If A's best candidate is B but B's best candidate is C, then A–B is ambiguous. The rule avoids a greedy one-sided match. The margin checks add a measure of separation between the best and next-best candidate. These values are experimental thresholds, not calibrated probabilities.

If an endpoint has only one candidate, its second-best margin is not finite in the current code. It therefore cannot pass the strict automatic margin check and remains reviewable if the score is high enough.

## 13. Step 10 — Construct provisional Global ID groups

Part 7 uses a union-find/disjoint-set data structure:

- `find_root` finds the representative node for a tracklet's current cluster and compresses the path;
- `merge_clusters` unions clusters, subject to a temporal-overlap safeguard;
- clusters are processed from highest-scoring high-similarity proposals downward;
- IDs are named in a deterministic ordering by source order and first frame.

Every tracklet in the cleaned tracking log receives a Global ID. Tracklets with no usable crop evidence are **not deleted from the registry**; they receive their own separate provisional ID and status `insufficient_reid_crops`.

This is a central reason why a provisional count can remain too high: a fragmented tracklet with no valid appearance evidence has no basis for a confident merge, so the safe default is a separate ID.

The Part 7 registry sets `identity_verified=False`. A multi-tracklet group is still provisional.

## 14. Outputs

Saved under `outputs/<video_id>/part7_global_identity/`:

| File/folder | Purpose |
|---|---|
| `excluded_tracklets.csv` | Tracklets rejected by the heuristic junk filter, including reason and quality metadata. |
| `tracklet_crops/` | Saved representative image crops grouped by video and local tracker ID. |
| `crop_manifest.csv` | Crop path, source frame/time, confidence, original crop dimensions and quality score. |
| `global_identity_registry.csv` | One row per local tracklet, its provisional Global ID, interval, best candidate and match status. |
| `candidate_matches.csv` | Pairwise similarity, spatial, rank, margin and proposal diagnostics. |
| `manual_review_queue.csv` | Candidates at or above the Part 7 review threshold. |
| `<video_id>_global_ids.mp4` | Annotated video with provisional Global ID and local tracker ID labels. |
| `global_identity_summary.json` | Run-level summary and active thresholds. |

Part 7 also writes `<video_id>_track_log_clean.csv` in the video output folder and updates `active_video_config.json` to make Parts 8–10 use it.

## 15. Common errors and interpretation

| Symptom | Likely explanation / next check |
|---|---|
| No `world_x`/`world_y` columns | Run the fixed Part 1 with the expected helper module; Part 7 falls back to appearance-only when spatial inputs are missing. |
| Very few crop-bearing tracklets | Inspect `excluded_tracklets.csv`, crop confidence/size filters, and source video/log frame alignment. |
| Incorrect crop images | Verify video path, segment start and 1-based frame convention. Incorrect crops invalidate embeddings. |
| A genuine return is not matched | Check crop quality, raw appearance score, fused score, ranks, margins, time gap, spatial rejection reason and revisit registration diagnostics. |
| Two different people are merged | Inspect crop pairs, background/scene correlation, clothing similarity and cluster composition; add a manual `different` constraint in Part 9/10. |
| Global ID count is still high | Unmatched and no-crop tracklets remain separate. A lower threshold cannot solve tracklets with no embedding or unreliable crops. |

## 16. Defense explanation in one minute

> “Part 7 converts each local tracklet into a multi-shot appearance representation. It chooses several quality-ranked crops spread over the tracklet's duration, extracts an OSNet embedding from each crop, L2-normalises those vectors, averages them to form one tracklet prototype and normalises the prototype again. It compares compatible, non-overlapping tracklets using cosine similarity. The fixed version also uses camera-derived geometry: short-gap physical plausibility and long-gap scene revisit localisation can reject or add bounded spatial evidence. It ranks candidate partners and only creates an automatic proposal when the match is mutual-best and both margins pass the threshold. It then forms provisional clusters, while tracklets without usable crops remain separate. The result is an auditable candidate graph and provisional registry, not a ground-truth identity decision.”

## References

- [OSNet — Omni-Scale Feature Learning for Person Re-Identification (Zhou et al., ICCV 2019)](https://openaccess.thecvf.com/content_ICCV_2019/html/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.html)
- [OSNet paper on arXiv](https://arxiv.org/abs/1905.00953)
- [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track)
- [OpenCV feature matching and homography tutorial](https://docs.opencv.org/4.x/d7/dff/tutorial_feature_homography.html)
