# 04 — Part 9: Candidate-Graph Consolidation and Cluster-Level Identity Reasoning

## 1. Purpose

Part 9 takes the candidate similarity table from Part 7 and the provisional registry from Part 8 (preferred) or Part 7 (fallback). It rebuilds the Global ID clusters using stricter group-level safeguards and a lower-threshold experimental policy.

Part 9 **does not load OSNet or extract embeddings**. It uses the similarity evidence already computed in Part 7. It also does not re-run YOLO or BoT-SORT. The annotated video is rendered from the existing tracking log and the consolidated identity mapping.

## 2. Inputs

Required inputs:

- active video's cleaned tracking log;
- Part 7 `candidate_matches.csv`;
- Part 7 `global_identity_registry.csv` or Part 8 `global_identity_registry_with_counts.csv`;
- Part 7 `crop_manifest.csv` for evidence-quality reporting.

The Part 8 registry is preferred if available because it preserves the upstream IDs and count/observation metadata. However, Part 9 explicitly ignores old Global ID assignments inside the candidate table when rebuilding clusters; it uses the pair scores and current tracklet keys.

## 3. Similarity fields and their meaning

The primary score is `multi_mean_similarity`. In this fixed version it is the fused score that Part 7 writes: raw OSNet mean-prototype cosine similarity plus spatial/revisit contributions when applicable.

The supporting `multi_max_similarity` is the maximum similarity across any individual crop pair. It is useful evidence, but Part 9's automatic thresholds use `multi_mean_similarity`.

Other fields include:

- `rank_for_a`, `rank_for_b`: each endpoint's position in the other's ranked candidate list;
- `margin_for_a`, `margin_for_b`: best-vs-second-best score difference for each endpoint;
- `mutual_best`: whether the pair is rank 1 from both directions;
- `same_video`, `gap_seconds`: video compatibility and time gap;
- `appearance_similarity`, `spatial_bonus`, `spatial_reason`: diagnostic separation of appearance and camera-context evidence.

Part 9 removes candidate rows whose endpoints are missing from the current tracking log. It reconstructs `tracklet_key` and tracklet time metadata from the current log so old registry/candidate output cannot silently introduce tracklets from a different run.

## 4. Tracklet quality report

Part 9 describes the evidence available for each local tracklet. It measures:

- first and last frame/time;
- duration and observation count;
- mean/median detector confidence;
- median box width, height and area;
- crop count from Part 7;
- previous Global ID;
- an evidence category.

Evidence categories are assigned in the current code as follows:

- `reid_eligible`: at least one crop exists in the registry;
- `short_tracklet`: no crop and fewer than five observations;
- `no_usable_reid_crops`: no crop but at least five observations.

These labels describe the availability of appearance evidence. They do not prove whether a tracklet is a person. A short tracklet can be a real person seen briefly, a false positive or an imperfect partial trajectory.

**Important counting consequence:** Part 9 retains all tracklets in the registry. A tracklet with no usable crop is still assigned a Global ID and normally remains its own group unless a compatible manual decision or other allowed graph evidence exists. This conservative default prevents unsupported merges, but it can overestimate unique people when several fragments belong to the same person.

## 5. Graph model

The identity problem is represented as a graph:

- each local tracklet is a node;
- each compatible candidate pair is a weighted edge;
- the edge score is the fused multi-mean similarity;
- manual `different` labels are hard-negative constraints;
- same-video time-overlap is an incompatibility constraint.

A final Global ID corresponds to a connected/merged cluster in the disjoint-set structure after the allowed passes.

The notebook uses a union-find/disjoint-set implementation with a parent mapping, a member set per root and path compression. The graph is not a neural network. The edges are scores computed upstream by OSNet and camera-aware logic; Part 9 applies deterministic clustering rules to them.

## 6. Matching parameters in the uploaded Part 9

```python
DIRECT_MATCH_THRESHOLD = 0.72
DIRECT_MIN_MARGIN = 0.015

CHAIN_EXTENSION_THRESHOLD = 0.80
CHAIN_EXTENSION_MIN_MARGIN = 0.01
CHAIN_EXTENSION_MAX_RANK = 2

CLUSTER_MIN_PAIR_SIMILARITY = 0.50
CLUSTER_MEAN_PAIR_SIMILARITY = 0.62

ENABLE_AVERAGE_LINK_PASS = True
AVERAGE_LINK_THRESHOLD = 0.62
REVIEW_THRESHOLD = 0.65
ALLOW_CROSS_VIDEO_AUTO_MERGES = False
VISIBILITY_GRACE_SECONDS = 1.0
```

These are experimental settings for the current fixed version. Similarity is not a probability. A threshold of 0.72 means a score cutoff under this model and score-fusion setup; it must be validated on manually labelled target-video pairs.

## 7. Manual merge file and hard constraints

Part 9 creates or reloads:

`outputs/<video_id>/part9_tracklet_consolidation/manual_merge_decisions.csv`

It includes candidate pairs whose score is at least `REVIEW_THRESHOLD`. Existing decisions are preserved when the notebook is rerun. A reviewer may write:

- `same` — the tracklets show the same physical person;
- `different` — the tracklets show different physical people;
- `uncertain` — evidence is insufficient.

`different` is a hard negative. The clustering algorithm checks conflicts across the full groups, not just the directly proposed pair. This prevents a chain from indirectly merging two tracklets that a reviewer marked different.

A manual `same` decision is applied after automatic passes. It may bypass appearance consistency, but it cannot bypass same-video temporal overlap or a conflicting manual `different` decision.

## 8. Pass 1 — Direct mutual-best merge

A direct edge is proposed for automatic consolidation if:

1. `multi_mean_similarity >= 0.72`;
2. `mutual_best == True`;
3. both endpoint margins are at least `0.015`;
4. if the edge is cross-video, cross-video automatic merge must be enabled (it is not in this workflow);
5. it does not conflict with a manual `different` pair;
6. merging the two current clusters does not create overlapping same-video tracklet intervals;
7. the cluster-level similarity guard passes.

This pass aims for high-confidence reciprocal pairings.

## 9. Pass 2 — Chain extension

A candidate may extend an existing multi-tracklet group if:

- its score is at least `0.80`;
- both margins are at least `0.01`;
- sorted candidate ranks are `[1, 2]` (one direction is rank 1 and the other rank 2);
- at least one endpoint already belongs to a multi-tracklet group;
- it does not violate cross-video, manual-negative, overlap or cluster-similarity constraints.

The one-sided rank difference makes this a controlled way to extend a group without allowing arbitrary low-ranked chain links. Requiring an existing multi-tracklet cluster prevents this pass from becoming a second unrestricted direct matching pass.

## 10. Pass 3 — Iterative average-link consolidation

This pass is especially relevant to people who leave the view and later return, where appearance scores may be less decisive than direct mutual-best matches.

The code repeatedly evaluates pairs of clusters. For every cross-cluster pair of member tracklets, it requires a candidate similarity to exist. It then calculates:

\[
 \bar{s}(A,B)=\frac{1}{|A||B|}\sum_{a\in A,b\in B}s(a,b)
\]

and:

\[
 s_{min}(A,B)=\min_{a\in A,b\in B}s(a,b)
\]

A cluster pair is eligible for the next merge when:

\[
 \bar{s}(A,B)\ge0.62\quad\text{and}\quad s_{min}(A,B)\ge0.50
\]

Among eligible cluster pairs, the notebook chooses the pair with the highest average score, merges it if the common safety checks pass, and repeats until no eligible pair remains.

### Terminology clarification for the defense

The introductory text in one Part 9 markdown cell mentions “complete-link”. The **actual executable code** uses an average-link criterion with a minimum cross-pair floor. It is more accurate to describe the implementation as **average-link consolidation with a minimum pairwise-similarity safeguard**, not pure complete-link clustering.

Pure complete-link commonly uses the worst pairwise distance/similarity as the cluster-to-cluster criterion. Here the code checks both the minimum pair score (floor 0.50) and the mean (0.62). State the code's formula rather than relying on the one markdown label.

## 11. Manual `same` pass

After automatic matching, Part 9 processes explicit manual `same` pairs. It uses the same overlap and manual-negative checks but sets `manual_override=True`, which bypasses the appearance cluster-consistency guard. The decision therefore has human evidence behind it, while the algorithm still prevents two simultaneous same-video tracklets from being treated as one person.

## 12. Global ID regeneration

Part 9 creates new Global IDs deterministically:

1. order tracklets by source order;
2. then by first observed frame;
3. then by video ID and local tracker ID;
4. assign `G0001`, `G0002`, … as new cluster roots are encountered.

All current tracklets are retained. Group size greater than one is marked `provisional_consolidated`; unmatched singletons and no-crop tracklets are labelled by evidence status. `identity_verified` remains false.

Part 9's regenerated Global ID values are **not the persistent IDs** from Part 10. Part 10 imports them into a persistent SQLite mapping on first initialization, then preserves them using aliases and assignments.

## 13. Quality and duplicate-box diagnostics

Part 9 writes `tracklet_quality_report.csv` so a researcher can see which IDs have strong or weak Re-ID evidence.

It also calculates box Intersection over Union (IoU) for different tracker IDs that overlap in a frame and reports `possible_same_frame_duplicate_boxes.csv`. IoU is:

\[
 IoU(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

A high-overlap pair can indicate duplicated detections or an identity/tracking issue, but it is not automatically a same-person match. Two people can overlap spatially in a crowd, so these rows require visual inspection.

## 14. Count recalculation and dashboard

After clusters are rebuilt, Part 9 maps each detection to the new Global ID and recalculates:

- exact visible IDs per frame;
- recently active IDs within the 1-second grace window;
- cumulative provisional unique IDs;
- first-observed/reappearance/not-visible episodes;
- per-video and combined summary statistics.

The Part 9 dashboard has four panels:

1. visible and recently active IDs over time;
2. cumulative provisional Global IDs;
3. largest consolidated identity groups;
4. tracklet Re-ID evidence categories.

The annotated Part 9 video uses the original video and tracking log; it does not re-run YOLO, BoT-SORT or OSNet. It displays the consolidated Global ID alongside the local tracker ID.

## 15. Outputs

Saved under `outputs/<video_id>/part9_tracklet_consolidation/`:

- `consolidated_identity_registry.csv`;
- `identity_group_report.csv`;
- `merge_events.csv` (type, accepted/rejected flag and reason for each attempted merge);
- `candidate_graph_with_new_global_ids.csv`;
- `manual_merge_decisions.csv`;
- `tracklet_quality_report.csv`;
- `possible_same_frame_duplicate_boxes.csv`;
- `part9_frame_count_timeline.csv`;
- `part9_visibility_events.csv`;
- `part9_video_count_summary.csv`;
- `part9_combined_count_summary.csv`;
- `<video_id>_part9_dashboard.png`;
- `<video_id>_part9_consolidated.mp4` when `CREATE_ANNOTATED_VIDEO=True`;
- `part9_consolidation_summary.json`.

## 16. What to inspect before accepting a lower count

A lower Global ID count is not automatically better. It is better only if it reduces false splits without introducing false merges.

For every new multi-tracklet group, inspect:

- each member's crop gallery;
- the time intervals and gap length;
- appearance score versus spatial bonus;
- minimum internal similarity in the group;
- whether the members overlap in time (they should not under the safeguards);
- any manual `different` constraints;
- the annotated video around the transitions.

A wrong merge is usually more damaging than leaving a candidate unresolved, because it causes two people to share one identity and undercounts the population.

## 17. Defense explanation in one minute

> “Part 9 treats tracklets as graph nodes and Part 7 candidate similarities as weighted edges. It rebuilds the groups rather than trusting old group labels. The first pass takes high-score mutual-best links with sufficient margins. The second pass allows a limited top-1/top-2 chain extension when one cluster is already multi-tracklet. The third pass iteratively merges cluster pairs with average cross-pair score at least 0.62 and no individual cross-pair below 0.50. Every pass is subject to same-video temporal-overlap prevention and manually rejected-pair constraints. Manual same decisions are applied last and can override appearance consistency but not temporal overlap or a different-pair conflict. The final IDs and counts remain provisional.”
