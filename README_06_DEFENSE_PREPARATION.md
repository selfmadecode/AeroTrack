# 06 — Professor-Level Defense Preparation and Oral-Exam Guide

This guide is designed to help you explain the implementation to professors in computer vision, machine learning or video analytics. It distinguishes what the code implements from what has been empirically demonstrated.

## 1. Suggested opening statement (about 90 seconds)

> “AeroTrack is a single-video aerial person detection, tracking and re-identification pipeline. Its main challenge is that a moving drone changes the camera viewpoint and people may be small, occluded or temporarily absent from the image. A conventional tracker can lose a person and assign a new local ID when they return. AeroTrack separates short-term tracking from longer-term identity reasoning.
>
> “First, a pretrained YOLO26n detector finds person boxes. BoT-SORT associates detections across adjacent frames and creates temporary tracklet IDs. We retain camera-motion information and export a frame-level log. Second, Part 7 samples representative crops from each tracklet and extracts OSNet appearance embeddings. It compares non-overlapping tracklets, using both appearance and camera-aware spatial evidence. Mutual-best and margin rules create provisional Global ID proposals. Part 8 turns those identity assignments into per-frame visible and cumulative counts. Part 9 builds a candidate graph and consolidates clusters through direct, chain and average-link passes with temporal-overlap and manual-negative safeguards. Finally, Part 10 provides human verification and stores persistent Global ID assignments and audit history in SQLite.
>
> “The Global ID is intended to remain stable when a local tracker ID changes. The current output is provisional; a ground-truth-labelled evaluation is needed before claiming a measured unique-person counting accuracy.”

## 2. The strongest conceptual explanation

The most important idea is that **tracking and re-identification are not the same problem**.

- Tracking answers: “Which detection in this frame belongs to a track observed in nearby frames?”
- Re-ID answers: “Does this later, separate tracklet belong to a person represented by an earlier tracklet?”

A person can be represented by local tracklets `T12` and `T57`. The intended result is one Global ID `G0008`, displayed on both fragments. The local IDs are allowed to differ. The Global ID should only be shared if the appearance/context evidence or human review supports the match.

## 3. Equations you should be able to explain

### 3.1 Bounding-box geometry

For a detection box `B=(x1,y1,x2,y2)`:

\[
 w=x_2-x_1,\qquad h=y_2-y_1,\qquad A=wh
\]

### 3.2 Intersection over Union (IoU)

For two boxes A and B:

\[
 IoU(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

IoU measures spatial overlap. It is useful for association/duplicate-box analysis, but high IoU alone does not prove identity.

### 3.3 L2-normalised embedding

\[
 \hat e=\frac{e}{\|e\|_2}
\]

Normalisation ensures that feature vector length does not dominate the dot product.

### 3.4 Cosine similarity

\[
 s(a,b)=\frac{e_a^T e_b}{\|e_a\|_2\|e_b\|_2}
\]

With L2-normalised embeddings, cosine similarity becomes the dot product. It is a similarity score, not a probability.

### 3.5 Multi-shot prototype

For a tracklet with `m` crop embeddings:

\[
 p_t=\operatorname{norm}\left(\frac{1}{m}\sum_{i=1}^{m}\hat e_{t,i}\right)
\]

This uses more than one observed view to form a tracklet-level representation.

### 3.6 Mutual-best margin

If A's best and second-best candidate scores are `s1` and `s2`:

\[
 m_A=s_1-s_2
\]

A candidate pair should be the top-ranked partner for both endpoints and both margins must be large enough. This reduces ambiguous one-sided matches.

### 3.7 Average-link cluster score

For clusters A and B:

\[
 \bar s(A,B)=\frac{1}{|A||B|}\sum_{a\in A,b\in B}s(a,b)
\]

The implementation also applies a minimum pairwise floor so a strong average cannot hide one extremely weak cross-pair.

## 4. Likely viva questions and model answers

### Q1. What is the main problem you are solving?

**Answer:** A moving drone can cause detection gaps and local tracker ID changes. The system needs to decide whether separate tracklets observed at different times are the same physical person so the person is not counted as a new identity every time they reappear.

### Q2. Why is YOLO not enough?

**Answer:** YOLO performs object detection on individual frames. It returns boxes, classes and confidence scores. It does not, by itself, maintain identity across time. Tracking and Re-ID are separate stages.

### Q3. Why use YOLO26n?

**Answer:** It is the pretrained nano-size detector variant selected in the current implementation. The nano model is intended to balance inference cost and detection quality. The current notebook uses the COCO person class, and uses a 1280 inference-size setting to provide more input detail for small aerial people. The exact model checkpoint and inference settings must be reported with results.

### Q4. Why do you use class ID 0?

**Answer:** The pretrained COCO class mapping used by the notebook labels class 0 as `person`. The detector call passes `classes=[0]`, limiting the output to person detections.

### Q5. What is BoT-SORT?

**Answer:** It is an online multi-object tracker. It associates current detections with existing track states using motion prediction and detection/track matching, and it includes global-motion compensation for moving cameras. Its design is related to the ByteTrack family of tracking approaches.

### Q6. Why are the tracker IDs not stable for the whole video?

**Answer:** A local tracker ID belongs to a trajectory that the tracker can maintain. If the detection disappears longer than the retained-track buffer, or matching becomes ambiguous, the track can be terminated and a new local ID started. A local tracker is not a long-term person identity database.

### Q7. Why set detector confidence to 0.08?

**Answer:** The BoT-SORT configuration has a low-score threshold of 0.08. The detector call must not filter out detections before the tracker can use them. The tracker has high and low association thresholds, so lower-score detections can support recovery of an existing track. The trade-off is more possible false positives, which must be monitored.

### Q8. What does `track_buffer=90` mean?

**Answer:** Lost tracks are retained for up to 90 frames before removal. At 30 FPS this is approximately three seconds. It provides short-term tolerance for occlusion and detector flicker, but it is not a permanent memory and does not guarantee ID stability after longer gaps.

### Q9. Does BoT-SORT use Re-ID in this implementation?

**Answer:** No. The current YAML sets `with_reid=False`. BoT-SORT uses its tracking association and camera-motion compensation. AeroTrack performs a separate appearance-based Re-ID step in Part 7 using OSNet. This separation allows local tracking and long-gap identity reasoning to be configured independently.

### Q10. What is global motion compensation?

**Answer:** The camera moves, so apparent object motion includes both the person's movement and camera movement. Global-motion compensation estimates the common motion of the background/camera and adjusts the track motion predictions or associations. This helps the tracker avoid interpreting camera movement as independent motion of every person.

### Q11. Why do you estimate camera motion again outside BoT-SORT?

**Answer:** BoT-SORT's internal camera-motion compensation is used for local tracking. AeroTrack also needs camera-derived location evidence that can be compared across separated tracklets in Part 7. The Part 1 helper estimates a frame-to-reference transform and attaches location/scale fields. They are two separate uses of camera motion.

### Q12. What does OSNet do?

**Answer:** OSNet is an appearance feature extractor for person Re-ID. It maps a person crop into a feature vector. Its omni-scale design uses multiple convolutional streams and a unified aggregation gate to capture features at different scales. AeroTrack compares these vectors rather than comparing the original pixels directly.

### Q13. What is an embedding?

**Answer:** An embedding is a learned numeric representation of an image. The model maps each crop to a vector such that appearance-similar crops should have more similar vectors under the training objective. The vector is not a person's name or a guaranteed biometric identifier.

### Q14. Why use several crops per tracklet?

**Answer:** A single crop may have an unusual pose, blur, partial occlusion or poor viewing angle. Multiple crops from different times provide more appearance evidence. The notebook selects crops across temporal bins and averages their normalised embeddings into a tracklet prototype.

### Q15. Why use cosine similarity?

**Answer:** The embeddings are L2-normalised, so their dot product equals cosine similarity. It measures the angular similarity between feature directions and is convenient for comparing vectors. It is not a probability, and the thresholds must be calibrated on labelled pairs.

### Q16. What does `multi_mean_similarity` mean in this fixed version?

**Answer:** It starts with the cosine similarity between the multi-shot mean prototypes. When spatial evidence is applicable, the code can add a bounded spatial/revisit bonus. Therefore, the exported `multi_mean_similarity` is the fused ranking score, while `appearance_similarity` preserves the raw OSNet cosine score.

### Q17. Why compare only non-overlapping tracklets?

**Answer:** If two separate tracklets from the same video overlap in time, they should not normally represent one person observed simultaneously. The non-overlap condition removes such impossible same-person candidates and helps prevent two simultaneously visible people being merged.

### Q18. What is the purpose of SIFT and RANSAC in the revisit method?

**Answer:** According to the Part 7 notebook description, the revisit localiser registers two reference frames directly. SIFT detects distinctive local image features and describes them; matching descriptors gives correspondences between frames. RANSAC estimates a geometric transform while rejecting inconsistent matches. This can establish whether the drone has returned to a previously observed scene area. It provides scene-position evidence, not a stand-alone identity proof.

### Q19. Why use a spatial gate if OSNet already compares appearance?

**Answer:** Similar-looking people can have similar clothing. Spatial-temporal consistency provides another cue: for short gaps, a person's movement should be physically plausible after accounting for camera motion. An impossible transition can be rejected, while a plausible transition can receive a bounded score contribution. It must be used carefully because a person can walk and the camera can move.

### Q20. Why require mutual-best matching?

**Answer:** A tracklet may have several visually similar candidates. A pair can be the best match for A but not the best match for B. Mutual-best reduces one-sided ambiguous links. The margin threshold further checks how far the best candidate is ahead of the second-best candidate for each endpoint.

### Q21. Why does Part 9 use a graph?

**Answer:** Pairwise candidate matches form a weighted graph, with tracklets as nodes and similarity evidence as edges. Identity grouping is a clustering problem over these relationships. The graph makes it possible to inspect the score and reason behind each proposed link and to apply constraints at cluster level.

### Q22. What is the difference between direct matching, chain extension and average-link consolidation?

**Answer:** Direct matching accepts strong reciprocal best pairs. Chain extension adds a constrained candidate to an existing multi-tracklet group when the endpoint ranks are first and second and the margins pass. Average-link repeatedly compares the complete cross-pair evidence between two clusters and merges the strongest compatible pair while requiring both a minimum pair floor and a sufficient average. Each pass has temporal-overlap and manual-negative safeguards.

### Q23. Is Part 9 using complete-link clustering?

**Answer:** The notebook's introductory markdown has a complete-link label in one place, but the executable function calculates the mean of cross-cluster scores and also requires every pair to meet a minimum floor. The additional average-link pass similarly uses mean and minimum thresholds. I describe the actual implementation as average-link with a minimum pairwise floor, not pure complete-link.

### Q24. What happens to a tracklet without a usable crop?

**Answer:** It remains in the Part 9 registry with evidence status such as `short_tracklet` or `no_usable_reid_crops`. It receives its own Global ID unless supported by an allowed manual/cluster decision. This avoids an unsupported merge, but it can increase the provisional unique count if it is actually a fragment of an existing person.

### Q25. Why is the Part 8 count called provisional?

**Answer:** Part 8 counts distinct Global IDs, not people independently verified against ground truth. A false split creates too many IDs; a false merge creates too few; false detections and missed detections also affect the result. The count is only as reliable as the identity assignments and detections feeding it.

### Q26. What does the one-second visibility grace period do?

**Answer:** It keeps a Global ID in the recently-active count for up to one second after its last logged detection. It prevents a short gap from immediately being represented as a disappearance in that secondary count. The exact visible count remains separate.

### Q27. Why use SQLite in Part 10?

**Answer:** SQLite provides a persistent local relational database for tracklet assignments, identity records, ID aliases, manual decisions and undo history. It preserves review decisions across notebook sessions. CSV files are exports; the SQLite file is the source of truth.

### Q28. How do you merge two Global IDs without losing history?

**Answer:** The older Global ID becomes canonical and the other becomes an alias. A resolver follows aliases to the canonical ID. The merge action is stored in the decision history, and the individual tracklet assignments do not need to be rewritten immediately.

### Q29. What if the human reviewer accidentally merges two different people?

**Answer:** The reviewer can undo the most recent action or split a selected tracklet into a new Global ID. The action is recorded in the audit history. A manual DIFFERENT decision also becomes a hard negative that blocks future merges involving those members.

### Q30. What are the biggest limitations?

**Answer:** Small aerial person crops can lack discriminative pixels; changes in viewpoint/scale/pose can reduce appearance similarity; false detections can create tracklets; long-gap spatial estimates depend on reliable scene registration; some tracklets have insufficient crops; and thresholds are not yet calibrated to a labelled target-video set. The current Global IDs are provisional, and there is no demonstrated exact-count guarantee.

## 5. Evaluation metrics you should know

The current five notebooks do not calculate a complete ground-truth evaluation. Know these metrics so you can explain how you would validate AeroTrack.

| Metric | Layer | High-level meaning |
|---|---|---|
| Precision | Detection | Of predicted person detections, what fraction are correct? |
| Recall | Detection | Of actual people, what fraction are detected? |
| AP / mAP | Detection | Precision-recall performance integrated/averaged across classes and/or IoU thresholds. |
| MOTA | MOT | Combines false positives, false negatives and identity switches relative to ground-truth detections. |
| IDF1 | MOT | Identity-level F1 based on correctly matched detections and identity assignments. |
| ID switches | MOT | Times a ground-truth object is assigned a different predicted identity. |
| Fragmentation | MOT | Number of times one ground-truth trajectory becomes interrupted in the predicted tracking output. |
| HOTA | MOT | Balances detection and association accuracy across localisation thresholds. |
| CMC / Rank-k | Re-ID | Whether the true identity appears within the top-k ranked gallery candidates. |
| mAP (Re-ID) | Re-ID | Average precision over identity retrieval queries. |
| Pairwise precision/recall | Tracklet matching | Quality of SAME/DIFFERENT decisions for candidate tracklet pairs. |
| Cluster purity | Global identity clustering | How consistently each predicted cluster contains a single ground-truth person. |
| Count MAE | Counting | Mean absolute difference between predicted and ground-truth unique-person counts. |

Do not report benchmark scores from papers as if they were AeroTrack results. They are evidence about the published methods, not measurements of this implementation.

## 6. A practical defense experiment

1. Select a short video interval with a manageable number of people.
2. Manually annotate a ground-truth ID for each person across selected frames, including at least a few return/reappearance events.
3. Run Part 1 with a frozen configuration.
4. Compare local tracker IDs to ground truth and record fragments/ID switches.
5. Run Part 7 and save candidate pairs, raw appearance scores, spatial bonuses, fused scores and margins.
6. Label candidate pairs as SAME or DIFFERENT using video context, ideally by two reviewers for a subset.
7. Measure pairwise precision/recall and false merges/false splits at each proposed threshold.
8. Run Part 9 with the chosen thresholds and compare cluster purity/fragmentation before and after consolidation.
9. Review results in Part 10 and record every manual correction.
10. Compare the final Global ID count with ground-truth distinct person count. Report uncertainty and all excluded/low-quality tracklets.

Freeze parameters before the final test split. Do not repeatedly tune the threshold on the same test examples and then report those examples as independent validation.

## 7. Claims to avoid

Avoid saying:

- “A 0.85 similarity means 85% confidence.”
- “Every Global ID is one verified person.”
- “The system tracks a person forever.”
- “The one-second visibility event means the person exited the area.”
- “SIFT identifies the person.”
- “BoT-SORT ReID is active.” (It is disabled in the current Part 1 YAML.)
- “Part 9 is pure complete-link clustering.” (The code implements average-link with a minimum pair floor.)
- “The count is accurate because it is lower.”

A strong defense explains the mechanism, the assumptions, the evidence, the limitations and the experiment needed to validate each claim.

## 8. Questions you can ask yourself before the defense

- Can I explain the difference between detection, tracking, Re-ID and identity clustering without mixing their outputs?
- Can I point to the code that disables BoT-SORT's built-in ReID?
- Can I explain why Part 7 requires non-overlapping intervals?
- Can I calculate a crop's quality score from confidence and box area?
- Can I explain why cosine similarity is not a probability?
- Can I explain the direct, chain and average-link merge passes?
- Can I explain exactly what the 1-second grace window changes?
- Can I find the canonical ID and its alias in SQLite exports?
- Can I show that every claimed merge is auditable?
- Can I state the support files and model weights needed to reproduce the run?
