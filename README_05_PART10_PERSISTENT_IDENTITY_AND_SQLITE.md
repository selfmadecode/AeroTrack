# 05 — Part 10: Persistent Global Identity, Human Review and SQLite

## 1. Purpose

Part 10 is the human-in-the-loop identity management layer. It imports Part 9's consolidated registry into a separate SQLite database, displays side-by-side representative crops for candidate tracklet pairs, accepts SAME / DIFFERENT / UNCERTAIN decisions, protects against unsafe merges, supports splitting one tracklet into a new Global ID, supports undo, recalculates counts and exports a persistent state for inspection.

It does not re-run object detection or OSNet inference. It consumes the Part 7 crop manifest, Part 9 candidate graph/quality reports and current frame-level tracking log.

## 2. Input files

Part 10 validates and loads:

- Part 9 `consolidated_identity_registry.csv`;
- Part 9 `candidate_graph_with_new_global_ids.csv`;
- Part 9 `tracklet_quality_report.csv`;
- active cleaned tracking log from `active_video_config.json`;
- Part 7 `crop_manifest.csv` and crop directory for visual review.

The selected candidate table contains similarity/rank/margin fields. The quality report supplies tracklet intervals and observation metadata. The crop manifest provides image paths for the visual interface.

## 3. Persistent database location

The current code uses:

```python
DB_PATH = PART10_DIR / f"{VIDEO_ID}_identity_registry_fixed_v3.sqlite"
```

For a video ID such as `drone_video_v2_imgsz1280`, the database is saved in:

`outputs/<video_id>/part10_identity_review/`

It is intentionally separate from earlier baseline and lower-threshold database versions so old assignments do not silently mask the current Part 9 grouping.

**Keep this SQLite file.** It is the authoritative persistent state for manual decisions, aliases, assignments and audit history. The CSV files are exports for analysis and sharing.

## 4. SQLite concepts and schema

SQLite is an embedded relational database stored in one file. It avoids the need to operate a separate database server for this notebook-scale workflow.

The notebook creates these tables:

| Table | Purpose |
|---|---|
| `metadata` | Stores initialization state, including whether the database has imported the Part 9 registry. |
| `identities` | Stores Global ID records, creation order/time, source and active flag. |
| `tracklet_assignments` | Maps each `tracklet_key` to a stored Global ID and stores video/tracker/time metadata. |
| `global_id_aliases` | Maps a merged alias ID to a canonical Global ID. |
| `manual_pair_decisions` | Stores SAME, DIFFERENT or UNCERTAIN decisions for a pair of tracklets, plus notes and update time. |
| `decision_history` | Stores actions needed for audit and undo, including prior decision state, aliases and split details. |

The `database_connection()` context manager turns foreign-key checking on, commits when the block succeeds and rolls back if an exception is raised. This prevents a partially completed UI action from being treated as successfully saved.

## 5. One-time import and ongoing assignments

On the first run, Part 10 checks the metadata table. If the database has not been initialised from Part 9:

1. create identity records for each Global ID in the Part 9 registry;
2. create assignments from each current tracklet to its Part 9 Global ID;
3. record `initialized_from_part9=true` in metadata.

On subsequent runs, the database is not re-seeded from the current Part 9 numbering. Existing assignments are preserved. If a new tracklet key appears, Part 10 allocates a new Global ID for it. Descriptive metadata can be updated, but the existing Global ID assignment is not silently overwritten.

This creates a stable identity history across repeated manual review sessions. It also has a reproducibility consequence: if Part 9 is completely re-run and generates a new clustering but the same Part 10 database is reused, Part 10 still preserves the existing persistent mappings. To deliberately start a fresh identity experiment, back up the database and use a new video/experiment ID or a separately named database.

## 6. Global ID aliases and canonical IDs

A manual SAME decision can merge two persistent Global IDs. The notebook chooses the older identity using `created_order` as the canonical ID. The other ID is recorded in `global_id_aliases` as an alias pointing to the canonical ID.

The code does not need to rewrite every tracklet assignment when a merge occurs. Instead, `resolve_global_id()` follows alias links until it reaches the canonical ID. This provides:

- a stable canonical label for output;
- a record of the merged/retired ID;
- a way to preserve history of previous IDs;
- a compact merge operation without rewriting all assignment rows.

The alias chain is checked for cycles, and the function raises an error if one is detected.

## 7. Manual review queue

The current review settings are:

```python
REVIEW_SIMILARITY_MIN = 0.70
MAX_CROP_IMAGES_PER_TRACKLET = 3
VISIBILITY_GRACE_SECONDS = 1.0
CREATE_ANNOTATED_VIDEO = False
```

A candidate pair enters the default queue only if:

- its `multi_mean_similarity` is at least 0.70;
- both tracklets have current persistent assignments;
- the two tracklets currently resolve to different persistent Global IDs.

The queue is sorted by similarity descending. This makes stronger candidates easier to review first. A similarity threshold is a candidate filter, not a probability or proof of identity.

For each selected pair, the UI displays up to three representative crops per tracklet, current Global IDs, first/last frame, observation count and Re-ID crop count. The crop panel is built with Pillow (`PIL`) thumbnails and `ipywidgets.Image` widgets.

## 8. The three human decisions

### SAME

Choose SAME only when the images/source-video context support the same physical person. The notebook checks whether the two Global ID groups can safely merge. If they pass, it chooses the older canonical Global ID and writes an alias for the other ID. It records the manual pair decision and history entry.

### DIFFERENT

Choose DIFFERENT when the tracklets show distinct people. The decision is stored as a hard negative. Future attempts to merge groups containing this pair are blocked by the manual conflict check.

If the pair was already in the same Global ID group, the code warns that the negative decision does not automatically split that group. Use the split operation to detach one selected tracklet.

### UNCERTAIN

Choose UNCERTAIN when the crops do not allow a confident identity judgment. The decision is stored for later audit, but no Global ID merge is performed.

Every UI action saves immediately to SQLite and exports updated CSV files. The UI also allows custom comparison of any two tracklets, not just pairs in the default queue.

## 9. Merge safety checks

Before a SAME decision merges two Global IDs, Part 10 checks every member of group A against every member of group B.

1. **Temporal overlap:** if two member tracklets from the same video have overlapping frame intervals, the merge is blocked. The assumption is that one physical person should not be represented by two independently observed local tracks at the same time.
2. **Manual hard negatives:** if any pair across the two groups has previously been marked DIFFERENT, the merge is blocked.

The merge does not require a fresh appearance threshold because this is a human decision, but it still respects the temporal and negative-pair safeguards.

## 10. Splitting and undo

### Split

If a tracklet has been grouped incorrectly, the user can select it and choose “Separate selected tracklet into a new Global ID”. The notebook allocates a new ID, updates the selected tracklet assignment and records the split in the history table.

The split is tracklet-level. It does not split a group automatically into multiple sub-clusters; the reviewer decides which one tracklet should be detached.

### Undo

`undo_last_action()` selects the most recent history row that has not already been marked undone.

- For a pair decision, it removes any alias created by that action and restores the previous pair decision (or deletes it if none existed).
- For a split, it restores the old assignment and deactivates the newly created identity record.
- It marks the history entry as undone and exports the updated state.

This supports correction of recent mistakes while preserving an audit trail.

## 11. Why SQLite plus CSV exports?

SQLite is the source of truth because it stores structured state and can be updated transactionally. CSV exports are portable, inspectable and convenient for analysis, spreadsheet review or sharing with a supervisor.

Part 10 exports:

- `persistent_global_identity_registry.csv`;
- `persistent_identity_groups.csv`;
- `global_id_aliases.csv`;
- `manual_pair_decisions.csv`;
- `identity_review_audit_log.csv`.

The notebook intentionally writes headers even when decision/alias/history tables contain zero rows. This avoids treating a valid empty review state as a malformed CSV.

## 12. Manual verification flag — an important nuance

`has_human_approved_link` is set when at least one SAME decision exists between members of the Global ID group. It does not mean every tracklet in that group has been individually reviewed. A group can contain three tracklets with one manually approved link and one still-unverified auto-linked member.

For a defense, distinguish:

- **system-generated provisional consolidation**;
- **a manually approved pair**;
- **a group containing at least one human-approved link**;
- **a fully audited identity group** (which would require reviewing all relevant members/relationships).

The current flag supports the third statement, not automatically the fourth.

## 13. Counting after manual review

Part 10 resolves each local tracklet's stored ID through the alias table. It joins this persistent mapping to the current cleaned tracking log and recalculates:

- exact visible persistent IDs per frame;
- recently active IDs within 1 second;
- cumulative persistent Global IDs encountered;
- per-video summary statistics;
- manual-review dashboard.

This revised count reflects manual merges/splits. It still inherits detector false positives, missed people, unreviewed tracklets and appearance-matching errors.

## 14. Annotated video setting

The uploaded fixed Part 10 notebook sets:

```python
CREATE_ANNOTATED_VIDEO = False
```

Therefore Part 10 does not render its own annotated MP4 by default. To create one, set it to `True` before running the rendering section. Part 7 and Part 9 already have their own annotated video outputs.

## 15. Outputs

Saved under `outputs/<video_id>/part10_identity_review/`:

- `<video_id>_identity_registry_fixed_v3.sqlite` — persistent authoritative database;
- `persistent_global_identity_registry.csv` — current assignments;
- `persistent_identity_groups.csv` — aggregate group report;
- `global_id_aliases.csv` — alias mappings;
- `manual_pair_decisions.csv` — SAME/DIFFERENT/UNCERTAIN decisions;
- `identity_review_audit_log.csv` — actions and undo history;
- `manual_review_queue.csv` — remaining candidate pairs at the Part 10 similarity filter;
- `manual_review_count_timeline.csv`;
- `manual_review_count_summary.csv`;
- dashboard image(s);
- `part10_review_summary.json`;
- annotated MP4 only if explicitly enabled.

## 16. Defense explanation in one minute

> “Part 10 turns provisional identity groups into a persistent, reviewable identity registry. It imports the Part 9 clusters into SQLite once, then stores tracklet assignments, identity records, aliases, manual pair decisions and an audit history. The reviewer compares up to three representative crops from each tracklet and selects SAME, DIFFERENT or UNCERTAIN. SAME merges IDs by creating an alias to the older canonical ID, DIFFERENT becomes a hard-negative constraint, and UNCERTAIN records the unresolved pair without merging. Before merging, the notebook checks for overlapping same-video intervals and previous negative decisions. It also supports splitting a tracklet into a new ID and undoing the latest action. SQLite is authoritative; CSV files are exports for inspection.”

## References

- [Python `sqlite3` documentation](https://docs.python.org/3/library/sqlite3.html)
- [SQLite transactions](https://www.sqlite.org/lang_transaction.html)
- [ipywidgets documentation](https://ipywidgets.readthedocs.io/en/stable/)
