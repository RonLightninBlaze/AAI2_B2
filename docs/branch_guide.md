# Branch guide

This repository contains several independent result lines. Use `main` for the
accepted primary analysis; use the other result branches only when the
corresponding comparison or exploratory analysis is needed.

## Result branches to retain

| Branch | Purpose | Status |
| --- | --- | --- |
| `main` | Primary `ConnectivityCNN_v1` age-shift analysis and accepted production Task 6 results. | Canonical project line. |
| `experiment/brainnetcnn-task5` | BrainNetCNN age-shift experiment and its Task 6 comparison results. | Keep as the model-comparison result line. |
| `pair-b-task-6-nyu-site-shift` | BrainNetCNN workflow and exploratory NYU held-out-site analysis. | Keep while this extension is being documented; the NYU split is not an untouched confirmatory site test. |

The BrainNetCNN age-shift results are a separate comparison line, not a
replacement for `main`. The NYU branch builds on the Task 6 integration and
BrainNetCNN workflow, and its result should retain the exploratory qualification
in `docs/site_shift_nyu_v1.md`.

## Historical and review branches

| Branch | Relationship | Suggested handling |
| --- | --- | --- |
| `pair-b-task-6` | Earlier Task 6 integration point; its tip is an ancestor of `pair-b-task-6-nyu-site-shift`. | No longer needed for new work once the NYU branch is retained. It can be archived or its branch pointer removed after the team confirms that history is sufficient. |
| `origin/pair-a-task4-release` | Its changes are included in `main` through the reviewed merge (PR #1). | Keep the PR/merge record. The remote branch can be retired after the handoff is complete. |
| `archive/legacy-pair-b-task6` | Preserved history from the older `pair-b-task6` line, including its distinct real-data multi-seed run; it is not an ancestor of the current NYU branch. | Keep as an archive. Use the three result branches above for active work. |

## Suggested steady state

Keep the three result branches above available and retain the legacy run under
its archive name. Retire completed task branches after their reviewed changes
are present in the relevant result history. Branch names are part of the
provenance for the separate experiments, so do not merge the age-shift and NYU
results into one undifferentiated result directory.

This guide describes the branch refs visible in the working copy when it was
reviewed. The old `pair-b-task6` name is retained as an archival ref so its
unique run history remains available without appearing as an active task branch.
