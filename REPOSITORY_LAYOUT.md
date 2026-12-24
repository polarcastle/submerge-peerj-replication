# Repository layout (2026-12-24 sync)

This repository maps the current research-workspace delivery contents onto the repository root so that package tests and offline reproduction scripts run directly from the root.

## Current manuscript (independent review PASS)

- `SubMerge_PeerJ_Aligned_Classroom_MultiTopic_Final.docx`
- `SubMerge_PeerJ_Aligned_Classroom_MultiTopic_Final.pdf`

Title: *SubMerge: Alignment-Aware Low-Rank KV Compression and Cross-Request Sharing in Controlled PD Serving* (26 pages, 8 tables, 8 figures). A fresh, non-resumed independent review agent gave technical **PASS (6/10, 0 gate blocker, 0 major, 3 moderate, 2 minor)**, bound only to DOCX/PDF SHA-256 `c0711cb8f375cc2d76c9d649a9f22e0bceef2e146dfd934d7036a14d06dd1b25` / `b1b513c5544c5b6ca021ad3dcb732727344c7ebaccf81fab4558af171a8b15e7` and source `manuscript/multitopic.md` SHA-256 `503c65a5d4567d190defbd83b381ba2a34a6a52fd7fd100309621c4d79474c36`. This is a technical review of a controlled mechanism prototype, not journal acceptance.

Key boundaries preserved in the manuscript and package:
- The six-topic study is a controlled mechanism and negative-result study, not a validated quality-preserving admission policy (B-tree remains at 7/8 native token agreement in every arm; pair-pass counts are 4/6, 4/6 and 5/6).
- The allocator increment over fixed-rate sharing is inconclusive (interval crossing zero); its budget is an offline captured-state plan, not an online hard cap.
- No comparative advantage over non-prefix KV sharing systems is claimed (no matched third-party baseline).
- Author names/affiliations/ORCID/CRediT, declarations, public archival DOI, and teacher plus second-reviewer review of ClassroomQA remain author-side items. No new release, tag or DOI is created by this sync.

## Directories and archives

- Repository root (except the items below): the current replication package (contents of `SubMerge_PD_replication/`). Run offline verification and CPU tests per `README.md`. `manifest.sha256` covers 1,197 package files and passes via `sha256sum -c manifest.sha256`.
- `archive/predecessor_drafts_20261224/`: two previously reviewed predecessor baselines (`SubMerge_PeerJ_Aligned_Classroom_Final` and `SubMerge_PeerJ_PD_Classroom`), byte-identical to the workspace `dist/` copies.
- `archive/r6_20261221/`: complete self-contained r6 PeerJ package and r6 manuscripts/SI/reviews/responses from the previous `main` commit (`8a76129`). To verify the archived package checksums inside that directory run `(cd archive/r6_20261221 && sha256sum -c manifest.sha256)`. Archived `.github/` is inert because GitHub Actions reads only root `.github/workflows/`.
- `code/`: legacy v1.0.x directory preserved unchanged from earlier repository history. Older release tags `v1.0.0`–`v1.0.2` are unchanged.
