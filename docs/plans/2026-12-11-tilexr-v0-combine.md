# TileXR V0 Combine adaptation

Approved scope: port PR43 V0 payload coalescing, compact return layout and arrival-driven reduction to PR5. Preserve the existing TileXR link setup, registered-memory ownership, destination-to-QP mapping and single SQ owner. Only the final unpublished payload WRITE requests SO + completion. Do not add NOPs or control WRITEs.

## Implementation

1. Make the shared CQ parser support sparse completion frontiers; add a register-resident nonblocking drain. Keep Dispatch and Combine cursors coherent.
2. Allocate two return banks through the existing workspace sizing path. Publish compact return rows in metadata for actual source BS128–512. Initialize arrival markers before publishing corresponding route records.
3. Store TileXR dispatched rows in source order within each expert, retaining URMA input transport. Send consecutive rows in groups of at most four through the existing destination owner, respecting source/expert/block boundaries.
4. Use the active bank and source-side metadata to locate returned rows. Probe arrival markers, pipeline existing reduction and overlap final CQ retirement. Preserve complete peer retirement before workspace reuse.
5. Adapt seven-mode preparation and MTE completion checks to the new banks and return layout. Keep validation based on final output.

## Verification

- Production queue adapters with TileXR CPU stubs: sparse CQEs, shared queues, nonzero cursors, rollover and final-WRITE flags.
- Pure layout/return tests: BS boundaries, skew/empty sources, partial packets, contiguous source/return intervals and complete nonduplicated coverage.
- Existing Python CPU regression suite, C++ communication tests, Python syntax checks and diff checks.
- Attempt matching Host/device compilation when available. CPU stubs do not prove device ordering or numerical correctness. EP16/64 final-output checks, repeated calls, mixed BS and no-timer performance comparisons require NPU validation.

Queue and metadata/layout changes have disjoint ownership; the main agent integrates the fused kernel and replay preparation. No build, NPU or performance result may be inferred from static checks.

## Outcome

Implemented with ordinary unsignaled doorbells and final real-payload checkpoints, retaining destination owners and current links. Source-major dispatch landing and compact per-source return rows supply four-row payloads. Final CQ drain overlaps arrival-based reduction. Independent review found and verified corrections for the all-metadata readiness gate and the post-clear AIC join before epoch publication. Detailed evidence and remaining device checks are recorded in `docs/pr3/pr5-v0-combine.md`.
