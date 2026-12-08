# Phases 285–286 — Architecture review and candidate selection

Use the Phase 260 practical trainer at `4012b42e9bd541912d6ee9121d61cfae355e563e` with SH0, the frozen Phase 230 objective, and the existing bounded dynamic population policy. The complete baseline source and evidence checkout is `a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11`. The added experiment files keep both identities distinct. The campaign does not change the selected runtime modules.

| Component | Decision | Evidence |
| --- | --- | --- |
| Cached targets with dynamic population edits | Research only | Correctness and recovery passed. Real Bonsai development quality declined and optimized runs selected different parents. |
| Bonsai edit cadence | Retain the original policy | Two tested alternatives traded intermediate quality against endpoint quality across seeds. |
| SH1 adapter and checkpoint | Separate experimental path | Independent math, gradient and bounded recovery contracts passed. The pilot quality gains were small and did not extend to all metrics. |
| 50,000-point recovery | Extend the measured synthetic envelope for SH0 | Two 160-step 512×512 trials and four exact stored-state recoveries. |
| Native changes, mixed precision, GPU-resident edits, and progressive SH | Deferred | No demonstrated end-to-end benefit for a proposed runtime change in this campaign. |

Phase 287 evaluates the selection against SH1, with the Phase 262 fixed-population and Phase 257 dynamic comparisons retained as differently scoped context. Phase 288 verifies repeated resumed training at longer duration. Phase 289 verifies the installed private SH0 trainer. Phase 200 and Phase 230 are separately qualified fixed-population references. No new matched replay across those runtime identities is claimed.
