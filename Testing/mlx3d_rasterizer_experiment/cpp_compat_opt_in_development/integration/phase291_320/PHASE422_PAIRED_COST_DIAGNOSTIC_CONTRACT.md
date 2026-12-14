# Phase 422 · Retained Kitchen timing diagnostic

The Phase 421 ordinary state missed the 0.98 median cost gate. The Room arm specified conditionally in the Phase 420–422 contract stays blocked. No worker launch, shader substitution, timing rerun, gate change or promotion is authorized by this analysis. This is a post hoc diagnostic whose calculations are specified before inspecting stratified results.

Authenticate the original Phase 401 and 421 Kitchen supervisors, source manifests, workers, admission and both exact states. Require the same camera, state outputs and checkpoint identities. Phase 401 compared subgroup liveness with the original reduction under the compact loss. Phase 421 compared two subtotal banks with subgroup liveness under the fixed forward filter. Treat ratios independently within each experiment. Neither a historical timing difference nor a product of ratios estimates a matched current speedup.

For each phase and each state exclude the two prescribed warm pairs. Keep all 12 measured pairs in their original order, with candidate elapsed nanoseconds divided by baseline elapsed nanoseconds. Recompute the median and original decision. Report the medians of the six baseline-first pairs and the six candidate-first pairs. Count individual ratios at or below 0.98. Omit each of the twelve pairs in turn, report all twelve medians of the remaining eleven ratios and their range. These omissions describe sensitivity and never alter the observed decision. No interpolation, outlier removal, pooling or uncertainty claim. Keep all raw timing and receipts private.

Use the Phase 420 four exported variables and pinned interpreter from Phases/active. Run only after independent source review and freeze.

~~~sh
umask 077
python -B "$d/analyze_phase422_paired_cost.py" --out "$p/phase422-paired-cost-$(date -u +%Y%m%d-%H%M%S).json"
~~~
