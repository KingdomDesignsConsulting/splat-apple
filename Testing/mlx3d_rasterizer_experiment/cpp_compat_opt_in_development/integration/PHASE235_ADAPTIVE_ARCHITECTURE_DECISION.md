# Phase 235 adaptive architecture decision

The earlier 2.18× elapsed Fern regression did not reproduce in either 120-step replay. The 600-step historical result remains part of the evidence.

Fern peaked at 23.238 dB at the matched endpoint. Bonsai peaked at 12.807 dB at the matched endpoint.

Prioritize three independently testable questions. First, qualify bounded repeated population edits and compare held-out convergence against the identical fixed start. Second, qualify checkpoint capacity above 8,192 rows with exact state restoration and an independent numerical next step. Third, retain the profiler and Fern counterbalanced replay as gates before adopting any further kernel or default changes.

The growth and recovery priorities follow the previous positive one-edit pilot and the verified Phase 230 checkpoint limit. Carry forward the frozen tile and loss implementations in the growth candidate to keep same-start comparisons interpretable. New appearance expressivity and native pipeline replacement require separate evidence and remain unselected.
