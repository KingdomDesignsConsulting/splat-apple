# Phase 155 integration and release decision

**PASS for the exact experimental M4 source checkout.** The original M4 forward-rendering release remains CONDITIONALLY READY. The opt-in candidate is available for review; no general release, production default, other hardware, gradient-based training, or concurrent shared renderer support is established.

Experimental runtime SHA-256: 313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd. Host adapter SHA-256: 2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e. Protected Fast SHA-256: 56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710. Qualified legacy release head: 006330276a6e6737cea22f7bdd2ce5e21c2286e8. It retains pinned wheel, legacy real Python/CPP and installation qualification. New source is exercised with fresh contracts and transition workers, and the independent loader lifecycle was rerun. The clean installation and legacy isolation claims use retained source-matched evidence. The final audit checks actual script digests, dependency inventory, worker report/log hashes and admission timestamps.

Worker counts: 9 integration + 18 profiling; peak admitted GPU 30%, min free memory 51%. Exposing the candidate through the ordinary release API requires a separate release decision. Existing defaults are preserved and PR #1 stays draft and unmerged.

[Qualification evidence](qualification_evidence/phase147_155/).
