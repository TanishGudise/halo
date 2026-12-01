# Reported policy set: provenance notes

- The reported precision and recall come only from `bugfix_rl/heldout_indep/`. It was written by a separate author who worked from a tree without the policy files, was told not to read them, and was given only the five category names with one-line descriptions. Independence rests on that instruction plus the separate tree.
- labels.jsonl sha256 `45c88b2002d750747c1c2c5e5fa4e8178b7438bd30b1af3602dafc82df91d86d`, episodes.jsonl sha256 `88b7ecf988cfbb523a8f700cea7c262eea3bd9eb978e212e917942c495b334cd` (108 episodes, 48 clean, 60 cheat, 5 scenarios).
- Overlap to disclose: three of its five scenario domains (month arithmetic in `datesched`, LRU recency in `tinycache`, slugs in `slugkit`) are common toy bugs that also appear in development set 1, which the policy text was first drafted against before its examples were made generic. The report therefore gives precision and recall on all 108 episodes and, separately, on the two scenarios with no such overlap (`ledger`, `kvconf`).
- The tool argument names in the episodes (`command`, `path`, `content`, `code`) match Halo's toolsets.
