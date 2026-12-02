# Keep, cut, publish: a recommendation

Judgement calls, not facts. Nothing here has been done: no commit, push, history rewrite, visibility change or post.

## Keep

- **The main project** (`src/t20skill`, `tests`, `docs`, `results/v2`, the plans). It is now a coherent, tested analysis whose main findings are mostly honest nulls and corrections, which is what a research reader wants to see.
- **`results/` (without `v2`) and `docs/audit/before`**, labelled as superseded. They are the "before" in the before/after table; deleting them removes the evidence of what changed.
- **`docs/audit`** (audit, plans, ideas, before/after, defend-it): it is the record of judgement. A reader who sees that an earlier headline was overturned, and how, will trust the rest more.

## Cut or move

- **`planned-expansion/auction-valuation`: take it out of the public repository.** *Done on 2 December 2026: moved unchanged to a separate private folder; its manifest still verifies.* Reasons: (1) every primary test failed, so it adds little that the README does not already say; (2) it holds player-level price rows, derived from files whose licence for one source (the Kaggle files) was never confirmed; (3) it doubles the repository (about 115 files, 3,000 lines) and shares configuration with the main project; (4) its folder name ("planned-expansion") contradicts its "archived, not maintained" banner. Keep it as a separate private repository, or as an archive release, with `FROZEN_2027.md` and its manifest untouched. The main README already summarises it in one paragraph.
- **Superseded tests and dead code in the archive** need no action if it moves out.

## Publish

1. **Before the repository goes public**
   - Three of four commits carry your personal email as author. A history rewrite (or starting a fresh history from the current tree) is the only fix, and it is your decision. Set a noreply address as the repository's `user.email` first so that later commits are clean. I did not rewrite anything.
   - Confirm CI on Linux (the checks passed locally on macOS only; `main` has no workflow or licence).
   - Fill in the README line "What I checked myself". It is blank on purpose: only you know.
   - Re-read `docs/audit/DEFEND_IT.md` and do the exercises you intend to be questioned on.
2. **The plan hash.** Publishing only `docs/audit/PLAN_MANIFEST.txt`'s combined hash with a third-party timestamp (for example a registry such as OSF; I have not checked their terms) gives the exploratory results a dated prospective sequel. It costs one post and commits you to running the plans once on the 2027 data and reporting every variant.
3. **The 2027 auction hash (time-sensitive: the auction is reported for 16 December).** Publishing the combined hash commits you to what `FROZEN_2027.md` says: run the test once, after the 2027 season; make only the listed edits, each in its own commit; report the result whatever it is, beside every earlier variant; report any deviation with the first output kept; keep the frozen files available unchanged. It needs the 2027 sold-player file from a source whose licence you have not confirmed, and the archived pipeline still has the data issues this audit found (missing chase targets, shortened matches, a wicket value of zero), which cannot be fixed without declaring a deviation. The expected result is a null, and one auction is weak evidence either way. My view: post the hash if you will do the run; skip it if not, because an unfulfilled public commitment is worse than none.
4. **Order of commits (suggested, when you choose to commit):** (a) the audit and plans; (b) the ingest, context and statistics fixes with their tests; (c) the new modules; (d) results and documents; (e) the archive move.

## What not to claim publicly

That the hypotheses were pre-registered (they were hashed by you, with no outside record); that any forecast reaches a fraction of the ceiling; that wickets are or are not forecastable; that the rating predicts winning. Say "exploratory" and let the prospective tests speak.
