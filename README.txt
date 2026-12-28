Lexical Preprocessing and Fusion Weights in Hybrid Retrieval for Question Answering across Ten Languages
Multilingual XQuAD supplement

Complete verification
From this directory run python verify_all.py with Python 3.11 or later, NumPy and pandas. This single entry point runs the four checks below and compares the regenerated files against the supplied results. It writes the verified absolute scores, Table 12, XQuAD-TR ceiling calculations and SQuAD overlap counts to verified_outputs. No model inference is needed. The overlap check downloads any missing reference data. For offline use, specify --cache PATH to a directory containing train-v1.1.json, dev-v1.1.json, train-v2.0.json, dev-v2.0.json and xquad.en.json.

Quick verification without a GPU or network
Run the commands from the directory containing this README. With Python 3.11 or later, NumPy and pandas installed, run
    python check_results.py
Use a normal Python process with assertions enabled. The script rebuilds all 390 configuration scores and 1170 contrasts from the first-ranked passage indices and unrounded answer scores. It checks the reported confidence limits, sign-flip probabilities and Holm adjustments. It then prints the post hoc sensitivity and BM25-only table. It does not rerun the encoders or readers.

Results
* analysis_plan.json is the local plan saved by the original notebook. The Turkish results and a preliminary ten-language BM25 comparison were known. The file is not a public preregistration.
* summary.json contains model names, revisions reported at runtime, software versions, the plan, and counts. Reported model revisions are metadata from the model hub. They were not enforced during inference.
* all_weights.csv contains scores on a 0 to 100 scale. The BM25 weight ranges from 0 (dense only) to 1 (BM25 only). The endpoints repeat across inputs or encoders by design.
* contrasts.csv contains estimates and percentile limits in points. Advantage is the score at 0.25 minus the score at 0.50. Interaction is the whitespace advantage minus the alternative advantage. Text at equal weight compares the alternative with whitespace at 0.50. The primary row is F1, XLM-R, E5, Mean of ten, punct, interaction. The languages column is authoritative. For snowball, the labels Mean of ten and Mean without Turkish denote nine and eight available versions because Vietnamese has no stemmer here. The two-sided article sign-flip p values use a plus-one correction. Holm adjustment is within each family of language interactions.
* per_question.csv.gz contains 1190 aligned rows. The id field is the XQuAD question ID. The article and gold fields are zero-based. Each additional column is named language|input|encoder|weight#measure. The first field after # identifies a passage when it is named first. Other columns contain reader F1 fractions rounded to five decimals. Passage indices refer to the common ordering by digest of the corresponding English passage.
* pair_scores.csv.gz contains 36,976 reader and question-passage combinations. Question is the zero-based row in per_question. EM and F1 are fractions using punctuation removal. F1_keep_punct is a post hoc alternative with whitespace splitting and casefolding. Predictions were rescored against the first reference. Source texts and extracted spans are omitted from this supplement.
* annotated_passage_supplied.csv reports reader F1 with the annotated passage. dense_lead_and_advantage.csv and its figure describe component differences. The best weight by Recall@1 is descriptive and was never used to choose a system for testing.

Inference replication
Open replicate.ipynb in a fresh Colab GPU session. The notebook downloads XQuAD and models and includes compatibility checks for SentencePiece. Use a clean cache. It is a replication copy with an updated setup and a replication label on the generated plan. The original plan and runtime record are supplied separately. Revisions, devices, software changes or numerical ties may affect a rerun. The original study and the replication use 10,000 bootstrap samples and 10,000 shared sign patterns, with seeds 20261228 and 20261229.

To rescore new predictions, extract the replication output into its own working directory. Place the ten xquad.<code>.json files from the notebook cache in a subdirectory named xdata, beside answers and per_question.csv.gz. Run score_predictions.py from that directory. It verifies input digests and writes rebuilt_pair_scores.csv.gz. To check the new output, copy that file to pair_scores.csv.gz in the replication directory and run check_results.py there. The post hoc metric is calculated by the scoring script.

XQuAD source and original data terms
https://github.com/google-deepmind/xquad
Turkish experiments and accompanying materials
https://github.com/muratsimsek003/RAGFTLRQA

Additional verification for the revised manuscript

Run python make_tables.py to reproduce absolute_scores.tex (Table 12) and absolute_scores.csv. The CSV contains F1 for each encoder and reader plus Recall@1 for both encoders. For each condition the script checks the unrounded difference in differences against contrasts.csv. To regenerate Figure 6, run python draw_languages.py with Matplotlib installed.

Run python check_ceiling.py to reproduce ceiling_xquad_tr.csv from D1_xquad_all_weights.csv and extra_xquad_per_question.csv.gz, copied from the Turkish experiment repository. The net share is 100 times gained hits minus lost hits, divided by misses at equal weighting. The denominator is recomputed for each input and each draw. The last two columns are pointwise percentile limits for the difference in percentage points between the whitespace share and each input share. This check uses 10,000 paired resamples of 48 article groups, seed 20261228, in the Turkish experiment only. It is exploratory.

Run python check_overlap.py to regenerate split_overlap.csv. It downloads four SQuAD split files and English XQuAD into downloaded_splits. An existing local cache can be passed with --cache PATH. It counts distinct exact strings without normalization. Question text, identifier, title, full passage and passage/identifier pair are separate comparisons. The one training-set match on question wording was a question about average family size referring to two different cities. This check does not establish the complete training history of any model. No source passages or model weights are distributed.

Models and data
XLM-R checkpoint and reported evaluation sets
https://huggingface.co/deepset/xlm-roberta-base-squad2
mDeBERTa checkpoint
https://huggingface.co/timpal0l/mdeberta-v3-base-squad2
Multilingual E5 and BGE-M3 supervised training descriptions
https://arxiv.org/abs/2402.05672
https://aclanthology.org/2024.findings-acl.137/
SQuAD releases
https://rajpurkar.github.io/SQuAD-explorer/
