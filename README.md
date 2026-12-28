# Lexical Preprocessing and Fusion Weights in Hybrid Retrieval for Question Answering across Ten Languages

Code and results for the study of this title by Murat Şimşek ([ORCID 0000-0002-8648-3693](https://orcid.org/0000-0002-8648-3693)), Department of Artificial Intelligence Engineering, OSTIM Technical University, Ankara, Türkiye.

## What the study asks

A search service that passes one passage to an answer extractor needs the right passage in first place. The study mixes normalized BM25 and dense scores,

```
S(q, d) = α · BM25(q, d) + (1 − α) · E(q, d),
```

selects the BM25 weight α on validation questions with passage identifiers only, and compares it with equal weighting (α = 0.5) on unseen documents. Three Turkish BERT readers extract the answers. The main question is how the preparation of the BM25 text changes the gain from tuning the weight.

## Ten-language comparison

The Turkish validation study selects weights. The multilingual comparison evaluates two fixed BM25 weights on 1190 aligned XQuAD questions in ten languages. Each version uses its own 240 passages. All versions share 48 source articles, so the bootstrap draws an article for all languages together. The Turkish version reuses XQuAD-TR. Turkish-only results use a different reader, answer normalization and tie protocol.

### Main answer scores

Mean token F1 across the ten languages with multilingual E5 and XLM-R, in points.

| BM25 input | Weight 0.50 | Weight 0.25 | Difference |
|---|---:|---:|---:|
| Whitespace | 65.42 | 69.23 | +3.81 |
| Punctuation removed | 68.85 | 70.19 | +1.34 |

The difference between the two gains is 2.47 points (95% article bootstrap interval 1.95 to 3.03). It is 2.45 without Turkish. At equal weights, removing punctuation adds 3.43 points. Lowering the weight and removing punctuation together add 4.77. Figures use unrounded values for differences.

### Reproduce the multilingual tables

Run `python multilingual/verify_all.py` to check the 390 configurations and 1170 contrasts, reproduce the absolute scores and XQuAD-TR ceiling analysis, and compare the English source with the SQuAD splits. The script checks all four regenerated files before writing them to `multilingual/verified_outputs/`. It requires Python 3.11+, NumPy and pandas. For offline verification, use `--cache PATH` with the five data files listed in [the replication notes](multilingual/README.txt). Otherwise the overlap check downloads the missing data.

The [multilingual directory](multilingual/) contains the [replication notebook](multilingual/replicate.ipynb), [original local plan](multilingual/analysis_plan.json), [runtime information](multilingual/summary.json), [all 390 configurations](multilingual/all_weights.csv), [1170 contrasts](multilingual/contrasts.csv), and [question-level results](multilingual/per_question.csv.gz). The original plan was written after the Turkish analyses and the preliminary multilingual BM25 results were known. The additional ceiling and overlap checks are post hoc.

With Python 3.11 or later, NumPy, pandas and Matplotlib installed, run the following commands from the repository root. The first four require no model downloads and run on CPU.

```bash
python multilingual/check_results.py
python multilingual/make_tables.py
python multilingual/draw_languages.py
python multilingual/check_ceiling.py
```

- [Absolute scores](multilingual/absolute_scores.csv) and [Table 12 in LaTeX](multilingual/absolute_scores.tex) report both encoders and readers at the two weights. The CSV also includes retrieval scores. The LaTeX fragment uses the MDPI document class.
- [Figure 6](multilingual/fig_languages.pdf) uses paired differences and article bootstrap limits. The language p values use Holm adjustment.
- [XQuAD-TR ceiling check](multilingual/ceiling_xquad_tr.csv) divides the change in first-rank hits by the number of misses at 0.50. It uses the Turkish study files, not the multilingual reader results.
- [Exact overlap counts](multilingual/split_overlap.csv) compare English XQuAD with the official SQuAD 1.1 and 2.0 files. Running `python multilingual/check_overlap.py` downloads the original data. No exact English XQuAD passage or question identifier occurred in either SQuAD training file. One question string recurred with different context. The SQuAD 2.0 development file shares 817 question identifiers. This comparison does not audit pretraining.
- [Replication notes and model cards](multilingual/README.txt) explain how to rerun inference, score answers and interpret the files. Multilingual F1 uses punctuation removal in answer normalization. A separate sensitivity check retains punctuation.

## Turkish results

Data: TQuAD, 8361 questions on 2058 passages. Test set: 1662 questions from 109 document groups. F1 values are means over three reader seeds, intervals are 95% bootstrap intervals over document groups.

**Weight 0.25 minus weight 0.5, token F1 in points**

| BM25 text | E5 | BGE-M3 |
|---|---|---|
| Split on whitespace | +1.52 (0.27 to 2.87) | +3.61 (2.40 to 4.91) |
| Words truncated to five characters | −0.97 (−2.17 to 0.24) | −0.05 (−1.18 to 1.09) |
| **Interaction (first row minus second)** | **+2.50 (1.03 to 3.94)** | **+3.66 (2.36 to 4.97)** |

The interaction appeared again on XQuAD-TR: 3.91 points with E5 (2.84 to 5.11) and 3.67 with BGE-M3 (2.39 to 5.07).

**Gains over equal weighting on whitespace-split text (E5)**

| System | Recall@1 (%) | Token F1 (%) | F1 gain (95% CI) |
|---|---|---|---|
| Equal weighting, BM25 text split on whitespace | 53.49 | 46.72 | |
| Tuned weight (α = 0.25), same text | 55.54 | 48.24 | +1.52 (0.27 to 2.87) |
| Equal weighting, punctuation removed | 55.90 | 49.68 | +2.96 (1.32 to 4.52) |
| Equal weighting, words truncated to five characters | 58.48 | 51.12 | +4.40 (2.60 to 6.09) |
| Truncated text, reader compares three passages | | 54.17 | +7.45 (5.67 to 9.21) |
| Truncated text, 20 passages reranked by a cross-encoder | 68.59 | 59.86 | +13.14 (10.46 to 15.70) |

- **The selection adds uncertainty.** When the weight is selected again in every bootstrap replicate, the F1 interval of the tuned weight on whitespace-split text includes zero (−0.49 to 2.86).
- **Tuning can do harm with few labels.** With truncated text and 40 to 150 labeled questions, the selected weight lowered Recall@1 in about half of the draws.
- **Reranking left little of the effect of the text.** After reranking 20 passages, truncation was still 0.69 F1 points better than the whitespace split with equal weights (0.27 to 1.17), and 0.15 points with the weight 0.25 (−0.12 to 0.42).

## Status of the analyses

Three expectations were written to `analysis_plan.json` before any mixture or answer on these partitions was computed. The first two held. The third held by construction, because the rule returned equal weighting for the truncated text. The F1 interaction, the intervals with repeated selection, the reranking design, the fixed weights on XQuAD-TR and the diagnostics were added after the first results were known. Their questions are in `extra_analysis_plan.json`. The expectations came from preliminary experiments with a larger question set that included 1468 of the 1662 test questions.

## Repository contents

The files below are the Turkish workflow. The multilingual replication is in a separate directory.

```
README.md, LICENSE, CITATION.cff, requirements.txt
tquad_experiment.ipynb           the experiment (GPU)
tquad_added_analyses.ipynb       the added analyses, run after the first notebook (GPU)
additional_statistics.py         further statistics of the paper, from the result files (CPU, seconds)
draw_figures.py                  Figures 2 to 5, from the result files (CPU, seconds)
bm25_inputs_and_languages.py     BM25 alone, Table 6 and preliminary multilingual estimates
*.csv, *.csv.gz, *.npz, *.json   result files, listed below
```
## Data

The experiment uses [TQuAD](https://github.com/TQuad/turkish-nlp-qa-dataset), a Turkish reading comprehension dataset on Turkish and Islamic science history. The notebook downloads both files and checks their SHA-256 digests. The texts are not redistributed here.

1. The training file (8308 records) and the development file (892 records) are joined, because 74 of the 255 development passages occur unchanged in the training file.
2. The first record of each combination of passage, question and answer is kept. This removes 839 duplicates.
3. Articles with the same title, a shared passage or a near-duplicate passage form one document group.
4. Each group is assigned to a partition by a hash of its first title. The code alone reproduces the partitions.

| Partition | Questions | Document groups | Passages |
|---|---|---|---|
| Training | 4678 | 271 | 1119 |
| Validation | 2021 | 96 | 467 |
| Test | 1662 | 109 | 472 |

[XQuAD](https://github.com/google-deepmind/xquad) is used as an external collection and is downloaded from its own repository.

## Running the Turkish experiments

**Check the reported statistics (no model, no download)**

```bash
pip install -r requirements.txt
python additional_statistics.py
python draw_figures.py figures
```

**BM25 results (CPU, downloads TQuAD and XQuAD)**

```bash
python bm25_inputs_and_languages.py data
```

**Experiment and added analyses (GPU)**

1. Open `tquad_experiment.ipynb` in Google Colab, choose a GPU runtime and select *Run all*. Results, embeddings and trained readers are written to `MyDrive/turkish_hybrid_retrieval_tquad`.
2. Then run `tquad_added_analyses.ipynb` with the same account. It reuses the saved readers and embeddings and stops if the ranks differ from the first run.

The reported runs used an NVIDIA A100 GPU, Python 3.13.18, PyTorch 2.14.1, Transformers 4.57.6 and Sentence Transformers 5.7.0. On other hardware the retrained readers can differ slightly.

## Turkish experiment models

| Role | Model | Revision |
|---|---|---|
| Dense encoder | [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) | `d12875059715` |
| Second dense encoder | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | `5617a9f61b02` |
| Dense baseline | [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | `e8f8c211226b` |
| Reranker | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `953dc6f6f85a` |
| Reader | [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased), fine-tuned with seeds 13, 42 and 123 | `b6e1de16c983` |

Reader settings: 384 tokens, stride 128, batch size 8, learning rate 3e-5, weight decay 0.01, two epochs, checkpoint with the lowest validation loss. BM25 settings: `rank-bm25` 0.2.2 with k1 = 1.5, b = 0.75, epsilon = 0.25.

## Turkish result files

| File | Content |
|---|---|
| `analysis_plan.json` | the three expectations with the date of their record |
| `question_partitions.csv` | identifier, partition, document group, title, passage and question digests of all 8361 questions |
| `index_passages.csv.gz` | SHA-256 digests of the 2058 passages |
| `A_selection.csv` | validation and test hits of the five weights |
| `B_tokenizer_by_encoder.csv` | weight selection for five BM25 inputs and two dense encoders |
| `C_learning_curve.csv` | weight selection with 3 to 160 labeled document groups |
| `D_fusion_methods.csv` | ranking results of all fusion rules and the reranker |
| `E_reader.csv`, `E2_selection_by_f1.csv` | exact match and F1 of all systems, weight selection by validation F1 |
| `F_relevance_credit.csv` | near-duplicate and answer-string credit |
| `G_xquad_tr.csv` | transfer to XQuAD-TR |
| `H_question_profiles.csv` | results by question type and lexical overlap |
| `additional_statistics.csv` | output of `additional_statistics.py`: direct comparisons, sensitivity checks, interactions in Recall@1 and F1 |
| `xquad_languages_bm25.csv` | preliminary BM25-only estimates. Use the output of multilingual/check_results.py for Table A3 |
| `test_per_question.csv.gz` | rank, first passage, exact match and F1 of every test question under every system |
| `test_question_profile.csv.gz`, `xquad_per_question.csv.gz` | question types and overlap, XQuAD-TR results by question |
| `test_questions_in_earlier_collection.csv` | whether a test question or its passage was part of the preliminary experiments |
| `predictions.csv.gz` | answers of the three readers, with the reference answer |
| `rank_cubes.npz` | rank of the annotated passage for each weight, BM25 input and encoder |
| `summary.json` | versions, model revisions, training logs and all tables in one file |

Files of the added analyses:

| File | Content |
|---|---|
| `extra_analysis_plan.json` | the questions of the added analyses with the date of their record |
| `A1_f1_all_inputs_weights.csv` | Recall, exact match and F1 for five BM25 inputs, five weights and two dense encoders |
| `A2_advantage_interaction.csv` | weight 0.25 minus 0.5 for every input, and the interaction with the input |
| `A3_text_preparation.csv` | direct comparisons of the BM25 inputs at fixed weights |
| `B_selection_inclusive.csv` | intervals that repeat the weight selection |
| `C1_reranking_grid.csv`, `C2_reranking_contrasts.csv` | reranking with input and weight varied separately |
| `D1_xquad_all_weights.csv`, `D2_xquad_contrasts.csv` | XQuAD-TR with all fixed weights |
| `E1_diagnostics.csv`, `E1_diagnostics_per_question.csv.gz` | matched terms, zero scores, overlap of the lists and margins |
| `E2_zscore.csv` | mixtures of z-scores |
| `extra_test_per_question.csv.gz`, `extra_xquad_per_question.csv.gz` | results by question for the added analyses |
| `extra_summary.json` | versions, model revisions and response time of the reranker |

Names used in these files: `whitespace`, `punct`, `turkish`, `prefix5` and `snowball` are the five BM25 inputs. `raw` marks systems with the whitespace split, `clean` systems with the five-character prefix. `d_raw` and `d_clean` are differences from equal weighting with that input. Question identifiers such as `train-00042` give the file of TQuAD and the position of the record in it, counted from zero.

**Two runs of the reranker.** For the whitespace split with weight 0.25, `D_fusion_methods.csv` (first notebook) counts 1137 first-rank hits and `C1_reranking_grid.csv` (second notebook) 1138. The scores were computed at half precision, and for one test question (`train-02438`) two nearly identical passages changed places. Exact match and F1 are the same. The paper reports the second notebook.

## Turkish evaluation

- **Recall@k:** share of questions whose annotated passage is among the first k results. A passage is identified by the SHA-256 digest of its exact text.
- **Exact match and token F1:** computed after casefolding and whitespace normalization, with punctuation kept, against the first reference answer.
- **Intervals:** percentile bootstrap over document groups. All questions and reader seeds of a group are resampled together.

## License

- **Code** (notebooks and scripts): MIT, see `LICENSE`.
- **Result files:** CC BY 4.0. Question titles, reference answers and extracted answers come from TQuAD and stay under the terms of their source. The TQuAD repository states no license.
- **XQuAD:** CC BY-SA 4.0, not redistributed here.

## Sources

- TQuAD: https://github.com/TQuad/turkish-nlp-qa-dataset
- XQuAD: https://github.com/google-deepmind/xquad
  Artetxe, M.; Ruder, S.; Yogatama, D. On the Cross-lingual Transferability of Monolingual Representations. ACL 2020, 4623–4637. https://doi.org/10.18653/v1/2020.acl-main.421

## Citation

The manuscript is not published yet. Until then, please cite this repository with the entry in `CITATION.cff`.

## Contact

Murat Şimşek, murat.simsek@ostimteknik.edu.tr
