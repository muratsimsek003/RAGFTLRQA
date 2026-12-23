# Text preprocessing and weight selection for hybrid retrieval in Turkish extractive question answering

Code and results for the study *Text Preprocessing Before Weight Tuning in Hybrid Retrieval for Turkish Extractive Question Answering* by Murat Şimşek ([ORCID 0000-0002-8648-3693](https://orcid.org/0000-0002-8648-3693)), Department of Artificial Intelligence Engineering, OSTIM Technical University, Ankara, Türkiye.

## What the study asks

A search service that passes one passage to an answer extractor needs the right passage in first place. The study mixes normalized BM25 and multilingual E5 scores,

```
S(q, d) = α · BM25(q, d) + (1 − α) · E5(q, d),
```

selects the BM25 weight α on validation questions with passage identifiers only, and compares it with equal weighting (α = 0.5) on unseen documents. Three Turkish BERT readers extract the answers. The study then asks whether the gain of the tuned weight remains when the BM25 text is prepared better.

## Main results

Data: TQuAD, 8361 questions on 2058 passages. Test set: 1662 questions from 109 document groups. F1 values are means over three reader seeds. Gains are measured against the first row, with 95% bootstrap intervals over document groups.

| System | Recall@1 (%) | Token F1 (%) | F1 gain (95% CI) |
|---|---|---|---|
| Equal weighting, BM25 text split on whitespace | 53.49 | 46.72 | |
| Tuned weight (α = 0.25), same text | 55.54 | 48.24 | +1.52 (0.27 to 2.87) |
| Equal weighting, words truncated to five characters | 58.48 | 51.12 | +4.40 (2.60 to 6.09) |
| Truncated text, reader compares three passages | | 54.17 | +7.45 (5.67 to 9.21) |
| Truncated text, 20 passages reranked by a cross-encoder | 68.59 | 59.86 | +13.14 (10.46 to 15.70) |

- **The gain of the tuned weight depended on the text.** With truncated text the same rule returned equal weighting. The advantage of the weight 0.25 over 0.5 was 3.79 Recall@1 points larger with the whitespace split than with truncation (1.79 to 5.85).
- **Tuning can do harm with few labels.** With truncated text and 40 to 150 labeled questions, the selected weight lowered Recall@1 in about half of the draws.
- **Reranking removed the effect of the text.** After reranking, the two BM25 inputs ended within 0.1 F1 points of each other.

Three expectations were written to `results/analysis_plan.json` before any mixture or answer on these partitions was computed. All three held.

## Repository contents

```
README.md, LICENSE, CITATION.cff, requirements.txt
notebooks/tquad_experiment.ipynb         the whole experiment (GPU)
scripts/additional_statistics.py         further statistics of the paper, from results/ (CPU, seconds)
scripts/draw_figures.py                  Figures 2 to 5, from results/ (CPU, seconds)
scripts/bm25_inputs_and_languages.py     BM25 alone, Table 5 and Table A3 (CPU, under a minute)
results/                                 all result files, listed below
```

**Files of earlier work.** `combined_data.json` and the notebooks in the root folder belong to earlier analyses. The study described here does not use them. `combined_data.json` joins the TQuAD training file with other question records, some of unrecorded origin. It served only to mark the test questions that had been part of the earlier analysis (`results/test_questions_in_earlier_collection.csv`).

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

## How to run

**Check the reported statistics (no model, no download)**

```bash
pip install -r requirements.txt
python scripts/additional_statistics.py
python scripts/draw_figures.py figures
```

**BM25 results (CPU, downloads TQuAD and XQuAD)**

```bash
python scripts/bm25_inputs_and_languages.py data
```

**Whole experiment (GPU)**

Open `notebooks/tquad_experiment.ipynb` in Google Colab, choose a GPU runtime and select *Run all*. Results, embeddings and trained readers are written to `MyDrive/turkish_hybrid_retrieval_tquad`. The reported run used an NVIDIA A100 GPU, Python 3.13.18, PyTorch 2.14.1, Transformers 4.57.6 and Sentence Transformers 5.7.0. On other hardware the retrained readers can differ slightly.

## Models

| Role | Model | Revision |
|---|---|---|
| Dense encoder | [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) | `d12875059715` |
| Second dense encoder | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | `5617a9f61b02` |
| Dense baseline | [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | `e8f8c211226b` |
| Reranker | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `953dc6f6f85a` |
| Reader | [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased), fine-tuned with seeds 13, 42 and 123 | `b6e1de16c983` |

Reader settings: 384 tokens, stride 128, batch size 8, learning rate 3e-5, weight decay 0.01, two epochs, checkpoint with the lowest validation loss. BM25 settings: `rank-bm25` 0.2.2 with k1 = 1.5, b = 0.75, epsilon = 0.25.

## Result files

| File in `results/` | Content |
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
| `additional_statistics.csv` | output of `additional_statistics.py`: interaction tests, direct comparisons, sensitivity checks |
| `xquad_languages_bm25.csv` | BM25 with and without punctuation in ten languages |
| `test_per_question.csv.gz` | rank, first passage, exact match and F1 of every test question under every system |
| `test_question_profile.csv.gz`, `xquad_per_question.csv.gz` | question types and overlap, XQuAD-TR results by question |
| `test_questions_in_earlier_collection.csv` | whether a test question or its passage was part of the earlier analysis |
| `predictions.csv.gz` | answers of the three readers, with the reference answer |
| `rank_cubes.npz` | rank of the annotated passage for each weight, BM25 input and encoder |
| `summary.json` | versions, model revisions, training logs and all tables in one file |

Names used in these files: `whitespace`, `punct`, `turkish`, `prefix5` and `snowball` are the five BM25 inputs. `raw` marks systems with the whitespace split, `clean` systems with the five-character prefix. `d_raw` and `d_clean` are differences from equal weighting with that input. Question identifiers such as `train-00042` give the file of TQuAD and the position of the record in it, counted from zero.

## Evaluation

- **Recall@k:** share of questions whose annotated passage is among the first k results. A passage is identified by the SHA-256 digest of its exact text.
- **Exact match and token F1:** computed after casefolding and whitespace normalization, with punctuation kept, against the first reference answer.
- **Intervals:** percentile bootstrap over document groups. All questions and reader seeds of a group are resampled together.

## License

- **Code** (notebook and scripts): MIT, see `LICENSE`.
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
