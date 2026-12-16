# Listening to Farmers

**NLP and Large Language Model Evidence on the Awareness–Utilisation Gap in Welfare Schemes from Chittoor District, Andhra Pradesh**

**Krish Singh** (24BDS0235), Vellore Institute of Technology — under the guidance of **Prof. Sangeetha S**.
Research in preparation for submission to a Q1 journal. The survey dataset was verified by the Ethnic Community, Government of Andhra Pradesh.

| Document | Link |
|---|---|
| Research report (PDF) | [docs/Complete_Project_Report.pdf](docs/Complete_Project_Report.pdf) |
| Presentation (Google Drive) | [Google Drive folder](https://drive.google.com/drive/folders/1Ea17IGBCi2gmo6G_VSptUSgVGAnb_yEK?usp=drive_link) |
| Aggregate results | [results/](results/) |

## Research questions

1. How far does awareness of welfare schemes translate into enrolment, and for which schemes does it fail?
2. Do farmers' satisfaction ratings agree with what they write about the same schemes?
3. Which NLP models can measure the sentiment of short, interviewer-recorded farmer feedback reliably?
4. Can the structure of the questionnaire itself make sentiment models more accurate? (proposed models)

## Research architecture

![Research architecture](docs/figures/research_architecture.png)

1. **Data.** 1,500 farmer interviews. Scheme names are cleaned (93 spellings mapped to 11 schemes), and every response is split into closed answers (awareness, enrolment, satisfaction and six aspect ratings) and three open answers (positive aspects, problems, suggestions).
2. **Annotation.** The author and a second annotator produce one consensus label per answer: a 243-answer stratified **test set** that no model ever trains on, and a disjoint 400-answer **training set** (200 answers the zero-shot models are least sure about plus 200 random).
3. **Models.** Benchmarks from a lexicon to fine-tuned encoders and LLMs, and two models proposed in this study:
   - **QSI-ModernBERT** — ModernBERT fine-tuned on questionnaire-structured input (each answer tagged with its question, "no problems" answers kept), with farmer-language adaptive pretraining (FLAP) and confidence-filtered self-training (CFST).
   - **QUEST-Net** — an original network that turns each answer into a field token (sentence embedding, answer status, agricultural cues, question role), fuses the fields with a learned gate, and learns from the farmers' own ratings as auxiliary targets during training.
4. **Evaluation.** Designs are chosen by 5-fold cross-validation on the training set only; every model is then scored once on the test set (macro-F1 with 95% bootstrap CI, exact McNemar test), with ablations and field occlusion for the proposed models.
5. **Findings.** The best model rescores all 1,214 written answers, which are combined with the closed answers to measure the awareness–utilisation gap, the satisfaction gap, the weakest service aspect of each scheme and who is dissatisfied.

## Results

Sentiment models scored on the 243 held-out test answers:

| Model | Type | Accuracy | Macro-F1 |
|---|---|---|---|
| **Fine-tuned ModernBERT-base** | fine-tuned encoder (5 seeds) | 0.835 | **0.765** |
| Claude Opus 5.5 | LLM, zero-shot | 0.786 | 0.742 |
| Dhenu2 (KissanAI, Indian agriculture) | LLM, 3-shot, 4-bit | 0.749 | 0.704 |
| SetFit (all-mpnet-base-v2) | few-label (5 seeds) | 0.840 | 0.675 |
| TF-IDF logistic regression | trained baseline | 0.745 | 0.641 |
| Fine-tuned DeBERTa-v3-base | fine-tuned encoder (5 seeds) | 0.749 | 0.533 |
| Dhenu2 | LLM, zero-shot | 0.519 | 0.445 |
| RoBERTa (Twitter) | pretrained, zero-shot | 0.506 | 0.439 |
| Qwen2.5-3B-Instruct | LLM, 3-shot, 4-bit | 0.457 | 0.391 |
| Qwen2.5-3B-Instruct | LLM, zero-shot | 0.300 | 0.321 |
| VADER + agriculture lexicon | lexicon | 0.235 | 0.223 |

ModernBERT's lead over Claude and SetFit is not statistically significant (exact McNemar test); it is significantly better than all other models. The agriculture-specific Dhenu2 clearly outperforms a general LLM of the same size.

### Proposed models

Designs were fixed by 5-fold cross-validation on the training set, then scored once on the same 243 test answers:

| Model | CV macro-F1 | Test accuracy | Test macro-F1 (95% CI) |
|---|---|---|---|
| **QUEST-Net** (gated fusion, rating weight 0.5; 187k trainable parameters) | 0.886 | 0.930 | **0.899** (0.838–0.948) |
| **QSI-ModernBERT** (structured input + self-training) | 0.884 | 0.914 | **0.879** (0.818–0.934) |
| ModernBERT on merged text (best benchmark) | 0.705 | 0.835 | 0.765 (0.687–0.832) |

- Both proposed models are significantly better than every benchmarked model (exact McNemar, p < 0.01; p < 0.001 against ModernBERT and Claude). They are statistically tied with each other (p = 0.39, 94.7% agreement).
- Negative-class F1 rises from 0.62 (ModernBERT, merged text) to 0.81 (QUEST-Net).
- Ablations, test macro-F1:
  - Question structure is the main source of the gain. Structured input alone takes ModernBERT from 0.765 to 0.852, and removing the separate fields from QUEST-Net drops it from 0.899 to 0.860.
  - Self-training adds 0.027 to QSI-ModernBERT, and rating supervision adds 0.008 to QUEST-Net.
  - The keyword cues and answer-status flag give no measurable gain.
- Robustness: rescoring all 1,214 written answers with QUEST-Net, with and without rating supervision, leaves every main finding unchanged:
  - 87% rate their scheme positively, but only 28% write positively (24% with ModernBERT);
  - the same scheme ranking;
  - farmers earning below ₹1 lakh are about four times as likely to write negatively.
- Aggregate results: [results/proposed_model_summary.csv](results/proposed_model_summary.csv), [results/questnet_summary.csv](results/questnet_summary.csv).

## Folder structure

```
data/        raw survey, never modified                                   (private)
src/         reusable research modules
scripts/     ten numbered experiments, run in order
notebooks/   Colab GPU notebook for the LLM runs
output/      per-farmer results and the label sets                        (private)
models/      farmer-adapted encoder from script 08                        (private)
results/     aggregate results, no per-farmer data
docs/        research report and figures
archive/     superseded code and earlier coursework outputs, not used     (private)
```

Private folders are excluded from Git because they contain farmers' personal details.

| Module | Role |
|---|---|
| `config`, `preprocess`, `schemes`, `data_quality` | paths and column names, text cleaning, scheme-name matching, data-quality checks |
| `sentiment_lexicon`, `sentiment_transformer`, `absa`, `topic_model`, `suggestions`, `preprocess_nlp` | lexicon and zero-shot sentiment, aspect-based sentiment, topics, suggestion mining |
| `descriptive`, `crosstabs`, `statistical_tests`, `triangulate` | sample description, chi-square and McNemar–Bowker tests, rating–text comparison |
| `worksheets`, `active_learning`, `evaluation`, `excel_style` | label-set construction, uncertainty sampling, metrics with bootstrap CIs, workbook formatting |
| `model_comparison` | benchmark models: TF-IDF, SetFit, fine-tuning, LLM prompting, ABSA |
| `proposed`, `questnet` | the two proposed models |

## Reproducing the results

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

| Step | Script | Produces (in `output/` unless stated) |
|---|---|---|
| 01 | `scripts/01_prepare_data.py` | `sentiment_analysis_results.xlsx` (master, one row per farmer), `divergence_summary.csv`, `sentiment_distribution.csv`, `scheme_name_normalization_counts.csv` |
| 02 | `scripts/02_explore_data.py` | data-quality checks, chi-square and correlation tests, `topic_modeling_results.xlsx` |
| 03 | `scripts/03_describe_sample.py` | `descriptive_statistics.xlsx`, `report_numbers.json` |
| 04 | `scripts/04_build_test_set.py` | `Annotation_Worksheet.xlsx` (test set), `ABSA_Annotation_Worksheet.xlsx` (aspect labels); never overwrites labelled sheets |
| 05 | `scripts/05_build_training_set.py` | `Training_Worksheet.xlsx` (400 rows, disjoint from the test set), `Annotation_Worksheet_rater2.xlsx` |
| 06 | `scripts/06_validate_pipeline.py` | `validation_results.xlsx`: lexicon and zero-shot pipeline against the human labels |
| 07 | `scripts/07_benchmark_models.py` | `model_comparison_results.xlsx`, `results/model_comparison.csv` |
| 08 | `scripts/08_qsi_modernbert.py` | `proposed_model_results.xlsx`, `results/proposed_model_summary.csv` |
| 09 | `scripts/09_questnet.py` | `questnet_results.xlsx`, `results/questnet_summary.csv` |
| 10 | `scripts/10_rescore_findings.py` | `validated_sentiment.xlsx`, `validated_numbers.json`: every finding recomputed with the best benchmark model; `--overall-model questnet` (optionally `--rating-weight 0`) repeats it with QUEST-Net as a robustness check |

Script 01 downloads the RoBERTa model (~500 MB) on first run; `--skip-transformer` runs without it. Scripts 06–10 need the label sets from 04 and 05. Scripts 07–09 cache their predictions in `output/`, so an interrupted run resumes.

The full benchmark, as reported above:

```
python scripts/07_benchmark_models.py --finetune-backbone microsoft/deberta-v3-base --finetune-backbone answerdotai/ModernBERT-base --external "Claude Opus 5.5 (zero-shot)=output/claude_test_predictions.csv" --llm Qwen/Qwen2.5-3B-Instruct --llm KissanAI/Dhenu2-In-Llama3.2-3B-Instruct --llm-4bit
```

Fine-tuning and the LLMs need a CUDA GPU and `bitsandbytes`; `notebooks/colab_model_comparison.ipynb` runs them on free Google Colab.

### Tests

```
pytest
```

The tests in `tests/` cover text cleaning and scheme-name matching. They need no data, model downloads or GPU.

## Annotation protocol

- **Test set**: a stratified random 20% sample, never used for training, prompt examples or any design decision.
- **Training set**: 200 answers the zero-shot models are least sure about (RoBERTa entropy plus VADER/RoBERTa disagreement, spread across 20 TF-IDF clusters) and 200 stratified random answers.
- **AI-assisted training labels (disclosed)**: `Training_Worksheet.xlsx` has a locked `AI_Suggestion` column (pre-labels by Claude, Anthropic; provenance in `output/training_ai_suggestions.csv`). The annotator verified or corrected every row, and script 07 reports how many suggestions were changed. The test, aspect and second-rater sheets carry no AI suggestions.
- Never label the test, aspect or second-rater sheets with model or AI help: the human labels are the ground truth every model is scored against.

## Data availability

The raw survey, the label sets and per-farmer outputs contain personal details and are not included in this repository. The code rebuilds every output from the original file.
