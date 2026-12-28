# CUA Smart Guide
## Intent classification experiment

**Jacqueline Mukamisha · Machine Learning final project**

### Goal and dataset

The project asks which classical text classifier is most effective at recognizing the intent of a short question and how well each classifier rejects unfamiliar requests. An intent is the task expressed by the user, such as checking a calendar or adding an event.

CLINC150 is a public dataset of **23,700 labeled utterances** across 150 supported intents and a separate out-of-scope category. This run uses the authors' original partitions. [Larson et al., 2019](https://aclanthology.org/D19-1131/)

| Partition | Supported intents | Out of scope |
| --- | ---: | ---: |
| Train | 15,000 | 100 |
| Validation | 3,000 | 100 |
| Test | 4,500 | 1,000 |

### Experimental method

1. Fit one TF-IDF vectorizer on the 15,000 in-scope training questions. It learns up to 5,000 features made from single words and adjacent word pairs. Transform validation and test questions with that same fitted vectorizer.
2. Train three classifiers on identical features and labels. Multinomial Naive Bayes estimates label likelihoods from text features. Logistic Regression learns weighted evidence for each label. Random Forest combines the predictions of many decision trees.
3. Select each model's settings using in-scope validation macro-F1, which gives each intent equal weight. Choose a per-model confidence threshold using the 3,000 in-scope and 100 out-of-scope validation rows, maximizing the average of in-scope retention and out-of-scope recall. The out-of-scope training rows were left unused.
4. Freeze the settings and thresholds. Measure intent accuracy on all 4,500 in-scope test rows before rejection. For the rejection test, record how many of the 1,000 out-of-scope examples are rejected and how many in-scope examples the model still accepts.

### Results

| Classifier | Test accuracy | Macro-F1 | Out-of-scope recall | In-scope retained |
| --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 87.76% | 0.8758 | 80.30% | 86.84% |
| **Logistic Regression** | **90.64%** | **0.9056** | 87.50% | 85.24% |
| Random Forest | 86.76% | 0.8666 | **89.40%** | 76.00% |

**Logistic Regression performed best overall in this run.** It led on accuracy and macro-F1. Random Forest rejected more out-of-scope questions and also rejected more valid questions. Naive Bayes retained the most valid questions and had the lowest out-of-scope recall.

Logistic Regression mislabeled eight calendar questions as calendar updates. That confusion suggests shared words sometimes carry more weight than the verb that tells the system what the user wants to do. The CSV provides per-intent metrics, and the JSON records the most frequent confusions, chosen parameters, thresholds, and prediction times. Prediction time covers a single warmed, already-vectorized example and varies by machine.

### Limitations and demonstration

- CLINC150 contains general assistant questions. These figures measure model performance on its labels. The demo's CUA facts and citations would need a campus-specific evaluation.
- The official partitions contain a small amount of repeated text. After lowercasing and normalizing whitespace, this run found three distinct strings shared by training and validation and two shared by training and test. The published splits were kept intact.
- A model's maximum predicted probability can be high on an unfamiliar question. The rejection results illustrate a trade-off between recognizing that uncertainty and keeping valid questions.
- In the demo, ask about the AI program, then ask about its courses. This shows how a conversation can use the user's intent and the previous turn to reach information from CUA's knowledge base. The demo uses rules and a local Ollama fallback.

See `README.md` for the commands to reproduce the results and run the demo.

