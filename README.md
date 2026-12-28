# CUA Smart Guide

**Jacqueline Mukamisha · Machine Learning final project**

Research question **Which of three classical classifiers best identifies the intent of a short user question, and how well can each reject requests outside its known categories?**

The experiment uses the real CLINC150 dataset to compare Multinomial Naive Bayes, Logistic Regression, and Random Forest. The local CUA Smart Guide demonstrates how students could ask campus questions in everyday English.

## Open in VS Code on your Mac

Unzip the project and open the **CUA-Smart-Guide-ML** folder in VS Code. From its terminal, create a fresh environment with Python 3.12 and install the dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Run the experiment

```bash
python ml/run_experiment.py
```

The dataset is included, and the run works without Ollama or an API key. The script prints validation scores and writes a new comparison to `results/`. The ZIP already includes a completed run.

### Open the chatbot demo

```bash
python -m streamlit run app.py
```

Try **Tell me about the AI program** and then **What are the courses in it?** The app uses the earlier message to select the same program and gives the curriculum link. Open **Machine Learning results** below the chat to show the three classifiers' scores.

Common CUA questions and the results panel work without Ollama. For questions that use the local language model, start the Ollama app and run `ollama pull qwen2.5:7b` in a terminal if that model is missing from your Mac. The chatbot uses its local service on port 11434. [Ollama Qwen2.5 model](https://ollama.com/library/qwen2.5)

## Read the project

| File | What it does |
| --- | --- |
| `ml/run_experiment.py` | Turns questions into TF-IDF features, trains three classifiers, selects settings using validation, and evaluates on the official test splits. |
| `ML_REPORT.md` | Explains the dataset, method, model comparison, errors, and limitations. |
| `results/summary.json` and `results/model_comparison.csv` | Store the completed run's metrics and selected settings. |
| `results/per_intent_metrics.csv` | Contains test precision, recall, F1, and support for all 150 intents per model. |
| `app.py` | Provides the Streamlit chat interface and model comparison panel. |
| `ai_engine.py` | Handles campus questions with rules and retrieves context for the Ollama fallback. |
| `data/campus.json`, `data/programs.json`, and `knowledge_base.py` | Store curated CUA facts and official resource links used by the demo. |

The classifier benchmark measures intent prediction on CLINC150. The app's answers use the local CUA knowledge base. Evaluate the chat separately before drawing conclusions about answer accuracy or citation quality.

## Dataset credit

`data/clinc150.json` is the authors' unmodified `data_full.json` from CLINC's `oos-eval` repository, revision `828f8093932c8fe6ca7936c3d2e52903b1c523de`. The repository's Creative Commons Attribution 3.0 license is included in `data/CLINC150-LICENSE.txt`. [Pinned dataset](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json)

Larson, S., et al. (2019). *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*. Proceedings of EMNLP-IJCNLP. [ACL Anthology](https://aclanthology.org/D19-1131/)

