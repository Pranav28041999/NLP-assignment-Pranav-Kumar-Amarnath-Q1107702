# NLP: Emotion and Sentiment Classification

A set of NLP experiments comparing a classical machine-learning pipeline with fine-tuned transformer models, plus word-embedding experiments. Built in Python as part of my MSc in Artificial Intelligence (BSBI Berlin).

## Experiments

| # | Task | Approach |
| --- | --- | --- |
| 1 | Emotion classification (anger, fear, joy, sadness) | Classical pipeline: NLTK tokenisation + Porter stemming → bag-of-words (CountVectorizer) → Multinomial Naive Bayes |
| 2 | Emotion classification | Transformer pipeline: fine-tuned **DistilBERT** (`distilbert-base-uncased`) with the Hugging Face `Trainer` |
| 3 | Case study: product review sentiment (positive / neutral / negative) | DistilBERT fine-tuned on 5,000 Amazon reviews, with star ratings mapped to sentiment |
| 4 | Word embeddings | **Word2Vec** (CBOW and skip-gram) trained with Gensim; word similarity and analogy tests |
| 5 | Mini project | TF-IDF + logistic regression text classifier, evaluated with F1 and ROC-AUC |

## Results

| Model | Data | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Naive Bayes (bag-of-words) | Emotion, 629 test texts | 77% | 0.76 |
| DistilBERT, fine-tuned (2 epochs) | Emotion, 2,000 test texts | **92.6%** | **0.88** |
| DistilBERT, fine-tuned (8 epochs) | Amazon reviews, 3-class sentiment | 83.3% | – |

**Takeaway:** the fine-tuned transformer clearly beats the classical baseline. Naive Bayes struggled most with *sadness* (recall 0.57), which DistilBERT's context-aware representations handle better.

**Word2Vec:** trained on a small corpus, so similarity results were noisy (for example, nearest neighbours of "happy" included unrelated words). It shows why pretrained embeddings or transformers are needed when data is limited.

## Run it

1. Open `NLP_Assignment_PranavKumar.ipynb` in Google Colab (a GPU is recommended for the DistilBERT cells).
2. Upload the datasets the cells expect (`emotion-labels-test.csv`, `amazon review dataset.csv`).
3. Run the cells in order.

## Tech stack

Python · NLTK · scikit-learn · Hugging Face Transformers & Datasets · PyTorch · Gensim · Pandas · Matplotlib · Seaborn

## Next steps

- Evaluate both emotion models on exactly the same test split for a strict like-for-like comparison.
- Add a TF-IDF + logistic regression baseline to the emotion task.
- Use pretrained embeddings (GloVe or fastText) instead of training Word2Vec on a small corpus.

---

**Author:** Pranav Kumar Amarnath · MSc Artificial Intelligence, BSBI Berlin · [LinkedIn](https://www.linkedin.com/in/pranav-kumar2804)
