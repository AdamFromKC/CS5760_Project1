# CS5760 Natural Language Processing - Project I

**Student Name:** Adam Ridings  
**Student ID:** 700775773  
**Course:** CS5760 Natural Language Processing  
**Semester:** Spring 2026  

## Project Overview

This project covers tokenization, n-gram language modeling, add-k smoothing, perplexity, random sentence generation, Naive Bayes classification, Logistic Regression classification, and confusion matrix analysis.

The classification sections use the **20 Newsgroups dataset** from scikit-learn. I used three categories to keep the classification task and confusion matrix readable:

- `rec.sport.baseball`
- `sci.space`
- `talk.politics.misc`

This dataset is appropriate because it is a labeled text dataset with predefined topic categories.

## How to Run

Install the requirements:

```bash
pip install -r requirements.txt
```

Run the n-gram sections:

```bash
python ngram_project.py
```

Run the classification sections:

```bash
python classification_project.py
```

The first time the classification script runs, scikit-learn may download the 20 Newsgroups dataset.

## Part 1: Tokenization

The tokenization writeup is in:

```text
tokenization_analysis.md
```

It includes naive space-based tokenization, manually corrected tokenization, a comparison with NLTK-style tokenization, multiword expressions, and a short reflection.

## Part 2: Add-k Smoothing Demo

For the Add-k smoothing section, I used a separate sports-style training corpus:

```text
The team practiced on Monday before the championship game.
The quarterback completed a pass to the receiver.
The team scored a touchdown late in the game.
The defense forced a turnover and the crowd cheered.
The coach praised the team after the game.
```

I used a **bigram language model** with add-one smoothing, where `k = 1`. The sample bigrams include frequent examples like `the team` and `the game`, rare examples like `team practiced` and `quarterback completed`, and an unseen example, `coach scored`.

The output table is saved here:

```text
outputs/smoothing_table.csv
```

Smoothing changes probabilities because it gives every possible next word a small amount of probability mass. Without smoothing, an unseen bigram has probability 0. With add-one smoothing, unseen bigrams get a small nonzero probability, which prevents the entire sentence probability from becoming 0. The tradeoff is that frequent seen bigrams usually receive slightly lower probabilities after smoothing because some probability mass is reserved for unseen events.

## Part 3: Perplexity Calculation

For the perplexity section, I used a separate training corpus:

```text
The coach reviewed the game film after practice.
The players studied the defense before the next game.
The quarterback threw a pass during practice.
The receiver caught the pass near the sideline.
The team prepared for another close game.
```

The test text was:

```text
The quarterback threw the pass.
```

The perplexity output is saved here:

```text
outputs/perplexity_output.txt
```

Perplexity measures how surprised the language model is by the test text. A lower perplexity means the model assigns higher probability to the test text, so it is doing a better job predicting the sequence. A higher perplexity means the model is more uncertain and finds the test text harder to predict. Smoothing is important because it prevents unseen bigrams from getting zero probability, which would make perplexity infinite or impossible to compute.

## Part 4: Random Sentence Generation

For random sentence generation, I used another separate football-style corpus:

```text
The quarterback called the play before the snap.
The running back found a gap in the defense.
The receiver ran a route down the sideline.
The coach watched the offense from the bench.
The defense pressured the quarterback late in the game.
The crowd cheered after the touchdown.
The kicker made the field goal before halftime.
The team celebrated the win after the game.
```

The generated sentences are saved here:

```text
outputs/generated_sentences.txt
```

Some generated sentences may sound unnatural because a bigram model only looks at one previous word at a time. It does not understand the full meaning of the sentence, so it may combine words in ways that are grammatically possible but awkward. Probabilistic sampling also adds randomness, which helps create variety but can produce strange word choices. A larger model, such as a trigram model or neural language model, would usually generate more natural sentences because it uses more context.

## Part 5: Naive Bayes Text Classifier

For the Naive Bayes classifier, I used the 20 Newsgroups dataset with these three classes:

```text
rec.sport.baseball
sci.space
talk.politics.misc
```

The data is split into training and test sets using an 80/20 split. I used TF-IDF features with English stop words removed, then trained a Multinomial Naive Bayes classifier.

The Naive Bayes classification report is saved here after running the classification script:

```text
outputs/classification_report_nb.txt
```

In my run, Naive Bayes achieved an accuracy of 0.933 and a macro-F1 score of 0.932.

Naive Bayes is useful because it is fast, simple, and often performs well as a baseline for text classification. It works especially well with Bag-of-Words or TF-IDF features. Its weakness is that it assumes features are conditionally independent given the class, which is not always realistic for natural language because words often depend on each other.

## Part 6: Logistic Regression Text Classifier

For Logistic Regression, I used the same 20 Newsgroups dataset, the same three classes, the same 80/20 train-test split, and the same TF-IDF feature representation used in Part 5. This keeps the comparison fair because the main thing changing is the classifier, not the data or features.

The model is trained with scikit-learn's `LogisticRegression` classifier:

```python
lr_model = LogisticRegression(max_iter=1000, random_state=42)
```

The Logistic Regression classification report is saved here after running the classification script:

```text
outputs/classification_report_lr.txt
```

In my run, Logistic Regression achieved an accuracy of 0.928 and a macro-F1 score of 0.926.

Logistic Regression is a discriminative classifier, so it directly learns how the TF-IDF features relate to the class labels. Compared with Naive Bayes, it can often perform better when there is enough training data because it learns feature weights more flexibly. In this run, however, Naive Bayes performed slightly better than Logistic Regression, with 0.933 accuracy compared to 0.928. This shows that Naive Bayes can still be a strong baseline for text classification, especially with TF-IDF features.

## Part 7: Confusion Matrix Report

For the confusion matrix report, I used the Logistic Regression predictions from Part 6. The matrix compares the true labels against the predicted labels so I can see where the classifier made mistakes.

The confusion matrix outputs are saved here after running the classification script:

```text
outputs/confusion_matrix.csv
outputs/confusion_matrix.png
outputs/confusion_matrix_interpretation.txt
```

The CSV file gives the matrix values in table form, and the PNG file displays the same information as a heatmap. The interpretation file automatically identifies the largest off-diagonal value, which shows which two classes were most often confused. Confusion may happen when posts contain overlapping vocabulary, such as political discussions about science funding or space policy, or when a document uses general words that do not strongly identify one topic.
