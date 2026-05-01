"""
CS5760 Project I: Text classification sections
Covers:
5. Naive Bayes text classifier
6. Logistic Regression text classifier
7. Confusion matrix report

Dataset: scikit-learn 20 Newsgroups, using three categories.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

CATEGORIES = [
    "rec.sport.baseball",
    "sci.space",
    "talk.politics.misc",
]


def load_dataset():
    """Load 20 Newsgroups text documents and labels."""
    dataset = fetch_20newsgroups(
        subset="all",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    return dataset.data, dataset.target, dataset.target_names


def save_confusion_matrix(cm, labels, filename):
    """Save confusion matrix as both CSV and PNG heatmap."""
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix - Logistic Regression")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(fig)


def save_confusion_matrix_interpretation(cm, labels):
    """Save a short interpretation of which classes are most confused."""
    confusion_pairs = []
    for i, true_label in enumerate(labels):
        for j, predicted_label in enumerate(labels):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append((cm[i, j], true_label, predicted_label))

    confusion_pairs.sort(reverse=True)

    lines = [
        "Confusion Matrix Interpretation",
        "================================",
        "",
        "Rows are true labels and columns are predicted labels.",
        "The diagonal values are correct predictions. Off-diagonal values are mistakes.",
        "",
    ]

    if confusion_pairs:
        top_count, top_true, top_pred = confusion_pairs[0]
        lines.append(
            f"The most common confusion was true '{top_true}' being predicted as '{top_pred}' ({top_count} times)."
        )
        lines.append("")
        lines.append("Top confusion pairs:")
        for count, true_label, predicted_label in confusion_pairs[:5]:
            lines.append(f"- True {true_label} predicted as {predicted_label}: {count}")
        lines.append("")
        lines.append(
            "These confusions can happen when posts share overlapping vocabulary or when a document does not contain many strong topic-specific words."
        )
    else:
        lines.append("There were no off-diagonal errors in the confusion matrix.")

    (OUTPUT_DIR / "confusion_matrix_interpretation.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    texts, labels, target_names = load_dataset()

    # Same train/test split for both models.
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Same TF-IDF features for both classifiers.
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Part 5: Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    nb_pred = nb_model.predict(X_test_vec)
    nb_accuracy = accuracy_score(y_test, nb_pred)
    nb_report = classification_report(y_test, nb_pred, target_names=target_names, digits=3)

    nb_output = f"Naive Bayes Accuracy: {nb_accuracy:.3f}\n\n{nb_report}"
    (OUTPUT_DIR / "classification_report_nb.txt").write_text(nb_output, encoding="utf-8")

    # Part 6: Logistic Regression
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_vec, y_train)
    lr_pred = lr_model.predict(X_test_vec)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_report = classification_report(y_test, lr_pred, target_names=target_names, digits=3)

    lr_output = f"Logistic Regression Accuracy: {lr_accuracy:.3f}\n\n{lr_report}"
    (OUTPUT_DIR / "classification_report_lr.txt").write_text(lr_output, encoding="utf-8")

    # Part 7: Confusion matrix using Logistic Regression predictions
    cm = confusion_matrix(y_test, lr_pred)
    save_confusion_matrix(cm, target_names, "confusion_matrix.png")
    save_confusion_matrix_interpretation(cm, target_names)

    print(nb_output)
    print("\n" + "=" * 80 + "\n")
    print(lr_output)
    print("\nConfusion matrix saved to outputs/confusion_matrix.png and outputs/confusion_matrix.csv")
    print("Confusion matrix interpretation saved to outputs/confusion_matrix_interpretation.txt")


if __name__ == "__main__":
    main()
