"""
CS5760 Project I: N-gram language model sections
Covers:
2. Add-k smoothing demo
3. Perplexity calculation
4. Random sentence generation
"""

import math
import random
import re
from collections import Counter
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Part 2 uses a short sports-style corpus for the Add-k smoothing demo.
SMOOTHING_TRAIN_TEXT = """
The team practiced on Monday before the championship game.
The quarterback completed a pass to the receiver.
The team scored a touchdown late in the game.
The defense forced a turnover and the crowd cheered.
The coach praised the team after the game.
"""

# Part 3 uses a separate corpus for perplexity.
PERPLEXITY_TRAIN_TEXT = """
The coach reviewed the game film after practice.
The players studied the defense before the next game.
The quarterback threw a pass during practice.
The receiver caught the pass near the sideline.
The team prepared for another close game.
"""

PERPLEXITY_TEST_TEXT = """
The quarterback threw the pass.
"""

# Part 4 uses a separate corpus for random sentence generation.
GENERATION_TRAIN_TEXT = """
The quarterback called the play before the snap.
The running back found a gap in the defense.
The receiver ran a route down the sideline.
The coach watched the offense from the bench.
The defense pressured the quarterback late in the game.
The crowd cheered after the touchdown.
The kicker made the field goal before halftime.
The team celebrated the win after the game.
"""


def tokenize(text):
    """Lowercase text and split into words/punctuation."""
    return re.findall(r"[A-Za-z]+|[.!?]", text.lower())


def sentence_tokenize(text):
    """Simple sentence split for this project."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sentences if s]


def add_sentence_markers(text):
    """Tokenize each sentence with start/end markers."""
    all_tokens = []
    for sent in sentence_tokenize(text):
        words = [tok for tok in tokenize(sent) if tok not in ".!?"]
        all_tokens.extend(["<s>"] + words + ["</s>"])
    return all_tokens


def build_bigram_counts(tokens):
    unigram_counts = Counter(tokens)
    bigram_counts = Counter(zip(tokens[:-1], tokens[1:]))
    vocab = sorted(set(tokens))
    return unigram_counts, bigram_counts, vocab


def bigram_probability(prev_word, word, unigram_counts, bigram_counts):
    """Maximum likelihood bigram probability without smoothing."""
    denominator = unigram_counts[prev_word]
    if denominator == 0:
        return 0.0
    return bigram_counts[(prev_word, word)] / denominator


def add_k_probability(prev_word, word, unigram_counts, bigram_counts, vocab, k=1.0):
    """Add-k smoothed bigram probability."""
    numerator = bigram_counts[(prev_word, word)] + k
    denominator = unigram_counts[prev_word] + (k * len(vocab))
    return numerator / denominator


def smoothing_demo(unigram_counts, bigram_counts, vocab):
    sample_bigrams = [
        ("the", "team"),              # frequent
        ("the", "game"),              # frequent
        ("team", "practiced"),        # rare
        ("quarterback", "completed"), # rare
        ("coach", "scored"),          # unseen
    ]

    rows = []
    for bg in sample_bigrams:
        count = bigram_counts[bg]
        raw_p = bigram_probability(bg[0], bg[1], unigram_counts, bigram_counts)
        smooth_p = add_k_probability(bg[0], bg[1], unigram_counts, bigram_counts, vocab, k=1.0)
        rows.append((f"{bg[0]} {bg[1]}", count, raw_p, smooth_p))
    return rows


def perplexity(test_text, unigram_counts, bigram_counts, vocab, k=1.0):
    """Compute add-k smoothed bigram perplexity."""
    test_tokens = add_sentence_markers(test_text)
    bigrams = list(zip(test_tokens[:-1], test_tokens[1:]))
    log_prob = 0.0
    for prev_word, word in bigrams:
        p = add_k_probability(prev_word, word, unigram_counts, bigram_counts, vocab, k=k)
        log_prob += math.log(p)
    n = len(bigrams)
    ppl = math.exp(-log_prob / n)
    return len(test_tokens), log_prob, ppl


def generate_sentence(unigram_counts, bigram_counts, vocab, max_len=20):
    """Generate one sentence by sampling from observed next words.

    This uses probabilistic sampling, not greedy selection. Sampling only from
    observed bigrams keeps the generated output readable for a small corpus.
    """
    sentence = []
    current = "<s>"

    for _ in range(max_len):
        candidates = []
        weights = []
        for (prev_word, next_word), count in bigram_counts.items():
            if prev_word == current:
                candidates.append(next_word)
                weights.append(count)

        if not candidates:
            break

        next_word = random.choices(candidates, weights=weights, k=1)[0]
        if next_word == "</s>":
            break
        sentence.append(next_word)
        current = next_word

    if not sentence:
        return "[empty sentence]"
    return " ".join(sentence).capitalize() + "."


def main():
    random.seed(42)

    # Part 2 output table
    smoothing_tokens = add_sentence_markers(SMOOTHING_TRAIN_TEXT)
    smoothing_unigrams, smoothing_bigrams, smoothing_vocab = build_bigram_counts(smoothing_tokens)
    rows = smoothing_demo(smoothing_unigrams, smoothing_bigrams, smoothing_vocab)
    table_lines = ["N-gram,Count,Unsmoothed P,Smoothed P"]
    for ngram, count, raw_p, smooth_p in rows:
        table_lines.append(f"{ngram},{count},{raw_p:.6f},{smooth_p:.6f}")
    (OUTPUT_DIR / "smoothing_table.csv").write_text("\n".join(table_lines), encoding="utf-8")

    # Part 3 perplexity
    perplexity_tokens = add_sentence_markers(PERPLEXITY_TRAIN_TEXT)
    p_unigrams, p_bigrams, p_vocab = build_bigram_counts(perplexity_tokens)
    total_tokens, log_prob, ppl = perplexity(PERPLEXITY_TEST_TEXT, p_unigrams, p_bigrams, p_vocab, k=1.0)
    perplexity_output = (
        f"Total test tokens: {total_tokens}\n"
        f"Log probability: {log_prob:.6f}\n"
        f"Final perplexity: {ppl:.6f}\n"
    )
    (OUTPUT_DIR / "perplexity_output.txt").write_text(perplexity_output, encoding="utf-8")

    # Part 4 generated sentences
    generation_tokens = add_sentence_markers(GENERATION_TRAIN_TEXT)
    g_unigrams, g_bigrams, g_vocab = build_bigram_counts(generation_tokens)
    sentences = [generate_sentence(g_unigrams, g_bigrams, g_vocab) for _ in range(10)]
    generated_output = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    (OUTPUT_DIR / "generated_sentences.txt").write_text(generated_output, encoding="utf-8")

    print("Smoothing table written to outputs/smoothing_table.csv")
    print(perplexity_output)
    print(generated_output)


if __name__ == "__main__":
    main()
