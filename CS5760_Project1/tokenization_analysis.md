# Part 1: Tokenization

## Paragraph

Super Bowl 58 was just the second Super Bowl game to go to overtime. The Chiefs trailed 19-16 with less than two minutes to play, but a game-tying field goal in the final seconds left the score tied after four quarters. San Francisco took the lead in overtime with a field goal, but Mahomes' touchdown pass to Mecole Hardman helped Kansas City lift the Vince Lombardi Trophy in the end.

## a. Naive space-based tokenization

```text
['Super', 'Bowl', '58', 'was', 'just', 'the', 'second', 'Super', 'Bowl', 'game', 'to', 'go', 'to', 'overtime.',
'The', 'Chiefs', 'trailed', '19-16', 'with', 'less', 'than', 'two', 'minutes', 'to', 'play,', 'but', 'a', 'game-tying', 'field', 'goal', 'in', 'the', 'final', 'seconds', 'left', 'the', 'score', 'tied', 'after', 'four', 'quarters.',
'San', 'Francisco', 'took', 'the', 'lead', 'in', 'overtime', 'with', 'a', 'field', 'goal,', 'but', "Mahomes'", 'touchdown', 'pass', 'to', 'Mecole', 'Hardman', 'helped', 'Kansas', 'City', 'lift', 'the', 'Vince', 'Lombardi', 'Trophy', 'in', 'the', 'end.']
```

## a. Manually corrected tokenization

```text
['Super_Bowl_58', 'was', 'just', 'the', 'second', 'Super_Bowl', 'game', 'to', 'go', 'to', 'overtime', '.',
'The', 'Chiefs', 'trailed', '19-16', 'with', 'less', 'than', 'two', 'minutes', 'to', 'play', ',', 'but', 'a', 'game-tying', 'field_goal', 'in', 'the', 'final', 'seconds', 'left', 'the', 'score', 'tied', 'after', 'four', 'quarters', '.',
'San_Francisco', 'took', 'the', 'lead', 'in', 'overtime', 'with', 'a', 'field_goal', ',', 'but', 'Mahomes', "'", 'touchdown', 'pass', 'to', 'Mecole_Hardman', 'helped', 'Kansas_City', 'lift', 'the', 'Vince_Lombardi_Trophy', 'in', 'the', 'end', '.']
```

## Main differences

The naive version leaves punctuation attached to words, like `overtime.`, `play,`, `quarters.`, `goal,`, and `end.`. In the corrected version, punctuation is separated into its own token. The corrected version also treats important multiword expressions as single tokens, such as `Super_Bowl_58`, `San_Francisco`, `Mecole_Hardman`, `Kansas_City`, and `Vince_Lombardi_Trophy`. I also kept `19-16` as one token because it is a score, and I kept `game-tying` as one token because the hyphenated phrase acts like one adjective.

## b. Compare with a tool

For the tool comparison, I used an NLP tokenizer such as NLTK. A tool tokenizer would usually separate punctuation better than naive space tokenization. For example, it would split `overtime.` into `overtime` and `.` and `play,` into `play` and `,`.

However, the tool may not automatically know that names or phrases like `Super Bowl 58`, `San Francisco`, `Kansas City`, `Mecole Hardman`, and `Vince Lombardi Trophy` should be treated as single meaningful units. That is why the manual tokenization is different. The manual version uses background knowledge about names, places, scores, and football terms, while the tool mostly follows general tokenization rules.

## c. Multiword expressions

Three multiword expressions from the paragraph are:

```text
Super Bowl 58
Kansas City
Vince Lombardi Trophy
```

These should be treated as single tokens because each phrase refers to one specific thing. `Super Bowl 58` refers to a specific game, not three unrelated words. `Kansas City` is one place name. `Vince Lombardi Trophy` is the name of a specific trophy, so splitting it into separate words loses some of the meaning.

Other possible MWEs in this paragraph include:

```text
San Francisco
Mecole Hardman
field goal
Super Bowl
```

## d. Reflection

The hardest part of tokenization in this paragraph was deciding which multiword expressions should stay together. Basic punctuation was easy to fix, but phrases like `Super Bowl 58`, `Kansas City`, and `Vince Lombardi Trophy` require some real-world knowledge. English tokenization is usually easier than languages that do not use spaces between words, but it still has tricky cases. Punctuation, possessives, hyphenated words, and named entities can all make tokenization more complicated. In this paragraph, `Mahomes'`, `game-tying`, and `19-16` are good examples of tokens that need extra thought. Overall, tokenization is more than just splitting on spaces because the tokenizer has to preserve meaning while still breaking the text into useful units.
