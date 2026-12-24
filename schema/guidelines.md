# Marking guide

You mark two papers by hand. The result is the yardstick every stack is
scored against, so the rules matter more than speed. About three to four
hours. Stop after an hour and come back; accuracy drops before you notice.

## What you get, what you give

Your sheet (`gold/sheets/<paper>.xlsx`) lists the sentences to mark, one per
row: abstract and body prose, without related work, conclusions,
acknowledgements or appendices. The `labels` sheet lists every type with its
description.

Fill five columns on a row: `subject`, `subject_type`, `relation`, `object`,
`object_type`. One row is one relation. An entity that takes part in no
relation gets its own row with `relation` and `object` left empty. A sentence
with nothing to mark stays empty. `note` is free text for doubts.

## Eight rules

1. **Copy the entity exactly as the sentence spells it.** No corrections, no
   expansions, no added words. `Permutation entropy` and `permutation entropy`
   are both fine. A misspelling in the paper stays misspelled.
2. **Quote a contiguous span.** Drop a leading "the" or "a". Leave out an
   abbreviation in brackets: *permutation entropy (PE)* is marked
   `permutation entropy`. When the sentence only has the abbreviation, mark
   the abbreviation: *PE is a function of...* gives `PE`.
3. **A reference is written as `phrase=what it refers to`.** When the sentence
   says "it", "this method" or "this dataset", write the phrase, an equals
   sign, then the entity as the paper names it elsewhere:
   `this dataset=Panoradio data set`. Never write a bare pronoun.
4. **Mark what the sentence states. Nothing else.** You know that multi-scale
   permutation entropy is a variant of permutation entropy. A sentence that
   does not say so gets no `variant-of`. No inference across sentences.
5. **Values are not entities. Names of quantities are.** `30 epochs`, `94.2%`,
   `n = 3` are values: skip them. `batch size`, `accuracy`, `window length`
   are names: mark them, as `Parameter` or `Metric`.
6. **Generic words are not entities.** "The model", "the data", "this
   approach", "results", "experiments", "time series" in general, bare symbols
   like `n` or `τ`: skip them. Mark a thing only when the sentence names it.
7. **Direction follows the relation's definition.** `parameter-of` runs from
   the parameter to the thing it defines. `uses` runs from the user to the
   thing used. The tables below give the direction for each.
8. **When in doubt, leave it out.** A missed item costs a little recall. A
   wrong item corrupts the yardstick. If the same doubt comes back three
   times, write it in `note` and move on.

## Entity types

| Type | Mark it when the sentence names a… | Example |
|---|---|---|
| `Concept` | scientific idea, quantity or measure computed from data | permutation entropy, ordinal pattern, Shannon entropy |
| `Method` | technique, algorithm, model or procedure that computes or processes | CNN, ResNet, autoencoder, LSTM |
| `Task` | problem a method is applied to | classification of RF signal modulations |
| `Dataset` | collection of data an experiment runs on | Panoradio data set, raw signal |
| `Metric` | quantity that scores a result | accuracy, RMSE, F1 |
| `Parameter` | setting that a method or measure is defined by | batch size, window length, embedding dimension |
| `Domain` | field, kind of system or kind of signal | radio frequency signals, financial time series |
| `Software` | tool, library or package | Python, scikit-learn |

The confusion that matters: **Concept or Method?** A quantity computed *from*
data is a `Concept`, even when the paper calls it a method. An algorithm that
*processes* data is a `Method`. *Permutation entropy as a method extracts
information...* gives `Concept`. *The CNN trained on the raw signal* gives
`Method`.

The stand-in paper names no software. The row is there for the real papers.

## Relations

Read each as `subject`, relation, `object`.

| Relation | Means | Direction |
|---|---|---|
| `used-for` | the subject is applied to a task or problem | Concept or Method → Task |
| `applied-to` | the subject is applied to a domain or kind of data, with no result reported | Concept or Method → Domain or Dataset |
| `evaluated-on` | the subject is tested on a dataset, with a result reported | Concept or Method → Dataset |
| `measured-by` | the subject's performance is scored with the metric | Concept or Method → Metric |
| `compared-with` | the subject is compared with the object | Concept or Method → Concept or Method |
| `variant-of` | the subject is a variant or extension of the object | Concept or Method → Concept or Method |
| `parameter-of` | the subject is a parameter that defines the object | Parameter → Concept or Method |
| `uses` | the subject uses the object as an ingredient | Method → Concept, Method, Metric, Dataset or Software |

`applied-to` versus `evaluated-on`: a result with a number makes it
`evaluated-on`. `applied-to time series data` without a result is `applied-to`.

## Ten worked examples

Quoted from arXiv:2312.00964v3 (Kay et al., *Permutation Entropy for Signal
Analysis*), as the parser returned them.

1. *In this document, we focus on the so-called permutation entropy (PE) as
   applied to time series data.*
   `permutation entropy` `Concept` · `time series data` `Domain` ·
   `permutation entropy` `applied-to` `time series data`
   Rule 2: the bracketed abbreviation is left out.
2. *We trained each CNN for 30 epochs with a batch size of 10.*
   `CNN` `Method` · `batch size` `Parameter` ·
   `batch size` `parameter-of` `CNN`
   Rule 5: `30 epochs` and `10` are values. Rule 7: the parameter is the subject.
3. *Permutation entropy as a method extracts information from time series by
   considering only the distribution of permutation patterns which occur in
   the data.*
   `Permutation entropy` `Concept` · `permutation patterns` `Concept`
   No relation: none of the eight labels fits "extracts information by
   considering". Entities without a relation still get their rows.
4. *This paper includes the first application of multi-scale permutation
   entropy to the classification of RF signal modulations, which will be
   explained in Section 3.*
   `multi-scale permutation entropy` `Concept` ·
   `classification of RF signal modulations` `Task` ·
   `multi-scale permutation entropy` `used-for`
   `classification of RF signal modulations`
   Rule 4: no `variant-of`, because the sentence does not state it.
5. *The data we work with is the Panoradio data set introduced in and sourced
   at Scholl (2019a).*
   `Panoradio data set` `Dataset`
   `Scholl (2019a)` is citation debris left by the parser. Not an entity.
6. *In the original work classifying this dataset the authors found at a best
   performance of approximately 98% using a ResNet with 41 layers and 1.4
   million parameters.*
   `ResNet` `Method` · `this dataset=Panoradio data set` `Dataset` ·
   `ResNet` `evaluated-on` `this dataset=Panoradio data set`
   Rule 3: write the reference and its referent. Rule 5: layers and parameter
   counts are values.
7. *As a more fair comparison using just our CNN, we can see that when trained
   on the raw signal the accuracy is 48.4% at 25 dB and then degrades slowly
   with decreasing logarithmic SNR, ending in an accuracy of 28.4%.*
   `CNN` `Method` · `raw signal` `Dataset` · `accuracy` `Metric` ·
   `CNN` `evaluated-on` `raw signal` · `CNN` `measured-by` `accuracy`
   Mark an entity once, though it appears twice.
8. *In summary, the MSPE CNN outperformed both the signal and spectrogram
   CNNs with an average test accuracy of 94.2%, 48.4%, and 81.5%,
   respectively.*
   `MSPE CNN` `Method` · `spectrogram CNNs` `Method` ·
   `average test accuracy` `Metric` ·
   `MSPE CNN` `compared-with` `spectrogram CNNs` ·
   `MSPE CNN` `measured-by` `average test accuracy`
   "the signal CNN" is not a contiguous span. Skip what you cannot quote.
9. *Variants of Shannon entropy (e.g., Renyi entropy , joint entropy ) have
   been used to measure the information content of specific random variables
   in signals processing , quantum physics Van Herstraeten and Cerf (2021),
   finance Bill and many other application spaces.*
   `Shannon entropy` `Concept` · `Renyi entropy` `Concept` ·
   `joint entropy` `Concept` ·
   `Renyi entropy` `variant-of` `Shannon entropy` ·
   `joint entropy` `variant-of` `Shannon entropy`
   The names after "quantum physics" and "finance" are more citation debris.
10. *More sophisticated modulation/demodulation schemes will be introduced in
    Section 5, where we show that permutation entropy serves as a high
    fidelity input to a convolution neural network which classifies signals
    by modulation mode.*
    `permutation entropy` `Concept` · `convolution neural network` `Method` ·
    `convolution neural network` `uses` `permutation entropy`
    Rule 7: the user is the subject.

## Two sentences to leave empty

*PE is a function of the relative positions of the entries of x to one
another, and is thus amplitude agnostic.* Mark `PE` `Concept`. Nothing else:
"entries of x" and "amplitude" are not named entities here.

*In Fig. 2a we show an example permutation (k = 2) with n = 3 and τ = 2 in a
time series of length t = 9.* Leave it empty. `n`, `τ`, `t`, `k` are bare
symbols and their values. Rule 6.
