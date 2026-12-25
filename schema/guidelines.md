# Marking guide

You mark two papers by hand. The result is the yardstick every stack is
scored against, so the rules matter more than speed. About three to four
hours. Stop after an hour and come back; accuracy drops before you notice.

The schema is SciERC's annotation inventory, adopted wholesale: the same
five entity types and six relations that the DyGIE++ stack was trained on,
with definitions taken verbatim from SciERC's official annotation guideline.
One deliberate change: SciERC's `Generic` placeholder class (pronouns and
vague mentions) is not in this schema — the guide already excludes those.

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
   permutation entropy is a hyponym of permutation entropy. A sentence that
   does not say so gets no `hyponym-of`. No inference across sentences.
5. **Values are not entities. Names of quantities are.** `30 epochs`, `94.2%`,
   `n = 3` are values: skip them. `batch size`, `accuracy`, `window length`
   are names: mark them, as `OtherScientificTerm` or `Metric`.
6. **Generic words are not entities.** "The model", "the data", "this
   approach", "results", "experiments", "time series" in general, bare symbols
   like `n` or `τ`: skip them. Mark a thing only when the sentence names it.
7. **Direction follows the relation's definition.** `used-for` runs from the
   serving entity to the thing it serves. `hyponym-of` runs from the specific
   to the general. The tables below give the direction for each.
8. **When in doubt, leave it out.** A missed item costs a little recall. A
   wrong item corrupts the yardstick. If the same doubt comes back three
   times, write it in `note` and move on.

## Entity types

Five types, SciERC's definitions verbatim from the official guideline, with
this corpus's examples.

| Type | Definition (SciERC guideline, verbatim) | In this corpus |
|---|---|---|
| `Task` | "Applications, problems to solve, systems to construct." | forecasting, anomaly detection, modulation classification |
| `Method` | "Methods, models, systems to use, or tools, components of a system, frameworks." | CNN, ResNet, autoencoder, a change-point procedure |
| `Metric` | "Metrics, measures, or entities that can express quality of a system/method." | accuracy, RMSE, mutual information |
| `Material` | "Data, datasets, resources, Corpus, Knowledge base." | Panoradio data set, sunspot counts, market data |
| `OtherScientificTerm` | "Phrases that are scientific terms but do not fall into any of the above classes." | permutation entropy, ordinal pattern, embedding dimension, window length |

Two disambiguations that decide most rows:

- **Metric or OtherScientificTerm?** A quantity that *scores* a result is a
  `Metric` (accuracy, RMSE). A quantity the paper *studies or computes* is an
  `OtherScientificTerm` (permutation entropy, ordinal pattern).
- **Method or OtherScientificTerm?** An algorithm or system that *processes*
  data is a `Method` (CNN, change-point procedure). A quantity or mathematical
  object that is *defined or studied* is an `OtherScientificTerm`
  (permutation entropy, Brownian motion). SciERC puts tools inside Method
  ("tools, CORENLP"): software stays a `Method` here too.

Settings such as `embedding dimension`, `window length` and `time delay` are
`OtherScientificTerm` in this schema. That is coarser than we might like, and
it is deliberate: the refinement is deferred to a post-experiment schema
revision, and your marking is the evidence that decision will be judged on.

## Relations

Read each as `subject`, relation, `object`.

| Relation | Means | Direction |
|---|---|---|
| `used-for` | the subject serves the object: is used for it, models it, is trained on it, is based on it | any → any |
| `evaluate-for` | the subject is evaluated for the object: a task, a setting or a dataset, with a result reported | Method/OtherScientificTerm → Task/Material |
| `compare` | the two entities are compared | Method/OtherScientificTerm ↔ Method/OtherScientificTerm |
| `hyponym-of` | the subject is a subtype or instance of the object | any → any |
| `part-of` | the subject is a part of the object | any → any |
| `feature-of` | the subject is a feature, property or domain characteristic of the object | any → any |

`evaluate-for` versus `used-for`: a reported result makes it
`evaluate-for`. A statement of use without a result is `used-for`.

`Conjunction` ("A and B") is coordination, not a claim: do not mark it.

## Ten worked examples

Quoted from arXiv:2312.00964v3 (Kay et al., *Permutation Entropy for Signal
Analysis*), as the parser returned them.

1. *In this document, we focus on the so-called permutation entropy (PE) as
   applied to time series data.*
   `permutation entropy` `OtherScientificTerm` · `time series data`
   `Material` · `permutation entropy` `used-for` `time series data`
   Rule 2: the bracketed abbreviation is left out.
2. *We trained each CNN for 30 epochs with a batch size of 10.*
   `CNN` `Method` · `batch size` `OtherScientificTerm`
   Rule 5: `30 epochs` and `10` are values. No relation: SciERC's inventory
   has no "setting defines method" label — that gap is the deferred
   refinement, not an oversight.
3. *Permutation entropy as a method extracts information from time series by
   considering only the distribution of permutation patterns which occur in
   the data.*
   `Permutation entropy` `OtherScientificTerm` · `permutation patterns`
   `OtherScientificTerm` · `time series` `Material`
   No relation: none of the six labels fits "extracts information by
   considering". Entities without a relation still get their rows.
4. *This paper includes the first application of multi-scale permutation
   entropy to the classification of RF signal modulations, which will be
   explained in Section 3.*
   `multi-scale permutation entropy` `OtherScientificTerm` ·
   `classification of RF signal modulations` `Task` ·
   `multi-scale permutation entropy` `used-for`
   `classification of RF signal modulations`
   Rule 4: no `hyponym-of`, because the sentence does not state it.
5. *The data we work with is the Panoradio data set introduced in and sourced
   at Scholl (2019a).*
   `Panoradio data set` `Material`
   `Scholl (2019a)` is citation debris left by the parser. Not an entity.
6. *In the original work classifying this dataset the authors found at a best
   performance of approximately 98% using a ResNet with 41 layers and 1.4
   million parameters.*
   `ResNet` `Method` · `this dataset=Panoradio data set` `Material` ·
   `ResNet` `evaluate-for` `this dataset=Panoradio data set`
   Rule 3: write the reference and its referent. Rule 5: layers and parameter
   counts are values.
7. *As a more fair comparison using just our CNN, we can see that when trained
   on the raw signal the accuracy is 48.4% at 25 dB and then degrades slowly
   with decreasing logarithmic SNR, ending in an accuracy of 28.4%.*
   `CNN` `Method` · `raw signal` `Material` · `accuracy` `Metric` ·
   `CNN` `evaluate-for` `raw signal` · `accuracy` `used-for` `CNN`
   Mark an entity once, though it appears twice.
8. *In summary, the MSPE CNN outperformed both the signal and spectrogram
   CNNs with an average test accuracy of 94.2%, 48.4%, and 81.5%,
   respectively.*
   `MSPE CNN` `Method` · `spectrogram CNNs` `Method` ·
   `average test accuracy` `Metric` ·
   `MSPE CNN` `compare` `spectrogram CNNs` ·
   `average test accuracy` `used-for` `MSPE CNN`
   "the signal CNN" is not a contiguous span. Skip what you cannot quote.
9. *Variants of Shannon entropy (e.g., Renyi entropy , joint entropy ) have
   been used to measure the information content of specific random variables
   in signals processing , quantum physics Van Herstraeten and Cerf (2021),
   finance Bill and many other application spaces.*
   `Shannon entropy` `OtherScientificTerm` · `Renyi entropy`
   `OtherScientificTerm` · `joint entropy` `OtherScientificTerm` ·
   `Renyi entropy` `hyponym-of` `Shannon entropy` ·
   `joint entropy` `hyponym-of` `Shannon entropy`
   The names after "quantum physics" and "finance" are more citation debris.
10. *More sophisticated modulation/demodulation schemes will be introduced in
    Section 5, where we show that permutation entropy serves as a high
    fidelity input to a convolution neural network which classifies signals
    by modulation mode.*
    `permutation entropy` `OtherScientificTerm` ·
    `convolution neural network` `Method` ·
    `permutation entropy` `used-for` `convolution neural network`

## Two sentences to leave empty

*PE is a function of the relative positions of the entries of x to one
another, and is thus amplitude agnostic.* Mark `PE` `OtherScientificTerm`.
Nothing else: "entries of x" and "amplitude" are not named entities here.

*In Fig. 2a we show an example permutation (k = 2) with n = 3 and τ = 2 in a
time series of length t = 9.* Leave it empty. `n`, `τ`, `t`, `k` are bare
symbols and their values. Rule 6.
