# Part B: what you do, column by column

Part B is your part of the pilot: about five hours in total, none of it at a
computer for more than an hour at a time. Everything mechanical around your
work is already built and tested.

| Touch | What you do | Time | When |
|---|---|---|---|
| B1 | Tell me the folder with the 10 PDFs | 1 min | first |
| B2 | Optional: close the game and the editor, for ~0.6 GB more GPU memory | 1 min | before the bench |
| B3 | Mark two papers, guided by `schema/guidelines.md` | 3–4 h | after the sheets exist |
| B4 | Grade one sheet of extracted facts | 1–2 h | after all stacks have run |

---

## B1. The papers

Name the folder. I copy the PDFs into `corpus/` (gitignored), parse them all
with GROBID, run the parse quality check, and pick the roles: two papers
become **gold** (the ones you will mark), one becomes **dev** (used to tune
stack s1 only), the other seven are test papers. The default pick is the two
papers with the most in-scope sentences; you can name two instead.

If you prefer, copy them yourself:

```bash
cp /your/folder/*.pdf /home/pete/src/kg-pilot/corpus/
```

## B2. GPU headroom (optional)

The measured free VRAM is 4,354 MiB, which is enough for every stack. About
1.1 GiB of the 3.7 GiB in use belongs to desktop applications, the largest
being the Civ4 game under Bottles (360 MiB) and VSCodium's GPU process
(277 MiB). Closing those before the bench adds headroom. Nothing to stop:
`ollama` holds no model.

## B3. Marking the two gold papers

### Getting your sheets

After the papers are parsed and the roles are picked, I run, for each gold
paper:

```bash
make scope PAPER=<paper_id>
```

which writes three files:

| File | What it is | In git |
|---|---|---|
| `gold/<paper>.scope.txt` | the sentences you are asked to mark, one id per line | yes |
| `gold/sheets/<paper>.xlsx` | your working sheet, with the sentence text filled in | no |
| `gold/sheets/<paper>.csv` | the same sheet as CSV, if you prefer a text editor | no |

Open the xlsx in LibreOffice (or the csv anywhere). The columns:

| Column | Filled already? | What you type |
|---|---|---|
| `paper_id`, `sent_id` | yes | leave as is |
| `section`, `sentence` | yes | the sentence you are marking; do not edit |
| `subject` | no | the first entity, exactly as the sentence spells it |
| `subject_type` | no | one of the eight types (drop-down in the xlsx) |
| `relation` | no | the relation label, or empty for an entity with no relation |
| `object`, `object_type` | no | the second entity, same rules |
| `note` | no | doubts, in your own words |

The shape of a filled sheet is in `docs/part-b/mark-sheet-template.csv`.

### The rules, in short

The full rule book is `schema/guidelines.md` — one page, eight rules, ten
worked examples quoted from a real paper. The rules that decide most rows:

1. Copy the entity exactly as the sentence spells it. Drop a leading "the".
   Leave out a bracketed abbreviation: *permutation entropy (PE)* is marked
   `permutation entropy`; when only *PE* appears, mark `PE`.
2. A reference is written `phrase=referent`, for example
   `this dataset=Panoradio data set`. Never write a bare pronoun.
3. Mark what the sentence states, nothing else. No cross-sentence inference.
4. Values (`30 epochs`, `94.2%`) are not entities; the names of quantities
   (`batch size`, `accuracy`) are.
5. Generic words ("the model", "the data", "results", bare symbols like `n`)
   are not entities.
6. Concept or Method: a quantity computed *from* data is a `Concept`; an
   algorithm that *processes* data is a `Method`.
7. When in doubt, leave it out, and mention the doubt in `note`.

There is one row per relation; an entity that takes part in no relation gets
its own row with `relation` and `object` empty. Every entity appears at
least once, even if only as an argument of another row.

### Checking your work

```bash
make gold-import SHEET=gold/sheets/<paper>.xlsx
```

validates every row (the entity must be an exact substring of its sentence,
labels must exist, a relation row needs both endpoints) and writes
`gold/<paper>.gold.csv` without the sentence text. Bad rows are listed by
line number and nothing is written until they are fixed.

### Time

About 150–220 in-scope sentences per paper, at 15–20 seconds a sentence:
three to four hours for both papers. Split it; mark one paper per sitting.

---

## B4. Grading the extracted facts

After all three stacks have run on all ten papers, I run:

```bash
make grading EXPS=s1,s2,s3
```

which writes `out/grading/grading_sheet.xlsx` (+ `.csv` and a `sample` sheet
stating the seed and the frame sizes). It is a **seeded sample**, not
everything: per stack, up to 80 labelled triples and up to 30 unlabelled
raw edges. On the two stand-in papers the sheet had 258 rows; expect a
similar size on ten papers.

You fill two columns:

| Column | Values | Meaning |
|---|---|---|
| `verdict` | accept / reject / unsure (drop-down) | accept: the sentence states this fact. reject: it does not, or the text is garbled. unsure: you cannot tell |
| `note` | free text | anything worth remembering |

Each row shows the subject, the relation label (or the raw phrase, marked
`kind = raw`), the object, and the sentence it came from. A fact found by
several stacks appears once and counts for each of them.

When you are done, tell me. `kgp-eval score` reads the sheet and computes
graded precision per stack, mapped facts and raw edges reported separately,
each with its 95% interval, its graded count and the frame size it was
drawn from. A stack with fewer than 30 graded rows is reported as too small
to compare.

---

## What happens after

I run the scoring, the statistics and the decision rule (`kgp-eval decide`),
write the results note into `~/src/research/notes/`, and close the plan. You
get: which stack won, by how much, where it failed, and what breaks at
1,000 papers.

---

## Template

`docs/part-b/mark-sheet-template.csv` shows the marking columns with four
example rows (the sentence texts are synthetic). It is for reference only:
your real sheets come from `make scope`, and `make gold-import` reads the
sheet you filled, not this template.
