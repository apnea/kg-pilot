"""The TEI adapter (contract/README.md, section 1): GROBID's TEI to
``sentences.json``, and the text rules it leans on (``kgp.textsplit``)."""

from __future__ import annotations

from pathlib import Path

import kgp_contract as kc
import pytest

from kgp.errors import HarnessError
from kgp.tei import tei_to_document
from kgp.textsplit import (
    clean,
    looks_like_front_matter,
    looks_like_text,
    merged_heading,
    split_sentences,
)

SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
 <teiHeader>
  <fileDesc>
   <titleStmt>
    <title level="a" type="main">Ordinal patterns in short noise series: a worked example</title>
    <funder ref="#x"><orgName>Battelle</orgName></funder>
   </titleStmt>
   <publicationStmt><publisher/>
    <date type="published" when="2024-07-18">18 Jul 2024</date></publicationStmt>
   <sourceDesc>
    <biblStruct status="extracted">
     <analytic>
      <title>Ordinal patterns in short noise series</title>
      <author><persName><forename type="first">Ada</forename><surname>Lovelace</surname></persName>
        <affiliation><orgName>Analytical Engines Ltd</orgName></affiliation></author>
      <author><persName><forename>Alan</forename><surname>Turing</surname></persName></author>
      <author><persName><forename>Alan</forename><surname>Turing</surname></persName></author>
     </analytic>
     <monogr><idno type="DOI">10.1000/xyz123</idno><idno type="MD5">ABC</idno>
      <idno type="arXiv">arXiv:2312.00964v3[cs.IT]</idno></monogr>
    </biblStruct>
   </sourceDesc>
  </fileDesc>
  <profileDesc>
   <textClass><keywords><term>Signal Analysis</term><term>Entropy</term></keywords></textClass>
   <abstract>
    <div>
     <p><s>Permutation entropy counts the ordinal patterns hidden in a time series.</s>
        <s>We compare it with sample entropy on three synthetic datasets.</s></p>
    </div>
   </abstract>
  </profileDesc>
 </teiHeader>
 <text xml:lang="en">
  <body>
   <div>
    <p>Ada Lovelace, Alan Turing. Analytical Engines Ltd.
       arXiv:2312.00964v3 [cs.IT] 18 Jul 2024.</p>
    <div>
     <head>Abstract</head>
     <p><s>Permutation entropy counts the ordinal patterns hidden in a time series.</s>
        <s>We compare it with sample entropy on three synthetic datasets.</s>
        <s>An extra sentence that the header abstract does not have.</s></p>
    </div>
    <div>
     <head n="1">Introduction</head>
     <p><s>Bandt and Pompe <ref type="bibr" target="#b0">[1]</ref> introduced permutation entropy
           with embedding dimension m and delay tau.</s>
        <s>It is defined <formula xml:id="f0" type="inline">H = -&#8721; p log p</formula> for a
           series of length N<footnote>We use natural logarithms here.</footnote>.</s>
        <s>See <ref type="bibr">[2]</ref> and <ref type="bibr">[3]</ref> also.</s>
        <s>We use m &#8712; <ref type="bibr">[3,</ref> <ref type="bibr">4,</ref>
           <ref type="bibr">5]</ref> and delay tau &#8712;
           <ref type="bibr" target="#b1">[1, 2]</ref>.</s>
        <s>The method was introduced in <ref type="bibr" target="#b0">Bandt and Pompe (2002)</ref>
           and has applications<ref type="bibr" target="#b2">[4]</ref>;
           <ref type="bibr" target="#b3">[5]</ref>;<ref type="bibr" target="#b4">[6]</ref>
           ranging from finance to medicine.</s>
     </p>
     <p>Shannon entropy was introduced in 1948. Fig. 2 shows the result! Do you agree?
        &#8220;Yes,&#8221; she said. <note place="foot" n="1">A footnote that goes away.</note>The
        method follows J. Smith et al. It costs 3.14 on average.</p>
     <p>x = ( w 1 5,.4 (x)</p>
     <p>1</p>
    </div>
    <div>
     <head n="2">Experiments</head>
     <p><s>It was evaluated on logistic maps, on noisy sinusoids and on sunspot counts.</s>
        <s>Forecast error dropped by eight percent when the delay was tuned.</s></p>
     <figure xml:id="fig_1"><head>Fig. 1 :</head><label>1</label>
      <figDesc><div><p><s>(a) Time series and permutation.(b)</s>
        <s>Histogram of permutation patterns for t = 3.</s></p></div></figDesc>
      <graphic type="bitmap" url="fig1.png"/></figure>
     <figure xml:id="fig_2"><head>Fig. 2</head><label>2</label>
      <figDesc>Figure 2: Accuracy of the method against the series length.</figDesc>
      <graphic type="bitmap" url="fig2.png"/></figure>
     <figure xml:id="fig_3"><head>Fig. 3</head><label>3</label>
      <graphic type="bitmap" url="fig3.png"/></figure>
     <list><item>We tried three window sizes in the first run.</item>
      <item>The second run used a longer window for every series.</item></list>
     <table xml:id="tab_1"><head>Table 1</head>
      <figDesc>Results for m = 3 and m = 4 on every dataset.</figDesc></table>
    </div>
    <div><head n="3">Related Work</head>
     <p><s>Bandt and Pompe introduced permutation entropy in 2002 for time series.</s></p></div>
    <div><head>Acknowledgements</head>
     <p><s>We thank the reviewers for comments that improved the paper.</s></p></div>
   </div>
  </body>
  <back>
   <div type="references"><head>References</head>
    <listBibl>
     <biblStruct xml:id="b0"><analytic>
      <title>Permutation entropy: a natural complexity measure for time series</title>
      <author><persName><forename>C</forename><surname>Bandt</surname></persName></author>
      <author><persName><forename>B</forename><surname>Pompe</surname></persName></author>
     </analytic>
     <monogr><title level="j">Physical review letters</title>
      <imprint><biblScope unit="volume">88</biblScope>
       <date type="published" when="2002">2002</date></imprint></monogr></biblStruct>
     <biblStruct xml:id="b1"><analytic><title>Another paper</title></analytic>
      <monogr><title level="j">Some journal</title></monogr></biblStruct>
    </listBibl>
   </div>
  </back>
 </text>
</TEI>
"""
PAPER = "2312.00964v3"
PROSE_PARAGRAPH = (
    "Shannon entropy was introduced in 1948.",
    "Fig. 2 shows the result!",
    "The method follows J. Smith et al. It costs 3.14 on average.",
)
FRONT_MATTER = (
    "Ada Lovelace, Alan Turing.",
    "Analytical Engines Ltd. arXiv:2312.00964v3 [cs.IT] 18 Jul 2024.",
)


#: The byline words of the TEI samples' headers.
VOCAB = frozenset({"ada", "lovelace", "alan", "turing", "analytical", "engines", "ltd"})


def parse(xml: str = SAMPLE, version: str = "0.9.1"):
    return tei_to_document(xml, f"{PAPER}.pdf", version, record_dropped=True)


def kinds(doc):
    return [sentence["kind"] for sentence in doc["sentences"]]


def texts(doc, kind):
    return [sentence["text"] for sentence in doc["sentences"] if sentence["kind"] == kind]


def section_of(doc, sentence):
    return next(s["name"] for s in doc["sections"] if s["section_id"] == sentence["section_id"])


@pytest.fixture(scope="module")
def parsed():
    return parse()


def test_the_document_passes_the_contract(parsed):
    doc, stats = parsed
    assert kc.validate_sentences(doc) == []
    assert (doc["paper_id"], doc["source_file"]) == (PAPER, f"{PAPER}.pdf")
    assert doc["title"] == "Ordinal patterns in short noise series: a worked example"
    assert doc["parser"] == {"name": "grobid", "version": "0.9.1+mixed"}
    numbers = [int(s["sent_id"].rsplit("S", 1)[1]) for s in doc["sentences"]]
    assert numbers == list(range(1, len(doc["sentences"]) + 1))
    assert all(s["sent_id"].startswith(f"{PAPER}-S") for s in doc["sentences"])
    assert stats["sentences"] == 31 and stats["sections"] == 6
    assert stats["by_source"] == {"tei": 13, "adapter": 5}


def test_meta_from_the_header(parsed):
    meta = parsed[0]["meta"]
    assert meta == {
        "doi": "10.1000/xyz123",
        "arxiv_id": PAPER,
        "year": 2024,
        "authors": ["Ada Lovelace", "Alan Turing"],
    }


def test_title_and_abstract(parsed):
    doc, _ = parsed
    assert doc["sentences"][0] == {
        "sent_id": f"{PAPER}-S0001",
        "section_id": "ABS",
        "kind": "title",
        "text": "Ordinal patterns in short noise series: a worked example",
    }
    assert texts(doc, "abstract") == [
        "Permutation entropy counts the ordinal patterns hidden in a time series.",
        "We compare it with sample entropy on three synthetic datasets.",
        "An extra sentence that the header abstract does not have.",
    ]
    assert {s["section_id"] for s in doc["sentences"] if s["kind"] == "abstract"} == {"ABS"}
    assert doc["sections"][0] == {"section_id": "ABS", "name": "Abstract", "number": None}


def test_citation_calls_formulas_and_footnotes_are_removed(parsed):
    doc, stats = parsed
    prose = texts(doc, "prose")
    assert (
        "Bandt and Pompe introduced permutation entropy with embedding dimension m and delay tau."
        in prose
    )
    assert "It is defined for a series of length N." in prose
    assert (
        "The method was introduced in and has applications; ranging from finance to medicine."
        in prose
    )
    assert "See and also." in [reason_text for _, _, reason_text in stats["dropped"]]  # three words
    for call in ("[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[1, 2]", "Bandt and Pompe (2002)"):
        assert call not in "".join(prose), call


def test_a_parameter_list_tagged_as_a_citation_stays(parsed):
    doc, _ = parsed
    prose = texts(doc, "prose")
    assert "We use m ∈ [3, 4, 5] and delay tau ∈." in prose
    # one with a target is a citation and goes, like any other
    assert not any("[1, 2]" in text for text in prose)


def test_prose_without_sentence_elements_is_split_by_the_adapter(parsed):
    doc, _ = parsed
    for piece in PROSE_PARAGRAPH:
        assert piece in texts(doc, "prose"), piece
    assert "Do you agree?" not in texts(doc, "prose")  # three words: dropped


def test_lines_that_are_only_formula_remains_are_dropped(parsed):
    doc, stats = parsed
    everything = [sentence["text"] for sentence in doc["sentences"]]
    assert "x = ( w 1 5,.4 (x)" not in everything and "1" not in everything
    assert [reason for reason, _, _ in stats["dropped"]].count("unusable") == 1


def test_front_matter_is_other_and_body_abstract_duplicates_are_dropped(parsed):
    doc, stats = parsed
    front = [s for s in doc["sentences"] if s["section_id"] is None]
    assert [s["text"] for s in front] == list(FRONT_MATTER)
    assert {s["kind"] for s in front} == {"other"} and stats["front_matter"] == 2
    assert [reason for reason, _, _ in stats["dropped"]].count("duplicate") == 2
    assert (
        texts(doc, "abstract").count(
            "Permutation entropy counts the ordinal patterns hidden in a time series."
        )
        == 1
    )


def test_headings_start_sections(parsed):
    doc, _ = parsed
    headings = [(s["text"], s["section_id"]) for s in doc["sentences"] if s["kind"] == "heading"]
    assert headings == [
        ("Abstract", "ABS"),
        ("Introduction", "SEC8"),
        ("Experiments", "SEC16"),
        ("Related Work", "SEC25"),
        ("Acknowledgements", "SEC27"),
        ("References", "SEC29"),
    ]
    sections = {section["section_id"]: section for section in doc["sections"]}
    assert sections["SEC8"] == {"section_id": "SEC8", "name": "Introduction", "number": "1"}
    assert sections["SEC25"] == {"section_id": "SEC25", "name": "Related Work", "number": "3"}
    assert sections["SEC27"]["number"] is None
    for sentence in doc["sentences"]:
        if sentence["kind"] == "prose":
            assert section_of(doc, sentence) in {
                "Introduction",
                "Experiments",
                "Related Work",
                "Acknowledgements",
            }


def test_captions_references_and_lists(parsed):
    doc, _ = parsed
    assert texts(doc, "caption") == [
        "(a) Time series and permutation.(b)",
        "Histogram of permutation patterns for t = 3.",
        # the next one has no <s>, so it is the adapter's split
        "Figure 2: Accuracy of the method against the series length.",
        "Results for m = 3 and m = 4 on every dataset.",
    ]
    references = [s for s in doc["sentences"] if s["kind"] == "reference"]
    assert [s["text"] for s in references] == [
        "Permutation entropy: a natural complexity measure for time series C Bandt B Pompe "
        "Physical review letters 88 2002",
        "Another paper Some journal",
    ]
    assert {section_of(doc, s) for s in references} == {"References"}
    assert "Fig. 3" not in texts(doc, "caption")  # a head that is only a label is no caption
    listed = [s for s in doc["sentences"] if s["kind"] == "other" and s["section_id"] == "SEC16"]
    assert [s["text"] for s in listed] == [
        "We tried three window sizes in the first run.",
        "The second run used a longer window for every series.",
    ]


def test_in_scope_ids(parsed):
    doc, _ = parsed
    scope = kc.scope_ids(doc)
    kept = [s for s in doc["sentences"] if s["sent_id"] in scope]
    assert all(s["kind"] in ("abstract", "prose") for s in kept)
    assert not any(section_of(doc, s) in ("Related Work", "Acknowledgements") for s in kept)
    assert all(s["kind"] not in ("title", "heading", "caption", "reference", "other") for s in kept)
    assert scope == [f"{PAPER}-S{number:04d}" for number in (2, 3, 7, *range(9, 16), 17, 18)]


def test_without_sentence_elements_the_adapter_splits_and_says_so():
    doc, stats = parse(SAMPLE.replace("<s>", "").replace("</s>", ""))
    assert doc["parser"]["version"] == "0.9.1+split"
    assert stats["by_source"] == {"adapter": 17}  # "(b)" no longer starts its own caption
    prose = texts(doc, "prose")
    assert (
        "Bandt and Pompe introduced permutation entropy with embedding dimension m and delay tau."
        in prose
    )
    # "N." before a capital letter reads as an initial, so the adapter keeps the two together
    assert "It is defined for a series of length N. See and also." in prose
    assert all(piece in prose for piece in PROSE_PARAGRAPH)


def test_the_parser_says_when_every_sentence_came_from_grobid():
    xml = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>
      <title>A paper</title></titleStmt></fileDesc></teiHeader>
      <text><body><div><head n="1">Introduction</head>
      <p><s>One sentence that is long enough to be kept here.</s>
         <s>Another sentence that is also long enough to keep.</s></p>
      </div></body></text></TEI>"""
    doc, stats = tei_to_document(xml, "p.pdf", "0.8.2")
    assert doc["parser"]["version"] == "0.8.2+sentences"
    assert stats["by_source"] == {"tei": 2}


def test_a_body_without_any_head_leaves_its_paragraphs_as_prose():
    xml = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>
      <title>A letter</title></titleStmt></fileDesc></teiHeader>
      <text><body><div>
      <p>Some authors from somewhere wrote this short letter for you.</p>
      <p>It has no section headings at all in its whole body.</p>
      </div></body></text></TEI>"""
    doc, _ = tei_to_document(xml, "letter.pdf", "0.9.1")
    assert [(s["kind"], s["section_id"]) for s in doc["sentences"]] == [
        ("title", "ABS"),
        ("prose", None),
        ("prose", None),
    ]


MERGED = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>
  <title>A paper</title></titleStmt>
  <sourceDesc><biblStruct><analytic>
  <author><persName><forename>Ada</forename><surname>Lovelace</surname></persName>
  <affiliation><orgName>Analytical Engines Ltd</orgName></affiliation></author>
  <author><persName><forename>Alan</forename><surname>Turing</surname></persName></author>
  </analytic></biblStruct></sourceDesc></fileDesc></teiHeader>
  <text><body>
   <div>
    <p>Ada Lovelace and Alan Turing. Analytical Engines Ltd, London. ada@analytical.example</p>
    <p><s>1 Introduction Plasma turbulence drives the transport of energy.</s>
       <s>It does so across many scales at once.</s></p>
    <p><s>Background ideas come from earlier work on the subject.</s></p>
    <p><s>2 Method Overview We adopt a simple model of the system.</s></p>
    <div><head n="3">Results</head>
     <p><s>4 Discussion The results hold for every dataset we tried here.</s></p>
     <p><s>2.1 Windowing The signal is cut into windows first.</s>
        <s>2 GHz signals were used in every run.</s></p>
    </div>
   </div>
  </body></text></TEI>"""


def test_a_heading_merged_into_its_paragraph_still_starts_the_section():
    doc, stats = tei_to_document(MERGED, "p.pdf", "0.9.1")
    assert kc.validate_sentences(doc) == []
    assert stats["merged_headings"] == 3 and stats["front_matter"] == 2
    sections = {s["section_id"]: (s["name"], s["number"]) for s in doc["sections"]}
    headings = [(s["text"], s["section_id"]) for s in doc["sentences"] if s["kind"] == "heading"]
    assert [name for name, _ in headings] == [
        "Introduction",
        "Method Overview",
        "Results",
        "Discussion",
    ]
    assert [sections[sid] for _, sid in headings] == [
        ("Introduction", "1"),
        ("Method Overview", "2"),
        ("Results", "3"),
        ("Discussion", "4"),  # follows the last heading's number
    ]
    kinds = [
        (s["kind"], s["text"]) for s in doc["sentences"] if s["kind"] not in ("heading", "title")
    ]
    assert kinds[:2] == [
        ("other", "Ada Lovelace and Alan Turing."),  # a byline: the header names her
        ("other", "Analytical Engines Ltd, London. ada@analytical.example"),
    ]
    assert kinds[2] == ("prose", "Plasma turbulence drives the transport of energy.")
    assert ("prose", "Background ideas come from earlier work on the system.") not in kinds
    assert ("prose", "Background ideas come from earlier work on the subject.") in kinds
    assert ("prose", "2 GHz signals were used in every run.") in kinds  # not a heading
    assert ("prose", "2.1 Windowing The signal is cut into windows first.") in kinds
    introduction = next(s["section_id"] for s in doc["sections"] if s["name"] == "Introduction")
    assert [s["text"] for s in doc["sentences"] if s["section_id"] == introduction] == [
        "Introduction",
        "Plasma turbulence drives the transport of energy.",
        "It does so across many scales at once.",
        "Background ideas come from earlier work on the subject.",  # a sentence, not a heading
    ]


@pytest.mark.parametrize(
    ("text", "last", "seen", "expected"),
    [
        (
            "1 Introduction Plasma turbulence drives it.",
            None,
            False,
            ("Introduction", "1", "Plasma turbulence drives it."),
        ),
        (
            "3 Results and Discussion In this work",
            "2.2",
            True,
            ("Results and Discussion", "3", "In this work"),
        ),
        ("2 Method the encoder takes", "1", True, ("Method", "2", "the encoder takes")),
        ("Results show that it works.", None, False, None),
        ("Introduction of new methods changed that.", None, False, None),
        ("2 GHz signals show that", "1", True, None),  # neither a section word nor the next number
        (
            "4 Experiments We test it.",
            "9",
            True,
            ("Experiments", "4", "We test it."),
        ),  # a section word
        ("3D printing is", None, False, None),
        ("In 2001 Smith showed", None, False, None),
        ("4 Discussion", "3", True, ("Discussion", "4", "")),  # a heading on its own
        ("", None, False, None),
        (
            "2 Unusual Title Here comes the text",
            "1",
            True,
            ("Unusual Title", "2", "Here comes the text"),
        ),
    ],
)
def test_merged_heading(text, last, seen, expected):
    assert merged_heading(text, last, seen) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ada Lovelace, Alan Turing.", True),  # the header's names
        ("Analytical Engines Ltd, London.", True),  # the header's affiliation
        ("ada@analytical.example or twitter handle", True),  # an e-mail address
        ("arXiv:2312.00964v3 [cs.IT] 18 Jul 2024", True),
        ("© 2024 the authors. Published by ACM.", True),
        ("Department of Physics, University of Nowhere", True),  # no sentence end, not a sentence
        ("18 Jul 2024", True),
        ("Plasma turbulence drives the transport of energy.", False),
        ("The Shannon entropy H of a signal is defined as", False),  # a sentence cut by a formula
        ("Results on three datasets are reported in Table 2.", False),
    ],
)
def test_looks_like_front_matter(text, expected):
    assert looks_like_front_matter(text, VOCAB) is expected


def test_a_missing_title_falls_back_to_the_file_stem():
    xml = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>
      </titleStmt></fileDesc></teiHeader><text><body><div><head>One</head>
      <p><s>This is the only sentence of the whole paper right here.</s></p>
      </div></body></text></TEI>"""
    doc, _ = tei_to_document(xml, "A Great Paper (final).pdf", "0.9.1")
    assert doc["paper_id"] == "a-great-paper-final"  # the stem, without ".pdf"
    assert doc["title"] == "a-great-paper-final"


def test_an_unparseable_document_is_a_harness_error():
    with pytest.raises(HarnessError, match="not well-formed"):
        tei_to_document("<TEI><text>", "p.pdf", "0.9.1")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One sentence. Two sentences!", ["One sentence.", "Two sentences!"]),
        ("Is this a question? Yes it is.", ["Is this a question?", "Yes it is."]),
        (
            "We use Fig. 2 and Tab. 3 here. Then we stop.",
            ["We use Fig. 2 and Tab. 3 here.", "Then we stop."],
        ),
        (
            "It was shown by J. Smith et al. in 2001. It holds.",
            ["It was shown by J. Smith et al. in 2001.", "It holds."],
        ),
        ("Cost is 3.14 on average. It is fine.", ["Cost is 3.14 on average.", "It is fine."]),
        ("No break inside U.S. data. But here.", ["No break inside U.S. data.", "But here."]),
        ("Trailing dots... A new sentence.", ["Trailing dots...", "A new sentence."]),
        ("Lowercase follows. and nothing breaks", ["Lowercase follows. and nothing breaks"]),
        ("", []),
        ("No terminal punctuation", ["No terminal punctuation"]),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("introduced   by\n\n   to", "introduced by to"),
        ("applications ; ; ; ranging", "applications; ranging"),
        ("value , and , more", "value, and, more"),
        ("  a  b  ", "a b"),
    ],
)
def test_clean(raw, expected):
    assert clean(raw) == expected


def test_clean_puts_no_space_before_punctuation():
    assert clean("a , b ; c : d . e ) f") == "a, b; c: d. e) f"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("This is a real sentence here.", True),
        ("PE is used for this.", True),
        ("x = ( w 1 5,.4 (x)", False),
        ("π(x) := a 1 a 2 . . .", False),
        ("1", False),
        ("a t,", False),
        (", x t ) ∈ R t, where things are", True),
    ],
)
def test_looks_like_text(text, expected):
    assert looks_like_text(text) is expected


REAL_SAMPLE = Path("/tmp/opencode/kgp/a3/2312.00964v3.segmentSentences.tei.xml")


@pytest.mark.skipif(not REAL_SAMPLE.is_file(), reason="no live GROBID sample on this machine")
def test_a_real_grobid_output_parses():
    doc, stats = tei_to_document(REAL_SAMPLE.read_bytes(), f"{PAPER}.pdf", "0.9.1")
    assert kc.validate_sentences(doc) == []
    assert doc["title"] == "Permutation Entropy for Signal Analysis"
    assert doc["meta"]["arxiv_id"] == PAPER
    assert stats["by_kind"]["reference"] == 29
    assert stats["by_kind"]["caption"] == 15
    assert stats["by_source"]["tei"] > 200 and stats["by_source"].get("adapter", 0) == 0
    assert doc["parser"]["version"] == "0.9.1+sentences"
    names = [section["name"] for section in doc["sections"]]
    assert "Introduction" in names and "Acknowledgements" in names and "References" in names
    scope = kc.scope_ids(doc)
    assert 150 < len(scope) < stats["sentences"]
    prose = " ".join(s["text"] for s in doc["sentences"] if s["kind"] == "prose")
    assert "MSPE for n ∈ [3,4,5,6,7] and τ ∈ [1,5,10,15,20,30,40,50]" in prose
