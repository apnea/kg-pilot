"""Tests for kgp-contract. Run from the harness environment: ``make test``."""

import copy
import json
import os
import shutil

import pytest

import kgp_contract as c

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def fixture_path(name):
    return os.path.join(FIXTURES, name)


@pytest.fixture(scope="module")
def doc():
    return c.load_sentences(fixture_path("standin_00.sentences.json"))


@pytest.fixture(scope="module")
def idx(doc):
    return c.sentence_index(doc)


@pytest.fixture(scope="module")
def schema():
    return c.load_schema(fixture_path("schema_min.json"))


# ---------------------------------------------------------------- sentences


def test_sentences_fixture_is_valid(doc):
    assert c.validate_sentences(doc) == []
    assert len(doc["sentences"]) == 10
    assert doc["sentences"][4]["sent_id"] == "standin_00-S0005"


def test_sentences_problems_are_collected(doc):
    broken = copy.deepcopy(doc)
    broken["sentences"][1]["kind"] = "paragraph"
    broken["sentences"][2]["sent_id"] = broken["sentences"][1]["sent_id"]
    broken["sentences"][3]["text"] = "two\nlines"
    broken["sentences"][4]["section_id"] = "NOPE"
    problems = c.validate_sentences(broken)
    joined = " | ".join(problems)
    assert "kind 'paragraph'" in joined
    assert "duplicate sent_id" in joined
    assert "line break" in joined
    assert "unknown section_id 'NOPE'" in joined


def test_sentence_numbers_must_increase(doc):
    broken = copy.deepcopy(doc)
    broken["sentences"][5]["sent_id"] = "standin_00-S0005"
    joined = " | ".join(c.validate_sentences(broken))
    assert "must increase" in joined
    assert "does not start with paper_id" not in joined  # id shape is fine


def test_sent_id_must_carry_the_paper_id(doc):
    broken = copy.deepcopy(doc)
    broken["sentences"][0]["sent_id"] = "other-S0001"
    joined = " | ".join(c.validate_sentences(broken))
    assert "does not start with paper_id" in joined


def test_slug_and_ids():
    assert c.slugify("2312.00964v3") == "2312.00964v3"
    assert c.slugify("  A Great Paper (final).pdf ") == "a-great-paper-final-pdf"
    assert c.make_sent_id("p", 7) == "p-S0007"
    assert c.make_sent_id("p", 12345) == "p-S12345"


def test_new_document_roundtrip(tmp_path):
    document = c.new_document("p", "Title", "p.pdf", "grobid", "0.8")
    c.add_section(document, "ABS", "Abstract")
    first = c.add_sentence(document, "ABS", "abstract", "One  sentence,\nfolded.")
    assert first == "p-S0001"
    assert document["sentences"][0]["text"] == "One sentence, folded."
    path = str(tmp_path / "nested" / "p.sentences.json")
    c.write_sentences(document, path)
    assert c.load_sentences(path)["sentences"][0]["text"] == "One sentence, folded."


def test_load_sentences_rejects_bad_file(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"paper_id": "p"}), encoding="utf-8")
    with pytest.raises(c.ContractError) as caught:
        c.load_sentences(str(path))
    assert "missing key: title" in str(caught.value)


# --------------------------------------------------------------- assertions


def test_assertion_fixture_is_valid(idx, schema):
    rows = c.read_assertions(fixture_path("standin_00.assertions.jsonl"), idx, schema)
    assert c.summarize(rows) == {"entity": 3, "relation": 3, "coref": 1}
    assert all(row["stack"] == "" for row in rows)


def _row(idx, **changes):
    start = idx["standin_00-S0005"].index("delay")
    row = c.entity(
        "standin_00", "standin_00-S0005", "t", "delay", "OtherScientificTerm", start, start + 5
    )
    row.update(changes)
    return row


def test_offset_mismatch_is_a_problem(idx, schema):
    wrong = _row(idx)  # "delay"
    wrong["subject_end"] += 1  # now selects "delay " with its space
    assert c.validate_assertion(wrong, idx, schema) == [
        "subject offsets select 'delay ', the row says 'delay'"
    ]
    beyond = _row(idx)
    beyond["subject_end"] = 999
    assert c.validate_assertion(beyond, idx, schema) == ["subject offsets run past the sentence"]


def test_surface_text_must_be_in_the_sentence(idx, schema):
    row = c.entity("standin_00", "standin_00-S0005", "t", "delay parameter", "OtherScientificTerm")
    joined = " | ".join(c.validate_assertion(row, idx, schema))
    assert "'delay parameter' is not in the sentence" in joined
    assert c.validate_assertion(row, None, schema) == []  # no sentences, no check


def test_unknown_labels_are_problems(idx, schema):
    row = _row(idx, subject_type="Gadget")
    assert "subject_type 'Gadget' is not in the schema" in c.validate_assertion(row, idx, schema)
    rel = c.relation(
        "standin_00", "standin_00-S0005", "t", "delay", "tau", predicate="has", raw_predicate="has"
    )
    joined = " | ".join(c.validate_assertion(rel, idx, schema))
    assert "predicate 'has' is not in the schema" in joined
    assert c.validate_assertion(rel, idx, None) == []  # without a schema any label passes


def test_unknown_and_missing_keys(idx, schema):
    row = _row(idx, confidence=0.9)
    assert c.validate_assertion(row, idx, schema) == ["unknown keys: confidence"]
    del row["score"]
    assert c.validate_assertion(row, idx, schema) == ["missing keys: score"]
    assert c.validate_assertion("not a dict", idx, schema) == ["row is not an object"]


def test_stack_is_required_only_when_asked(idx, schema):
    row = _row(idx)
    assert c.validate_assertion(row, idx, schema) == []
    assert c.validate_assertion(row, idx, schema, require_stack=True) == ["stack must not be empty"]


def test_coref_rules(idx, schema):
    good = c.coref(
        "standin_00", "standin_00-S0007", "t", "It", "permutation entropy", "standin_00-S0005"
    )
    assert c.validate_assertion(good, idx, schema) == []
    same_sentence = c.coref("standin_00", "standin_00-S0007", "t", "sinusoids", "noisy sinusoids")
    assert c.validate_assertion(same_sentence, idx, schema) == []
    typed = c.coref(
        "standin_00", "standin_00-S0007", "t", "It", "permutation entropy", "standin_00-S0005"
    )
    typed["predicate"] = "refers-to"
    assert "predicate fields must be empty on coref rows" in c.validate_assertion(
        typed, idx, schema
    )
    elsewhere = c.coref(
        "standin_00", "standin_00-S0007", "t", "It", "not in any sentence", "standin_00-S0005"
    )
    joined = " | ".join(c.validate_assertion(elsewhere, idx, schema))
    assert "object text 'not in any sentence' is not in the sentence" in joined


def test_object_sent_id_must_equal_sent_id_on_relations(idx, schema):
    row = c.relation("standin_00", "standin_00-S0005", "t", "delay", "tau", raw_predicate="and")
    row["object_sent_id"] = "standin_00-S0007"
    joined = " | ".join(c.validate_assertion(row, idx, schema))
    assert "object_sent_id must equal sent_id" in joined
    assert "unknown object_sent_id" not in joined


def test_relation_needs_a_raw_predicate(idx, schema):
    row = c.relation("standin_00", "standin_00-S0005", "t", "delay", "tau")
    assert "raw_predicate must not be empty on relation rows" in c.validate_assertion(
        row, idx, schema
    )


def test_score_bounds(idx, schema):
    out_of_range = c.validate_assertion(_row(idx, score=1.5), idx, schema)
    assert out_of_range == ["score must be null or a number from 0 to 1, got 1.5"]
    assert c.validate_assertion(_row(idx, score=True), idx, schema) == [
        "score must be null or a number from 0 to 1, got True"
    ]
    assert c.validate_assertion(_row(idx, score="0.9"), idx, schema) == [
        "score must be null or a number from 0 to 1, got '0.9'"
    ]
    assert c.validate_assertion(_row(idx, score=1), idx, schema) == []


def test_spans_go_together(idx, schema):
    half = _row(idx, subject_end=None)
    assert c.validate_assertion(half, idx, schema) == ["subject_start and subject_end go together"]
    backwards = _row(idx, subject_start=80, subject_end=74)
    assert c.validate_assertion(backwards, idx, schema) == [
        "subject offsets must satisfy 0 <= start < end, got 80:74"
    ]
    with pytest.raises(ValueError):
        c.entity("standin_00", "standin_00-S0005", "t", "delay", "OtherScientificTerm", 74, None)


def test_graph_mentions_prefer_the_resolved_one():
    row = c.relation(
        "standin_00", "standin_00-S0007", "t", "It", "logistic maps", raw_predicate="on"
    )
    assert c.graph_subject(row) == "It"
    row["subject_resolved"] = "permutation entropy"
    assert c.graph_subject(row) == "permutation entropy"
    assert c.graph_object(row) == "logistic maps"


def test_read_write_roundtrip(idx, schema, tmp_path):
    rows = c.read_assertions(fixture_path("standin_00.assertions.jsonl"), idx, schema)
    for row in rows:
        row["stack"] = "s1"
    path = str(tmp_path / "out" / "a.assertions.jsonl")
    c.write_assertions(rows, path, idx, schema, require_stack=True)
    again = c.read_assertions(path, idx, schema, require_stack=True)
    assert again == rows
    assert list(again[0]) == list(c.ROW_KEYS)
    with open(path, encoding="utf-8") as handle:
        assert len(handle.readlines()) == len(rows)


def test_read_reports_bad_lines_and_caps_message(idx, schema, tmp_path):
    path = tmp_path / "bad.jsonl"
    good = json.dumps(_row(idx))
    bad_rows = [good.replace('"OtherScientificTerm"', '"Gadget"')] * 30
    path.write_text("{not json}\n\n" + "\n".join(bad_rows) + "\n", encoding="utf-8")
    with pytest.raises(c.ContractError) as caught:
        c.read_assertions(str(path), idx, schema)
    message = str(caught.value)
    assert "line 1 is not JSON" in message
    assert "row 1: subject_type 'Gadget' is not in the schema" in message
    assert "and 11 more problems" in message  # 20 shown of 31


# ------------------------------------------------------------------- canon


def test_normalize_makes_one_key():
    assert c.normalize("BERT-base") == "bert base"
    assert c.normalize("  bert   BASE ") == "bert base"
    assert c.normalize("Permutation\u00adEntropy") == "permutation entropy"  # soft hyphen
    assert c.normalize("m=4, τ=1") == "m 4 1"


def test_alias_table_follows_chains_and_stops_at_cycles(tmp_path):
    table = c.AliasTable({"pe": "permutation entropy", "perm entropy": "pe"})
    assert table.key("PE") == "permutation entropy"
    assert table.key("Perm. Entropy") == "permutation entropy"
    assert table.key("Permutation Entropy") == "permutation entropy"
    assert table.display(table.key("PE")) == "permutation entropy"
    assert table.display("sample entropy") is None
    loop = c.AliasTable({"a": "b", "b": "a"})
    assert loop.key("a") == "a"
    assert loop.key("b") == "b"
    itself = c.AliasTable({"x": "x"})
    assert itself.key("X") == "x"
    assert c.AliasTable().key("anything") == "anything"


def test_identity_row_only_sets_the_display_form():
    table = c.AliasTable(
        {"root-mean-square error": "root mean square error", "rmse": "root mean square error"}
    )
    assert len(table) == 1  # the identity row is not an alias
    assert table.key("RMSE") == "root mean square error"  # the chain does not stop on it
    assert table.key("Root-Mean-Square Error") == "root mean square error"
    assert table.display("root mean square error") == "root mean square error"


def test_alias_table_from_csv(tmp_path):
    table = c.AliasTable.from_csv(fixture_path("aliases.csv"))
    assert len(table) == 3
    assert table.key("Logistic Map!") == "logistic maps"
    bad = tmp_path / "bad.csv"
    bad.write_text("from,to\nx,y\n", encoding="utf-8")
    with pytest.raises(c.ContractError):
        c.AliasTable.from_csv(str(bad))
    empty = tmp_path / "empty.csv"
    empty.write_text("alias,canonical\npe,\n", encoding="utf-8")
    with pytest.raises(c.ContractError):
        c.AliasTable.from_csv(str(empty))


def test_token_jaccard():
    assert c.token_jaccard("permutation entropy", "Permutation-entropy") == 1.0
    assert c.token_jaccard("weighted permutation entropy", "permutation entropy") == pytest.approx(
        2 / 3
    )
    assert c.token_jaccard("alpha", "beta") == 0.0
    assert c.tokens("a, b-c") == ["a", "b", "c"]


# ------------------------------------------------------------------ schema


def test_schema_fixture_loads(schema):
    assert schema.entity_labels == ["Material", "Method", "Metric", "OtherScientificTerm", "Task"]
    assert schema.is_relation("used-for") and not schema.is_relation("used_for")
    assert not schema.is_entity("used-for")


def test_schema_problems():
    broken = {
        "schema_id": "",
        "entities": {"method": "lower case", "Tool": ""},
        "relations": {
            "Used_For": {"description": "x"},
            "used-for": {"description": "x", "subject": ["Gadget"], "object": "Task"},
            "coref": {"description": "reserved"},
        },
    }
    joined = " | ".join(c.validate_schema(broken))
    for fragment in (
        "schema_id must be a non-empty string",
        "entity label 'method' must match",
        "entity 'Tool' needs a description",
        "relation label 'Used_For' must match",
        "unknown entity label 'Gadget'",
        "object must be a list",
        "'coref' is reserved",
    ):
        assert fragment in joined
    assert c.validate_schema([]) == ["schema is not a JSON object"]


# --------------------------------------------------------------------- cli


def _write_upstream(directory):
    os.makedirs(directory, exist_ok=True)
    source = fixture_path("standin_00.assertions.jsonl")
    with open(source, encoding="utf-8") as handle:
        rows = [line for line in handle if '"entity"' in line]
    target = os.path.join(directory, "ner.assertions.jsonl")
    with open(target, "w", encoding="utf-8") as handle:
        handle.writelines(rows)


def _args(tmp_path):
    upstream = tmp_path / "upstream"
    _write_upstream(str(upstream))
    return c.job_parser("test job").parse_args(
        [
            "--input",
            fixture_path("standin_00.sentences.json"),
            "--schema",
            fixture_path("schema_min.json"),
            "--upstream",
            str(upstream),
            "--output",
            str(tmp_path / "out" / "assertions.jsonl"),
        ]
    )


def test_load_job_inputs_reads_roles(tmp_path):
    inputs = c.load_job_inputs(_args(tmp_path))
    assert inputs.sentences["paper_id"] == "standin_00"
    assert inputs.schema.schema_id == "fixture"
    assert set(inputs.upstream) == {"ner"}
    assert c.summarize(inputs.upstream["ner"]) == {"entity": 3, "relation": 0, "coref": 0}


def test_finish_writes_and_summarises(tmp_path, capsys):
    args = _args(tmp_path)
    rows = [c.entity("standin_00", "standin_00-S0005", "t", "delay", "OtherScientificTerm")]
    c.finish(rows, args)
    assert "wrote 1 rows" in capsys.readouterr().err
    assert os.path.exists(args.output)


def test_finish_exits_2_on_a_contract_error(tmp_path, capsys):
    args = _args(tmp_path)
    rows = [c.entity("standin_00", "standin_00-S0005", "t", "delay", "Gadget")]
    with pytest.raises(SystemExit) as caught:
        c.finish(rows, args)
    assert caught.value.code == 2
    assert "CONTRACT ERROR" in capsys.readouterr().err
    assert not os.path.exists(args.output)
    shutil.rmtree(str(tmp_path / "out"), ignore_errors=True)


# ------------------------------------------------------------------- scope


def test_scope_rule_keeps_abstract_and_prose(doc):
    assert c.scope_ids(doc) == [
        "standin_00-S0002",
        "standin_00-S0003",  # abstract
        "standin_00-S0005",
        "standin_00-S0006",  # Introduction prose
        "standin_00-S0007",
        "standin_00-S0008",  # Experiments prose
    ]


def test_scope_rule_drops_excluded_sections(doc):
    related = copy.deepcopy(doc)
    related["sections"][2]["name"] = "2 Related Work"
    assert c.scope_ids(related) == [
        "standin_00-S0002",
        "standin_00-S0003",
        "standin_00-S0005",
        "standin_00-S0006",
    ]
    assert c.is_in_scope({"kind": "prose"}, "Supplementary Material") is False
    assert c.is_in_scope({"kind": "prose"}, "ACKNOWLEDGEMENTS") is False
    assert c.is_in_scope({"kind": "prose"}, "Results and Discussion") is True
    assert c.is_in_scope({"kind": "caption"}, None) is False
    assert c.is_in_scope({"kind": "prose"}, None) is True
    assert c.is_in_scope({"kind": "prose"}, "") is True
    # Boilerplate sections are out. A technical background section is in.
    for name in (
        "Data availability",
        "Author Contributions",
        "Declaration of conflicting interest",
        "Competing interests",
        "Funding",
        "3 Conclusions",
        "Appendix A",
        "References",
        "2. Related Work and Preliminaries",
    ):
        assert c.is_in_scope({"kind": "prose"}, name) is False, name
    assert c.is_in_scope({"kind": "prose"}, "RF signal processing background") is True


def test_section_name_lookup(doc):
    assert c.section_name(doc, "SEC1") == "Introduction"
    assert c.section_name(doc, "NOPE") is None
    assert c.section_name(doc, None) is None
