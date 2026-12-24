"""Experiment files and the role rules: one component filling two roles
runs once (contract/README.md, section 5)."""

from __future__ import annotations

import pytest
from conftest import EXPERIMENTS

from kgp.docker import param_flags
from kgp.errors import HarnessError
from kgp.experiments import load_experiment
from kgp.paths import Repo
from kgp.warmup import job_images, referenced_models

BASE = "experiment: s1\nschema: schema/schema_v1.json\ncoref: null\nner: gliner-ner\nrel: openie\n"


def write_experiment(tmp_path, name: str, text: str) -> Repo:
    (tmp_path / "experiments").mkdir(exist_ok=True)
    (tmp_path / "experiments" / f"{name}.yaml").write_text(text, encoding="utf-8")
    return Repo(tmp_path)


def test_s1_is_three_stages_in_role_order(repo):
    experiment = load_experiment(repo, "s1")
    assert experiment.title.startswith("GLiNER stack")
    assert experiment.unknown_keys == ()
    assert experiment.schema == repo.path("schema", "schema_v1.json")
    assert experiment.aliases == repo.path("schema", "aliases.csv")
    stages = experiment.stages()
    assert [(stage.component, stage.roles) for stage in stages] == [
        ("coreferee", ("coref",)),
        ("gliner-ner", ("ner",)),
        ("gliner-relex", ("rel",)),
    ]
    assert stages[1].params == {"model": "gliner-community/gliner_medium-v2.5", "threshold": 0.5}
    assert stages[2].params == {}


def test_one_component_filling_two_roles_runs_once(repo):
    experiment = load_experiment(repo, "s3")
    stages = experiment.stages()
    assert len(stages) == 1
    assert stages[0].component == "dygiepp"
    assert stages[0].roles == ("ner", "rel")
    assert experiment.stage_filling("ner") == experiment.stage_filling("rel") == stages[0]
    assert experiment.stage_filling("coref") is None
    assert experiment.role("coref") is None


def test_stage_filling_names_the_stage_whose_file_stands_for_a_role(repo):
    experiment = load_experiment(repo, "s1")
    assert experiment.stage_filling("coref").component == "coreferee"
    assert experiment.stage_filling("rel").component == "gliner-relex"
    assert experiment.stage_filling("nope") is None


def test_coref_may_be_absent_but_ner_and_rel_must_be_set(tmp_path):
    text = EXPERIMENTS["s1"].replace("coref: coreferee", "coref: null")
    experiment = load_experiment(write_experiment(tmp_path, "s1", text), "s1")
    assert [stage.component for stage in experiment.stages()] == ["gliner-ner", "gliner-relex"]
    with pytest.raises(HarnessError, match="role 'rel' must be set"):
        load_experiment(write_experiment(tmp_path, "s1", EXPERIMENTS["s1"] + "rel: null\n"), "s1")
    without_ner = EXPERIMENTS["s1"].replace("ner:", "ner: null\nold_ner:")
    with pytest.raises(HarnessError, match="role 'ner' must be set"):
        load_experiment(write_experiment(tmp_path, "s1", without_ner), "s1")


def test_a_component_filling_two_roles_must_agree_with_itself(tmp_path):
    text = BASE.replace("ner: gliner-ner", "ner: {component: openie, params: {max-tokens: 500}}")
    text = text.replace("rel: openie", "rel: {component: openie, params: {max-tokens: 400}}")
    with pytest.raises(HarnessError, match="different params"):
        load_experiment(write_experiment(tmp_path, "s1", text), "s1")
    text = text.replace("max-tokens: 400", "max-tokens: 500")
    experiment = load_experiment(write_experiment(tmp_path, "s1", text), "s1")
    assert [(stage.component, stage.roles) for stage in experiment.stages()] == [
        ("openie", ("ner", "rel"))
    ]


def test_a_role_keeps_its_place_when_it_joins_an_earlier_stage(tmp_path):
    text = BASE.replace("coref: null", "coref: {component: openie, params: {}}")
    stages = load_experiment(write_experiment(tmp_path, "s1", text), "s1").stages()
    assert [(stage.component, stage.roles) for stage in stages] == [
        ("openie", ("coref", "rel")),
        ("gliner-ner", ("ner",)),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (BASE.replace("schema: schema/schema_v1.json", "schema: ''"), "needs the schema file"),
        (BASE.replace("rel: openie", "rel: nope"), "not a component"),
        (BASE.replace("rel: openie", "rel: {params: {}}"), "needs a 'component' name"),
        (BASE.replace("rel: openie", "rel: {component: openie, extra: 1}"), "unknown keys"),
        (
            BASE.replace("rel: openie", "rel: {component: openie, params: 3}"),
            "params must be a mapping",
        ),
        (
            BASE.replace("rel: openie", "rel: {component: openie, params: {rules: [1, {a: 1}]}}"),
            "must be a",
        ),
        (BASE + "cleanup: 4\n", "'cleanup' must be a mapping"),
        (BASE + "cleanup: {aliases: 7}\n", "must be a file path"),
        ("- just a list", "must be a mapping of keys to values"),
        ("experiment: other\n" + BASE.replace("experiment: s1\n", ""), "says 'experiment: other'"),
        ("title: [1, 2]\n" + BASE, "'title' must be a string"),
    ],
)
def test_broken_files_are_refused_with_a_reason(tmp_path, text, message):
    with pytest.raises(HarnessError, match=message):
        load_experiment(write_experiment(tmp_path, "s1", text), "s1")


def test_bad_names_and_missing_files(tmp_path):
    repo = write_experiment(tmp_path, "s1", BASE)
    with pytest.raises(HarnessError, match="not an experiment name"):
        load_experiment(repo, "../etc")
    with pytest.raises(HarnessError, match="no experiment file"):
        load_experiment(repo, "s9")
    (tmp_path / "experiments" / "s2.yaml").write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(HarnessError, match="not valid YAML"):
        load_experiment(repo, "s2")


def test_unknown_keys_are_reported_not_refused(tmp_path):
    experiment = load_experiment(
        write_experiment(tmp_path, "s1", BASE + "tuning: {dev: paper_a}\n"), "s1"
    )
    assert experiment.unknown_keys == ("tuning",)
    assert experiment.title == "s1"


def test_paths_are_relative_to_the_root(tmp_path):
    experiment = load_experiment(write_experiment(tmp_path, "s1", BASE), "s1")
    assert experiment.schema == tmp_path.resolve() / "schema" / "schema_v1.json"
    assert experiment.aliases is None


def test_param_flags_follow_the_contract():
    assert param_flags({"model": "a/b", "threshold": 0.5, "batch_size": 8}) == [
        "--model",
        "a/b",
        "--threshold",
        "0.5",
        "--batch_size",
        "8",
    ]
    assert param_flags({"download": True, "skip": False, "nothing": None}) == ["--download"]
    assert param_flags({"label": ["a", "b"], "ratio": 0.25}) == [
        "--label",
        "a",
        "--label",
        "b",
        "--ratio",
        "0.25",
    ]


def test_the_registry_groups_job_components_by_image():
    images = job_images()
    assert set(images) == {"kgp/gliner:0.1.0", "kgp/dygiepp:0.1.0"}
    gliner = images["kgp/gliner:0.1.0"]
    assert [spec.name for spec in gliner] == ["coreferee", "gliner-ner", "gliner-relex"]
    assert all(spec.warmup == "warmup.py" for spec in gliner)
    assert [spec.script for spec in images["kgp/dygiepp:0.1.0"]] == ["extract.py"]


def test_warmup_fetches_the_models_the_experiments_name(repo):
    assert referenced_models(repo) == {"gliner-ner": ["gliner-community/gliner_medium-v2.5"]}
    (repo.path("experiments", "stack_health.yaml")).write_text("rank: 1\n", encoding="utf-8")
    assert referenced_models(repo) == {"gliner-ner": ["gliner-community/gliner_medium-v2.5"]}
