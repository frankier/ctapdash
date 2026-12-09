from pathlib import Path

import pytest

from ctapdash.io.paths import collect_qc, qc_step_options, qc_to_tree


def test_collect_qc_matches_flat_and_recording_directory_plots(tmp_path):
    plots = [
        "CTAP_fir_filter/set1_fun5/subject_filter.png",
        "CTAP_peek_data/set3_fun5/subject/EEG_allchan_stats.png",
    ]
    for relative in [
        *plots,
        "CTAP_peek_data/set3_fun5/subject_other/EEG_allchan_stats.png",
        "CTAP_peek_data/set3_fun5/subject/signal.mat",
        "CTAP_peek_data/set3_fun5/subject/peek_times.txt",
    ]:
        path = tmp_path / "quality_control" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    assert collect_qc(tmp_path, "subject") == [Path(plot) for plot in plots]


@pytest.mark.parametrize("participant", ["subject", "subject_other"])
def test_collect_qc_filter_diagnostics(tmp_path, participant):
    for step in ("set1_fun5", "set1_fun6"):
        for function in ("CTAP_fir_filter", "CTAP_peek_data"):
            directory = tmp_path / "quality_control" / function / step
            directory.mkdir(parents=True)
            for name in (
                "filter_effects_subject.png",
                "filter_effects_subject_other.png",
                "filter_properties.png",
                "filter_properties.mat",
                "unrelated.png",
            ):
                (directory / name).touch()

    qc = collect_qc(tmp_path, participant)
    expected = [
        Path("CTAP_fir_filter") / step / name
        for step in ("set1_fun5", "set1_fun6")
        for name in (f"filter_effects_{participant}.png", "filter_properties.png")
    ]
    assert qc == expected
    assert qc_to_tree(qc) == {
        "CTAP_fir_filter": {
            step: ({}, {path.name: path for path in expected if path.parts[1] == step})
            for step in ("set1_fun5", "set1_fun6")
        }
    }


def test_qc_names_prefer_logged_ids_and_fall_back_when_ambiguous(tmp_path):
    for directory in ("1_load", "2_rough_clean", "02_other", "3_fine_clean"):
        (tmp_path / directory).mkdir()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "runlog_a.txt").write_text(
        "STEP SET 3_fine_clean\n"
        "Saving diagnostics to 'C:\\analysis\\quality_control\\CTAP_peek_data\\set1_fun2\\case'\n"
        "Saving diagnostics to '/analysis/quality_control/CTAP_peek_data/set3_fun7-badchans/case'\n"
    )
    (logs / "runlog_b.txt").write_text(
        "STEP SET 2_rough_clean\n"
        "Saving diagnostics to '/analysis/quality_control/CTAP_peek_data/set3_fun7-badchans/case'\n"
    )
    steps = ["set1_fun1", "set1_fun2", "set2_fun1", "set3_fun7-badchans", "set4_fun1"]

    assert qc_step_options(tmp_path, "CTAP_peek_data", steps) == {
        "1_load": [("set1_fun1", "Step 1")],
        "3_fine_clean": [("set1_fun2", "Step 2")],
        "Step set 2": [("set2_fun1", "Step 1")],
        "Step set 3": [("set3_fun7-badchans", "Step 7 (badchans)")],
        "Step set 4": [("set4_fun1", "Step 1")],
    }


def test_branch_manifest_coordinates_and_unsaved_cases(tmp_path):
    import json
    from ctapdash.io.paths import collect_step_sets

    tapped = tmp_path / "TAPPED"
    root = tapped / "pipe1A/pipe2C/tppd"
    root.mkdir(parents=True)
    job = {
        "format": "ctap-job",
        "schemaVersion": 1,
        "plan": {
            "cases": ["case"],
            "instances": [
                {
                    "analysisRoot": "pipe1A/pipe2C/tppd",
                    "stepSets": [
                        {
                            "id": "1_cut_blinks",
                            "save": False,
                            "qcSet": 5,
                            "calls": [
                                {
                                    "operation": "ctap:detect_bad_comps",
                                    "args": {},
                                    "funAtSet": 2,
                                }
                            ],
                        }
                    ],
                }
            ],
        },
    }
    (tapped / "ctap-job.json").write_text(json.dumps(job))
    assert collect_step_sets(root)["participants"] == [("case", 0)]
    assert qc_step_options(root, "CTAP_detect_bad_comps", ["set5_fun2-blink"]) == {
        "1_cut_blinks": [("set5_fun2-blink", "Step 2 (blink)")]
    }


def test_unbound_design_labels_selected_branch_steps(tmp_path):
    import json
    from ctapdash.io.paths import collect_step_sets

    tapped = tmp_path / "TAPPED"
    root = tapped / "parent/child/tppd"
    root.mkdir(parents=True)
    job = {
        "format": "ctap-job",
        "schemaVersion": 1,
        "design": {
            "recipe": {"source": "absent.xlsx", "arguments": []},
            "pipelines": [
                {
                    "id": "clean",
                    "stepSets": [
                        {"id": "prepare", "calls": []},
                        {
                            "id": "blink",
                            "save": False,
                            "calls": [
                                {"id": "a", "operation": "ctap:peek_data", "args": {}},
                                {
                                    "id": "b",
                                    "operation": "ctap:detect_bad_comps",
                                    "args": {"bounds": [-1, 1]},
                                },
                            ],
                        },
                    ],
                }
            ],
            "instances": [
                {
                    "id": "parent",
                    "pipeline": "clean",
                    "selected": ["prepare"],
                    "analysisRoot": "parent/tppd",
                },
                {
                    "id": "child",
                    "pipeline": "clean",
                    "selected": ["blink"],
                    "setOffset": 3,
                    "source": {
                        "kind": "checkpoint",
                        "instanceId": "parent",
                        "stepSetId": "prepare",
                    },
                    "analysisRoot": "parent/child/tppd",
                },
            ],
        },
    }
    (tapped / "ctap-job.json").write_text(json.dumps(job))
    overview = collect_step_sets(root)
    assert overview["participants"] == []
    (step,) = overview["planned_steps"]
    assert (step.id, step.qcSet, step.save) == ("blink", 5, False)
    assert step.calls[1].args == {"bounds": [-1, 1]}
    assert qc_step_options(root, "CTAP_detect_bad_comps", ["set5_fun2-blink"]) == {
        "blink": [("set5_fun2-blink", "Step 2 (blink)")]
    }


def test_study_validates_roots_and_deduplicates_warming(tmp_path):
    import json
    from ctapdash.io.manifest import analysis_directories, read_study
    from ctapdash.setup_ui import _find_datasets

    root = tmp_path / "study"
    child = root / "branch"
    child.mkdir(parents=True)
    instance = {"analysisRoot": "branch", "stepSets": []}
    doc = {
        "format": "ctap-job",
        "schemaVersion": 1,
        "plan": {"cases": [], "instances": [instance]},
    }
    manifest = root / "ctap-job.json"
    manifest.write_text(json.dumps(doc))
    assert _find_datasets(root) == ([root], False)
    assert analysis_directories([root, child]) == [child]

    instance["analysisRoot"] = "../outside"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Invalid analysis directory"):
        read_study(root)
    assert analysis_directories([root]) == []
