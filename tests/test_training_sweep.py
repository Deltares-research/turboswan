"""Tests for the turboswan.training_sweep entrypoint."""

import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import mlflow
import pytest
from mlflow.tracking import MlflowClient


def test_imports_without_cycles() -> None:
    import turboswan.training_sweep  # noqa: F401


def test_sweep_notebook_loads_and_displays_its_recipe(monkeypatch, capsys) -> None:
    notebook_path = Path(__file__).parents[1] / "notebooks" / "demo_sweep.ipynb"
    notebook = json.loads(notebook_path.read_text())
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and any(
            marker in "".join(cell["source"])
            for marker in ("import logging", "SWEEP_FILE =", "BASE_RECIPE =")
        )
    )
    monkeypatch.chdir(notebook_path.parent)
    monkeypatch.setitem(sys.modules, "ray", ModuleType("ray"))
    namespace = {}
    exec(compile(code, str(notebook_path), "exec"), namespace)

    assert namespace["recipe"].training.batch_size == namespace["base_config"]["training"]["batch_size"]
    assert namespace["recipe_toml"] == namespace["BASE_RECIPE"].read_bytes()
    shown = capsys.readouterr().out
    assert "[training]" in shown
    assert "[mlflow]" in shown


@pytest.mark.parametrize("strategy", ["random", "optuna"])
def test_config_validation_and_stepped_sweep_without_tensorflow(tmp_path, strategy) -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import json
        import os
        import pathlib
        import sys

        class BlockTrainingLibraries(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"tensorflow", "keras"}:
                    raise AssertionError(f"unexpected training library import: {fullname}")

        sys.meta_path.insert(0, BlockTrainingLibraries())

        from pydantic import ValidationError
        from turboswan import training_sweep
        from turboswan.core import configuration

        directory = pathlib.Path(sys.argv[1])
        strategy = sys.argv[2]
        os.environ["OPTUNA_STORAGE"] = f"sqlite:///{directory / 'studies.db'}"
        recipe = directory / "base.toml"
        recipe.write_text(
            f'[data]\\nsource = "{directory}"\\n'
            f'[run]\\nmodel_dir = "{directory}"\\nmodel_version = "base"\\n'
            f'[mlflow]\\nexperiment_name = "test"\\nlocal_tracking_dir = "{directory}"\\n'
        )
        config = configuration.load_config(recipe)
        assert config.training.batch_size == 32
        assert '[data]' in configuration.recipe_section(config, "data")
        raw = configuration.apply_overrides(config.model_dump(), {"training.batch_size": 0})
        try:
            configuration.TrainConfig.model_validate(raw)
        except ValidationError:
            pass
        else:
            raise AssertionError("invalid batch size was accepted")

        class FakeExecutor:
            cancelled = []
            def __init__(self, workdir):
                pass
            def connect(self):
                pass
            def submit(self, config_index, **kwargs):
                assert kwargs["recipe_toml"] == recipe.read_text()
                return str(config_index)
            def poll(self, jobs):
                return {
                    index: {"config_index": index, "overrides": {}, "run_id": "trial",
                            "val_loss": 1.0}
                    for index in jobs
                }
            def cancel(self, job_id):
                self.cancelled.append(job_id)

        training_sweep.LocalProcessExecutor = FakeExecutor
        sweep = directory / "sweep.toml"
        sweep.write_text(
            '[sweep]\\nbase_config_toml = "base.toml"\\n'
            f'[strategy]\\nname = "{strategy}"\\nmax_configs = 1\\n'
            + ('[strategy.pruner]\\nname = "MedianPruner"\\n' if strategy == "optuna" else "")
        )
        state = directory / "state.json"
        args = ["--executor", "local-process", "--sweep-config", str(sweep),
                "--sweep-id", "test", "--state-path", str(state)]
        assert training_sweep.main(args) == training_sweep.NOT_FINISHED
        assert json.loads(state.read_text())["pending"]
        assert training_sweep.main(args) == 0
        assert json.loads(state.read_text())["finished"]
        cancel_state = directory / "cancel.json"
        cancel_args = ["--executor", "local-process", "--sweep-config", str(sweep),
                       "--sweep-id", "cancel", "--state-path", str(cancel_state)]
        assert training_sweep.main(cancel_args) == training_sweep.NOT_FINISHED
        assert training_sweep.main([*cancel_args, "--cancel"]) == 0
        assert FakeExecutor.cancelled == ["0"]
        assert not any(name.split(".")[0] in {"tensorflow", "keras"} for name in sys.modules)
        """
    )
    subprocess.run([sys.executable, "-c", script, str(tmp_path), strategy], check=True)


def test_main_passes_original_recipe_before_sweep_overrides(tmp_path, monkeypatch) -> None:
    import sys
    from unittest.mock import Mock

    from turboswan import training_sweep

    recipe_toml = (
        b'# Starting recipe\n[data]\nsource = "/tmp/data"\n'
        b'[run]\nmodel_dir = "/tmp/models"\nmodel_version = "baseline"\n'
        b'[mlflow]\nexperiment_name = "turboswan/test"\n'
    )
    (tmp_path / "base.toml").write_bytes(recipe_toml)
    sweep_path = tmp_path / "sweep.toml"
    sweep_path.write_text(
        '[sweep]\nbase_config_toml = "base.toml"\n'
        '[strategy]\nname = "random"\nmax_configs = 1\n'
    )
    run_sweep = Mock()
    monkeypatch.setattr(training_sweep, "run_sweep", run_sweep)
    monkeypatch.setattr(
        sys, "argv",
        ["training_sweep", "--sweep-config", str(sweep_path), "--sweep-id", "test"],
    )

    assert training_sweep.main() == 0

    assert run_sweep.call_args.kwargs["recipe_toml"] == recipe_toml
    assert run_sweep.call_args.args[3]["run"]["model_version"] == "baseline-test"
    assert run_sweep.call_args.kwargs["sweep_id"] == "test"


def test_main_passes_original_recipe_to_stepped_sweep(tmp_path, monkeypatch) -> None:
    from unittest.mock import Mock

    from turboswan import training_sweep

    recipe_toml = (
        b'[data]\nsource = "/tmp/data"\n'
        b'[run]\nmodel_dir = "/tmp/models"\nmodel_version = "baseline"\n'
        b'[mlflow]\nexperiment_name = "turboswan/test"\n'
    )
    (tmp_path / "base.toml").write_bytes(recipe_toml)
    sweep_path = tmp_path / "sweep.toml"
    sweep_path.write_text(
        '[sweep]\nbase_config_toml = "base.toml"\n'
        '[strategy]\nname = "random"\nmax_configs = 1\n'
    )
    step_sweep = Mock(return_value=True)
    monkeypatch.setattr(training_sweep, "step_sweep", step_sweep)

    exit_code = training_sweep.main([
        "--executor", "local-process", "--sweep-config", str(sweep_path),
        "--sweep-id", "test", "--state-path", str(tmp_path / "state.json"),
    ])

    assert exit_code == 0
    assert step_sweep.call_args.kwargs["recipe_toml"] == recipe_toml


@pytest.mark.e2e
def test_sweep_trial_is_a_finished_child_run_with_a_selectable_metric(e2e_config_dict: dict) -> None:
    from turboswan.mlops.sweeps.blocking.driver import run_sweep
    from turboswan.mlops.sweeps.configuration import StrategyConfig, SweepConfig

    e2e_config_dict["training"]["n_epochs"] = 1

    result = run_sweep(
        SweepConfig(base_config_toml="unused.toml"),
        StrategyConfig(max_configs=1),
        {},
        e2e_config_dict,
        sweep_id="e2e",
    )
    trial = MlflowClient(mlflow.get_tracking_uri()).get_run(result["winner"]["run_id"])

    assert trial.info.status == "FINISHED"
    assert trial.data.tags["mlflow.parentRunId"] == result["parent_run_id"]
    assert math.isfinite(result["winner"]["val_loss"])
