"""Configure MLflow tracking without importing the training stack."""

from pathlib import Path
from typing import Literal

import mlflow
from deltares_ai_platform_sdk.mlflow_utils import configure_tracking
from mlflow.tracking import MlflowClient


# TODO: add functionality of configure_local_tracking/configure_run_tracking to sdk's configure_tracking
def configure_local_tracking(experiment_name: str, tracking_dir: Path) -> str:
    """Create or select a local SQLite-backed MLflow experiment.

    Args:
        experiment_name: Name used to group comparable local runs.
        tracking_dir: Directory that will contain ``mlflow.db`` and the
            experiment's ``artifacts`` directory.

    Returns:
        SQLite MLflow tracking URI for the selected experiment.
    """
    tracking_dir = tracking_dir.expanduser().resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = tracking_dir / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    # Run settings, metrics and tags live in one SQLite file; larger files
    # (plots, the model) are stored as ordinary files in ``artifacts/``.
    tracking_uri = f"sqlite:///{tracking_dir / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri)
    # The artifact location can only be chosen when an experiment is first
    # created, so look it up first rather than creating it every time.
    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(
            experiment_name, artifact_location=artifact_dir.as_uri()
        )
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def configure_run_tracking(
    experiment_name: str,
    *,
    mode: Literal["dnai", "local"] = "dnai",
    local_tracking_dir: Path | None = None,
) -> str:
    """Select Data & AI platform or local MLflow tracking for one training run.

    ``mode`` is the recipe's ``run.mode``. ``"dnai"`` uses the platform tracking
    URI and injected credentials. ``"local"`` uses a SQLite database in
    ``local_tracking_dir``, defaulting to ``~/turboswan/mlflow``.
    """
    if mode == "dnai":
        return configure_tracking(experiment_name)
    if mode == "local":
        return configure_local_tracking(
            experiment_name,
            local_tracking_dir or Path.home() / "turboswan" / "mlflow",
        )
    raise ValueError("mode must be either 'dnai' or 'local'")
