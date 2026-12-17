"""Tests for turboswan.mlops.sweeps.stepped.executors.SlurmExecutor, with a fake SFTP and a scripted ssh runner."""

import io
import json

import pytest
from deltares_ai_platform_sdk.slurm import client

from turboswan.mlops.sweeps.stepped.executors import SlurmExecutor, SlurmSettings


class FakeFile(io.StringIO):
    def __init__(self, files: dict[str, str], path: str, mode: str) -> None:
        super().__init__("" if "w" in mode else files[path])
        self._files, self._path, self._write = files, path, "w" in mode

    def close(self) -> None:
        if self._write:
            self._files[self._path] = self.getvalue()
        super().close()


class FakeSftp:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.dirs: set[str] = {"/"}

    def stat(self, path: str):
        if path not in self.dirs and path not in self.files:
            raise FileNotFoundError(path)

    def mkdir(self, path: str) -> None:
        self.dirs.add(path)

    def open(self, path: str, mode: str = "r") -> FakeFile:
        if "w" not in mode and path not in self.files:
            raise FileNotFoundError(path)
        return FakeFile(self.files, path, mode)


@pytest.fixture
def make_executor(monkeypatch):
    env = {
        "SNELLIUS_USER": "jdoe",
        "TURBOSWAN_SWEEP_SLURM__ACCOUNT": "acc",
        "TURBOSWAN_SWEEP_SLURM__REMOTE_DIR": "/projects/jobs",
        "TURBOSWAN_SWEEP_SLURM__PARTITION": "rome",
        "TURBOSWAN_SWEEP_SLURM__CPUS_PER_TASK": "16",
        "TURBOSWAN_SWEEP_SLURM__TIME_LIMIT": "00:15:00",
        "TURBOSWAN_SWEEP_APPTAINER__REPOSITORY": "docker://containers.deltares.nl/turboswan/training",
        "TURBOSWAN_SWEEP_APPTAINER__TAG": "dev-0.1.0-fab4c90",
        "TURBOSWAN_SWEEP_APPTAINER__CACHE_DIR": "/projects/apptainer",
        "TURBOSWAN_SWEEP_DATA_DIR": "/projects/data",
    }

    def make(responses: dict[str, tuple[int, str, str]] | None = None, **overrides: str):
        for name, value in {**env, **overrides}.items():
            monkeypatch.setenv(name, value)
        executor = SlurmExecutor(SlurmSettings(), "sweep-1")
        commands: list[str] = []
        scripted = responses or {}

        def run(command: str, timeout: float) -> tuple[int, str, str]:
            commands.append(command)
            for prefix, response in scripted.items():
                if command.startswith(prefix):
                    return response
            return 0, "", ""

        # skip connect(), which would open a real ssh connection
        executor._ssh = object()
        executor._sftp = FakeSftp()
        executor._run = run
        executor._slurm = client.SlurmClient(run)
        return executor, commands

    return make


def test_submit_stages_script_and_args(make_executor):
    executor, commands = make_executor({"cd ": (0, "4242\n", "")})
    kwargs = {"sweep_id": "sweep-1", "overrides": {"a": 1}, "base_config": {}}

    job_id = executor.submit(3, **kwargs)

    job_dir = "/projects/jobs/sweep-1/3"
    assert job_id == "4242"
    assert commands == [f"cd {job_dir} && sbatch --parsable job.sbatch"]
    script = executor._sftp.files[f"{job_dir}/job.sbatch"]
    assert "--job-name=sweep-1-cfg03" in script
    assert f'python -m turboswan.mlops.sweeps.trial "{job_dir}/3.json"' in script
    assert "--nv" not in script
    assert json.loads(executor._sftp.files[f"{job_dir}/3.json"]) == {"config_index": 3, **kwargs}


def test_submit_uses_gpu_flags_when_configured(make_executor):
    executor, _ = make_executor({"cd ": (0, "1\n", "")}, TURBOSWAN_SWEEP_SLURM__GPUS="1")

    executor.submit(0, sweep_id="sweep-1")

    script = executor._sftp.files["/projects/jobs/sweep-1/0/job.sbatch"]
    assert "#SBATCH --gpus=1" in script
    assert "--nv" in script


def test_poll_returns_only_finished_jobs(make_executor):
    executor, _ = make_executor(
        {
            "sacct -X -n -P -j 10": (0, "RUNNING|0:0\n", ""),
            "sacct -X -n -P -j 11": (0, "COMPLETED|0:0\n", ""),
            "sacct -X -n -P -j 12": (0, "FAILED|1:0\n", ""),
        }
    )
    executor._sftp.files["/projects/jobs/sweep-1/1/1.result.json"] = json.dumps({"val_loss": 0.5})

    done = executor.poll({0: "10", 1: "11", 2: "12"})

    assert set(done) == {1, 2}
    assert done[1] == {"val_loss": 0.5}
    assert "FAILED (exit 1:0)" in done[2]["error"]
    assert "/projects/jobs/sweep-1/2/slurm-12.out" in done[2]["error"]


def test_cancel_does_not_raise_on_failure(make_executor):
    executor, commands = make_executor({"scancel": (1, "", "Invalid job id")})

    executor.cancel("99")

    assert commands == ["scancel 99"]


def test_remote_dir_must_be_absolute(make_executor):
    with pytest.raises(ValueError, match="slurm.remote_dir"):
        make_executor(TURBOSWAN_SWEEP_SLURM__REMOTE_DIR="relative/jobs")


def test_parse_private_key_loads_a_concrete_key_type():
    import paramiko

    from turboswan.mlops.sweeps.stepped.executors import _parse_private_key

    text = io.StringIO()
    paramiko.RSAKey.generate(2048).write_private_key(text)
    assert isinstance(_parse_private_key(text.getvalue()), paramiko.RSAKey)
