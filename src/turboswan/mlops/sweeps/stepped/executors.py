"""Executors that run trials as detached jobs, which a stepped sweep polls."""

import io
import json
import logging
import os
import pathlib
from typing import Protocol

import paramiko
from deltares_ai_platform_sdk.slurm import client, core
from deltares_ai_platform_sdk.slurm.settings import ApptainerConfig, SnelliusProjectSettings
from pydantic import field_validator
from pydantic_settings import SettingsConfigDict

# remove with LocalProcessExecutor
import subprocess
import sys
import psutil

log = logging.getLogger(__name__)


class SteppedExecutor(Protocol):
	"""Job ids are owned by the caller, so the executor itself holds no state between steps."""

	def connect(self) -> None: ...

	def submit(self, config_index: int, **kwargs) -> str: ...

	def poll(self, jobs: dict[int, str]) -> dict[int, dict]: ...

	def cancel(self, job_id: str) -> None: ...


class SlurmSettings(SnelliusProjectSettings):
	"""Read from the environment only: TURBOSWAN_SWEEP_SLURM__*, TURBOSWAN_SWEEP_APPTAINER__*,
	TURBOSWAN_SWEEP_DATA_DIR and SNELLIUS_USER."""

	model_config = SettingsConfigDict(env_prefix="TURBOSWAN_SWEEP_", env_nested_delimiter="__", extra="forbid")

	apptainer: ApptainerConfig
	data_dir: str  # absolute directory on Snellius, bound read-only to /data

	@field_validator("data_dir", mode="after")
	@classmethod
	def _validate_data_dir(cls, value: str) -> str:
		return core.validate_remote_abs_path(value, label="data_dir")

	@field_validator("slurm", mode="after")
	@classmethod
	def _validate_remote_dir(cls, value):
		core.validate_remote_abs_path(value.remote_dir, label="slurm.remote_dir")
		return value


_TEMPLATE = pathlib.Path(__file__).with_name("trial.sbatch.j2")


def _parse_private_key(text: str) -> paramiko.PKey:
	"""The base PKey can't load a key itself, so try each concrete key type in turn."""
	for key_class in (paramiko.Ed25519Key, paramiko.ECDSAKey, paramiko.RSAKey):
		try:
			return key_class.from_private_key(io.StringIO(text))
		except paramiko.SSHException:
			continue
	raise ValueError("private_key is not a supported Ed25519, ECDSA or RSA key")


def _ssh_connect(conn_id: str) -> paramiko.SSHClient:
	"""Connect with the platform's Airflow connection, which a pod gets as the JSON env var AIRFLOW_CONN_<CONN_ID>."""
	var = f"AIRFLOW_CONN_{conn_id.upper()}"
	if var not in os.environ:
		raise RuntimeError(f"{var} is not set; it holds the Snellius SSH connection (is SNELLIUS_USER set?)")
	conn = json.loads(os.environ[var])
	extra = conn.get("extra", {})
	host, port = conn["host"], conn.get("port", 22)
	ssh = paramiko.SSHClient()
	entry = paramiko.hostkeys.HostKeyEntry.from_line(f"{host} {extra['host_key']}")
	ssh.get_host_keys().add(host if port == 22 else f"[{host}]:{port}", entry.key.get_name(), entry.key)
	ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
	# without a private key paramiko falls back to the ssh-agent, which is what a local run uses
	pkey = _parse_private_key(extra["private_key"]) if extra.get("private_key") else None
	ssh.connect(host, port=port, username=conn["login"], pkey=pkey, timeout=extra.get("conn_timeout", 30))
	return ssh


class SlurmExecutor:
	"""Submit trials as Slurm batch jobs on Snellius over SSH; jobs run in <remote_dir>/<sweep_id>/<config_index>/."""

	def __init__(self, settings: SlurmSettings, sweep_id: str):
		self.settings = settings
		self.base = core.job_dir(settings.slurm.remote_dir, sweep_id)
		self._ssh = None

	def connect(self) -> None:
		# one connection per process, which is one step; opened on first use since cancel_sweep never calls connect
		if self._ssh is None:
			self._ssh = _ssh_connect(self.settings.conn_id)
			self._sftp = self._ssh.open_sftp()
			self._run = client.paramiko_run(self._ssh)
			self._slurm = client.SlurmClient(self._run)

	def submit(self, config_index: int, **kwargs) -> str:
		self.connect()
		job_dir = core.job_dir(self.base, str(config_index))
		args_path = f"{job_dir}/{config_index}.json"
		script = core.render_sbatch(
			_TEMPLATE,
			{
				**self.settings.slurm.model_dump(),
				"sif": self.settings.apptainer.sif_path(self.settings.apptainer.tag),
				"data_dir": self.settings.data_dir,
				"job_dir": job_dir,
				"job_name": f"{kwargs['sweep_id']}-cfg{config_index:02d}",
				"args_path": args_path,
			},
		)
		client.stage_job(self._sftp, job_dir, script)
		with self._sftp.open(args_path, "w") as fh:
			fh.write(json.dumps({"config_index": config_index, **kwargs}))
		return self._slurm.submit(job_dir)

	def poll(self, jobs: dict[int, str]) -> dict[int, dict]:
		self.connect()
		done = {}
		for config_index, job_id in jobs.items():
			# check the job state before the file, so a job finishing in between is never missed
			state, exit_code = self._slurm.state(job_id)
			if not core.is_terminal(state):
				continue
			job_dir = core.job_dir(self.base, str(config_index))
			try:
				with self._sftp.open(f"{job_dir}/{config_index}.result.json") as fh:
					done[config_index] = json.loads(fh.read())
			except FileNotFoundError:
				done[config_index] = {
					"error": f"slurm job {job_id} ended {state} (exit {exit_code}) without a result; "
					f"log: {job_dir}/{core.slurm_log_name(job_id)}"
				}
		return done

	def cancel(self, job_id: str) -> None:
		self.connect()
		status, _, stderr = self._run(core.scancel_cmd(job_id), 60)
		# never raise: the job may already be finished, and the driver retries a failed cancel every step
		if status:
			log.warning("scancel %s exited %d: %s", job_id, status, stderr.strip())


def _alive(pid: int) -> bool:
	try:
		# an exited child stays a zombie while the in-process step loop is its parent
		return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
	except psutil.NoSuchProcess:
		return False


class LocalProcessExecutor:
	"""Run each trial as a detached local process; the PID is the job id."""

	def __init__(self, workdir: pathlib.Path):
		self.workdir = workdir

	def connect(self) -> None:
		self.workdir.mkdir(parents=True, exist_ok=True)

	def submit(self, config_index: int, **kwargs) -> str:
		args_path = self.workdir / f"{config_index}.json"
		args_path.write_text(json.dumps({"config_index": config_index, **kwargs}))
		detach = (
			{"creationflags": subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP}
			if os.name == "nt"
			else {"start_new_session": True}
		)
		# on Windows each trial streams to its own console window; elsewhere it inherits this terminal
		proc = subprocess.Popen(
			[sys.executable, "-m", "turboswan.mlops.sweeps.trial", str(args_path)], **detach
		)
		return str(proc.pid)

	def poll(self, jobs: dict[int, str]) -> dict[int, dict]:
		done = {}
		for config_index, pid in jobs.items():
			# check the process before the file, so an exit in between is never missed
			if _alive(int(pid)):
				continue
			result = self.workdir / f"{config_index}.result.json"
			done[config_index] = (
				json.loads(result.read_text())
				if result.exists()
				else {"error": f"process {pid} exited without a result"}
			)
		return done

	def cancel(self, job_id: str) -> None:
		try:
			psutil.Process(int(job_id)).terminate()
		except psutil.NoSuchProcess:
			pass


__all__ = ["LocalProcessExecutor", "SlurmExecutor", "SlurmSettings", "SteppedExecutor"]
