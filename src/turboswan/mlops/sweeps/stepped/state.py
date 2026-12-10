"""State a stepped sweep persists between steps."""

import pathlib

from deltares_ai_platform_sdk.io import s3_client
from pydantic import BaseModel

# str only for "s3://bucket/key"; pathlib.Path would collapse the "//"
StateLocation = pathlib.Path | str


def _split_s3(url: str) -> tuple[str, str]:
	bucket, _, key = url.removeprefix("s3://").partition("/")
	return bucket, key


class PendingTrial(BaseModel):
	# exists so we don't have to keep 2 dicts in sync
	job_id: str
	overrides: dict


class SweepState(BaseModel):
	"""Everything a sweep step needs to pick up where the previous one stopped; must stay JSON serializable."""

	parent_run_id: str
	study_name: str | None = None
	prior_best: float | None = None
	first_index: int
	next_index: int
	pending: dict[int, PendingTrial] = {}
	results: list[dict] = []
	finished: bool = False

	def record(self, config_index: int, result: dict) -> None:
		"""Move a trial from pending to results."""
		self.pending.pop(config_index)
		self.results.append(result)

	@classmethod
	def load(cls, location: StateLocation) -> "SweepState | None":
		"""Return the saved state, or None if nothing is saved there yet."""
		if isinstance(location, str):
			bucket, key = _split_s3(location)
			client = s3_client()
			try:
				body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
			except client.exceptions.NoSuchKey:
				return None
			return cls.model_validate_json(body)
		return cls.model_validate_json(location.read_text()) if location.exists() else None

	def save(self, location: StateLocation) -> None:
		text = self.model_dump_json(indent=2)
		if isinstance(location, str):
			# a single PUT is atomic, so no tmp-then-rename is needed
			bucket, key = _split_s3(location)
			s3_client().put_object(
				Bucket=bucket, Key=key, Body=text.encode("utf-8"), ContentType="application/json"
			)
			return
		# write-then-rename so a killed pod never leaves a truncated state file
		tmp = location.with_suffix(".tmp")
		tmp.write_text(text)
		tmp.replace(location)


__all__ = ["PendingTrial", "StateLocation", "SweepState"]
