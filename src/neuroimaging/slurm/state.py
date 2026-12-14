"""Shared state for pending Slurm arrays and completion logs."""

import fcntl
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


@dataclass
class ArrayPlan:
    submitted_at: str | None = field(default=None, kw_only=True)
    pipeline: str
    group: str
    site: str
    subjects: list[str]
    completed_log: str
    settings: dict[str, Any]

    def write(self) -> Path:
        # Each submission gets its own snapshot. Later submissions cannot
        # change the subject assigned to a pending array index.
        log_dir = Path(self.completed_log).parent
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=log_dir,
            prefix=f"array_{self.pipeline}_", suffix=".json", delete=False,
        ) as stream:
            self.submitted_at = datetime.now().astimezone().isoformat(timespec="microseconds")
            json.dump(asdict(self), stream, indent=2)
            stream.write("\n")
        return Path(stream.name)

    @classmethod
    def read(cls, path: Path) -> "ArrayPlan":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def completed_subjects(path: Path) -> set[str]:
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        stream.seek(0)
        return set(stream.read().splitlines())


def record_completed(path: Path, subject: str) -> None:
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        existing = stream.read()
        if subject not in existing.splitlines():
            if existing and not existing.endswith("\n"):
                stream.write("\n")
            stream.write(subject + "\n")
            stream.flush()
    print(f"Recorded sub-{subject} in completed log: {path}")
