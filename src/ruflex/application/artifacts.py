from __future__ import annotations
import hashlib, json, os, re, sqlite3, stat, tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from threading import RLock
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from ruflex._paths import display_path, filesystem_path, replace_file

# In-process only. Windows cannot replace the index while SQLite has it open.
_index_guard = RLock()

class ArtifactIntegrityError(RuntimeError): pass
class ArtifactMetadata(BaseModel):
 model_config=ConfigDict(extra="forbid"); media_type:str; source_kind:Literal["upload","generated","imported","external"]; original_name:str|None=None; source_uri:str|None=None; parent_artifacts:list[str]=Field(default_factory=list); producer:dict[str,str]|None=None
class ArtifactRef(BaseModel): sha256:str=Field(pattern=r"^[0-9a-f]{64}$")
class ArtifactRecord(ArtifactMetadata): schema_version:int=1; sha256:str; size_bytes:int; relative_blob_path:str; created_at:datetime
class ArtifactVerification(BaseModel): sha256:str; valid:bool; actual_sha256:str|None=None; message:str
class IndexReport(BaseModel): artifact_count:int
class ArtifactStore:
 def __init__(self,project_root:Path):
  self.root = filesystem_path(Path(project_root).resolve())
  self.blob_root = self.root / "artifacts" / "sha256"
  self.metadata_root = self.root / "objects" / "artifacts"
  self.index_path = self.root / "artifacts" / "index.sqlite"
  # Check both destinations before mkdir can follow a pre-existing link.
  self._check_storage_directories()
  self.blob_root.mkdir(parents=True, exist_ok=True)
  self.metadata_root.mkdir(parents=True, exist_ok=True)
 def ingest_bytes(self, data: bytes, *, metadata: ArtifactMetadata) -> ArtifactRef:
  digest = hashlib.sha256(data).hexdigest()
  blob = self._blob(digest)
  record = self._record(digest)
  with self._write_lock():
   blob_exists = self._check_path(blob)
   record_exists = self._check_path(record)
   if blob_exists and hashlib.sha256(blob.read_bytes()).hexdigest() != digest:
    raise ArtifactIntegrityError(f"Existing artifact blob hash mismatch: {digest}")
   # A duplicate is successful only if the existing receipt describes these bytes.
   # Validate before writing even when the blob is missing (partial prior ingest).
   if record_exists:
    self._read_matching_record(ArtifactRef(sha256=digest), len(data))
   blob_written = False
   record_written = False
   try:
    if not blob_exists:
     self._write(blob, data)
     blob_written = True
    if not record_exists:
     payload = ArtifactRecord(
      **metadata.model_dump(),
      sha256=digest,
      size_bytes=len(data),
      relative_blob_path=self._relative_blob_path(blob),
      created_at=datetime.now(timezone.utc),
     )
     self._write(record, json.dumps(payload.model_dump(mode="json"), sort_keys=True).encode())
     record_written = True
    self._rebuild_index()
   except Exception:
    if record_written:
     record.unlink()
    if blob_written:
     blob.unlink()
    raise
  return ArtifactRef(sha256=digest)
 def ingest_file(self,path:Path,*,metadata:ArtifactMetadata)->ArtifactRef:
  path=Path(path)
  if not path.is_file() or path.is_symlink(): raise ArtifactIntegrityError("Artifact source must be a regular non-symlink file.")
  return self.ingest_bytes(path.read_bytes(),metadata=metadata)
 def verify(self, reference: ArtifactRef) -> ArtifactVerification:
  blob = self._blob(reference.sha256)
  if not self._is_canonical_file(blob):
   return ArtifactVerification(sha256=reference.sha256, valid=False, message="Artifact blob is missing or unsafe.")
  actual = hashlib.sha256(blob.read_bytes()).hexdigest()
  if actual != reference.sha256:
   return ArtifactVerification(sha256=reference.sha256, actual_sha256=actual, valid=False, message="Artifact blob hash mismatch.")
  try:
   self._read_matching_record(reference, blob.stat().st_size)
  except ArtifactIntegrityError as error:
   return ArtifactVerification(sha256=reference.sha256, actual_sha256=actual, valid=False, message=str(error))
  return ArtifactVerification(sha256=reference.sha256, actual_sha256=actual, valid=True, message="Artifact verified.")

 def _read_matching_record(self, reference: ArtifactRef, size: int) -> ArtifactRecord:
  record_path = self._record(reference.sha256)
  if not self._is_canonical_file(record_path):
   raise ArtifactIntegrityError("Artifact metadata is missing or unsafe.")
  try:
   record = ArtifactRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
  except (OSError, ValidationError, ValueError) as error:
   raise ArtifactIntegrityError("Artifact metadata is malformed.") from error
  canonical = self._relative_blob_path(self._blob(reference.sha256))
  # Only the two exact spellings are valid; never open the metadata-supplied path.
  if (
   record.sha256 != reference.sha256
   or record.size_bytes != size
   or record.relative_blob_path not in (canonical, canonical.replace("/", "\\"))
  ):
   raise ArtifactIntegrityError("Artifact metadata does not match the canonical blob identity.")
  return record

 def _relative_blob_path(self, blob: Path) -> str:
  return blob.relative_to(self.root).as_posix()

 def _check_path(self, path: Path, *, directory: bool = False) -> bool:
  """Reject existing linked/non-regular components; return False for a missing path.

  The resolved project root is the trust boundary. This check covers pre-existing
  links/reparse points, not concurrent hostile replacement of directories.
  """
  try:
   relative = path.relative_to(self.root)
  except ValueError as error:
   raise ArtifactIntegrityError("Artifact path escapes project root.") from error
  if ".." in relative.parts:
   raise ArtifactIntegrityError("Artifact path escapes project root.")
  components = (self.root, *(self.root.joinpath(*relative.parts[:i]) for i in range(1, len(relative.parts) + 1)))
  for index, current in enumerate(components):
   try:
    info = current.lstat()
   except FileNotFoundError:
    return False
   if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
    raise ArtifactIntegrityError(f"Unsafe artifact path (link or reparse point): {current}")
   needs_directory = index < len(components) - 1 or directory
   if not (stat.S_ISDIR(info.st_mode) if needs_directory else stat.S_ISREG(info.st_mode)):
    raise ArtifactIntegrityError(f"Unsafe artifact path (unexpected file type): {current}")
  return True

 def _check_storage_directories(self) -> None:
  self._check_path(self.blob_root, directory=True)
  self._check_path(self.metadata_root, directory=True)

 def _is_canonical_file(self, path: Path) -> bool:
  try:
   return self._check_path(path)
  except (ArtifactIntegrityError, OSError, RuntimeError):
   return False

 def open(self,reference:ArtifactRef):
  result=self.verify(reference)
  if not result.valid: raise ArtifactIntegrityError(result.message)
  return self._blob(reference.sha256).open("rb")
 def materialize(self,reference:ArtifactRef,destination:Path)->Path:
  target = filesystem_path((self.root / destination).resolve())
  try:target.relative_to(self.root)
  except ValueError as e: raise ArtifactIntegrityError("Materialization destination escapes project root.") from e
  if target.exists(): raise ArtifactIntegrityError("Materialization destination already exists.")
  with self.open(reference) as f:self._write(target,f.read())
  return target
 def index_snapshot(self) -> dict[str, tuple[int, str, str]]:
  """Copy index rows and close SQLite before returning to artifact readers."""
  if not self._check_path(self.index_path):
   raise ArtifactIntegrityError("Artifact index is missing.")
  uri = display_path(self.index_path).as_uri() + "?mode=ro&immutable=1"
  with _index_guard, closing(sqlite3.connect(uri, uri=True)) as connection:
   return {sha: (size, media, source) for sha, size, media, source in connection.execute(
    "SELECT sha256, size_bytes, media_type, source_kind FROM artifacts"
   )}

 @contextmanager
 def _write_lock(self) -> Iterator[None]:
  # SQLite coordinates threads and processes on a stable file while the derived
  # index is replaced. Closing the connection releases the transaction lock.
  self._check_storage_directories()
  self._check_path(self.index_path)
  lock_path = self.index_path.with_name(".index-write-lock.sqlite")
  self._check_path(lock_path)
  # SQLite may access a pre-existing journal while opening the lock database.
  for suffix in ("-journal", "-wal", "-shm"):
   self._check_path(lock_path.with_name(lock_path.name + suffix))
  with _index_guard, closing(sqlite3.connect(lock_path, timeout=30)) as lock:
   lock.execute("BEGIN IMMEDIATE")
   yield

 def rebuild_index(self) -> IndexReport:
  with self._write_lock():
   return self._rebuild_index()

 def _rebuild_index(self) -> IndexReport:
  self._check_storage_directories()
  self._check_path(self.index_path)
  records = self.list_records()
  report = IndexReport(artifact_count=len(records))
  fd, name = tempfile.mkstemp(prefix=".artifact-index-", suffix=".sqlite", dir=self.index_path.parent)
  os.close(fd)
  temp = Path(name)
  try:
   with closing(sqlite3.connect(temp)) as index:
    index.execute(
     "create table artifacts (sha256 text primary key,size_bytes integer,media_type text,source_kind text)"
    )
    index.executemany(
     "insert into artifacts values (?,?,?,?)",
     ((record.sha256, record.size_bytes, record.media_type, record.source_kind) for record in records),
    )
    index.commit()
   replace_file(temp, self.index_path)
  finally:
   temp.unlink(missing_ok=True)
  return report
 def list_records(self)->list[ArtifactRecord]:
  self._check_path(self.metadata_root, directory=True)
  records = []
  for path in sorted(self.metadata_root.glob("*.json")):
   if not self._check_path(path):
    raise ArtifactIntegrityError("Artifact metadata disappeared while reading inventory.")
   records.append(ArtifactRecord.model_validate_json(path.read_text(encoding="utf-8")))
  return records
 def _blob(self,digest:str)->Path:
  if not re.fullmatch(r"[0-9a-f]{64}",digest):raise ArtifactIntegrityError("Invalid artifact SHA-256.")
  return self.blob_root/digest[:2]/digest
 def _record(self,digest:str)->Path:return self.metadata_root/f"{digest}.json"
 def _write(self, path: Path, data: bytes):
  self._check_path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  self._check_path(path)
  fd, name = tempfile.mkstemp(prefix=".artifact-", dir=path.parent)
  temp = Path(name)
  try:
   with os.fdopen(fd,"wb") as h:h.write(data);h.flush();os.fsync(h.fileno())
   replace_file(temp,path)
  finally:temp.unlink(missing_ok=True)
