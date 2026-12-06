"""Wire identities for an in-memory preview, with binary32 values carried as text."""
import hashlib
import json
import struct
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
Bits = Annotated[str, Field(pattern=r'^[0-9a-f]{8}$')]


class NativeSelection(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    revision_id: UUID | None  # Explicit null selects the original artifact.


class NativeBinding(NativeSelection):
    source_run_id: UUID
    parent_model_sha256: Digest
    structure_sha256: Digest
    preprocessing_sha256: Digest
    bounds_sha256: Digest


class NativeScalarEdit(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    tensor_key: str = Field(min_length=1, max_length=200)
    index: list[Annotated[StrictInt, Field(ge=0)]] = Field(min_length=1, max_length=3)
    expected_before: Bits
    value: str = Field(min_length=1, max_length=192,
                       pattern=r'^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$')


class NativePreviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    binding: NativeBinding
    edits: list[NativeScalarEdit] = Field(min_length=1, max_length=128)


class NativeCommitRequest(NativePreviewRequest):
    request_id: UUID


class SavedScalarEdit(NativeScalarEdit):
    raw_before: str
    raw_after: str
    after_bits: Bits


class NativeEditAudit(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    request_id: UUID
    producer: Literal['ruflex.studio.native_parameter_edit/v1', 'ruflex.studio.native_parameter_edit/v2']
    binding: NativeBinding
    split_identity: Digest
    payload_sha256: Digest
    edits: list[SavedScalarEdit] = Field(min_length=1, max_length=128)

    def draft(self):
        return NativePreviewRequest(binding=self.binding, edits=[
            NativeScalarEdit(**edit.model_dump(include=set(NativeScalarEdit.model_fields))) for edit in self.edits])

    @model_validator(mode='after')
    def exact_values(self):
        addresses = set()
        for edit in self.edits:
            key = (edit.tensor_key, tuple(edit.index))
            if key in addresses:
                raise ValueError('Duplicate scalar address in native edit audit.')
            addresses.add(key)
            for bits, text in [(edit.expected_before, edit.raw_before), (edit.after_bits, edit.raw_after)]:
                exact = Decimal.from_float(struct.unpack('>f', bytes.fromhex(bits))[0])
                if not exact.is_finite() or str(exact) != text:
                    raise ValueError('Inconsistent raw value and bits in native edit audit.')
            try:
                value = Decimal(edit.value)
            except InvalidOperation as error:
                raise ValueError('Requested decimal exceeds the supported range.') from error
            saved = Decimal(edit.raw_after)
            if not value.is_finite() or value != saved or value.is_signed() != saved.is_signed():
                raise ValueError('Requested decimal differs from saved scalar.')
        if all(e.expected_before == e.after_bits for e in self.edits):
            raise ValueError('Без изменений. Сохранение отдельной версии не требуется.')
        if self.payload_sha256 != payload_hash(self.draft().model_dump(mode='json')):
            raise ValueError('Native edit audit request digest mismatch.')
        return self


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def payload_hash(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()
