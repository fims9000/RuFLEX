"""Deterministic Gaussian byte patches and declarative native scalar overlays.

The transport verifier treats data.pkl as opaque. No pickle reader, torch loader,
imported object or user path is used. The local verifier independently compares
the full named state of a trusted restored checkpoint against the S01 calculation.
"""
import io
import json
from hashlib import sha256
from math import prod
import re
import zipfile

from ruflex.domain.native_parameters import NativeEditAudit, canonical_bytes


def _layout(spec, storage):
    # Fixed registration order in TransparentFuzzyBlock and SugenoDecisionLayer,
    # one contiguous float32 storage per parameter. Input routing is in config.
    shapes = {}
    for prefix, layer in [('stages.0.blocks.0.block', spec['feature_block']), ('decision_layer', spec['decision_layer'])]:
        count = len(storage[len(shapes)]) // 4
        if count < 1:
            raise ValueError('Missing native rule storage.')
        shapes[prefix + '.rule_logits'] = (count,)
        if prefix == 'decision_layer':
            if layer['output_dim'] != 1:
                raise ValueError('Expected scalar decision layer.')
            shapes[prefix + '.rule_bias'] = (count, 1)
            shapes[prefix + '.rule_weights'] = (count, len(layer['variables']), 1)
        else:
            shapes[prefix + '.raw_consequents'] = (count, layer['n_concepts'])
        for i, variable in enumerate(layer['variables']):
            m = variable['membership']
            if m['kind'] != 'gaussian':
                raise ValueError('Expected Gaussian terms.')
            for field in ('centers', 'raw_spreads'):
                shapes[f'{prefix}.variables.{i}.membership.{field}'] = (len(m['term_names']),)
    if len(storage) != len(shapes) or any(len(storage[i]) != 4 * prod(shape) for i, shape in enumerate(shapes.values())):
        raise ValueError('Unsupported native storage layout.')
    return {name: (i, shape) for i, (name, shape) in enumerate(shapes.items())}


def edited_checkpoint(parent: bytes, spec: dict, audit: NativeEditAudit) -> bytes:
    if sha256(parent).hexdigest() != audit.binding.parent_model_sha256:
        raise ValueError('Native edit parent hash mismatch.')
    try:
        with zipfile.ZipFile(io.BytesIO(parent)) as archive:
            entries = archive.infolist()
            if (not entries or len(entries) > 1000 or sum(i.file_size for i in entries) > 64 * 1024**2
                    or any(i.compress_type != zipfile.ZIP_STORED or i.flag_bits & 1 for i in entries)):
                raise ValueError('Unsupported native checkpoint container.')
            prefix = entries[0].filename.partition('/')[0] + '/'
            members = {}
            for item in entries:
                name = item.filename.removeprefix(prefix)
                if (not item.filename.startswith(prefix) or name in members or not re.fullmatch(
                        r'data/[0-9]+|data\.pkl|\.format_version|\.storage_alignment|version|byteorder|\.data/serialization_id|ruflex-edit\.json', name)):
                    raise ValueError('Unsupported or duplicate native checkpoint member.')
                members[name] = archive.read(item)
        if 'data.pkl' not in members or members.get('byteorder', b'little') != b'little':
            raise ValueError('Expected little-endian native tensor storage.')
        storage = [bytearray(members[f'data/{i}']) for i in range(sum(n.startswith('data/') for n in members))]
        layout = _layout(spec, storage)
        for edit in audit.edits:
            slot, shape = layout[edit.tensor_key]
            if len(edit.index) != len(shape) or any(i >= n for i,n in zip(edit.index, shape)):
                raise ValueError('Native scalar offset exceeds stored shape.')
            offset = 0
            for index, size in zip(edit.index, shape):
                offset = offset * size + index
            pos = 4 * offset
            if storage[slot][pos:pos+4] != bytes.fromhex(edit.expected_before)[::-1]:
                raise ValueError('Native storage does not match the expected-before bits.')
            storage[slot][pos:pos+4] = bytes.fromhex(edit.after_bits)[::-1]
        members.update({f'data/{i}': value for i,value in enumerate(storage)})
        members['ruflex-edit.json'] = canonical_bytes(audit.model_dump(mode='json'))
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_STORED) as archive:
            for name, value in members.items():
                info = zipfile.ZipInfo(prefix + name)  # fixed ZIP epoch, platform and permissions
                info.create_system = 0
                info.external_attr = 0o600 << 16
                archive.writestr(info, value)
        return output.getvalue()
    except (KeyError, TypeError, IndexError, zipfile.BadZipFile) as error:
        raise ValueError('Invalid native edit storage layout.') from error


# V2 preserves the original checkpoint container and its own integrity fields.
# The immutable model version is a declarative, content-addressed overlay,
# not a PyTorch bundle. The local loader restores only verified parent weights.
OVERLAY_FORMAT = 'ruflex.native-scalar-overlay/v1'
OVERLAY_MEDIA_TYPE = 'application/vnd.ruflex.native-scalar-overlay+json'
OVERLAY_PRODUCER = 'ruflex.studio.native_parameter_edit/v2'


def native_edit_bytes(parent: bytes, spec: dict, audit: NativeEditAudit) -> bytes:
    if audit.producer != OVERLAY_PRODUCER:
        return edited_checkpoint(parent, spec, audit)
    if sha256(parent).hexdigest() != audit.binding.parent_model_sha256:
        raise ValueError('Native overlay parent hash mismatch.')
    return canonical_bytes({'format': OVERLAY_FORMAT, 'audit': audit.model_dump(mode='json')})


def read_overlay(data: bytes) -> NativeEditAudit:
    if len(data) > 256 * 1024:
        raise ValueError('Native overlay exceeds its size limit.')
    try:
        obj = json.loads(data)
        audit = NativeEditAudit.model_validate(obj['audit'])
        if (obj.get('format') != OVERLAY_FORMAT or audit.producer != OVERLAY_PRODUCER
                or data != canonical_bytes({'format': OVERLAY_FORMAT, 'audit': audit.model_dump(mode='json')})):
            raise ValueError('Noncanonical native overlay.')
        return audit
    except (KeyError, TypeError, RecursionError, UnicodeError) as error:
        raise ValueError('Invalid native scalar overlay.') from error
