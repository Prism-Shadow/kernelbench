"""Apply and audit one Agent-authored, bounded Skill patch without model calls.

CLI: apply --episode episode-request.json --operations workspace/ops.json
           --reflection workspace/reflection.json --candidate workspace/candidate_SKILL.md

Operations are an ordered JSON array, or an object with exactly ``schema``
(``kernelbench.skill-patch-operations/v1``) and ``operations``. At most four:
  {"op":"replace", "old_text":"unique text", "new_text":"replacement"}
  {"op":"delete", "old_text":"unique text"}
  {"op":"add", "anchor":"unique text", "position":"before|after", "text":"insertion"}
Anchors are evaluated after preceding operations. No version bump is implicit.
An empty array preserves the exact parent. Reflection remains Agent-authored;
this module does not analyze results, choose edits, or make acceptance decisions.

The receipt is the transaction commit marker. A sealed intent permits only the
same interrupted transaction to finish; changed inputs and existing conflicts
are refused. Immutable input snapshots make later collector verification
independent of mutable workspace notes. Native tool-call provenance must still
be checked by the controller: a content hash is not a digital signature.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from records import canonical_sha256, protocol_fingerprint, task_fingerprint


OPERATIONS_SCHEMA = 'kernelbench.skill-patch-operations/v1'
INTENT_SCHEMA = 'kernelbench.skill-patch-intent/v1'
RECEIPT_SCHEMA = 'kernelbench.skill-patch-receipt/v1'
SLOW_START = '<!-- SLOW_UPDATE_START -->'
SLOW_END = '<!-- SLOW_UPDATE_END -->'
MAX_OPERATIONS = 4
MAX_BYTES = 1024 * 1024


class PatchRefused(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise PatchRefused(reason)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def _pairs(items):
    value = {}
    for key, item in items:
        require(key not in value, 'Duplicate JSON key')
        value[key] = item
    return value


def decode_json(blob):
    def invalid_constant(_):
        raise PatchRefused('Non-finite JSON number')
    try:
        return json.loads(blob.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise PatchRefused('Malformed JSON evidence') from exc


def bytes_at(path):
    try:
        require(path.stat().st_size <= MAX_BYTES, 'Evidence exceeds size limit')
        blob = path.read_bytes()
    except OSError as exc:
        raise PatchRefused('Missing or unreadable evidence: '+path.name) from exc
    require(len(blob) <= MAX_BYTES, 'Evidence exceeds size limit')
    return blob


def object_at(path):
    value = decode_json(bytes_at(path))
    require(isinstance(value, dict), 'Expected evidence object: '+path.name)
    return value


def inside(raw, root, *, must_exist=True):
    p = Path(raw)
    require(p.is_absolute(), 'Paths must be absolute')
    try:
        relative = p.relative_to(root)
        p.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise PatchRefused('Path escapes the required episode directory') from exc
    require('..' not in relative.parts, 'Parent traversal is forbidden')
    require(not root.is_symlink(), 'Linked root is forbidden')
    for index in range(1, len(relative.parts)+1):
        require(not (root/Path(*relative.parts[:index])).is_symlink(),
                'Linked evidence or output is forbidden')
    if must_exist:
        require(p.is_file(), 'Missing evidence file: '+p.name)
    return p


def slow_span(text):
    require(text.count(SLOW_START) == text.count(SLOW_END) == 1,
            'Skill must contain exactly one protected slow block')
    start, end = text.index(SLOW_START), text.index(SLOW_END)+len(SLOW_END)
    require(start < end-len(SLOW_END), 'Protected slow markers are out of order')
    return start, end


def parse_operations(blob):
    value = decode_json(blob)
    if isinstance(value, dict):
        require(set(value) == {'schema', 'operations'} and
                value['schema'] == OPERATIONS_SCHEMA, 'Unsupported operations schema')
        value = value['operations']
    require(isinstance(value, list) and len(value) <= MAX_OPERATIONS,
            'An ordered list of at most four operations is required')
    shapes = {'replace': {'op', 'old_text', 'new_text'},
              'delete': {'op', 'old_text'},
              'add': {'op', 'anchor', 'position', 'text'}}
    for operation in value:
        require(isinstance(operation, dict) and isinstance(operation.get('op'), str)
                and operation['op'] in shapes, 'Unsupported patch operation')
        require(set(operation) == shapes[operation['op']], 'Unexpected operation fields')
        require(all(isinstance(v, str) and '\x00' not in v for v in operation.values()),
                'Operation fields must be text without NUL')
        if operation['op'] == 'add':
            require(operation['position'] in ('before', 'after') and
                    bool(operation['anchor']) and bool(operation['text']),
                    'Insertion needs a nonempty anchor/text and before/after position')
        else:
            require(bool(operation['old_text']), 'Replacement/deletion anchor is empty')
    return value


def replay(parent_bytes, operations):
    """Return exact candidate bytes; no normalization or metadata edits."""
    operations = parse_operations(json_bytes(operations))
    try:
        text = parent_bytes.decode('utf-8')
    except UnicodeError as exc:
        raise PatchRefused('Parent Skill is not UTF-8') from exc
    require('\x00' not in text, 'NUL in parent Skill')
    start, end = slow_span(text)
    protected = text[start:end]
    for operation in operations:
        start, end = slow_span(text)
        op = operation['op']
        anchor = operation['anchor'] if op == 'add' else operation['old_text']
        require(anchor in text and text.find(anchor) == text.rfind(anchor),
                'Patch anchor is absent or ambiguous')
        at = text.index(anchor)
        if op == 'add':
            position = at if operation['position'] == 'before' else at+len(anchor)
            require(not start < position < end, 'Insertion enters the protected slow block')
            text = text[:position]+operation['text']+text[position:]
        else:
            after = at+len(anchor)
            require(after <= start or at >= end, 'Patch touches the protected slow block')
            replacement = operation['new_text'] if op == 'replace' else ''
            text = text[:at]+replacement+text[after:]
        new_start, new_end = slow_span(text)
        require(text[new_start:new_end] == protected, 'Protected slow block changed')
        require(len(text.encode('utf-8')) <= MAX_BYTES, 'Candidate exceeds size limit')
    return text.encode('utf-8')


def episode_context(raw):
    path = Path(raw)
    require(path.is_absolute() and path.name == 'episode-request.json',
            'Expected the absolute episode-request.json path')
    episode = path.parent
    require(episode.resolve() == episode and not episode.is_symlink(),
            'Episode path must be canonical and unlinked')
    inside(path, episode)
    request_blob = bytes_at(path)
    request = decode_json(request_blob)
    require(isinstance(request, dict) and
            request.get('schema') == 'kernelbench.native-episode-request/v1',
            'Unsupported episode request')
    config = request.get('protocol_config', {})
    require(config.get('method') == 'skillopt' and config.get('rounds') == 1,
            'Only one declared SkillOpt update is supported')
    try:
        protocol = protocol_fingerprint(config)
        task = task_fingerprint(protocol, request['task_slug'],
                                request['task_source_sha256'], request['seed'])
    except (KeyError, TypeError, ValueError) as exc:
        raise PatchRefused('Invalid experiment identity') from exc
    require(request.get('workspace_dir') == str(episode/'workspace') and
            request.get('output_dir') == str(episode/'target'),
            'Request directories do not bind this episode')
    binding = {'request_sha256': digest(request_blob),
               'protocol_fingerprint': protocol, 'task_fingerprint': task}
    binding_path = inside(episode/'target/episode-binding.json', episode)
    require(object_at(binding_path) == binding, 'Target episode binding mismatch')
    return {'episode': episode, 'request_path': path, 'request': request,
            'binding': binding, 'binding_path': binding_path}


def sealed_parent(context):
    episode, binding = context['episode'], context['binding']
    evidence = {str(context['request_path']): binding['request_sha256'],
                str(context['binding_path']): digest(bytes_at(context['binding_path']))}
    measured = {}
    for kind, round_index in (('initial', 0), ('rollout', 1)):
        slot = f'{kind}-r{round_index:02d}'
        mp = inside(episode/'target/measured'/(slot+'.json'), episode)
        jp = inside(episode/'target/journals'/(slot+'.json'), episode)
        mb, jb = bytes_at(mp), bytes_at(jp)
        measurement, journal = decode_json(mb), decode_json(jb)
        require(isinstance(measurement, dict) and isinstance(journal, dict),
                'Malformed target evidence')
        require(measurement.get('status') == journal.get('status') == 'completed' and
                journal.get('measured_sha256') == digest(mb), 'Target stage is not sealed/completed')
        require(all(journal.get(k) == v for k, v in binding.items()) and
                all(measurement.get(k) == binding[k] for k in ('protocol_fingerprint', 'task_fingerprint')),
                'Target stage belongs to a different episode')
        require(measurement.get('task_slug') == context['request']['task_slug'] and
                measurement.get('kind') == journal.get('kind') == kind and
                measurement.get('round') == journal.get('round') == round_index and
                measurement.get('candidate_id') == slot,
                'Target stage identity mismatch')
        expected_path = episode/'target/states'/(slot+'.SKILL.md')
        require(measurement.get('skill_path') == str(expected_path),
                'Parent stage Skill path is unexpected')
        skill = bytes_at(inside(expected_path, episode))
        require(digest(skill) == measurement.get('skill_sha256') == journal.get('skill_sha256'),
                'Target Skill digest mismatch')
        evidence.update({str(mp): digest(mb), str(jp): digest(jb), str(expected_path): digest(skill)})
        measured[kind] = measurement
    initial, rollout = measured['initial'], measured['rollout']
    require(initial.get('method_accepted') is True and rollout.get('method_accepted') is False and
            all(m.get('accepted_skill_sha256') == initial['skill_sha256'] and
                m.get('accepted_skill_path') == initial['skill_path'] for m in measured.values()) and
            rollout['skill_sha256'] == initial['skill_sha256'],
            'Initial/rollout do not retain the sealed initial parent')
    parent = Path(initial['skill_path'])
    return parent, bytes_at(parent), evidence


@contextmanager
def episode_lock(context):
    path = inside(context['episode']/'target/episode.lock', context['episode'])
    with path.open('r+b') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PatchRefused('A target or patch operation is active') from exc
        yield


def put_new(path, blob):
    """Publish durable bytes atomically, never overwrite another artifact."""
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def ensure_bytes(path, blob):
    if path.exists():
        require(path.is_file() and not path.is_symlink() and bytes_at(path) == blob,
                'Existing transaction artifact conflicts: '+path.name)
    else:
        put_new(path, blob)


def _verify_locked(context):
    episode = context['episode']
    receipt_path = inside(episode/'patch/receipt.json', episode)
    receipt = object_at(receipt_path)
    require(receipt.get('schema') == RECEIPT_SCHEMA and receipt.get('status') == 'applied',
            'Unsupported patch receipt')
    intent_path = inside(episode/'patch/intent.json', episode)
    intent = object_at(intent_path)
    require(receipt.get('intent_sha256') == digest(bytes_at(intent_path)) and
            receipt.get('transaction') == intent and intent.get('schema') == INTENT_SCHEMA,
            'Patch transaction seal mismatch')
    require(intent.get('episode_request') == str(context['request_path']) and
            intent.get('binding') == context['binding'] and
            intent.get('helper_sha256') == digest(Path(__file__).read_bytes()),
            'Patch receipt belongs to another episode or helper')
    parent, parent_blob, evidence = sealed_parent(context)
    require(intent.get('evidence_sha256') == evidence and
            intent.get('parent') == {'path': str(parent), 'sha256': digest(parent_blob)},
            'Sealed parent evidence changed')
    inputs = intent.get('inputs', {})
    blobs = {}
    for label in ('operations', 'reflection'):
        info = inputs.get(label, {})
        inside(info.get('path', ''), episode/'workspace', must_exist=False)
        snapshot = inside(episode/'patch'/(label+'.json'), episode)
        require(info.get('snapshot_path') == str(snapshot), 'Unexpected input snapshot path')
        blobs[label] = bytes_at(snapshot)
        require(digest(blobs[label]) == info.get('sha256'), 'Input snapshot digest mismatch')
    reflection = decode_json(blobs['reflection'])
    require(isinstance(reflection, dict) and bool(reflection), 'Reflection snapshot is empty')
    operations = parse_operations(blobs['operations'])
    require(intent.get('operations_sha256') == canonical_sha256(operations) and
            intent.get('operation_count') == len(operations), 'Operations seal mismatch')
    candidate_info = intent.get('candidate', {})
    candidate = inside(candidate_info.get('path', ''), episode/'workspace')
    output = replay(parent_blob, operations)
    require(bytes_at(candidate) == output and candidate_info.get('sha256') == digest(output),
            'Candidate differs from exact patch replay')
    require(receipt.get('unchanged') is (output == parent_blob) and
            receipt.get('exact_replay') is True and receipt.get('protected_slow_block_preserved') is True,
            'Receipt replay claim is inconsistent')
    require(all(receipt.get(key) == value for key, value in receipt_aliases(episode, intent).items()),
            'Receipt convenience fields disagree with the sealed transaction')
    require(receipt.get('generated_by') == 'mechanical_skill_patch' and
            receipt.get('additional_model_calls') == receipt.get('additional_gpu_evaluations') == 0 and
            receipt.get('acceptance_decided') is False,
            'Receipt must describe only mechanical patching')
    return receipt


def receipt_aliases(episode, intent):
    """Stable controller/bridge fields, also checked against the full seal."""
    return {'receipt_path': str(episode/'patch/receipt.json'),
            'candidate_path': intent['candidate']['path'],
            'candidate_sha256': intent['candidate']['sha256'],
            'parent_path': intent['parent']['path'],
            'parent_sha256': intent['parent']['sha256'],
            'operation_count': intent['operation_count'],
            'operations_sha256': intent['operations_sha256'],
            'operations_snapshot_path': intent['inputs']['operations']['snapshot_path'],
            'operations_input_sha256': intent['inputs']['operations']['sha256'],
            'reflection_snapshot_path': intent['inputs']['reflection']['snapshot_path'],
            'reflection_sha256': intent['inputs']['reflection']['sha256']}


def verify_receipt(episode_request, *, already_locked=False):
    """Read-only verification; controller separately checks native tool trace.

    ``already_locked`` is for the target bridge/collector while it already owns
    this episode's exclusive target/episode.lock; it only avoids a second flock.
    """
    context = episode_context(episode_request)
    if already_locked:
        return _verify_locked(context)
    with episode_lock(context):
        return _verify_locked(context)


def apply_patch(episode_request, operations_path, reflection_path, candidate_path):
    context = episode_context(episode_request)
    episode, workspace = context['episode'], context['episode']/'workspace'
    operations_path = inside(operations_path, workspace)
    reflection_path = inside(reflection_path, workspace)
    candidate_path = inside(candidate_path, workspace, must_exist=False)
    require(candidate_path.suffix == '.md' and candidate_path.parent.is_dir(),
            'Candidate must be an .md file in an existing workspace directory')
    require(len({operations_path, reflection_path, candidate_path}) == 3,
            'Input and output paths must be distinct')
    blobs = {'operations': bytes_at(operations_path), 'reflection': bytes_at(reflection_path)}
    operations = parse_operations(blobs['operations'])
    reflection = decode_json(blobs['reflection'])
    require(isinstance(reflection, dict) and bool(reflection), 'Agent reflection must be a nonempty object')
    with episode_lock(context):
        # The immutable request must not change while obtaining the lock.
        require(digest(bytes_at(context['request_path'])) == context['binding']['request_sha256'],
                'Episode request changed before patching')
        parent, parent_blob, evidence = sealed_parent(context)
        output = replay(parent_blob, operations)
        patch_dir = episode/'patch'
        inside(patch_dir, episode, must_exist=False)
        patch_dir.mkdir(exist_ok=True, mode=0o700)
        intent_path, receipt_path = patch_dir/'intent.json', patch_dir/'receipt.json'
        intent = {'schema': INTENT_SCHEMA, 'episode_request': str(context['request_path']),
                  'binding': context['binding'], 'task_slug': context['request']['task_slug'],
                  'helper_sha256': digest(Path(__file__).read_bytes()),
                  'parent': {'path': str(parent), 'sha256': digest(parent_blob)},
                  'candidate': {'path': str(candidate_path), 'sha256': digest(output)},
                  'inputs': {label: {'path': str(path), 'sha256': digest(blobs[label]),
                                     'snapshot_path': str(patch_dir/(label+'.json'))}
                             for label, path in (('operations', operations_path), ('reflection', reflection_path))},
                  'operation_count': len(operations), 'operations_sha256': canonical_sha256(operations),
                  'evidence_sha256': evidence}
        if receipt_path.exists():
            receipt = _verify_locked(context)
            require(receipt['transaction'] == intent, 'The one allowed patch already used different inputs')
            return receipt
        for folder in ('journals', 'measured'):
            require(not (episode/'target'/folder/'selection-r01.json').exists(),
                    'Selection has started without a committed patch receipt')
        if intent_path.exists():
            require(object_at(inside(intent_path, episode)) == intent,
                    'An interrupted patch used different inputs')
        else:
            require(not candidate_path.exists(), 'Candidate already exists without a patch transaction')
            require(not any(patch_dir.iterdir()), 'Unrecognized partial patch artifacts')
            put_new(intent_path, json_bytes(intent))
        for label, blob in blobs.items():
            snapshot = inside(patch_dir/(label+'.json'), episode, must_exist=False)
            ensure_bytes(snapshot, blob)
        require(all(digest(bytes_at(Path(path))) == value
                    for path, value in evidence.items()), 'Parent evidence changed during patch transaction')
        ensure_bytes(candidate_path, output)
        receipt = {'schema': RECEIPT_SCHEMA, 'status': 'applied',
                   'generated_by': 'mechanical_skill_patch',
                   'created_at_utc': datetime.now(timezone.utc).isoformat(),
                   'transaction': intent, 'intent_sha256': digest(bytes_at(intent_path)),
                   'exact_replay': True, 'protected_slow_block_preserved': True,
                   'unchanged': output == parent_blob,
                   'additional_model_calls': 0, 'additional_gpu_evaluations': 0,
                   'acceptance_decided': False, **receipt_aliases(episode, intent)}
        put_new(receipt_path, json_bytes(receipt))
        return _verify_locked(context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    apply = subparsers.add_parser('apply')
    apply.add_argument('--episode', type=Path, required=True)
    apply.add_argument('--operations', type=Path, required=True)
    apply.add_argument('--reflection', type=Path, required=True)
    apply.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = apply_patch(args.episode, args.operations, args.reflection, args.candidate)
        receipt_path = args.episode.parent/'patch/receipt.json'
        print(json.dumps({'status': 'applied', 'receipt_path': str(receipt_path),
                          'receipt_sha256': digest(receipt_path.read_bytes()),
                          'candidate_sha256': receipt['transaction']['candidate']['sha256'],
                          'operation_count': receipt['transaction']['operation_count'],
                          'unchanged': receipt['unchanged']}, sort_keys=True))
        return 0
    except (PatchRefused, OSError, ValueError, KeyError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, PatchRefused) else 'Malformed or inaccessible patch evidence'
        print(json.dumps({'status': 'refused', 'reason': reason}, sort_keys=True))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
