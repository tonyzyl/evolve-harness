"""Trusted, data-only contracts for the workspace submit tool. No provider or ML dependency."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from types import MappingProxyType

from evolve_harness.storage.records import redact_json


def object_schema(properties, required=None):
    return {'type': 'object', 'properties': properties, 'required': list(properties if required is None else required),
            'additionalProperties': False}


class SubmissionContract:
    """Default: submit() freezes the source only. No implicit plan, inference, I/O or evaluation.

    A trusted problem can subclass this for structural file checks; give any custom semantics a distinct
    contract_id and bump it when they change. Publish only safe rules/instructions. check_files must not
    execute or import submitted code. Raise ValueError with a public, repairable reason, not private logs.
    """
    contract_id = 'source-only'
    instructions = 'Call submit() with no arguments when the edited files are ready.'

    def initial(self):
        return {}

    def parameters(self):
        return object_schema({})

    def rules(self):
        """Public, operator-owned semantic settings; never accepted as tool arguments implicitly."""
        return {}

    def validate(self, arguments):
        if arguments != {}:
            raise ValueError('submit() takes no arguments')
        return arguments

    def check_files(self, files, validated):
        """Optional pure structural check on a read-only mapping of paths to text and validated arguments."""

    def declaration(self):
        if not isinstance(self.contract_id, str) or not self.contract_id.strip() or (
                type(self) is not SubmissionContract and self.contract_id == SubmissionContract.contract_id):
            raise ValueError('A custom submission contract needs its own stable contract_id')
        schema = self.parameters()
        if (not isinstance(schema, dict) or schema.get('type') != 'object' or not isinstance(schema.get('properties'), dict)
                or schema.get('additionalProperties') is not False):
            raise ValueError('submit needs a closed object schema (for a typed model use extra="forbid")')
        required = schema.get('required', [])
        if (not isinstance(required, list) or not all(isinstance(k, str) and k in schema['properties'] for k in required)
                or len(set(required)) != len(required)):
            raise ValueError('Invalid required fields in submission schema')
        public = {'id': self.contract_id, 'parameters': schema, 'instructions': self.instructions, 'rules': self.rules()}
        if not isinstance(self.instructions, str) or not isinstance(public['rules'], dict):
            raise ValueError('Submission instructions must be text and public rules a JSON object')
        if json.loads(json.dumps(public, ensure_ascii=False, allow_nan=False).encode()) != public:
            raise ValueError('Submission declaration must be JSON data')
        if redact_json(public) != public:
            raise ValueError('Submission contract must not publish credentials')
        return public

    def accept(self, files, arguments):
        """Same gate for seed, submit and evaluator-side revalidation. Never normalize the frozen artifact."""
        schema = self.parameters()
        if not isinstance(arguments, dict) or not set(schema.get('required', ())) <= arguments.keys() <= schema['properties'].keys():
            raise ValueError(f"Incorrect submit arguments: allowed {list(schema['properties'])}, required {schema.get('required', [])}")
        # Tool input is JSON, but a problem's Python seed could otherwise smuggle in tuples/non-string keys;
        # also reject nonfinite floats and lone surrogates before a receipt or provider request is written.
        raw = json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode('utf-8')
        detached = json.loads(raw)
        if detached != arguments or redact_json(detached) != detached:
            raise ValueError('Submission arguments must be public JSON data without credentials')
        try:
            validated = self.validate(detached)
            self.check_files(MappingProxyType(files), validated)
        except (KeyError, RecursionError) as error:
            # The editing loop treats these as tool input faults elsewhere. A broken trusted hook is not
            # a public rejection; do not return its private exception payload to the model for repair.
            raise RuntimeError('Trusted submission validator failed') from error
        return validated


@dataclass(frozen=True, kw_only=True)
class TypedSubmission(SubmissionContract):
    """One problem-owned Pydantic v2 object model supplies BOTH the tool schema and strict validation.

    Only adapters choosing this helper need Pydantic. Use a module-level picklable model; field constraints,
    nested models and cross-field validators are supported. Freeze the exact submitted JSON, not model defaults.
    """
    contract_id: str
    model: type
    baseline: dict
    instructions: str = 'Call submit with the declared arguments when the edited files are ready.'

    def initial(self):
        return deepcopy(self.baseline)

    def parameters(self):
        if not callable(getattr(self.model, 'model_json_schema', None)):
            raise ValueError('TypedSubmission requires a problem-owned Pydantic v2 object model')
        return self.model.model_json_schema()

    def validate(self, arguments):
        from pydantic import ValidationError
        try:
            return self.model.model_validate_json(json.dumps(arguments, allow_nan=False), strict=True)
        except ValidationError as error:
            # Do not echo the candidate's input or private exception context into its next turn.
            reasons = ['.'.join(map(str, e['loc'])) + ': ' + e['msg'] for e in
                       error.errors(include_input=False, include_url=False, include_context=False)]
            raise ValueError('Invalid submit arguments: ' + '; '.join(reasons)) from None
