"""Direct OpenAI: Chat Completions for text, stateless Responses for workspace tools."""
from __future__ import annotations

import logging

from openevolve.llm.base import ModelOutputError

from evolve_harness.llm.accounting import prompt_cache_usage
from evolve_harness.llm.chat import ChatCompletionLLM, environment_key, output_budget

API_BASE = "https://api.openai.com/v1"


class _ToolReply(dict):
    """The usual journal-visible assistant message, plus transient native replay data for this turn only."""
    def __init__(self, response):
        if response.status == 'incomplete':
            raise ModelOutputError('OpenAI workspace response was incomplete')
        if response.status != 'completed':
            raise RuntimeError('OpenAI workspace request did not complete')
        self._items = []
        calls, text = [], []
        for item in response.output:
            if item.type == 'function_call':
                if not item.call_id or not item.name or not isinstance(item.arguments, str):
                    raise ModelOutputError('OpenAI returned a malformed function call')
                # Keep the provider item ID/order; take arguments from the public call after workspace redaction.
                self._items.append((len(calls), item.model_dump(mode='json', exclude_none=True, exclude={'arguments'}, by_alias=True)))
                calls.append({'id': item.call_id, 'type': 'function',
                              'function': {'name': item.name, 'arguments': item.arguments}})
            elif item.type in ('reasoning', 'message'):
                self._items.append(item.model_dump(mode='json', exclude_none=True))
                if item.type == 'message':
                    text.extend(part.text for part in item.content if part.type == 'output_text')
            else:
                raise ModelOutputError('OpenAI returned an unexpected workspace output item')
        if not calls:
            raise ModelOutputError('OpenAI ended the turn without a function call')
        super().__init__(role='assistant', content=''.join(text) or None, tool_calls=calls)

    def replay(self):
        for item in self._items:
            if isinstance(item, tuple):
                index, fields = item
                yield {**fields, 'arguments': self['tool_calls'][index]['function']['arguments']}
            else:
                yield item


def _responses_input(messages):
    for msg in messages:
        if isinstance(msg, _ToolReply):
            yield from msg.replay()
        elif msg['role'] == 'tool':
            yield {'type': 'function_call_output', 'call_id': msg['tool_call_id'], 'output': msg['content']}
        elif msg['role'] == 'user':
            yield msg
        else:
            raise ValueError('Unexpected message in direct OpenAI workspace history')


class DirectOpenAILLM(ChatCompletionLLM):
    def __init__(self, model_cfg, *, usage_directory=None, session_id, omitted_parameters=(), workspace_responses=False):
        self.workspace_responses = workspace_responses
        self.omitted_parameters = omitted_parameters
        super().__init__(model_cfg, api_base=API_BASE, provider_name="OpenAI",
                         get_api_key=lambda: environment_key("OPENAI_API_KEY"),
                         usage_directory=usage_directory, session_id=session_id)

    async def _call_api(self, params):
        if not self.workspace_responses or 'tools' not in params:
            return await super()._call_api(params)
        self.last_usage = None
        params, _, metadata = await self.prepare_request(dict(params))
        system, *messages = params.pop('messages')
        assert system['role'] == 'system'
        tools = params.pop('tools')
        # Responses has no seed parameter. Keep the ensemble's local RNG and Chat Completions unchanged.
        if params.pop('seed', None) is not None and not self._seed_skip_logged:
            logging.getLogger(__name__).info('Omitting unsupported model seed from OpenAI Responses requests')
            self._seed_skip_logged = True
        if 'max_completion_tokens' in params:
            params['max_output_tokens'] = params.pop('max_completion_tokens')
        if 'reasoning_effort' in params:
            params['reasoning'] = {'effort': params.pop('reasoning_effort')}
        if 'verbosity' in params:
            params['text'] = {'verbosity': params.pop('verbosity')}
        recorded = {k: params[k] for k in ('max_output_tokens', 'reasoning', 'temperature', 'top_p', 'store', 'text') if k in params}
        async with self._attempt({'endpoint': '/v1/responses', **recorded}) as (client, attempt):
            response = await client.responses.create(**params, instructions=system['content'],
                input=list(_responses_input(messages)), include=['reasoning.encrypted_content'],
                tools=[{'type': 'function', 'strict': False, **t['function']} for t in tools], stream=False)
            usage = response.usage
            normalized = None if usage is None else {
                'prompt_tokens': usage.input_tokens, 'completion_tokens': usage.output_tokens, 'total_tokens': usage.total_tokens,
                'prompt_tokens_details': prompt_cache_usage({'prompt_tokens_details': usage.input_tokens_details})}
            attempt.response(response, normalized_usage=normalized)
        if normalized is not None:
            self.last_usage = {**normalized, 'model': str(self.model), **metadata}
        return _ToolReply(response)

    async def prepare_request(self, params):
        for key in self.omitted_parameters:
            params.pop(key, None)
        requested = params.pop("max_tokens", params.pop("max_completion_tokens", self.max_tokens))
        effective = output_budget(requested, self.max_tokens)
        if effective is not None:
            params["max_completion_tokens"] = effective
        params["store"] = False  # Not a ZDR guarantee; account/project retention still applies.
        return {key: value for key, value in params.items() if value is not None}, None, {
            "output_token_limit": effective,
        }
