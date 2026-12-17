"""OpenEvolve adapter for the provider-independent workspace execution layer."""
from openevolve.llm.base import ModelOutputError
from openevolve.prompt.sampler import PromptSampler, ProposalDeadlineExceeded

from evolve_harness.workspace import WorkspaceRejected, WorkspaceSession
from evolve_harness.workspace.service import ServiceTimeout


class WorkspaceSampler(PromptSampler):
    proposal_mode = 'workspace'

    def __init__(self, config, *, spec, limit, directory):
        super().__init__(config)
        self.session = WorkspaceSession(spec, limit, directory)

    def build_prompt(self, current_program, program_metrics, program_artifacts=None, parent_prompt_context=None, **kwargs):
        return self.session.prompt(self.config.system_message, current_program, program_metrics, program_artifacts,
                                   parent_prompt_context=parent_prompt_context)

    async def propose(self, generate, prompt, parent, existing):
        try:
            return await self.session.run(generate, prompt, parent, existing)
        except ServiceTimeout as error:
            raise ProposalDeadlineExceeded(f'{error.kind}: {error}') from error
        except WorkspaceRejected as error:
            raise ModelOutputError(str(error)) from error
