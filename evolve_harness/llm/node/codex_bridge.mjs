// Model-only subscription transport: deliberately no coding-agent dependency.
import { pathToFileURL } from "node:url";
import { createInterface } from "node:readline/promises";
import { createModels, getSupportedThinkingLevels } from "@earendil-works/pi-ai/models";
import { openaiCodexProvider } from "@earendil-works/pi-ai/providers/openai-codex";
import { OAuthStore } from "./credentials.mjs";

export const PROVIDER = "openai-codex";
const API_BASE = "https://chatgpt.com/backend-api";
const integer = (value) => Number.isSafeInteger(value) && value >= 0 ? value : null;
const identifier = (value) => typeof value === "string" && value.length <= 256 ? value : null;

export function createRuntime(filename) {
  const models = createModels({ credentials: new OAuthStore(filename) });
  // This provider has OAuth only: even OPENAI_API_KEY cannot supply a fallback.
  models.setProvider(openaiCodexProvider());
  return models;
}

function usageCounters(usage) {
  if (!usage || typeof usage !== "object") return null;
  return {
    prompt_tokens: integer(usage.input_tokens),
    completion_tokens: integer(usage.output_tokens),
    total_tokens: integer(usage.total_tokens),
    prompt_tokens_details: {
      cached_tokens: integer(usage.input_tokens_details?.cached_tokens),
      cache_write_tokens: null,
    },
  };
}

function transcript(messages, model) {
  return messages.map((message) => {
    if (!message || !["user", "assistant"].includes(message.role) || typeof message.content !== "string") {
      throw new Error("Unsupported message");
    }
    if (message.role === "user") return { role: "user", content: message.content, timestamp: Date.now() };
    return {
      role: "assistant", content: [{ type: "text", text: message.content }],
      api: model.api, provider: PROVIDER, model: model.id, stopReason: "stop", timestamp: Date.now(),
      usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    };
  });
}

export async function complete(models, request, signal) {
  const result = { ok: false, usage: null, response_id: null, response_model: null,
    request_id: null, http_status: null };
  try {
    if (
      typeof request.system_prompt !== "string" || !Array.isArray(request.messages) ||
      !request.messages.length || typeof request.model !== "string"
    ) return { ...result, error_type: "invalid_request" };
    const model = models.getModel(PROVIDER, request.model);
    if (!model || model.api !== "openai-codex-responses" || model.baseUrl !== API_BASE) {
      return { ...result, error_type: "model_unavailable" };
    }
    if (!getSupportedThinkingLevels(model).includes(request.thinking)) {
      return { ...result, error_type: "unsupported_reasoning" };
    }
    result.provider_output_cap = integer(model.maxTokens);
    result.reasoning_effort = model.thinkingLevelMap?.[request.thinking] ??
      (request.thinking === "off" ? "none" : request.thinking);
    const messages = transcript(request.messages, model);
    // Resolve here so a failed refresh remains a typed auth error instead of
    // being folded into a generic inference stream error. No bearer leaves Node.
    const auth = await models.getAuth(PROVIDER, { signal });
    if (auth?.source !== "OAuth") return { ...result, error_type: "authentication" };
    const message = await models.completeSimple(model, {
      systemPrompt: request.system_prompt, messages, tools: [],
    }, {
      reasoning: request.thinking, toolChoice: "none", transport: "sse", maxRetries: 0,
      sessionId: request.session_id, signal,
      onPayload(payload) {
        if (payload.tools?.length) throw new Error("Unexpected tools");
        // Also suppress the transport's generic fallback when our prompt is empty.
        payload.instructions = request.system_prompt;
        payload.tool_choice = "none";
      },
      onResponse(response) {
        result.http_status = response.status;
        result.request_id = identifier(response.headers["x-request-id"]);
      },
      onProviderStreamEvent(event) {
        const response = event.response;
        if (!response) return;
        result.response_id = identifier(response.id) ?? result.response_id;
        result.response_model = identifier(response.model) ?? result.response_model;
        // Use raw provider counters, never Pi's catalog-priced cost estimates.
        result.usage = usageCounters(response.usage) ?? result.usage;
      },
    });
    if (message.stopReason === "aborted") return { ...result, error_type: "timeout" };
    if (message.stopReason === "error") {
      const detail = message.errorMessage || "";
      const category = [401, 403].includes(result.http_status) ? "authentication"
        : result.http_status === 429 || /usage.limit|usage_not_included/i.test(detail) ? "quota"
        : result.http_status >= 400 && result.http_status < 500 ? "invalid_request"
        : "provider_error";
      return { ...result, error_type: category };
    }
    if (message.stopReason === "length") return { ...result, error_type: "truncated" };
    if (message.stopReason !== "stop" || message.content.some((block) => block.type === "toolCall")) {
      return { ...result, error_type: "unexpected_output" };
    }
    const text = message.content.filter((block) => block.type === "text").map((block) => block.text).join("");
    return text.trim() ? { ...result, ok: true, text } : { ...result, error_type: "empty_response" };
  } catch (error) {
    // Provider errors may contain tokens or request content. Never serialize them.
    return { ...result, error_type: signal?.aborted ? "timeout"
      : ["auth", "oauth"].includes(error.code) ? "authentication" : "provider_error" };
  }
}

async function login(models, device, signal) {
  const terminal = createInterface({ input: process.stdin, output: process.stdout });
  try {
    await models.login(PROVIDER, "oauth", {
      signal,
      prompt(prompt) {
        if (prompt.type === "select") return Promise.resolve(device ? "device_code" : "browser");
        return terminal.question(`${prompt.message}\n`, { signal: prompt.signal ?? signal });
      },
      notify(event) {
        if (event.type === "auth_url") console.log(`Open this URL to sign in:\n${event.url}`);
        if (event.type === "device_code") console.log(`Open ${event.verificationUri} and enter ${event.userCode}`);
        if (event.type === "info" || event.type === "progress") console.log(event.message);
      },
    }, { agentName: "evolve-harness" });
    console.log("Subscription login saved. No model request was sent.");
  } finally {
    terminal.close();
  }
}

async function main() {
  const [action, filename, method] = process.argv.slice(2);
  const controller = new AbortController();
  // Abort requests on cancellation, but allow an in-flight rotating-token refresh
  // to finish and persist before Node exits (pi-ai bounds refresh to 15 seconds).
  process.once("SIGTERM", () => controller.abort());
  process.once("SIGINT", () => controller.abort());
  const parent = process.ppid;
  const parentWatch = setInterval(() => {
    if (process.ppid !== parent) controller.abort();
  }, 1000);
  parentWatch.unref();
  try {
    const models = createRuntime(filename);
    if (action === "login") await login(models, method === "device", controller.signal);
    else if (action === "logout") {
      await models.logout(PROVIDER, { signal: controller.signal });
      console.log("Local subscription credential removed. This does not revoke it at OpenAI.");
    } else if (action === "status") {
      const auth = await models.checkAuth(PROVIDER, { signal: controller.signal });
      console.log(JSON.stringify({ provider: PROVIDER, oauth_configured: auth?.type === "oauth", validation: "local_only" }));
    } else if (action === "models") {
      console.log(JSON.stringify(models.getModels(PROVIDER).map((model) => ({
        id: model.id, provider_output_cap: model.maxTokens, thinking: getSupportedThinkingLevels(model),
      })), null, 2));
    } else if (action === "complete") {
      let input = "";
      for await (const chunk of process.stdin) input += chunk;
      const request = JSON.parse(input);
      console.log(JSON.stringify(await complete(models, request, controller.signal)));
    } else throw new Error("Unknown action");
  } catch {
    if (action === "complete") console.log(JSON.stringify({ ok: false, error_type: "bridge_error" }));
    else console.error("Pi subscription operation failed. Check installation, credential permissions, or sign in again.");
    process.exitCode = 1;
  } finally {
    clearInterval(parentWatch);
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) await main();
