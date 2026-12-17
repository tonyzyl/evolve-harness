// All HTTP is intercepted; synthetic credentials only. No live login/model calls.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { test } from "node:test";
import { complete, createRuntime, PROVIDER } from "../../evolve_harness/llm/node/codex_bridge.mjs";
import { OAuthStore } from "../../evolve_harness/llm/node/credentials.mjs";

const payload = Buffer.from(JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: "account-test" } })).toString("base64url");
const token = `header.${payload}.signature`;
const credential = () => ({ type: "oauth", access: token, refresh: "synthetic-refresh", expires: Date.now() + 3600_000 });
const request = (system_prompt = "our exact system prompt") => ({
  model: "gpt-5.5", system_prompt, thinking: "high", session_id: "opaque",
  messages: [{ role: "user", content: "our exact user prompt 雪" }],
});

function temporary(t) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "evolve-codex-test-"));
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));
  return path.join(directory, "auth.json");
}

function sse(status = "completed") {
  const item = { id: "msg-test", type: "message", role: "assistant", content: [{ type: "output_text", text: "answer 雪" }] };
  const events = [
    { type: "response.output_item.added", output_index: 0, item: { ...item, content: [] } },
    { type: "response.output_text.delta", item_id: item.id, content_index: 0, delta: "answer 雪" },
    { type: "response.output_item.done", output_index: 0, item },
    { type: "response.completed", response: { id: "resp-test", model: "gpt-5.5", status,
      incomplete_details: status === "incomplete" ? { reason: "max_output_tokens" } : null,
      output: [item], usage: { input_tokens: 11, output_tokens: 2, total_tokens: 13,
        input_tokens_details: { cached_tokens: 8 } } } },
  ];
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("");
}

function mockFetch(t, handler) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  t.after(() => { globalThis.fetch = original; });
}

test("real Pi transport preserves only supplied prompts; no tools or agent framing", async (t) => {
  const filename = temporary(t);
  await new OAuthStore(filename).modify(PROVIDER, async () => credential());
  let count = 0;
  mockFetch(t, async (url, init) => {
    count++;
    assert.equal(String(url), "https://chatgpt.com/backend-api/codex/responses");
    assert.equal(init.headers.get("Authorization"), `Bearer ${token}`);
    let bytes = init.body;
    if (init.headers.get("content-encoding") === "zstd") {
      const { zstdDecompressSync } = await import("node:zlib");
      bytes = zstdDecompressSync(bytes);
    }
    const body = JSON.parse(typeof bytes === "string" ? bytes : Buffer.from(bytes).toString());
    assert.equal(body.instructions, count === 1 ? "our exact system prompt" : "");
    assert.deepEqual(body.input, [{ role: "user", content: [{ type: "input_text", text: "our exact user prompt 雪" }] }]);
    assert.equal(body.tools, undefined);
    assert.equal(body.tool_choice, "none");
    assert.equal(body.store, false);
    assert.equal(body.stream, true);
    assert.equal(body.max_output_tokens, undefined); // Provider's own limit, not a fictitious cap.
    return new Response(sse(), { headers: { "content-type": "text/event-stream", "x-request-id": "req-test" } });
  });
  const models = createRuntime(filename);
  for (const system of ["our exact system prompt", ""]) {
    const result = await complete(models, request(system), new AbortController().signal);
    assert.equal(result.ok, true, JSON.stringify(result));
    assert.equal(result.text, "answer 雪");
    assert.equal(result.provider_output_cap, 128000);
    assert.equal(result.request_id, "req-test");
    assert.deepEqual(result.usage, { prompt_tokens: 11, completion_tokens: 2, total_tokens: 13,
      prompt_tokens_details: { cached_tokens: 8, cache_write_tokens: null } });
    assert.equal(result.cost, undefined);
  }
  assert.equal(count, 2);
});

test("API key cannot substitute for missing OAuth", async (t) => {
  const previous = process.env.OPENAI_API_KEY;
  process.env.OPENAI_API_KEY = "must-not-be-used";
  t.after(() => {
    if (previous === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = previous;
  });
  mockFetch(t, async () => { throw new Error("No HTTP request is allowed"); });
  const result = await complete(createRuntime(temporary(t)), request(), new AbortController().signal);
  assert.equal(result.error_type, "authentication");
});

test("provider limit/HTTP errors retain usage but never emit private error details", async (t) => {
  const filename = temporary(t);
  await new OAuthStore(filename).modify(PROVIDER, async () => credential());
  let count = 0;
  mockFetch(t, async () => ++count === 1
    ? new Response(sse("incomplete"))
    : new Response(JSON.stringify({ error: { code: "usage_limit_reached", message: "private-token private-prompt" } }), { status: 429 }));
  const models = createRuntime(filename);
  const limited = await complete(models, request(), new AbortController().signal);
  assert.equal(limited.error_type, "truncated");
  assert.equal(limited.usage.total_tokens, 13);
  const quota = await complete(models, request(), new AbortController().signal);
  assert.equal(quota.error_type, "quota");
  assert.equal(count, 2); // No library retry loop.
  assert.ok(!JSON.stringify(quota).includes("private-"));
});

test("OAuth refresh is locked and the rotated credential is reused", async (t) => {
  const filename = temporary(t);
  await new OAuthStore(filename).modify(PROVIDER, async () => ({ ...credential(), expires: 1 }));
  let refreshes = 0;
  const makeModels = () => {
    const models = createRuntime(filename);
    const provider = models.getProvider(PROVIDER);
    models.setProvider({ ...provider, auth: { oauth: { ...provider.auth.oauth,
      async refresh(current) {
        assert.equal(current.refresh, "synthetic-refresh");
        refreshes++;
        await new Promise((resolve) => setTimeout(resolve, 50));
        return { ...credential(), refresh: "rotated-refresh" };
      },
    } } });
    return models;
  };
  mockFetch(t, async () => new Response(sse()));
  const results = await Promise.all([makeModels(), makeModels()].map((models) => complete(models, request(), new AbortController().signal)));
  assert.ok(results.every((result) => result.ok));
  assert.equal(refreshes, 1);
  assert.equal((await new OAuthStore(filename).read(PROVIDER)).refresh, "rotated-refresh");
  assert.equal(fs.statSync(filename).mode & 0o777, 0o600);
});

test("refresh failure is authentication, and cancellation does not discard a rotated token", async (t) => {
  const filename = temporary(t);
  const store = new OAuthStore(filename);
  await store.modify(PROVIDER, async () => ({ ...credential(), expires: 1 }));
  mockFetch(t, async () => { throw new Error("Inference must not run"); });
  const models = createRuntime(filename);
  const provider = models.getProvider(PROVIDER);
  models.setProvider({ ...provider, auth: { oauth: { ...provider.auth.oauth,
    async refresh() { throw new Error("private-refresh-token"); },
  } } });
  const failed = await complete(models, request(), new AbortController().signal);
  assert.equal(failed.error_type, "authentication");
  assert.ok(!JSON.stringify(failed).includes("private-refresh-token"));
  let finishRefresh;
  let started;
  const refreshing = new Promise((resolve) => { started = resolve; });
  models.setProvider({ ...provider, auth: { oauth: { ...provider.auth.oauth,
    async refresh() {
      started();
      await new Promise((resolve) => { finishRefresh = resolve; });
      return { ...credential(), refresh: "surviving-rotation" };
    },
  } } });
  const controller = new AbortController();
  const pending = complete(models, request(), controller.signal);
  await refreshing;
  controller.abort();
  assert.equal((await pending).error_type, "timeout");
  finishRefresh();
  for (let tries = 0; tries < 100; tries++) {
    if ((await store.read(PROVIDER)).refresh === "surviving-rotation") return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  assert.fail("Rotated credential was not persisted after cancellation");
});

test("credential modify serializes separate worker processes and rejects unsafe files", async (t) => {
  const filename = temporary(t);
  await new OAuthStore(filename).modify(PROVIDER, async () => ({ ...credential(), counter: 0 }));
  const moduleUrl = new URL("../../evolve_harness/llm/node/credentials.mjs", import.meta.url).href;
  const code = `import { OAuthStore } from ${JSON.stringify(moduleUrl)};
    await new OAuthStore(${JSON.stringify(filename)}).modify('openai-codex', async (current) => {
      await new Promise(resolve => setTimeout(resolve, 80));
      return {...current, counter: current.counter + 1};
    });`;
  await Promise.all([1, 2].map(() => promisify(execFile)(process.execPath, ["--input-type=module", "-e", code])));
  assert.equal((await new OAuthStore(filename).read(PROVIDER)).counter, 2);
  fs.chmodSync(filename, 0o644);
  await assert.rejects(new OAuthStore(filename).read(PROVIDER), /mode 0600/);
});
