// App-owned OAuth storage. Pi owns token refresh; modify() serializes it across
// workers. No Pi configuration, credential commands, or agent resources load.
import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { setTimeout as sleep } from "node:timers/promises";
import lockfile from "proper-lockfile";

export class OAuthStore {
  constructor(filename) {
    this.filename = filename;
  }

  readAll() {
    let contents;
    try {
      const stat = fs.lstatSync(this.filename);
      if (!stat.isFile() || stat.uid !== process.getuid() || (stat.mode & 0o777) !== 0o600) {
        throw new Error("OAuth credential file must be owned by this user with mode 0600");
      }
      contents = fs.readFileSync(this.filename, "utf8");
    } catch (error) {
      if (error.code === "ENOENT") return {};
      throw error;
    }
    const data = JSON.parse(contents);
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new Error("Invalid OAuth credential store");
    }
    for (const credential of Object.values(data)) {
      if (
        !credential || credential.type !== "oauth" ||
        typeof credential.access !== "string" || !credential.access ||
        typeof credential.refresh !== "string" || !credential.refresh ||
        !Number.isFinite(credential.expires)
      ) throw new Error("Only OAuth credentials are accepted");
    }
    return data;
  }

  async read(provider, options) {
    options?.signal?.throwIfAborted();
    return this.readAll()[provider];
  }

  async list(options) {
    options?.signal?.throwIfAborted();
    return Object.keys(this.readAll()).map((providerId) => ({ providerId, type: "oauth" }));
  }

  async withLock(fn, options) {
    const directory = path.dirname(this.filename);
    fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
    const stat = fs.statSync(directory);
    if (stat.uid !== process.getuid() || (stat.mode & 0o022)) {
      throw new Error("OAuth credential directory must be owned by this user and not writable by others");
    }
    let compromised;
    let release;
    while (!release) {
      options?.signal?.throwIfAborted();
      try {
        release = await lockfile.lock(this.filename, {
          realpath: false,
          stale: 30_000,
          onCompromised: (error) => { compromised = error; },
        });
      } catch (error) {
        if (error.code !== "ELOCKED") throw error;
        await sleep(50, undefined, { signal: options?.signal });
      }
    }
    try {
      options?.signal?.throwIfAborted();
      const data = this.readAll();
      const result = await fn(data);
      if (compromised) throw compromised;
      if (result.write) {
        const temporary = `${this.filename}.${randomUUID()}.tmp`;
        try {
          const fd = fs.openSync(temporary, "wx", 0o600);
          try {
            fs.writeFileSync(fd, JSON.stringify(data));
            fs.fsyncSync(fd);
          } finally {
            fs.closeSync(fd);
          }
          fs.renameSync(temporary, this.filename);
          const directoryFd = fs.openSync(directory, "r");
          try { fs.fsyncSync(directoryFd); } finally { fs.closeSync(directoryFd); }
        } finally {
          fs.rmSync(temporary, { force: true });
        }
      }
      return result.value;
    } finally {
      await release();
    }
  }

  modify(provider, fn, options) {
    return this.withLock(async (data) => {
      const next = await fn(data[provider]);
      if (next !== undefined) data[provider] = next;
      return { write: next !== undefined, value: data[provider] };
    }, options);
  }

  delete(provider, options) {
    return this.withLock(async (data) => {
      delete data[provider];
      return { write: true };
    }, options);
  }
}
