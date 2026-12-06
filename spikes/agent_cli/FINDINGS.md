# Phase 0 findings: driving coding-agent CLIs headless

Date: 2026-12-06, macOS (Darwin 25.5), Python 3 stdlib scripts in this directory.

| CLI | Version | Status |
|---|---|---|
| Claude Code | `claude --version` = `2.1.337 (Claude Code)` | All 9 items verified by running it |
| opencode | `opencode --version` = `v2.2.5` | All items verified except auth failure and rate-limit output |
| Codex | not installed | **Nothing verified.** `codex` on PATH was a shim whose target binary does not exist (`Error: codex not found in PATH`, exit 127), and there is no `~/.codex`, so no login either. `codex.py` is written from the official docs only. |

Files:

- `claude_code.py`, `opencode.py`, `codex.py`: `run(prompt, files=(), system=None, web_search=False, timeout=600, model=None, ...) -> dict` with `text`, `raw`, `returncode`, `seconds`, `timed_out`, `is_error`, `error`. Running a script with no argument does the PLAN.md check: it attaches `fixtures/tiny.pdf` and the fixture PNG, asks for a JSON object, and prints the parsed JSON. `latency`, `web` and `timeout` arguments run the other checks.
- `fixtures/tiny.pdf` (from `tiny.tex`): one page with the codeword `PERIWINKLE-42` and "87.3% top-1 accuracy on CIFAR-100".

Check results (`python <script>`):

- `claude_code.py`: `{'codeword': 'PERIWINKLE-42', 'accuracy': 87.3, 'legend': ['Scratch', 'Logit KD', 'WarmStart-KD (ours)'], 'best_at_300': 'WarmStart-KD (ours)'}` in 5.8 s, enforced through `--json-schema`.
- `opencode.py`: the same object in 17 s. The JSON was parsed from free text; the PDF was read through PNG renders, because the configured default model cannot take PDFs (see below).
- `codex.py`: exits 127 because the CLI is missing.

## Claude Code (`claude` 2.1.337)

Recommended command, prompt on stdin, cwd = a fresh temp dir:

```
claude -p --output-format json --no-session-persistence \
  --setting-sources "" --strict-mcp-config --disable-slash-commands \
  --tools Read[,WebSearch] --permission-mode dontAsk [--allowedTools WebSearch] \
  --system-prompt "<system>" [--model sonnet|opus|<full id>] [--json-schema '<schema>']
```

The environment has `CLAUDECODE`, `CLAUDE_CODE_*`, `CLAUDE_PID` and `CLAUDE_EFFORT` removed and `PWD` set to the temp dir.

| # | Item | Finding |
|---|---|---|
| 1 | Invocation | `-p` / `--print`. Prompt as a positional arg **or on stdin** (verified with a 60 KB prompt on stdin: correct answer in 2.1 s). `--model` takes an alias (`sonnet`, `opus`, `fable`) or a full id; `--model sonnet` ran `claude-sonnet-5-5` (from `modelUsage`). The account default here was `claude-opus-5-5`. There is no cwd flag, so set the subprocess cwd. `--add-dir` grants extra directories. |
| 2 | Output | `--output-format json` prints one JSON object. The final text is in `.result`. Other useful fields: `.is_error`, `.subtype`, `.api_error`, `.api_error_status`, `.terminal_reason`, `.permission_denials[]`, `.num_turns`, `.usage`, `.modelUsage{<model>: ...}`, `.session_id`, `.total_cost_usd` (list-price estimate, also reported on a subscription). `--output-format stream-json --verbose` gives JSONL events: `system/init` (tools, mcp_servers, model, permissionMode), `assistant`/`user` messages with tool_use/tool_result, `system/permission_denied`, `rate_limit_event`, then a final `result` with the same shape as `json`. **Structured output is enforced**: `--json-schema '<schema>'` validates the answer and returns it as the parsed object in `.structured_output`; `.result` holds the same JSON as a string. |
| 3 | System prompt | `--system-prompt <text>` replaces the default; `--append-system-prompt <text>` appends to it. File variants exist (`--system-prompt-file`, `--append-system-prompt-file`). Replacing it is much cheaper (see the token note below). |
| 4 | Tool restriction | `--tools Read` defines the only built-in tools that exist in the session; everything else is absent, not just denied. `--permission-mode dontAsk` denies any call that is not pre-approved, without prompting. `Read` is auto-approved in that mode; `WebSearch` is not and needs `--allowedTools WebSearch` (without it the search was denied and the model answered `NO_SEARCH`). **Do not put `Bash` in `--tools`**: in `dontAsk` mode a read-only `ls` was auto-approved and ran. A disallowed call does not hang: the tool returns an error, the denial appears in `.permission_denials[]` and as a `system/permission_denied` event, the model carries on, and exit code is 0. Tested with `--tools Read,Write,Bash`: Write was denied, `ls` ran, and no file was created. `--restricted` also exists (drops code-running tools, ignores settings files, confines file tools to the working dirs); not needed with an explicit `--tools`. |
| 5 | File input | The Read tool reads PDFs and PNGs by relative path from the cwd. Verified: codeword and accuracy from the PDF, the 3 legend labels and the top curve from the PNG. |
| 6 | Web search | Works with `--tools Read,WebSearch --allowedTools WebSearch`. It returned "Integrating Knowledge Distillation Methods: A Sequential Multi-Stage Framework — https://arxiv.org/abs/2601.15657" in 18 s (2 searches); the title matches arXiv. |
| 7 | Failures | **Timeout**: there is no built-in per-call timeout. The wrapper kills the process group, giving `returncode -9` and no JSON. **Auth failure** (observed by running with an empty `HOME`, so no credentials were found): exit 1 within 0.7 s, JSON with `is_error: true`, `api_error: "no_credential"`, `terminal_reason: "api_error"`, `result: "Not logged in · Please run /login"`. **Usage limit**: not triggered. Every call emits a `rate_limit_event` in stream-json, for example `{"rate_limit_info":{"status":"allowed","rateLimitType":"seven_day","resetsAt":<epoch>,"unifiedWindows":{"seven_day":{"utilization":0.5,...}}}}`, so the backend can watch `status`/`utilization` and stop before hitting the limit. What a rejected call returns was not observed (presumably `is_error: true` with a non-null `api_error_status`). |
| 8 | Latency | Trivial "reply with the word ok" with the recommended flags: **2.10 s, 1.86 s, 2.02 s**. With default flags (default system prompt): 3.9 s. |
| 9 | Isolation | `--no-session-persistence` means no transcript is written and the session cannot be resumed, and every `-p` call starts a new session anyway. `--setting-sources ""` stops `CLAUDE.md` **and** `AGENTS.md` loading. Verified: a `CLAUDE.md`/`AGENTS.md` holding a codename gave `UNKNOWN` with it and `ZEPHYR-9` without it. It also skips user settings (plugins, hooks from `settings.json`). Built-in plugins still run two `SessionStart` hooks, which are harmless. `--strict-mcp-config` removes MCP servers, including claude.ai connectors. `--disable-slash-commands` removes skills. A small side effect remains: each new cwd leaves an empty `~/.claude/projects/<mangled-path>/memory/` directory. |

Notes:

- **Token cost of the defaults.** The first PDF test, run without `--strict-mcp-config`/`--disable-slash-commands`, used about **175k cached input tokens per turn**: all the user's MCP connectors and skills were in the tool list. With the recommended flags it is about **1.7k**. This matters a lot for subscription quota.
- **Nested `claude -p` inside a Claude Code session** works without unsetting anything. However, the child inherits `CLAUDE_CODE_MESSAGING_SOCKET` and its init event reports the parent's messaging socket, so the scripts remove `CLAUDECODE`, `CLAUDE_CODE_*`, `CLAUDE_PID` and `CLAUDE_EFFORT`. It also works with them removed.
- **`--bare` cannot be used with a subscription**: it reads only `ANTHROPIC_API_KEY`/`apiKeyHelper` and never OAuth or the keychain.
- **Scratchpad trap.** Claude Code silently refuses to load `CLAUDE.md`/`AGENTS.md` from paths shaped like a session scratchpad (`.../claude/s/<12 digits>/scratchpad`). Temp dirs come from `tempfile.mkdtemp()`, which is under `$TMPDIR`.
- No dangerous or bypass flags were needed.

## opencode (`opencode` v2.2.5, `~/.opencode/bin/opencode`)

Recommended setup: write this `opencode.json` into a fresh temp dir and run there, prompt on stdin.

```json
{"permissions": [
   {"action": "*", "resource": "*", "effect": "deny"},
   {"action": "read", "resource": "*", "effect": "allow"},
   {"action": "glob", "resource": "*", "effect": "allow"},
   {"action": "grep", "resource": "*", "effect": "allow"}
   /* + websearch, webfetch: allow  when web_search=True */ ],
 "agents": {"po-oneshot": {"mode": "primary", "description": "...", "system": "<system>"}}}
```

```
PWD=<tempdir> OPENCODE_DISABLE_CLAUDE_CODE=1 OPENCODE_DISABLE_AUTOUPDATE=1 \
  opencode run --standalone --format json --agent po-oneshot [--model provider/model]
```

| # | Item | Finding |
|---|---|---|
| 1 | Invocation | `opencode run [message...]`. The prompt can be the positional message **or stdin** (verified with a 60 KB stdin prompt: correct in 2.1 s). `--model provider/model[#variant]` (verified with `opencode/deepseek-v4.1-flash-free`). The default model comes from `~/.config/opencode/opencode.json` and is `nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b` here. **Working directory: there is no flag, and opencode uses `$PWD`, not the process cwd.** Setting only `cwd=` in `subprocess` left the inherited `PWD` (the repo worktree) in place, and the agent wrote `hello.txt` **into the repo** and ran `ls` there. That file was deleted at once. **Always set `PWD`.** By default `run` talks to a shared background server (`opencode serve --service`); `--standalone` starts a private one for the call. |
| 2 | Output | `--format json` gives JSONL events: `step_start`, `text` (`part.text`), `tool_use` (`part.tool`, `part.state.{status,input,output,error}`), `step_finish` (`part.reason` = `tool-calls`/`stop`, `part.tokens`, `part.cost`) and `error` (`{"error":{"type","message"}}`). Final text = the `text` parts of the last step. The model id does not appear in the events; `opencode session export <id>` has it. **There is no JSON-schema / structured-output flag**, so JSON has to be parsed from text (the scripts strip a code fence if present). |
| 3 | System prompt | A custom agent in the config with a `system` key, selected with `--agent`. No CLI flag. The `instructions` config key adds instruction files. Overriding the built-in `build` agent's `system`/`permissions` in a project config had no effect. |
| 4 | Tool restriction | Config `permissions` rules (`action`, `resource`, `effect` = allow/ask/deny; last match wins). The built-in base policy is **allow everything**, so the deny-all rule is required. Project rules are appended after the base policy (checked with `opencode debug agents`). Denied tools are removed from the model's tool list: the model saw `No tool named "write"/"execute" is currently available`, `skill` failed, and a `glob` outside the dir failed with `Permission denied: external_directory`. No hang, exit 0, no file created. What happens to an `ask` rule in `run` was not tested (the docs only say non-interactive clients must decide). Do not use `ask`. |
| 5 | File input | The `read` tool returned "PDF read successfully" and "Image read successfully". **The PNG was answered correctly, but the default nemotron model replied "this model does not support PDF input".** PDF support therefore depends on the model's modalities. `opencode.py` also renders each PDF page to PNG with `pdftoppm` and names the pages in the prompt; with that the check passes. A PDF-capable model was not tried. `run --file/-f` attaches a file to the message; not tested. |
| 6 | Web search | Works with `websearch` allowed. opencode's own `websearch` tool works with the nvidia model, so it does not depend on the provider. It returned "On the Generalization of Knowledge Distillation: An Information-Theoretic View https://arxiv.org/abs/2605.13143" in 4.3 s; the title matches arXiv. |
| 7 | Failures | **Unknown model**: exit 1, `{"type":"error","error":{"type":"provider.no-route","message":"Model unavailable: nosuch/model"}}`. **Unknown agent**: exit 1, `error.message = 'Agent not found: "x"'` (this is also what a wrong `PWD` looks like). **Timeout**: no built-in timeout. Killing the client gives -9, and **with the shared background service the session keeps generating on the server after the client is killed**: a session killed at 2 s still completed two more assistant steps and went `idle/succeeded`. With `--standalone` the private server dies with the process group and no orphan processes were left. **Auth failure and rate limit**: not observed. They presumably arrive as `error` events. |
| 8 | Latency | Trivial call through the background service: **0.69 s, 0.77 s, 0.68 s**. With `--standalone`: **2.54 s, 2.17 s, 1.10 s**. Both with the default nvidia nemotron model. |
| 9 | Isolation | Each `run` without `-c`/`-s` creates a new session, but **sessions are always persisted** to opencode's DB (listed by `opencode session list` per directory). There is no ephemeral flag; `opencode session delete <id>` can clean up. `AGENTS.md` in the cwd **is** loaded (codename test: `ZEPHYR-9`); `CLAUDE.md` was not. The server also watches `~/.config/opencode/AGENTS.md` and `~/.claude/skills` (Claude Code compatibility); `OPENCODE_DISABLE_CLAUDE_CODE=1` turns that off, but env vars only reach a `--standalone` server, not the shared service. The global config (default model, providers, plugins) always applies; `OPENCODE_DISABLE_PROJECT_CONFIG`, `OPENCODE_CONFIG`, `OPENCODE_CONFIG_CONTENT` and `OPENCODE_CONFIG_DIR` exist in the binary but were not tested. Since the temp dir holds only our files, the only real risk is an `AGENTS.md` in a parent directory. |

No dangerous or bypass flags were used. (`--auto`, which auto-approves anything not explicitly denied, is not needed.)

## Codex (not installed, **unverified**, from docs)

Sources: the official Codex docs pages "Non-interactive mode", "Command line options" and "Sample configuration".

Command in `codex.py` (prompt on stdin via `-`):

```
codex exec --json --ephemeral --skip-git-repo-check --sandbox read-only --cd <tmp> \
  --output-last-message <ctl>/last.txt [--output-schema <ctl>/schema.json] \
  -c approval_policy="never" -c web_search="live"|"disabled" \
  -c developer_instructions="<system>" -c project_doc_max_bytes=0 \
  [--model <m>] [--image <png> ...] -
```

| # | Item | From the docs (not verified) |
|---|---|---|
| 1 | Invocation | `codex exec "<prompt>"`, or stdin when the prompt arg is omitted or `-`. If both are given, stdin becomes extra context. `--model/-m`, `--cd/-C <dir>`. Must run in a git repo unless `--skip-git-repo-check`. |
| 2 | Output | Without `--json`, stdout is only the final message and progress goes to stderr. With `--json`, JSONL events: `thread.started`, `turn.started`, `item.started`/`item.completed` (item types include `agent_message` with `.item.text`, `command_execution`, file changes, web searches, `reasoning`), `turn.completed` (`usage`), `turn.failed`, `error`. `-o/--output-last-message <file>` writes the final message to a file. **`--output-schema <file>` enforces a JSON Schema on the final response**; OpenAI strict mode generally needs `additionalProperties: false` and every key in `required`. |
| 3 | System prompt | `-c developer_instructions="..."` (injected before AGENTS.md) or `-c model_instructions_file=<path>` (replaces the built-in base instructions). No dedicated flag. |
| 4 | Tool restriction | Codex reads files **through its shell tool**, so "no shell" cannot be combined with reading files. The restriction is the sandbox: `--sandbox read-only` (the exec default) lets commands read but not write. `approval_policy="never"` should stop any waiting for approval. `[features] shell_tool = false` appears in the sample config without documentation. What happens when a write is attempted under read-only + never is not documented. |
| 5 | File input | Images: `--image/-i <file>` attaches them to the prompt. **No PDF tool**: the agent would have to run something like `pdftotext` in the sandbox. `codex.py` attaches PDF pages rendered as PNG. |
| 6 | Web search | Config `web_search = disabled \| cached \| indexed \| live` (default `cached`), or `--search` (sets `live`; a global flag, not in the exec flag table). |
| 7 | Failures | No exit-code table documented; `turn.failed` and `error` events. Usage-limit format not documented. |
| 8 | Latency | Not measured. |
| 9 | Isolation | `--ephemeral` stops the session rollout being saved, and every `exec` starts a new thread unless `exec resume` is used. AGENTS.md is embedded up to `project_doc_max_bytes` (default 32768); setting it to 0 *should* disable it. `--ignore-user-config` skips `$CODEX_HOME/config.toml`. `--ignore-rules` skips execpolicy rules. |

## What the shared backend base class must abstract

1. **Working directory.** Claude and Codex take the cwd (Codex also `--cd`). opencode needs `PWD` set in its environment; set `PWD` for every CLI. Use `tempfile.mkdtemp()`, not a Claude scratchpad path.
2. **Environment hygiene.** For Claude, strip `CLAUDECODE`/`CLAUDE_CODE_*`/`CLAUDE_PID`/`CLAUDE_EFFORT`. For opencode, add `OPENCODE_DISABLE_CLAUDE_CODE=1` (effective only with `--standalone`).
3. **Tool policy.** Claude uses flags (`--tools`, `--permission-mode dontAsk`, `--allowedTools WebSearch`). opencode uses a generated `opencode.json` (deny-all, then allow read/glob/grep[/websearch/webfetch]) plus a custom agent. Codex uses sandbox mode and `-c` config; its shell cannot be removed because file reading depends on it.
4. **System prompt.** A flag (Claude), the `system` key of an agent in the config (opencode), or `-c developer_instructions` (Codex).
5. **Structured output.** Claude and Codex can enforce a JSON Schema (`--json-schema` → `.structured_output`; `--output-schema`). opencode cannot, so it needs text parsing plus the repair retry. The base class should accept an optional schema and fall back to parsing.
6. **Final-text extraction.** Claude: one JSON object, `.result`. opencode: JSONL, the text parts of the last step. Codex: the `-o` file, or the last `item.completed`/`agent_message`.
7. **PDF input.** Claude reads PDFs natively. For opencode it depends on the model (the default here cannot). Codex has no PDF tool. Give the base class a capability flag `pdf_native`; when it is off, render pages to PNG with `pdftoppm` and/or extract text with `pdftotext`. Images are read by path (Claude, opencode) or attached with `-i` (Codex).
8. **Timeouts and cancellation.** None of the CLIs has a per-call timeout. Start the process with `start_new_session=True` and `killpg` it. With opencode, use `--standalone`, or a killed call keeps running (and spending quota) on the shared server.
9. **Error classification.** Claude: `is_error`/`api_error` (`no_credential`), with `rate_limit_event.status` in stream-json for limits. opencode: `{"type":"error"}` with `error.type` (`provider.no-route`, ...). Codex: `turn.failed`/`error`. Exit codes alone are not enough: Claude and opencode exit 0 on denied tools, and Claude exits 1 on auth failure.
10. **Session hygiene.** Claude: `--no-session-persistence`. Codex: `--ephemeral`. opencode always persists, so optionally `opencode session delete <id>` afterwards.

## What did not work or was not verified

- **Codex: nothing executed** (not installed, not logged in).
- opencode with the default nemotron model cannot read PDFs natively; worked around by rendering to PNG.
- opencode `--agent <custom>` fails with "Agent not found" when `PWD` is wrong. Overriding the built-in `build` agent through a project config did not take effect.
- Not observed for any CLI: usage-limit output, and auth failure for opencode.
- opencode `ask` permissions in `run`, and the `OPENCODE_CONFIG_CONTENT`/`OPENCODE_DISABLE_PROJECT_CONFIG` env vars, were not tested.
- Side effects left on the machine: opencode sessions for each test dir in opencode's DB.
