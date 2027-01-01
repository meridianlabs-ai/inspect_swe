# Changelog

## [0.3.8](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.7...0.3.8) (2027-01-01)


### Security

* publish to PyPI only releases made from a merged Release Please PR ([#355](https://github.com/meridianlabs-ai/inspect_swe/issues/355)) ([2ab34a2](https://github.com/meridianlabs-ai/inspect_swe/commit/2ab34a2819bdd05c8990b395dc3e4f621fded631))


### Bug Fixes

* kimi_code() keeps tool call ids that are already unique ([#382](https://github.com/meridianlabs-ai/inspect_swe/issues/382)) ([cab9323](https://github.com/meridianlabs-ai/inspect_swe/commit/cab93231dfedfcddad63412cfd7a8dec7de3dea0))

## [0.3.7](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.6...0.3.7) (2026-12-29)


### Features

* Resume Claude Code sessions by ID and preserve caller instructions ([#357](https://github.com/meridianlabs-ai/inspect_swe/issues/357)) ([a77075c](https://github.com/meridianlabs-ai/inspect_swe/commit/a77075c8076619018b899f67621f3d95c7841060))
* Resume Codex sessions by ID and isolate fresh sessions ([#350](https://github.com/meridianlabs-ai/inspect_swe/issues/350)) ([bffe78f](https://github.com/meridianlabs-ai/inspect_swe/commit/bffe78fb2edfe14431ff18e02d5adb4e3f3b4050))


### Bug Fixes

* imported Codex sessions miss the tokens of responses cut off mid-turn ([#344](https://github.com/meridianlabs-ai/inspect_swe/issues/344)) ([145bc09](https://github.com/meridianlabs-ai/inspect_swe/commit/145bc093b33c882ea439cb1d16050bde7d94555d))
* imported Codex sessions with web search have tool calls with no answer ([#341](https://github.com/meridianlabs-ai/inspect_swe/issues/341)) ([ed4ce15](https://github.com/meridianlabs-ai/inspect_swe/commit/ed4ce1543cf3ffea0ad451c02821b1b9bdafe631))
* installing Gemini CLI and the ACP adapters fails when the host has npm 12 ([#368](https://github.com/meridianlabs-ai/inspect_swe/issues/368)) ([ed4fdb0](https://github.com/meridianlabs-ai/inspect_swe/commit/ed4fdb0b619e0aaa234b28f303b08405dfc80b0a))
* Kimi Code bridged tool calls denied when MCP servers take over 2 s to start ([#354](https://github.com/meridianlabs-ai/inspect_swe/issues/354)) ([04ea73e](https://github.com/meridianlabs-ai/inspect_swe/commit/04ea73e21e1cef58fac5fc8da6d98e4cea149a9f))
* Limit Codex session attachment to the first call ([#356](https://github.com/meridianlabs-ai/inspect_swe/issues/356)) ([d41897e](https://github.com/meridianlabs-ai/inspect_swe/commit/d41897e59da7bf1f646b7a9f35348e295e7454df))
* model calls from Codex sessions before 0.165 have no system prompt ([#345](https://github.com/meridianlabs-ai/inspect_swe/issues/345)) ([077658b](https://github.com/meridianlabs-ai/inspect_swe/commit/077658b71603cd852139f80beb702446f8f49743))
* one odd tool output stops the conversion of a Codex session ([#343](https://github.com/meridianlabs-ai/inspect_swe/issues/343)) ([7660e62](https://github.com/meridianlabs-ai/inspect_swe/commit/7660e620267be89ae32657286207d00d38e56bd4))
* OpenCode fails to install when GitHub's latest release is not an OpenCode CLI release ([#348](https://github.com/meridianlabs-ai/inspect_swe/issues/348)) ([5b58e2d](https://github.com/meridianlabs-ai/inspect_swe/commit/5b58e2df64af76aa5c40630b496ec573aba2fc30))

## [0.3.6](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.5...0.3.6) (2026-12-15)


### Features

* read saved Codex CLI sessions as Inspect events ([#120](https://github.com/meridianlabs-ai/inspect_swe/issues/120)) ([0bdbf3b](https://github.com/meridianlabs-ai/inspect_swe/commit/0bdbf3b69b234bc3efdfeeb5423e0fb06bb5e082))


### Bug Fixes

* bridge ports collide across agent types in one sandbox ([#325](https://github.com/meridianlabs-ai/inspect_swe/issues/325)) ([91fee0b](https://github.com/meridianlabs-ai/inspect_swe/commit/91fee0b5cfa0fbe6057a1d468e6034875701cd8f))
* codex_cli selects an outdated model prompt when the release catalog is unavailable ([#333](https://github.com/meridianlabs-ai/inspect_swe/issues/333)) ([b916430](https://github.com/meridianlabs-ai/inspect_swe/commit/b9164305f96f63ddabd53a0f03bacf9deabefae9))
* converted Claude Code sessions overcount tokens for responses that make several tool calls ([#271](https://github.com/meridianlabs-ai/inspect_swe/issues/271)) ([e26621b](https://github.com/meridianlabs-ai/inspect_swe/commit/e26621b20ff615e21b280f59d3fba37a223be933))
* DeepSeek Harness compaction calls recorded as agent turns on dsh 0.2.3a3 ([#329](https://github.com/meridianlabs-ai/inspect_swe/issues/329)) ([0c1312b](https://github.com/meridianlabs-ai/inspect_swe/commit/0c1312be2741bf812b8a982e72e8dcfca9d878ab))

## [0.3.5](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.4...0.3.5) (2026-12-08)


### Features

* add Pi coding agent support ([#152](https://github.com/meridianlabs-ai/inspect_swe/issues/152)) ([eb8c76d](https://github.com/meridianlabs-ai/inspect_swe/commit/eb8c76d39587a6b26ec0ea81fad9593627efd9ed))
* DeepSeek Harness (dsh) agent ([#198](https://github.com/meridianlabs-ai/inspect_swe/issues/198)) ([92a94b4](https://github.com/meridianlabs-ai/inspect_swe/commit/92a94b472b14f237e2e18999466ad9c8f5dea14f))


### Bug Fixes

* codex_cli passes static MCP server tools allowlist to Codex ([#239](https://github.com/meridianlabs-ai/inspect_swe/issues/239)) ([221ad6d](https://github.com/meridianlabs-ai/inspect_swe/commit/221ad6d52b4c3d175510813008ba06ea643044e7))
* mini_swe_agent adds a trailing \n&lt;&gt; to replayed assistant text on OpenAI models ([#296](https://github.com/meridianlabs-ai/inspect_swe/issues/296)) ([b2ab4de](https://github.com/meridianlabs-ai/inspect_swe/commit/b2ab4de4c38a1dd6df20477d04a42b6f22469cd4))
* **opencode:** bridged tool calls denied on OpenCode 2.x ([#305](https://github.com/meridianlabs-ai/inspect_swe/issues/305)) ([65fb197](https://github.com/meridianlabs-ai/inspect_swe/commit/65fb19773544431f913bd70339f6131893f488a3))

## [0.3.4](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.3...0.3.4) (2026-12-01)


### Bug Fixes

* codex_cli falls back to an outdated Codex model list when the catalog can't be fetched ([#285](https://github.com/meridianlabs-ai/inspect_swe/issues/285)) ([cbf494a](https://github.com/meridianlabs-ai/inspect_swe/commit/cbf494a16eb6edaffa77d274d95081673f2ba06b))
* codex_cli writes a broken config.toml for MCP server names with dots, slashes or spaces ([#280](https://github.com/meridianlabs-ai/inspect_swe/issues/280)) ([9412aba](https://github.com/meridianlabs-ai/inspect_swe/commit/9412aba65f8f5442c676656018cd85f140f0f96a))
* gemini_cli downloads Gemini CLI for version "auto" and "sandbox" even when the sandbox already has it ([#274](https://github.com/meridianlabs-ai/inspect_swe/issues/274)) ([de88e43](https://github.com/meridianlabs-ai/inspect_swe/commit/de88e43f53d5237e3675c33471eef83389fec5a1))
* interactive_codex_cli writes array, boolean and number config_overrides as strings ([#281](https://github.com/meridianlabs-ai/inspect_swe/issues/281)) ([05a254d](https://github.com/meridianlabs-ai/inspect_swe/commit/05a254d0927f37750f80eaa58a4a13a5560b3345))
* mini_swe_agent drops the sandbox's PYTHONPATH from the model's commands ([#292](https://github.com/meridianlabs-ai/inspect_swe/issues/292)) ([9a931f4](https://github.com/meridianlabs-ai/inspect_swe/commit/9a931f4be3aa53d537f0673e85a304f1385421c3))
* mini_swe_agent fails on gpt-6 models with a reasoning_effort 400 ([#286](https://github.com/meridianlabs-ai/inspect_swe/issues/286)) ([d04d0c7](https://github.com/meridianlabs-ai/inspect_swe/commit/d04d0c7adc72b59007abd7bb8dba35def4869136))

## [0.3.3](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.2...0.3.3) (2026-11-26)


### Bug Fixes

* claude_code compaction events have no pre-compaction token count ([#267](https://github.com/meridianlabs-ai/inspect_swe/issues/267)) ([88f5e8c](https://github.com/meridianlabs-ai/inspect_swe/commit/88f5e8cc0e2ace245d967f40b5623952cdcb6480))
* importing inspect_swe fails on agent-client-protocol 1.1.0 ([#275](https://github.com/meridianlabs-ai/inspect_swe/issues/275)) ([f8debf6](https://github.com/meridianlabs-ai/inspect_swe/commit/f8debf6c9a9dc6c8b43a2fa07d7bceb91573a49f))

## [0.3.2](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.1...0.3.2) (2026-11-19)


### Features

* claude_code() and codex_cli() run as the member inside a sandbox identity scope ([#241](https://github.com/meridianlabs-ai/inspect_swe/issues/241)) ([3111670](https://github.com/meridianlabs-ai/inspect_swe/commit/3111670d474d49a5b168d488b1bc1e33db0243b8))

## [0.3.1](https://github.com/meridianlabs-ai/inspect_swe/compare/0.3.0...0.3.1) (2026-11-18)


### Features

* add tools and strict_mcp_config options to claude_code() ([#224](https://github.com/meridianlabs-ai/inspect_swe/issues/224)) ([60b7d0d](https://github.com/meridianlabs-ai/inspect_swe/commit/60b7d0dbf1c96cc31216b97f57f928c541288983))


### Bug Fixes

* agent CLIs installed from npm wait 7 days for new releases and skip install scripts ([#234](https://github.com/meridianlabs-ai/inspect_swe/issues/234)) ([6cdf0b0](https://github.com/meridianlabs-ai/inspect_swe/commit/6cdf0b0125e1643efca7794a25a3caafc04348a9))
* Claude ACP agent fails in Linux sandboxes when run from a macOS host ([#235](https://github.com/meridianlabs-ai/inspect_swe/issues/235)) ([5e105e6](https://github.com/meridianlabs-ai/inspect_swe/commit/5e105e69bdf44161cf0105cb8cad4235543458a9))
* Claude Code subagent model calls recorded under the wrong agent span ([#244](https://github.com/meridianlabs-ai/inspect_swe/issues/244)) ([38e0198](https://github.com/meridianlabs-ai/inspect_swe/commit/38e01985c725956d9c12a7d81d5ad18dff8d6267))
* claude_code() scores a killed Claude Code process as a clean exit ([#257](https://github.com/meridianlabs-ai/inspect_swe/issues/257)) ([3a68525](https://github.com/meridianlabs-ai/inspect_swe/commit/3a68525d805ee0b5c4538f1351a95a58973e6ab3))
* **claude_code:** carry the caller's system prompt into centaur sessions ([#132](https://github.com/meridianlabs-ai/inspect_swe/issues/132)) ([4874393](https://github.com/meridianlabs-ai/inspect_swe/commit/48743930d400dcdf9c5e3510dfe90d9c965f5a8d))
* gemini_cli ignores the tools allowlist of MCP servers and connects to SSE servers over streamable HTTP ([#240](https://github.com/meridianlabs-ai/inspect_swe/issues/240)) ([6558a8d](https://github.com/meridianlabs-ai/inspect_swe/commit/6558a8d93b185bf4813a6c1588e5e61df545834d))
* opencode agent fails on every sample with OpenCode 1.19.6 ([#259](https://github.com/meridianlabs-ai/inspect_swe/issues/259)) ([34a0185](https://github.com/meridianlabs-ai/inspect_swe/commit/34a0185df2448af56af4625fecd74a6683aed303))

## [0.3.0](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.72...0.3.0) (2026-11-11)


### ⚠ BREAKING CHANGES

* require Python 3.11 and test on Python 3.14 ([#194](https://github.com/meridianlabs-ai/inspect_swe/issues/194))

### Features

* a live sentinel follows Claude Code and Codex sub-agents into their own conversations ([#206](https://github.com/meridianlabs-ai/inspect_swe/issues/206)) ([661d6bf](https://github.com/meridianlabs-ai/inspect_swe/commit/661d6bf47e5a2892a652f7f00dc11a943fce8387))
* filter-time sub-agent attribution across all agents (agent bridge context) ([b69a5f9](https://github.com/meridianlabs-ai/inspect_swe/commit/b69a5f984759bb4a95abf37e1fa03151d97a20b3))
* record the agent binary each sample ran in the eval log ([#183](https://github.com/meridianlabs-ai/inspect_swe/issues/183)) ([192654a](https://github.com/meridianlabs-ai/inspect_swe/commit/192654a7e081b34ee3a518fdcc364ee114ce2db9))
* require Python 3.11 and test on Python 3.14 ([#194](https://github.com/meridianlabs-ai/inspect_swe/issues/194)) ([86cd990](https://github.com/meridianlabs-ai/inspect_swe/commit/86cd990387d93052ed1c14762056e85dee703321))


### Bug Fixes

* codex_cli picks its Codex model slug from a custom model_catalog_json ([#185](https://github.com/meridianlabs-ai/inspect_swe/issues/185)) ([7453133](https://github.com/meridianlabs-ai/inspect_swe/commit/7453133a381e1519ddd1e393569c59f1b67ef7b1))
* interactive Claude Code, Codex and Gemini CLI agents serve every model call with their own model ([#182](https://github.com/meridianlabs-ai/inspect_swe/issues/182)) ([862bc85](https://github.com/meridianlabs-ai/inspect_swe/commit/862bc8522fb5b75bd1b48154e68e87b4b44ff4b5))
* **mini_swe_agent:** agent fails to install on Alpine (musl) sandboxes ([#195](https://github.com/meridianlabs-ai/inspect_swe/issues/195)) ([7804cf7](https://github.com/meridianlabs-ai/inspect_swe/commit/7804cf7417999fcb743c48722e679ed3b5fe4d8d))
* send GITHUB_TOKEN on GitHub API requests to avoid rate limits ([#199](https://github.com/meridianlabs-ai/inspect_swe/issues/199)) ([714c1c1](https://github.com/meridianlabs-ai/inspect_swe/commit/714c1c15ea43cb70b060d46ab51ac242e2ab31d0))

## [0.2.72](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.71...0.2.72) (2026-10-20)


### Features

* pass plain Tools to bridged_tools without wrapping them in a BridgedToolsSpec ([ca3834f](https://github.com/meridianlabs-ai/inspect_swe/commit/ca3834fc22ed4f60daeee34e3f286683cad88e94))


### Bug Fixes

* codex_cli fails before launch when Codex code mode would deny every bridged tool call ([#184](https://github.com/meridianlabs-ai/inspect_swe/issues/184)) ([6bd7452](https://github.com/meridianlabs-ai/inspect_swe/commit/6bd7452602a8adc8ce224a422d1e075ce6ffad9f))

## [0.2.71](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.70...0.2.71) (2026-09-17)


### Features

* **bridge:** add transparent_proxy to codex_cli and claude_code ([#100](https://github.com/meridianlabs-ai/inspect_swe/issues/100)) ([f08dcca](https://github.com/meridianlabs-ai/inspect_swe/commit/f08dccac5d49d93b9e448fc0bd822cc289faae76))
* claude_code reasoning effort option and bridged-MCP allowlist opt-out ([#119](https://github.com/meridianlabs-ai/inspect_swe/issues/119)) ([7eb75e8](https://github.com/meridianlabs-ai/inspect_swe/commit/7eb75e8cc423c419dd7b75d447189daa14e1e5de))
* **codex_cli:** attach input images via codex exec --image ([#140](https://github.com/meridianlabs-ai/inspect_swe/issues/140)) ([e5ffedf](https://github.com/meridianlabs-ai/inspect_swe/commit/e5ffedfb26533252aafa096fc7bd68bbda56917b))
* **codex_cli:** configure sandbox and approval policies ([#88](https://github.com/meridianlabs-ai/inspect_swe/issues/88)) ([a038ece](https://github.com/meridianlabs-ai/inspect_swe/commit/a038ece49a6f296fb52625aa3b875efa61a3572b))
* **opencode:** skip the unused session-title model call ([#159](https://github.com/meridianlabs-ai/inspect_swe/issues/159)) ([800d538](https://github.com/meridianlabs-ai/inspect_swe/commit/800d538aa35a5a4e689a960ea3fa6fb388027867))
* resolve "stable"/"latest" to the agent version that will be installed ([#147](https://github.com/meridianlabs-ai/inspect_swe/issues/147)) ([9a6e92b](https://github.com/meridianlabs-ai/inspect_swe/commit/9a6e92b614fc224b157d7a7bed8df175ea13f7d4))


### Bug Fixes

* acquire the OpenCode binary host-side, not via in-sandbox npm ([#133](https://github.com/meridianlabs-ai/inspect_swe/issues/133)) ([e195f6a](https://github.com/meridianlabs-ai/inspect_swe/commit/e195f6aee5a3468c1a12500ab7b1e680397381d5))
* **claude_code:** disable auto-memory so sandboxed agents use task-provided memory tools ([#145](https://github.com/meridianlabs-ai/inspect_swe/issues/145)) ([8730154](https://github.com/meridianlabs-ai/inspect_swe/commit/8730154c58998fd1ddc963b586c538e6a805da57))
* **claude_code:** tolerate current install.sh DOWNLOAD_BASE_URL syntax ([#89](https://github.com/meridianlabs-ai/inspect_swe/issues/89)) ([654f8b4](https://github.com/meridianlabs-ai/inspect_swe/commit/654f8b44c70d8c912393915d0b4b91a98d9e5801))
* **codex_cli:** "latest" catalog slug ignores hidden models, matching Codex's picker ([#148](https://github.com/meridianlabs-ai/inspect_swe/issues/148)) ([1201ea3](https://github.com/meridianlabs-ai/inspect_swe/commit/1201ea308cdba555f16a865747798cd5ad72d4c2))
* default Claude Code env to disable SDK retry watchdogs behind the bridge ([#99](https://github.com/meridianlabs-ai/inspect_swe/issues/99)) ([0ccc009](https://github.com/meridianlabs-ai/inspect_swe/commit/0ccc009694cc6f75023bf1dffffcf119885a5eef))
* gate agent launch on bridged MCP readiness and block Claude Code's first model call on MCP connect ([#106](https://github.com/meridianlabs-ai/inspect_swe/issues/106)) ([cd03b95](https://github.com/meridianlabs-ai/inspect_swe/commit/cd03b957dc7ecdd0fddbef0c2794e078f043b1e5))
* make bridged MCP readiness timeouts configurable ([#123](https://github.com/meridianlabs-ai/inspect_swe/issues/123)) ([d63ca56](https://github.com/meridianlabs-ai/inspect_swe/commit/d63ca5699c72033272e35a655731424d5f4c2e5d))
* **opencode:** prompts containing double quotes no longer surface the session title as the answer ([#151](https://github.com/meridianlabs-ai/inspect_swe/issues/151)) ([fb03213](https://github.com/meridianlabs-ai/inspect_swe/commit/fb032131674a69e1261ef349309c93c3935d0fc8))
* prompt cache misses and eval-awareness leak from system prompt regenerated on resumed turns ([#142](https://github.com/meridianlabs-ai/inspect_swe/issues/142)) ([6752815](https://github.com/meridianlabs-ai/inspect_swe/commit/67528154144a3c6864c677318e2758cb8bac3be5))
* resolve npm agent versions once per process to avoid GitHub rate limits ([#127](https://github.com/meridianlabs-ai/inspect_swe/issues/127)) ([b4a988b](https://github.com/meridianlabs-ai/inspect_swe/commit/b4a988b5823bf515879018fef3ee7db24b5509d9))
* retry agent binary downloads and raise the http timeout ([#130](https://github.com/meridianlabs-ai/inspect_swe/issues/130)) ([cdf1010](https://github.com/meridianlabs-ai/inspect_swe/commit/cdf10108e271bcf5f00fd9668c1ab519458c7cdd))
* warn when unsupported input content is dropped from the agent ([e5ffedf](https://github.com/meridianlabs-ai/inspect_swe/commit/e5ffedfb26533252aafa096fc7bd68bbda56917b))

## [0.2.70](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.69...0.2.70) (2026-08-09)


### Features

* pass web_search to sandbox_agent_bridge based on web search config ([#116](https://github.com/meridianlabs-ai/inspect_swe/issues/116)) ([5ba7549](https://github.com/meridianlabs-ai/inspect_swe/commit/5ba754967343786f79e8c59808bce2df531daaf5))

## [0.2.69](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.68...0.2.69) (2026-08-08)


### Bug Fixes

* **codex_cli:** require inspect_ai&gt;=0.3.253 for Multi-Agent V2 delegation ([#109](https://github.com/meridianlabs-ai/inspect_swe/issues/109)) ([249479d](https://github.com/meridianlabs-ai/inspect_swe/commit/249479d31b79f2f481cebcab0f47dbe040ca30f6))
* **codex_cli:** support Codex Multi-Agent V2 — package-archive install and sub-agent span reconstruction ([#107](https://github.com/meridianlabs-ai/inspect_swe/issues/107)) ([51adaf0](https://github.com/meridianlabs-ai/inspect_swe/commit/51adaf05990ef33825ea06fc9e38103935235cf2))

## [0.2.68](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.67...0.2.68) (2026-08-04)


### Features

* **antigravity:** add native Antigravity SDK agent ([#94](https://github.com/meridianlabs-ai/inspect_swe/issues/94)) ([7d85ee9](https://github.com/meridianlabs-ai/inspect_swe/commit/7d85ee9bacc9955068c4333018067d726b7ce2c9))
* support replacing Claude Code system prompt ([#98](https://github.com/meridianlabs-ai/inspect_swe/issues/98)) ([58638bc](https://github.com/meridianlabs-ai/inspect_swe/commit/58638bcb4cef191fd5bff7b1a961792f0d16e190))

## [0.2.67](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.66...0.2.67) (2026-07-29)


### Features

* **claude_code:** add `permission_mode` option (deprecates `auto_mode`) ([5cc9e6d](https://github.com/meridianlabs-ai/inspect_swe/commit/5cc9e6d9a92ed71efc9d72d075528c598b4498d4))
* **claude_code:** control static MCP allowlisting ([#91](https://github.com/meridianlabs-ai/inspect_swe/issues/91)) ([5cc9e6d](https://github.com/meridianlabs-ai/inspect_swe/commit/5cc9e6d9a92ed71efc9d72d075528c598b4498d4))
* **codex_cli:** add auto_review option for automated approval review ([#102](https://github.com/meridianlabs-ai/inspect_swe/issues/102)) ([cc854fd](https://github.com/meridianlabs-ai/inspect_swe/commit/cc854fd00f6939f40d2004eb6e7d077283d8af18))
* **kimi:** add `kimi_code()` agent with Inspect bridging, MCP, skills, and Centaur support ([#73](https://github.com/meridianlabs-ai/inspect_swe/issues/73)) ([7fca27f](https://github.com/meridianlabs-ai/inspect_swe/commit/7fca27f4481a02e39122efd0fd98b306274251bb))


### Bug Fixes

* **claude_code:** correct "all" tools MCP allowlist wildcard to ([5cc9e6d](https://github.com/meridianlabs-ai/inspect_swe/commit/5cc9e6d9a92ed71efc9d72d075528c598b4498d4))
* **codex_cli:** refresh bundled model catalog snapshot to track live latest ([#95](https://github.com/meridianlabs-ai/inspect_swe/issues/95)) ([596be22](https://github.com/meridianlabs-ai/inspect_swe/commit/596be229bb3efb47adaab0edbb2997b7ae3c7d68))

## [0.2.66](https://github.com/meridianlabs-ai/inspect_swe/compare/0.2.65...0.2.66) (2026-07-14)


### Bug Fixes

* update ACP client for agent-client-protocol 0.11.0 compatibility ([#76](https://github.com/meridianlabs-ai/inspect_swe/issues/76)) ([#82](https://github.com/meridianlabs-ai/inspect_swe/issues/82)) ([22328dc](https://github.com/meridianlabs-ai/inspect_swe/commit/22328dc0082e0ed49f751d0f905ee249f640db70))

## 0.2.65 (05 July 2026)

- Codex CLI and Claude Code: Support checkpointing and resuming runs via `checkpointer()`, restoring session/attempt state across resumes.
- Claude Code: Handle Anthropic refusals gracefully — a content-filter refusal now scores the sample as incorrect and continues the eval (matching native Inspect solvers) instead of raising an error that aborts the run.
- Gemini CLI (ACP): Register bridged tools and MCP servers with the CLI (write `settings.json` and pass `--allowed-mcp-server-names`) so host-side tools are available to the agent.
- All agents: When no `cwd` is specified and the sandbox's default working directory is `/` (i.e. the image has no `WORKDIR`), run the agent in the user's home directory instead of the container root.

## 0.2.63 (10 June 2026)

- Remove ACP patch for connection initialization order issue (resolved in ACP 0.10.1).
- Codex CLI: Resolve "stable"/"latest" via the GitHub `releases/latest` endpoint — the full releases listing for openai/codex frequently 504s.

## 0.2.62 (05 June 2026)

- Claude Code: Present the real served model as the agent's own identity (e.g. its "You are powered by the model …" system prompt) instead of the bridge sentinel. Added a `model_config` parameter to override the presented identity.
- Claude Code: `opus_model` / `sonnet_model` / `haiku_model` / `subagent_model` are now actually honored — previously the bridge fallback collapsed them onto a single model.
- Tracing: Only trace full session output when `debug` option is passed.

## 0.2.61 (03 June 2026)

- Claude Code: Fix system prompt being re-sent on resumed turns.
- Codex CLI: Align `OpenAIAPI`-derived custom providers by their declared `service_model_name()`.
- Codex CLI: Fall back to a bundled model catalog when the version-matched `models.json` can't be fetched.

## 0.2.60 (02 June 2026)

- Update Inspect AI dependency to 0.3.234

## 0.2.59 (31 May 2026)

- Codex CLI: Detect and apply agent spans automatically from Codex event stream.

## 0.2.57 (30 May 2026)

- Codex CLI: Align the system prompt and tool set with the real bridged model. `model_config` now defaults to `None`, deriving Codex's `--model` slug from the actual model. Pass an explicit `model_config` to override.
- Codex CLI: Add options for enabling/disabling `web_search` and `goals` tools (both default to enabled).
- Codex CLI: Improve MCP tests to check for correct tool names and assert results.
- Gemini CLI: Explicity set auth type to "gemini-api-key" (required for recent versions of the CLI).

## 0.2.56 (25 May 2026)

- OpenCode: Install ripgrep for access to native skills.
- Claude Code: Improved live event capture (no longer requires injection of spans into transcript).
- Claude Code: Support for importing transcripts with new JSONL sub-agent file layout.
- Claude Code (ACP): Use officially supported ACP client (@agentclientprotocol/claude-agent-acp)

## 0.2.55 (16 May 2026)

- Workaround for `agent_client_protocol` v0.10.0 connection bug.

## 0.2.54 (13 May 2026)

- Claude Code (ACP): Allocate per-invocation bridge port.

## 0.2.53 (13 May 2026)

- Pin `agent-client-protocol>=0.9.0,<0.10` until [init ordering bug](https://github.com/agentclientprotocol/python-sdk/issues/97) is fixed.

## 0.2.52 (09 May 2026)

- OpenCode: New agent backend wrapping [OpenCode](https://github.com/anomalyco/opencode).
- Codex CLI: Disable telemetry by default.
- Gemini CLI: Disable telemetry by default.

## 0.2.51 (07 May 2026)

- Gemini CLI: Fix MCP registration via GEMINI_CLI_TRUST_WORKSPACE.
- Mini SWE Agent: Ensure that pip is available before attempting installation.

## 0.2.50 (29 April 2026)

- Codex CLI: Run ACP mode with approval_policy: never and sandbox_mode: danger_full_access
- Codex CLI: Fix for MCP tool calling (bump to Inspect v0.3.214 which has the fix).

## 0.2.48 (26 April 2026)

- Update download location for Claude Code binaries.

## 0.2.47 (13 April 2026)

- Codex CLI: Set 60 minute timeout for OpenAI streaming requests (default was 5 minutes).
- Gemini CLI: Use `gemini-3.1-pro-preview` as model for tests.
- Claude Code: Always use `--resume` for re-attaching to sessions (`--continue` sometimes drops history).

## 0.2.46 (26 March 2026)

- Update to latest ACP types.

## 0.2.45 (20 March 2026)

- ACP protocol improvements.

## 0.2.44 (18 March 2026)

- Claude Code: Retry uncaught errors (unexpected crashes of scaffold) up to 3 times by default.
- Claude Code: Retry refusals up to 3 times by default.

## 0.2.43 (16 March 2026)

- Improve ACP error reporting for adapter failures.

## 0.2.42 (09 March 2026)

- Claude Code: Improved detection of final agent span messages.
- Claude Code: Capture stdout and stderr to store in debug mode.

## 0.2.41 (04 March 2026)

- Claude Code: Annotate event stream with agent spans.
- Support for sub-agents defined using agent teams.
- Attach agent_span_id to tool events for agent spawning tools.
- Pass `sandbox` argument to `sandbox_agent_bridge()`.

## 0.2.40 (02 March 2026)

- Claude Code: Revert streaming events while we refine our approach.
- Use normal heading/body for task tool views.

## 0.2.39 (01 March 2026)

- Improvements to the structure and content of claude code tool events.

## 0.2.38 (28 February 2026)

- Mini SWE Agent: New `mini_swe_agent()` agent implementation.
- Agent Binaries: Make only a single request for the latest agent binary versions (vs. a request per sample).
- Model aliases: Enable passing `model_aliases` to all agents (passed through to `sandbox_agent_bridge()`).

## 0.2.37 (24 February 2026)

- Claude Code: Capture `stream-json` output to create agent spans within transcript.

## 0.2.36 (23 February 2026)

- Gemini CLI: New `gemini_cli()` agent for Google Gemini.
- Sandbox: Use `exec_remote()` interface for impoved robustness of long running processes.
- Claude Code: Remove `retry_timeouts` options (not longer necessary due to use of `exec_remote()`).
- Claude Code: Add `debug` option to enable `--debug` and `--verbose` CLI flags.
- Claude Code: Pre-seed auth token config to fix silent auth failure in sandbox.

## 0.2.34 (10 February 2026)

- Agent execution: Redirect stdin using `exec 0</dev/null;`
- Agent execution: Print returncode for failed processes.

## 0.2.33 (10 February 2026)

- Claude Code: Look for request timeout errors in stdout as well as stderr.
- Claude Code: Restore default "auto" version behavior (download latest stable version).

## 0.2.32 (31 January 2026)

- Claude Code: Set "auto" version to 2.1.3 (which avoids a not yet fixed compaction bug with gateways).
- Claude Code: Add `retry_timeouts` option for retrying "Request timed out" errors a configurable number of times.
- Claude Code: Add CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS environment variable.

## 0.2.31 (03 January 2026)

- [Centaur Mode](https://meridianlabs-ai.github.io/inspect_swe/claude_code.html#centaur-mode) for running Claude Code and Codex CLI alongside the Inspect [Human Agent](https://inspect.aisi.org.uk/human-agent.html).
- Update Inspect dependency to 0.3.159 (required for human agent integration).

## 0.2.30 (24 December 2025)

- Agent Skills: Support for adding [skills](https://inspect.aisi.org.uk/tools-standard.html#sec-skill) to Claude Code and Codex CLI agents.
- Update Inspect dependency to 0.3.158 (required for skills implementation).

## 0.2.29 (22 December 2025)

- Claude Code: Enable explicit specification of `opus_model`, `sonnet_model`, `haiku_model`, and `subagent_model`.
- Update Inspect dependency to 0.3.157 (required for changes to codex cli web search).

## 0.2.28 (05 December 2025)

- Codex CLI and Claude Code: Added `bridged_tools` parameter for exposing host-side Inspect tools to sandboxed agents via MCP protocol.
- Codex CLI: Use GPT 5.1 system prompt by default (includes guidance on using the `update_plan()` tool which is excluded from gpt-5-codex system prompt).
- Codex CLI: Add `config_overrides` parameter for overriding arbitrary config values.
- Update Inspect dependency to 0.3.152 (required for bridged tools).

## 0.2.27 (27 November 2025)

- Codex CLI: Use `RUST_LOG=warning` (rather than `debug`) to reduce amount of output produced by `exec()`.
- Codex CLI: Enable setting a custom `home_dir` (override default of ~).
- Handle multiple `run()` calls to the same agent (resume session and send only new messages in prompt).

## 0.2.26 (15 November 2025)

- Copy agent binary executables to /var/tmp/ (more liberal default permissions)
- Agent binary chmod+x using "root" user for scenarios where they agent isn't root.

## 0.2.25 (07 November 2025)

- Codex CLI: Execute `codex` using the `user` passed to `codex_cli()`.

## 0.2.24 (01 November 2025)

- Claude Code: Pass `model` through to agent bridge to accomodate scenarios where a non-Inspect model is specified.
- Claude Code: Remove `small_model` setting as it conflicts with aforementioned fix to non-Inspect model.

## 0.2.23 (27 October 2025)

- Codex: Eliminate use of `--include-plan-tool` option (no longer available as plan mode is now [always on](https://github.com/openai/codex/pull/5384)).

## 0.2.22 (16 October 2025)

- Codex CLI now uses the latest version of codex, which includes the `apply_patch` tool.
- Update `inspect_ai` requirement to >= 0.3.138.

## 0.2.20 (07 October 2025)

- Codex CLI now uses 0.44.0 as its default version (since later versions include the `apply_patch` tool which relies on "custom" tool types not currently supported by Inspect).

## 0.2.19 (05 October 2025)

- Automatically use a new port for each unique agent bridge invocation within a sample.
- Added `cached_agent_binaries()` function to list previously downloaded and cached agent binaries.

## 0.2.18 (23 September 2025)

- Update for Claude Code 2.0 (don't call `config list` after installation as it has been removed).
- Update `inspect_ai` requirement to >= 0.3.135.

## 0.2.17 (23 September 2025)

- Update `inspect_ai` requirement to >=0.3.134.

## 0.2.16 (23 September 2025)

- Add support for the `update_plan()` tool for Codex CLI.

## 0.2.15 (23 September 2025)

- Use `gpt-5-codex` as the default model config for Codex CLI (e.g. results in use of the `gpt-5-codex` specific system instructions).

## 0.2.14 (22 September 2025)

- Support multiple attempts for Codex CLI via `codex exec <...> resume --last` (requires Codex v0.36.0 or later).
- Add `retry_refusals` option to set a configurable number of retries for requests refused due to content filtering.
- Update `inspect_ai` requirement to >=0.3.133.

## 0.2.13 (12 September 2025)

- Update `inspect_ai` requirement to >=0.3.132.

## 0.2.12 (08 September 2025)

- Close stdin when running agent binaries (needed for k8s provider to work properly)

## 0.2.11 (06 September 2025)

- Codex CLI: New `codex_cli()` agent for OpenAI Codex.
- Added `filter` parameter to agents for intercepting model generations.

## 0.2.10 (03 September 2025)

- Add trace logging for claude code debug/verbose output.

## v0.2.8 (02 September 2025)

- Claude Code: `allowed_tools` and `disallowed_tools` options.

## v0.2.6 (01 September 2025)

- Claude Code: Add support for multiple agent `attempts`.

## v0.2.5 (01 September 2025)

Initial release.
