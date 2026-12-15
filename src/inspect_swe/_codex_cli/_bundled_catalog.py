"""Fallback Codex model catalog snapshot.

Used by ``codex_alignment_catalog`` when the version-matched ``models.json``
can't be fetched (offline, rate-limited ``raw.githubusercontent.com``, or a
pre-``models-manager`` Codex). We only consult the catalog to *decide* the ``--model``
slug — Codex supplies the actual prompt/tools from its own bundled catalog — so a
trimmed snapshot of the fields the resolver reads
(``slug``/``priority``/``visibility``/``apply_patch_tool_type``/
``supports_search_tool``) is sufficient. Hidden entries are kept: they are still
valid ``--model`` slugs for prefix matching, they just never count as "latest"
(see ``latest_openai_slug``).

Snapshot source: ``openai/codex`` ``codex-rs/models-manager/models.json``
(``rust-v0.177.4``, 2026-12-12). Refresh when bumping the default Codex
version; the live fetch keeps this exact when ``raw.githubusercontent.com`` is
reachable, and ``tests/test_codex_agentbinary.py::test_bundled_catalog_tracks_live_latest``
flags drift.
"""

from typing import Any

BUNDLED_CODEX_CATALOG: dict[str, Any] = {
    "models": [
        {
            "slug": "gpt-6.3-astra",
            "priority": 1,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6.2-sol",
            "priority": 2,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6.2-astra",
            "priority": 3,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6.1-terra",
            "priority": 4,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6.1-sol",
            "priority": 5,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6-astra",
            "priority": 6,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6-sol",
            "priority": 7,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-6-luna",
            "priority": 8,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-5.6-sol",
            "priority": 9,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-5.6-terra",
            "priority": 10,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-5.6-luna",
            "priority": 11,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-daybreak-blue-latest",
            "priority": 12,
            "visibility": "hide",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-daybreak-red-latest",
            "priority": 13,
            "visibility": "hide",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "gpt-5.5",
            "priority": 14,
            "visibility": "list",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
        {
            "slug": "codex-auto-review",
            "priority": 43,
            "visibility": "hide",
            "apply_patch_tool_type": "freeform",
            "supports_search_tool": True,
        },
    ]
}
