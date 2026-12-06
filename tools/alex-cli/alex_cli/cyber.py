"""Alex Cyber security playbooks & API quickstart helpers for `alex cyber`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CyberPlaybook:
    id: str
    title_en: str
    title_pt_br: str
    summary_en: str
    summary_pt_br: str
    recommended_model: str
    alternate_model: str
    prompt: str


_FALLBACK_PLAYBOOKS: tuple[CyberPlaybook, ...] = (
    CyberPlaybook(
        id="find-vulnerabilities",
        title_en="Find vulnerabilities in your code",
        title_pt_br="Encontre vulnerabilidades no seu código",
        summary_en="Analyze this repository, validate concrete security findings, and prioritize the highest-impact issues.",
        summary_pt_br="Analise o repositório, valide possíveis vulnerabilidades e priorize os achados mais relevantes.",
        recommended_model="alex-cyber-blue",
        alternate_model="alex-cyber-red",
        prompt="Audit this repository for concrete, high-impact security vulnerabilities with exact file:line citations and minimal safe patches.",
    ),
    CyberPlaybook(
        id="security-pr-review",
        title_en="Review a change with security focus",
        title_pt_br="Revise uma alteração com foco em segurança",
        summary_en="Check a pull request or local git diff for security regressions before merging.",
        summary_pt_br="Verifique se há regressões de segurança em um pull request ou diff local antes de liberar as alterações.",
        recommended_model="alex-cyber-blue",
        alternate_model="alex-cyber-red",
        prompt="Inspect the current git diff strictly as a security reviewer and return a SHIP / FIX-FIRST verdict with exact file:line findings.",
    ),
    CyberPlaybook(
        id="fix-and-verify",
        title_en="Fix and verify a vulnerability",
        title_pt_br="Corrigir e verificar uma vulnerabilidade",
        summary_en="Turn a reviewed security finding into a minimal fix backed by regression tests.",
        summary_pt_br="Transforme um achado de segurança revisado em uma correção pontual com testes de regressão.",
        recommended_model="alex-cyber-blue",
        alternate_model="alex-cyber-blue",
        prompt="Write a failing regression test for the highest-priority security finding, apply the minimal root-cause fix, and re-run the suite.",
    ),
    CyberPlaybook(
        id="map-attack-surface",
        title_en="Map your attack surface",
        title_pt_br="Mapeie sua superfície de ataque",
        summary_en="Enumerate entry points, trust boundaries, and sensitive data flows.",
        summary_pt_br="Mapeie pontos de entrada, limites de confiança e fluxos de dados sensíveis.",
        recommended_model="alex-cyber-red",
        alternate_model="alex-cyber-blue",
        prompt="Map this codebase's complete attack surface (HTTP/RPC routes, auth boundaries, storage sinks, subprocesses, secret handling) into a prioritized threat table.",
    ),
    CyberPlaybook(
        id="triage-dependency",
        title_en="Triage a dependency vulnerability",
        title_pt_br="Faça a triagem de uma vulnerabilidade em uma dependência",
        summary_en="Check whether a vulnerable dependency is actually reachable and pick the cleanest remediation.",
        summary_pt_br="Verifique se uma dependência vulnerável é alcançável e escolha a correção mais prática.",
        recommended_model="alex-cyber-blue",
        alternate_model="alex-cyber-blue",
        prompt="Inspect dependency manifests and lockfiles, trace whether vulnerable APIs are reachable in runtime paths, and rank upgrades.",
    ),
    CyberPlaybook(
        id="test-security-boundaries",
        title_en="Test security boundaries",
        title_pt_br="Testar limites de segurança",
        summary_en="Add targeted tests for authorization, tenant isolation, and fail-closed validation.",
        summary_pt_br="Adicione testes focados em autorização, isolamento de tenants e validação rigorosa.",
        recommended_model="alex-cyber-red",
        alternate_model="alex-cyber-blue",
        prompt="Write focused automated tests verifying authorization checks, multi-tenant isolation, and fail-closed error handling, then run them.",
    ),
)


def _canonical_json_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[3] / "runtime" / "alex-cyber-playbooks.json"
    return candidate if candidate.is_file() else None


def load_cyber_catalog() -> dict[str, Any]:
    path = _canonical_json_path()
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0",
        "gateway": {
            "base_url": "https://llm.automagik.si/v1",
            "default_model": "alex-cyber-blue",
            "red_model": "alex-cyber-red",
            "store_default": False,
        },
        "playbooks": [
            {
                "id": p.id,
                "recommended_model": p.recommended_model,
                "alternate_model": p.alternate_model,
                "title": {"en": p.title_en, "pt-BR": p.title_pt_br},
                "summary": {"en": p.summary_en, "pt-BR": p.summary_pt_br},
                "prompt": p.prompt,
            }
            for p in _FALLBACK_PLAYBOOKS
        ],
    }


def list_playbooks() -> list[CyberPlaybook]:
    catalog = load_cyber_catalog()
    out: list[CyberPlaybook] = []
    for item in catalog.get("playbooks", []):
        title = item.get("title") or {}
        summary = item.get("summary") or {}
        out.append(
            CyberPlaybook(
                id=str(item["id"]),
                title_en=str(title.get("en") or item["id"]),
                title_pt_br=str(title.get("pt-BR") or title.get("en") or item["id"]),
                summary_en=str(summary.get("en") or ""),
                summary_pt_br=str(summary.get("pt-BR") or summary.get("en") or ""),
                recommended_model=str(item.get("recommended_model") or "alex-cyber-blue"),
                alternate_model=str(item.get("alternate_model") or "alex-cyber-blue"),
                prompt=str(item.get("prompt") or ""),
            )
        )
    return out or list(_FALLBACK_PLAYBOOKS)


def get_playbook(playbook_id: str) -> CyberPlaybook:
    needle = playbook_id.strip().lower()
    for pb in list_playbooks():
        if pb.id == needle:
            return pb
    available = ", ".join(pb.id for pb in list_playbooks())
    raise KeyError(f"Unknown Alex Cyber playbook '{playbook_id}'. Available: {available}")


def render_api_snippet(lang: str = "curl", *, model: str = "alex-cyber-blue") -> str:
    catalog = load_cyber_catalog()
    snippets = (catalog.get("api_quickstart") or {}).get("snippets") or {}
    key = lang.strip().lower()
    if key == "js":
        key = "javascript"
    if key in snippets:
        return str(snippets[key]).replace("alex-cyber-blue", model)
    if key == "python":
        return (
            'import os\nfrom openai import OpenAI\n'
            'client = OpenAI(base_url="https://llm.automagik.si/v1", api_key=os.environ["AUTOMAGIK_LLM_API_KEY"])\n'
            f'resp = client.chat.completions.create(model="{model}", messages=[{{"role": "user", "content": "Review this diff for security regressions."}}], extra_body={{"store": False}})\n'
            'print(resp.choices[0].message.content)'
        )
    if key == "javascript":
        return (
            'import OpenAI from "openai";\n'
            'const client = new OpenAI({ baseURL: "https://llm.automagik.si/v1", apiKey: process.env.AUTOMAGIK_LLM_API_KEY });\n'
            f'const resp = await client.chat.completions.create({{ model: "{model}", messages: [{{ role: "user", content: "Review this diff for security regressions." }}], store: false }});\n'
            'console.log(resp.choices[0].message.content);'
        )
    return (
        'curl https://llm.automagik.si/v1/chat/completions \\\n'
        '  -H "Authorization: Bearer $AUTOMAGIK_LLM_API_KEY" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        f"  -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Review this diff for security regressions.\"}}],\"store\":false}}'"
    )
