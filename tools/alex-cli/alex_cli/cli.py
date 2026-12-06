"""Command-line entry point for the `alex` CLI wrapper.

Designed for zero-friction community onboarding:
  1. `alex` — If not logged in yet, signs you in via Automagik ID (`https://id.automagik.si`)
     or accepts an immediate Alex API key, lets you pick your favorite harness (`omp`, `claude`,
     `dsh`, ...), and launches you straight into a working session on `https://llm.automagik.si/v1`.
  2. Progressive, user-owned profile (`alex profile`): starts asking nothing, optionally adds
     name + avatar, and can gently evolve as you naturally talk to Alex via Automagik — always
     visible, editable, pausable, and permanently private (`commons_sharing=false`).
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from . import __version__
from .auth import (
    DeviceFlowUnavailableError,
    portal_token_instructions,
    probe_live_models,
    run_device_login,
)
from .config import (
    DEFAULT_MODEL,
    DEFAULT_PORTAL_URL,
    AlexConfig,
    AlexCredentials,
    clear_credentials,
    config_dir,
    load_config,
    load_credentials,
    mask_secret,
    save_config,
    save_credentials,
)
from .cyber import get_playbook, list_playbooks, load_cyber_catalog, render_api_snippet
from .harnesses import (
    ALEX_LIVE_MODELS,
    build_launch_plan,
    detect_harnesses,
    exec_launch_plan,
)
from .profile import UserProfile, load_profile, profile_path, save_profile


def _is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _prompt_optional_identity(profile: UserProfile, base_dir: Path | None) -> None:
    """Gentle, skippable Stage 1 onboarding (never blocks launch)."""
    if not _is_interactive() or profile.display_name or profile.avatar:
        return
    print("\nOptional (press Enter to skip everything and jump straight in):")
    try:
        name = input("  What should Alex call you? [skip]: ").strip()
        avatar = input("  Avatar emoji or image URL? [skip]: ").strip() if name else ""
        lang = input("  Preferred language (e.g. pt-BR, en)? [skip]: ").strip() if name else ""
    except (EOFError, KeyboardInterrupt):
        print("")
        return
    if name or avatar or lang:
        profile.set_identity(
            display_name=name or None,
            avatar=avatar or None,
            preferred_language=lang or None,
        )
        save_profile(profile, base_dir)
        print(f"  Saved locally to {profile_path(base_dir)} (private — never shared to Commons).")


def _choose_harness_interactive(default_harness: str = "") -> str:
    detected = detect_harnesses(probe_versions=True)
    installed = [d for d in detected if d.installed]
    primary_installed = [d for d in installed if d.spec.primary]
    ordered = primary_installed + [d for d in installed if not d.spec.primary]

    if not ordered:
        raise RuntimeError(
            "No supported coding-agent harnesses found on PATH (looked for: omp, claude, dsh, codex, agy, gemini).\n"
            "Install omp, claude, or dsh, or inspect your setup with `alex harnesses`."
        )

    if len(ordered) == 1:
        chosen = ordered[0].spec.id
        print(f"Using detected harness: {ordered[0].spec.name}")
        return chosen

    if not _is_interactive():
        return default_harness or ordered[0].spec.id

    print("\nChoose your coding harness for Alex:")
    default_idx = 1
    for idx, item in enumerate(ordered, start=1):
        star = " (default)" if item.spec.id == default_harness else ""
        ver = f" [{item.version}]" if item.version else ""
        print(f"  {idx}) {item.spec.name}{ver}{star}")
        print(f"     {item.spec.description}")
        if item.spec.id == default_harness:
            default_idx = idx

    while True:
        try:
            raw = input(f"\nSelect harness [1-{len(ordered)}] (default {default_idx}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            raise SystemExit(130)
        if not raw:
            return ordered[default_idx - 1].spec.id
        if raw.isdigit():
            pos = int(raw)
            if 1 <= pos <= len(ordered):
                return ordered[pos - 1].spec.id
        for item in ordered:
            if raw.lower() == item.spec.id:
                return item.spec.id
        print(f"  Invalid choice '{raw}'. Pick a number 1-{len(ordered)} or a harness id (omp, claude, dsh).")


def _cmd_login(args: argparse.Namespace, base_dir: Path | None = None) -> int:
    cfg = load_config(base_dir)
    profile = load_profile(base_dir)

    if args.api_key:
        creds = AlexCredentials(
            api_key=args.api_key.strip(),
            key_source="direct_api_key",
            issued_at=datetime.now(timezone.utc).isoformat(),
        )
        path = save_credentials(creds, base_dir)
        print(f"Saved Alex token ({mask_secret(creds.api_key)}) to {path} (mode 0600).")
        if not args.skip_profile_prompt:
            _prompt_optional_identity(profile, base_dir)
        return 0

    if not args.manual:
        try:
            res = run_device_login(
                device_start_url=args.device_url,
                device_poll_url=args.poll_url,
                open_browser=not args.no_browser,
                create_account=args.create,
            )
            creds = AlexCredentials(
                api_key=res.api_key,
                key_source=res.key_source,
                subject=res.subject,
                user_id=res.user_id,
                role=res.role,
                issued_at=res.issued_at,
            )
            save_credentials(creds, base_dir)
            if res.base_url and res.base_url != cfg.api_base:
                cfg.api_base = res.base_url
                save_config(cfg, base_dir)
            if res.subject:
                profile.subject = res.subject
            if res.name or res.picture:
                profile.set_identity(
                    display_name=res.name or None,
                    avatar=res.picture or None,
                )
            save_profile(profile, base_dir)
            who = res.name or res.user_id or res.subject or "Automagik ID user"
            print(f"Signed in as {who} via Automagik ID ({res.key_source}).")
            if not args.skip_profile_prompt:
                _prompt_optional_identity(profile, base_dir)
            return 0
        except DeviceFlowUnavailableError:
            print(
                f"CLI device flow is rolling out on {DEFAULT_PORTAL_URL}; falling back to portal sign-in.",
                file=sys.stderr,
            )
            if not _is_interactive():
                print(portal_token_instructions(), file=sys.stderr)
                return 1
        except Exception as exc:
            print(f"Automagik ID device sign-in did not complete ({exc}).", file=sys.stderr)
            if not _is_interactive():
                print(portal_token_instructions(), file=sys.stderr)
                return 1

    if not _is_interactive():
        print(portal_token_instructions(), file=sys.stderr)
        return 1

    print("\n" + portal_token_instructions())
    try:
        pasted = getpass.getpass("Paste your Alex API key (hidden, Enter to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("")
        return 130
    if not pasted:
        print("Login cancelled.")
        return 1

    creds = AlexCredentials(
        api_key=pasted,
        key_source="portal_paste",
        issued_at=datetime.now(timezone.utc).isoformat(),
    )
    save_credentials(creds, base_dir)
    print(f"Saved Alex token ({mask_secret(creds.api_key)}) locally (mode 0600).")
    if not args.skip_profile_prompt:
        _prompt_optional_identity(profile, base_dir)
    return 0


def _cmd_logout(base_dir: Path | None = None) -> int:
    removed = clear_credentials(base_dir)
    if removed:
        print("Removed saved Alex credentials. Your private local profile was kept (`alex profile clear` to wipe traits).")
    else:
        print("No saved Alex credentials found.")
    return 0


def _cmd_harnesses(args: argparse.Namespace) -> int:
    detected = detect_harnesses(probe_versions=True)
    if args.json:
        payload = [
            {
                "id": d.spec.id,
                "name": d.spec.name,
                "binary": d.spec.binary,
                "primary": d.spec.primary,
                "installed": d.installed,
                "path": d.path,
                "version": d.version,
                "description": d.spec.description,
            }
            for d in detected
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print("Alex-supported coding harnesses:\n")
    for d in detected:
        status = f"INSTALLED ({d.version or d.path})" if d.installed else "not installed"
        tag = " [preferred]" if d.spec.primary else ""
        print(f"  {d.spec.id:8s}  {d.spec.name:24s}  {status}{tag}")
        print(f"            {d.spec.description}")
    return 0


def _cmd_models(args: argparse.Namespace, base_dir: Path | None = None) -> int:
    cfg = load_config(base_dir)
    creds = load_credentials(base_dir)
    api_key = os.environ.get("ALEX_API_KEY") or os.environ.get("AUTOMAGIK_LLM_API_KEY") or creds.api_key
    live = probe_live_models(cfg.api_base, api_key) if args.live else []

    if args.json:
        print(
            json.dumps(
                {
                    "api_base": cfg.api_base,
                    "live_models": live,
                    "catalog_models": [m[0] for m in ALEX_LIVE_MODELS],
                },
                indent=2,
            )
        )
        return 0

    if live:
        print(f"Live models at {cfg.api_base} ({len(live)}):\n")
        for mid in live:
            print(f"  - {mid}")
        return 0

    print(f"Alex public models ({cfg.api_base}):\n")
    for mid, name, ctx, _, _, _ in ALEX_LIVE_MODELS:
        print(f"  {mid:16s}  {ctx:>7d} ctx  {name}")
    return 0


def _cmd_whoami(args: argparse.Namespace, base_dir: Path | None = None) -> int:
    cfg = load_config(base_dir)
    creds = load_credentials(base_dir)
    profile = load_profile(base_dir)
    env_key = os.environ.get("ALEX_API_KEY") or os.environ.get("AUTOMAGIK_LLM_API_KEY") or ""
    active_key = env_key or creds.api_key
    data = {
        "authenticated": bool(active_key),
        "api_base": cfg.api_base,
        "token_masked": mask_secret(active_key),
        "token_source": "env" if env_key else (creds.key_source or "none"),
        "default_harness": cfg.default_harness or None,
        "default_model": cfg.default_model,
        "subject": creds.subject or profile.subject or None,
        "onboarding_stage": profile.onboarding_stage,
        "display_name": profile.display_name or None,
        "avatar": profile.avatar or None,
        "preferred_language": profile.preferred_language or None,
        "auto_learn_from_conversations": profile.auto_learn_from_conversations,
        "commons_sharing": False,
        "learned_traits_count": len(profile.traits),
        "config_dir": str(base_dir or config_dir()),
    }
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0

    print("Alex CLI Status")
    print(f"  Authenticated: {data['authenticated']} ({data['token_masked']}, source={data['token_source']})")
    print(f"  API Endpoint:  {data['api_base']}")
    print(f"  Harness:       {data['default_harness'] or '<ask on launch>'}")
    print(f"  Model:         {data['default_model']}")
    print(f"  Profile Stage: {data['onboarding_stage']} (private — never shared to Commons)")
    if profile.display_name:
        print(f"  Name / Avatar: {profile.display_name} {profile.avatar}".rstrip())
    print(f"  Auto-Learn:    {'enabled' if profile.auto_learn_from_conversations else 'paused'} ({len(profile.traits)} traits)")
    return 0


def _cmd_profile(args: argparse.Namespace, base_dir: Path | None = None) -> int:
    profile = load_profile(base_dir)
    action = args.profile_cmd or "show"

    if action == "show":
        if args.json:
            print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
            return 0
        print(f"Alex User-Owned Profile ({profile_path(base_dir)})")
        print(f"  Stage:         {profile.onboarding_stage}")
        print(f"  Display Name:  {profile.display_name or '<not set>'}")
        print(f"  Avatar:        {profile.avatar or '<not set>'}")
        print(f"  Language:      {profile.preferred_language or '<not set>'}")
        print(f"  Auto-Learn:    {'on' if profile.auto_learn_from_conversations else 'paused'}")
        print("  Commons Share: NEVER (private user profile)")
        if profile.traits:
            print("  Learned Traits:")
            for k, item in sorted(profile.traits.items()):
                print(f"    - {k}: {item['value']} (source={item['source']}, at={item['learned_at']})")
        else:
            print("  Learned Traits: none yet")
        return 0

    if action == "set":
        profile.set_identity(
            display_name=args.name,
            avatar=args.avatar,
            preferred_language=args.lang,
        )
        save_profile(profile, base_dir)
        print(f"Updated private profile (stage={profile.onboarding_stage}).")
        return 0

    if action == "learn":
        ok = profile.learn_trait(
            args.key,
            args.value,
            source=args.source,
            confirmed=args.confirm,
        )
        if not ok:
            print("Auto-learning is paused (`alex profile auto-learn on` or pass `--confirm`).", file=sys.stderr)
            return 1
        save_profile(profile, base_dir)
        print(f"Recorded private trait '{args.key}' (stage={profile.onboarding_stage}).")
        return 0

    if action == "forget":
        if profile.forget_trait(args.key):
            save_profile(profile, base_dir)
            print(f"Removed trait '{args.key}'.")
        else:
            print(f"Trait '{args.key}' not found.")
        return 0

    if action == "clear":
        n = profile.clear_all_learned()
        save_profile(profile, base_dir)
        print(f"Cleared {n} learned trait(s).")
        return 0

    if action == "auto-learn":
        profile.auto_learn_from_conversations = args.state == "on"
        save_profile(profile, base_dir)
        print(f"Conversational profile learning is now {args.state.upper()} (strictly private, never Commons).")
        return 0

    return 1


def _cmd_launch(args: argparse.Namespace, extra_args: list[str], base_dir: Path | None = None) -> int:
    cfg = load_config(base_dir)
    creds = load_credentials(base_dir)
    profile = load_profile(base_dir)

    api_key = (
        getattr(args, "api_key", None)
        or os.environ.get("ALEX_API_KEY")
        or os.environ.get("AUTOMAGIK_LLM_API_KEY")
        or creds.api_key
    )
    if not api_key and not args.dry_run:
        print("Welcome to Alex — let's sign you in with Automagik ID first (takes seconds, starts on alex-free).")
        login_ns = argparse.Namespace(
            api_key=None,
            device_url=None,
            poll_url=None,
            no_browser=False,
            manual=False,
            create=False,
            skip_profile_prompt=False,
        )
        rc = _cmd_login(login_ns, base_dir=base_dir)
        if rc != 0:
            return rc
        creds = load_credentials(base_dir)
        profile = load_profile(base_dir)
        api_key = creds.api_key

    if not api_key and args.dry_run:
        api_key = "dryrun-token-unset"

    harness = args.harness or cfg.default_harness
    if not harness:
        harness = _choose_harness_interactive(default_harness=cfg.default_harness)
        if args.save_default or not cfg.default_harness:
            cfg.default_harness = harness
            save_config(cfg, base_dir)
    elif args.save_default:
        cfg.default_harness = harness
        save_config(cfg, base_dir)

    model = args.model or cfg.default_model or DEFAULT_MODEL
    if args.save_default and args.model:
        cfg.default_model = model
        save_config(cfg, base_dir)

    plan = build_launch_plan(
        harness=harness,
        model=model,
        api_key=api_key,
        api_base=cfg.api_base,
        anthropic_base=cfg.anthropic_base,
        effort=args.effort or cfg.default_effort,
        dsh_profile=args.dsh_profile or cfg.dsh_profile,
        yolo=args.yolo,
        headless=args.headless,
        prompt=args.prompt or "",
        store=getattr(args, "store", None),
        extra_args=extra_args,
        profile=profile,
        config_base_dir=base_dir,
        write_omp_profile=not args.dry_run,
    )

    if args.dry_run:
        payload = {
            "harness": plan.harness,
            "argv": plan.argv,
            "env": plan.redacted_env(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    try:
        return exec_launch_plan(plan)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 127


def _cmd_code(args: argparse.Namespace, extra_args: list[str], base_dir: Path | None = None) -> int:
    """First-class `alex code` shortcut: omp wired to Automagik ID + https://llm.automagik.si/v1."""
    if not args.harness:
        args.harness = "omp"
    if not args.model:
        args.model = "alex"
    if not args.effort:
        args.effort = "high"
    return _cmd_launch(args, extra_args=extra_args, base_dir=base_dir)


def _cmd_cyber(args: argparse.Namespace, extra_args: list[str], base_dir: Path | None = None) -> int:
    action = getattr(args, "cyber_cmd", None) or "list"
    if action == "list":
        playbooks = list_playbooks()
        if getattr(args, "json", False):
            print(json.dumps(load_cyber_catalog(), indent=2, ensure_ascii=False))
            return 0
        print("Alex Cyber Security Playbooks (store=false, zero retention by default):\n")
        for pb in playbooks:
            print(f"  {pb.id:26s}  [{pb.recommended_model}]  {pb.title_en}")
            print(f"  {'':26s}  {pb.summary_en}")
            print(f"  {'':26s}  Run: alex cyber run {pb.id} -H omp|claude|dsh|automagik\n")
        return 0

    if action == "prompt":
        try:
            pb = get_playbook(args.playbook)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(pb.prompt)
        return 0

    if action == "snippet":
        model = "alex-cyber-red" if getattr(args, "red", False) else "alex-cyber-blue"
        print(render_api_snippet(args.lang, model=model))
        return 0

    if action == "run":
        try:
            pb = get_playbook(args.playbook)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if getattr(args, "red", False):
            model = "alex-cyber-red"
        elif getattr(args, "blue", False):
            model = "alex-cyber-blue"
        else:
            model = args.model or pb.recommended_model
        args.model = model
        args.prompt = args.prompt or pb.prompt
        args.store = False
        if not args.effort:
            args.effort = "high"
        return _cmd_launch(args, extra_args=extra_args, base_dir=base_dir)

    return 1


def _add_launch_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-H",
        "--harness",
        choices=["alex-harness", "omp", "claude", "dsh", "automagik", "codex", "agy", "gemini"],
        help="Coding harness to launch",
    )
    p.add_argument("-m", "--model", help=f"Alex model alias (default: {DEFAULT_MODEL}; e.g. alex-free, alex-fast, alex-code)")
    p.add_argument("--effort", help="Reasoning effort level (e.g. low, medium, high, xhigh)")
    p.add_argument("--dsh-profile", help="DSH profile name when launching dsh (default: dsh-tui)")
    p.add_argument("--yolo", action="store_true", help="Pass harness auto-approval flag")
    p.add_argument("--headless", action="store_true", help="Run harness non-interactively")
    p.add_argument("-p", "--prompt", help="Optional initial prompt forwarded to the harness")
    p.add_argument("--save-default", action="store_true", help="Remember chosen --harness / --model as your default")
    p.add_argument("--dry-run", action="store_true", help="Print resolved argv & redacted environment without launching")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alex",
        description="Alexandria CLI — sign in via Automagik ID, keep a private living profile, and launch Alex Code (omp), Claude Code, DSH, Automagik, or Alex Cyber on https://llm.automagik.si/v1.",
    )
    parser.add_argument("--version", action="version", version=f"alex-cli {__version__}")
    _add_launch_flags(parser)

    sub = parser.add_subparsers(dest="command")

    p_code = sub.add_parser("code", help="Launch Alex Code (interactive omp authenticated with your Automagik ID)")
    _add_launch_flags(p_code)

    p_cyber = sub.add_parser("cyber", help="Run Alex Cyber security playbooks across omp, Claude Code, DSH, and Automagik")
    p_cyber.add_argument("--json", action="store_true", help="Output canonical Alex Cyber catalog JSON")
    cyber_sub = p_cyber.add_subparsers(dest="cyber_cmd")

    p_cl = cyber_sub.add_parser("list", help="List all 6 Alex Cyber security playbooks")
    p_cl.add_argument("--json", action="store_true", help="Output canonical JSON")

    p_cp = cyber_sub.add_parser("prompt", help="Print the copyable prompt for a security playbook")
    p_cp.add_argument("playbook", help="Playbook ID (e.g. find-vulnerabilities, security-pr-review)")

    p_cs = cyber_sub.add_parser("snippet", help="Print ready-to-run API snippet (store: false)")
    p_cs.add_argument("--lang", choices=["curl", "python", "javascript", "js"], default="curl", help="Snippet language")
    p_cs.add_argument("--red", action="store_true", help="Target alex-cyber-red (authorized testing)")

    p_cr = cyber_sub.add_parser("run", help="Launch a security playbook in omp, Claude Code, DSH, or Automagik")
    p_cr.add_argument("playbook", help="Playbook ID (e.g. find-vulnerabilities, map-attack-surface)")
    p_cr.add_argument("--blue", action="store_true", help="Force alex-cyber-blue (defensive)")
    p_cr.add_argument("--red", action="store_true", help="Force alex-cyber-red (authorized offensive audit)")
    _add_launch_flags(p_cr)

    p_login = sub.add_parser("login", help="Sign in with Automagik ID (device flow, works over SSH) or save an Alex API key")
    p_login.add_argument("--api-key", help="Save an Alex API key directly (headless / CI friendly)")
    p_login.add_argument("--device-url", help="Override /oidc/cli/device initiation URL")
    p_login.add_argument("--poll-url", help="Override /oidc/cli/device/poll URL")
    p_login.add_argument("--no-browser", action="store_true", help="Print verification URL without opening a browser")
    p_login.add_argument("--manual", action="store_true", help="Skip device flow and paste an API key from https://llm.automagik.si")
    p_login.add_argument("--create", action="store_true", help="Request Automagik ID account creation prompt")
    p_login.add_argument("--skip-profile-prompt", action="store_true", help="Skip optional name/avatar prompt")

    sub.add_parser("logout", help="Remove locally saved Alex credentials")

    p_run = sub.add_parser("run", help="Launch your preferred coding harness wired to Alex")
    _add_launch_flags(p_run)

    p_h = sub.add_parser("harnesses", help="List detected coding harnesses (omp, claude, dsh, ...)")
    p_h.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    p_m = sub.add_parser("models", help="List available alex-* models")
    p_m.add_argument("--live", action="store_true", help="Query live /v1/models from https://llm.automagik.si/v1")
    p_m.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    p_w = sub.add_parser("whoami", help="Show login status, active harness, and profile summary")
    p_w.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    p_prof = sub.add_parser("profile", help="Manage your progressive, strictly private Alex profile")
    p_prof.add_argument("--json", action="store_true", help="Output JSON (for show)")
    prof_sub = p_prof.add_subparsers(dest="profile_cmd")

    p_ps = prof_sub.add_parser("show", help="Show current private profile")
    p_ps.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    p_pset = prof_sub.add_parser("set", help="Set optional Stage 1 identity (name, avatar, language)")
    p_pset.add_argument("--name", help="Display name")
    p_pset.add_argument("--avatar", help="Avatar emoji or image URL")
    p_pset.add_argument("--lang", help="Preferred language (e.g. pt-BR, en)")

    p_pl = prof_sub.add_parser("learn", help="Record a conversational profile trait (private, transparent)")
    p_pl.add_argument("--key", required=True, help="Trait key (e.g. primary_stack, timezone, tone)")
    p_pl.add_argument("--value", required=True, help="Trait value")
    p_pl.add_argument("--source", default="conversation", help="Where this detail came from")
    p_pl.add_argument("--confirm", action="store_true", help="Explicit user confirmation")

    p_pf = prof_sub.add_parser("forget", help="Delete one learned profile trait")
    p_pf.add_argument("--key", required=True, help="Trait key to remove")

    prof_sub.add_parser("clear", help="Clear all learned conversational traits")

    p_pa = prof_sub.add_parser("auto-learn", help="Enable or pause conversational profile updates")
    p_pa.add_argument("state", choices=["on", "off"], help="Turn conversational updates on or off")

    return parser


def main(argv: Sequence[str] | None = None, *, base_dir: Path | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    extra_args: list[str] = []
    if "--" in raw_argv:
        idx = raw_argv.index("--")
        extra_args = raw_argv[idx + 1 :]
        raw_argv = raw_argv[:idx]

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "code":
        return _cmd_code(args, extra_args=extra_args, base_dir=base_dir)
    if args.command == "cyber":
        return _cmd_cyber(args, extra_args=extra_args, base_dir=base_dir)
    if args.command == "login":
        return _cmd_login(args, base_dir=base_dir)
    if args.command == "logout":
        return _cmd_logout(base_dir=base_dir)
    if args.command == "harnesses":
        return _cmd_harnesses(args)
    if args.command == "models":
        return _cmd_models(args, base_dir=base_dir)
    if args.command == "whoami":
        return _cmd_whoami(args, base_dir=base_dir)
    if args.command == "profile":
        return _cmd_profile(args, base_dir=base_dir)

    # Default `alex` or `alex run` -> launch chosen harness wired to Alex!
    return _cmd_launch(args, extra_args=extra_args, base_dir=base_dir)


if __name__ == "__main__":
    raise SystemExit(main())
