"""Creates SillyTavern connection presets for the local llama.cpp router.

The router is addressed by one URL, and the model is selected by the "model"
field of the request. SillyTavern does not send that field for the custom
source, so the model id goes into "custom_include_body" of the preset: the
preset then decides which model the router loads.

Usage:
    python make_preset.py --model gemma3-4b-antislop --name "Локальная - Gemma 3 4B Antislop" --ctx 16384
    python make_preset.py --model gemma3-4b-antislop --name "Локальная - Gemma 3 4B Antislop" --ctx 16384 --profile
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
USER_DIR = REPO_ROOT / "data" / "sillytavern" / "data" / "default-user"
PRESETS_DIR = USER_DIR / "OpenAI Settings"
SETTINGS_FILE = USER_DIR / "settings.json"
TEMPLATE = PRESETS_DIR / "Локальная - Gemma 3 12B Antislop.json"
ROUTER_URL = "http://127.0.0.1:8080/v1"


def write_preset(model: str, name: str, ctx: int) -> Path:
    preset = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    preset["custom_model"] = model
    preset["custom_url"] = ROUTER_URL
    preset["custom_include_body"] = json.dumps(
        {"chat_template_kwargs": {"enable_thinking": False}, "model": model}
    )
    preset["openai_max_context"] = ctx
    path = PRESETS_DIR / f"{name}.json"
    path.write_text(json.dumps(preset, ensure_ascii=False, indent=4), encoding="utf-8")
    return path


def write_profile(model: str, name: str) -> None:
    """Adds a connection profile so the endpoint can be switched in the UI."""

    settings = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    manager = settings.setdefault("extension_settings", {}).setdefault("connectionManager", {})
    profiles = manager.setdefault("profiles", [])
    profile_id = f"profile-local-{model}"
    for profile in profiles:
        if profile.get("id") == profile_id:
            profile.update({"name": name, "model": model, "preset": name})
            break
    else:
        profiles.append(
            {
                "id": profile_id,
                "mode": "cc",
                "name": name,
                "api": "custom",
                "api-url": ROUTER_URL,
                "model": model,
                "preset": name,
                "exclude": [],
            }
        )
    SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=4), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--profile", action="store_true", help="also add a connection profile")
    args = parser.parse_args()

    path = write_preset(args.model, args.name, args.ctx)
    print(f"preset: {path}")
    if args.profile:
        write_profile(args.model, args.name)
        print(f"profile: {args.name}")


if __name__ == "__main__":
    main()
