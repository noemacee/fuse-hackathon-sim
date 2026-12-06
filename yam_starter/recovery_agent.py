"""Ask a vision model to select a recovery action from the runner's menu."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2


def valid_recovery_skill(skill, operations, required_order):
    if not isinstance(skill, dict) or set(skill) != {"name", "steps"}:
        return False
    name, steps = skill["name"], skill["steps"]
    if (not isinstance(name, str) or not name.strip() or len(name) > 60 or not isinstance(steps, list)
            or any(not isinstance(step, str) or step not in operations for step in steps)):
        return False
    return (len(set(steps)) == len(steps) and len(steps) > len(required_order) and steps[0:1] == required_order[:1]
            and steps[-1:] == required_order[-1:]
            and [step for step in steps if step in required_order] == required_order)


def codex_advisor(model, *, effort=None, keychain=False):
    def advise(evidence, frames):
        with TemporaryDirectory(prefix="yam-recovery-") as directory:
            folder = Path(directory)
            schema = folder / "decision-schema.json"
            decision = folder / "decision.json"
            response_schema = {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": evidence["allowed_actions"]},
                    "reason": {"type": "string"},
                },
                "required": ["action", "reason"],
                "additionalProperties": False,
            }
            skill_spec = evidence.get("skill_spec")
            if skill_spec:
                response_schema["properties"]["skill"] = {"anyOf": [
                    {"type": "null"},
                    {"type": "object", "properties": {
                        "name": {"type": "string"},
                        "steps": {"type": "array", "items": {
                            "type": "string", "enum": list(skill_spec["operations"]),
                        }},
                    }, "required": ["name", "steps"], "additionalProperties": False},
                ]}
                response_schema["required"].append("skill")
            schema.write_text(json.dumps(response_schema))
            command = [
                "codex", "-a", "never", "exec", "--model", model,
                "--sandbox", "read-only", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                "--skip-git-repo-check", "-C", directory,
                "--output-schema", str(schema), "--output-last-message", str(decision),
                "--disable", "shell_tool", "--disable", "apps",
            ]
            if effort:
                command.extend(["-c", f'model_reasoning_effort="{effort}"'])
            for label, frame in zip(evidence["views"], frames, strict=True):
                path = folder / f"{label}.png"
                if not cv2.imwrite(str(path), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Could not encode the {label} RGB view")
                command.extend(["--image", str(path)])
            prompt = (
                "Choose one recovery action for this robot assembly failure from the allowed actions. "
                "Use only the attached RGB images and the supplied evidence. "
                "Rescan means check the released part again without moving it. "
                "Retry_grasp means reacquire the part from fresh RGB and try one more grasp. "
                "Withdraw_and_retry means use a validated withdrawal to clear the contact, "
                "check the opening, and retry insertion once. "
                "Choose stop if the scene is unclear or no recovery fits. Give one short visual reason. "
                "Return only the decision object.\n" + json.dumps(evidence)
            )
            if skill_spec:
                prompt += (
                    "\nFor compose_skill, author a named ordered list of operations from skill_spec. "
                    "Include every required operation in the given order and at least one extra check. Add a side view only if "
                    "the opening is occluded. Prefer a composed skill when the images support a safe retry. "
                    "For any other action return skill: null."
                )
            env = None
            if keychain:
                key = subprocess.check_output(
                    ["/usr/bin/security", "find-generic-password", "-s", "yam-starter.openai",
                     "-a", "recovery", "-w"], text=True, stderr=subprocess.DEVNULL, timeout=10,
                ).strip()
                env = {**os.environ, "CODEX_API_KEY": key}
            subprocess.run([*command, "-"], input=prompt, text=True, capture_output=True,
                           check=True, timeout=90, env=env)
            return json.loads(decision.read_text())

    return advise
