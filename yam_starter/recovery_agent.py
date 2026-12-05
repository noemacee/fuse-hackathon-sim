"""Ask a vision model to select a recovery action from the runner's menu."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2


def codex_advisor(model):
    def advise(evidence, frames):
        with TemporaryDirectory(prefix="yam-recovery-") as directory:
            folder = Path(directory)
            schema = folder / "decision-schema.json"
            decision = folder / "decision.json"
            schema.write_text(json.dumps({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": evidence["allowed_actions"]},
                    "reason": {"type": "string"},
                },
                "required": ["action", "reason"],
                "additionalProperties": False,
            }))
            command = [
                "codex", "-a", "never", "exec", "--model", model,
                "--sandbox", "read-only", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                "--skip-git-repo-check", "-C", directory,
                "--output-schema", str(schema), "--output-last-message", str(decision),
            ]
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
            subprocess.run([*command, "-"], input=prompt, text=True, capture_output=True,
                           check=True, timeout=90)
            return json.loads(decision.read_text())

    return advise
