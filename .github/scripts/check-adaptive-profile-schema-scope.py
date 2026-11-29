#!/usr/bin/env python3
"""Exit 1 for a profile-owned schema change, 0 for unchanged, 2 on error."""

import re
import subprocess
import sys

SCHEMA = "packages/database/prisma/schema.prisma"
OWNED = {"AdaptiveProfileEvidence", "AdaptiveProfileQuestionResponse"}


def projection(source: str) -> dict[str, tuple[str, ...]]:
    blocks = re.findall(
        r"(?ms)^(model|enum)\s+(\w+)\s*\{\s*\n(.*?)^\}", source
    )
    found = {name for _, name, _ in blocks}
    if not OWNED <= found:
        raise ValueError("Missing required Adaptive Profile models")
    result = {}
    for kind, name, body in blocks:
        lines = tuple(
            " ".join(line.split())
            for line in body.splitlines()
            if line.strip() and not line.lstrip().startswith("//")
        )
        if name in OWNED or name.startswith("AdaptiveProfile"):
            result[f"{kind}:{name}"] = lines
        else:
            refs = tuple(line for line in lines if "AdaptiveProfile" in line)
            if refs:
                result[f"refs:{name}"] = refs
    return result


def main() -> int:
    try:
        base = sys.argv[1]
        merge_base = subprocess.check_output(
            ["git", "merge-base", base, "HEAD"], text=True
        ).strip()
        before = subprocess.check_output(
            ["git", "show", f"{merge_base}:{SCHEMA}"], text=True
        )
        after = subprocess.check_output(
            ["git", "show", f"HEAD:{SCHEMA}"], text=True
        )
        return int(projection(before) != projection(after))
    except (IndexError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Cannot establish profile schema ownership: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
