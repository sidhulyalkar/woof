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


def self_test() -> None:
    original = """model AdaptiveProfileEvidence {
  id String @id
}
model AdaptiveProfileQuestionResponse {
  id String @id
}
model User {
  evidence AdaptiveProfileEvidence[]
}
model MediaAsset {
  id String @id
}
"""
    expected = projection(original)
    assert expected == projection(original.replace(
        "model MediaAsset {", "model MediaAsset {\n  requestId String?"
    ))
    assert expected != projection(original.replace(
        "model AdaptiveProfileEvidence {", "model AdaptiveProfileEvidence {\n  confidence Float"
    ))
    assert expected != projection(original.replace(
        "evidence AdaptiveProfileEvidence[]", "evidence AdaptiveProfileEvidence?"
    ))
    try:
        projection(original.replace("model AdaptiveProfileEvidence {", "model Other {"))
    except ValueError:
        pass
    else:
        raise AssertionError("Missing owned model must fail closed")


def main() -> int:
    try:
        self_test()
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
    except (AssertionError, IndexError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Cannot establish profile schema ownership: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
