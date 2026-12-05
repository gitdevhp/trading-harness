"""Study 2 registration (research/study2/PREREG.md, "Registration").

The registered text of PREREG.md is the file at the commit that the git tag
REG_TAG points to; the tag's date (tagger date of an annotated tag, else the
commit date) is the registration time. The registered PREREG.md states the
registered prompt set as "prompt_set_sha256 = <64 hex>".

Used by run_study2.py (refuses to send calls unless registered) and
analyze_study2.py (lists deviations). Standard library only. Python 3.10.
"""
import datetime
import hashlib
import os
import re
import subprocess

REG_TAG = "study2-prereg"
PREREG_REL = "research/study2/PREREG.md"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Files whose changes can alter what is sent or how a reply is coded. A resume
# on a commit where any of them changed needs an explicit override.
CODING_PATHS = ("ace_harness/agents.py", "ace_harness/llm_client.py",
                "research/study2/scenarios.py", "research/study2/run_study2.py")
_PROMPT_SET_RE = re.compile(r"prompt_set_sha256\s*=\s*`?([0-9a-f]{64})`?")


def git(args, repo_root=REPO_ROOT, binary=False):
    """(returncode, stdout) of a git command; (None, None) if git cannot run."""
    try:
        p = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, check=False)
    except Exception:
        return None, None
    out = p.stdout if binary else p.stdout.decode("utf-8", "replace").strip()
    return p.returncode, out


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def utc_text_to_unix(text):
    """'2031-01-02T03:04:05Z' -> unix seconds; None if it does not parse."""
    try:
        dt = datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return None
    return dt.replace(tzinfo=datetime.timezone.utc).timestamp()


def unix_to_utc_text(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def registered_prompt_set_sha256(text):
    """The prompt_set_sha256 stated in a PREREG.md text, or None."""
    m = _PROMPT_SET_RE.search(text or "")
    return m.group(1) if m else None


def registration(repo_root=REPO_ROOT, prereg_rel=PREREG_REL, tag=REG_TAG):
    """What the registration tag says. Keys: tag, found, error, commit, time_unix,
    time_utc, time_source, prereg_sha256, prompt_set_sha256, head_contains_tag."""
    out = {"tag": tag, "found": False, "error": None, "commit": None, "time_unix": None, "time_utc": None,
           "time_source": None, "prereg_sha256": None, "prompt_set_sha256": None, "head_contains_tag": None}
    rc, commit = git(["rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}"], repo_root)
    if rc is None:
        out["error"] = "git is not available"
        return out
    if rc != 0 or not commit:
        out["error"] = f"git tag {tag} not found"
        return out
    rc, blob = git(["show", f"{commit}:{prereg_rel}"], repo_root, binary=True)
    if rc != 0:
        out["error"] = f"{prereg_rel} is not in the commit tagged {tag}"
        return out
    out.update(found=True, commit=commit, prereg_sha256=sha256_bytes(blob),
               prompt_set_sha256=registered_prompt_set_sha256(blob.decode("utf-8", "replace")))
    rc, kind = git(["for-each-ref", f"refs/tags/{tag}", "--format=%(objecttype) %(taggerdate:unix)"], repo_root)
    parts = (kind or "").split()
    if rc == 0 and len(parts) == 2 and parts[0] == "tag" and parts[1].isdigit():
        out.update(time_unix=int(parts[1]), time_source="tagger date (annotated tag)")
    else:
        rc, ct = git(["log", "-1", "--format=%ct", commit], repo_root)
        if rc == 0 and ct.isdigit():
            out.update(time_unix=int(ct), time_source="commit date (lightweight tag)")
    if out["time_unix"] is not None:
        out["time_utc"] = unix_to_utc_text(out["time_unix"])
    rc, _ = git(["merge-base", "--is-ancestor", commit, "HEAD"], repo_root)
    out["head_contains_tag"] = (rc == 0) if rc in (0, 1) else None
    return out


def problems(reg, current_prereg_sha256, prompt_set_sha256):
    """Reasons the run may not start (empty list = registered and consistent)."""
    if not reg.get("found"):
        return [f"PREREG.md is not registered ({reg.get('error')}). Commit the reviewed PREREG.md, create the "
                f"annotated tag (git tag -a {reg.get('tag')} -m 'Study 2 registration' <commit>), push it "
                f"(git push origin {reg.get('tag')}) and fetch it where the job runs (git fetch --tags)"]
    out = []
    if reg.get("prereg_sha256") != current_prereg_sha256:
        out.append(f"PREREG.md differs from the registered version (tag {reg.get('tag')})")
    if reg.get("head_contains_tag") is not True:
        out.append(f"HEAD does not contain the registration commit (tag {reg.get('tag')})")
    if reg.get("prompt_set_sha256") is None:
        out.append("the registered PREREG.md states no prompt_set_sha256")
    elif reg["prompt_set_sha256"] != prompt_set_sha256:
        out.append(f"the generated prompt set ({prompt_set_sha256[:12]}) differs from the registered one "
                   f"({reg['prompt_set_sha256'][:12]})")
    return out


def coding_files_changed(old_sha, new_sha, repo_root=REPO_ROOT, paths=CODING_PATHS):
    """True if any CODING_PATHS file differs between two commits, False if none
    does, None if git cannot compare them (unknown commit, no git)."""
    if old_sha == new_sha:
        return False
    if not old_sha or not new_sha:
        return None
    rc, _ = git(["diff", "--quiet", old_sha, new_sha, "--", *paths], repo_root)
    return {0: False, 1: True}.get(rc)
