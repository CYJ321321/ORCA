"""Scan the repository for anything that could identify the authors.

    python tools/check_anonymity.py
    python tools/check_anonymity.py --extra my-github-name "Another Term"

Reports: identifying terms (names, institution, phone numbers, grant numbers),
e-mail addresses, absolute home paths, API keys, non-empty notebook outputs,
identifying file names and git commit authors. Exit code 1 if anything is found.
Run it again after every change, right before pushing.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The identifying terms are read from tools/anonymity_terms.local.txt (one per line).
# That file is listed in .gitignore and must never be committed: it contains the very
# names this script looks for.
TERMS_FILE = Path(__file__).resolve().parent / "anonymity_terms.local.txt"
PATTERNS = {
    "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "home path": re.compile(r"(/home/[\w.-]+|/Users/[\w.-]+|[A-Za-z]:\\\\?Users\\\\?[\w.-]+|/root/)"),
    "mobile number": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "API key": re.compile(r"(sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"),
    "wandb entity": re.compile(r"(wandb\.init\([^)]*entity\s*=|WANDB_ENTITY)"),
}
ALLOWED_EMAILS = {"anonymous@example.com"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".cfg", ".ini", ".toml",
            ".sh", ".bat", ".ipynb", ".csv", ".tsv", ".tex", ".bib", ".r", ".R", ".js", ".html", ""}
SKIP_DIRS = {".git", "raw", "__pycache__", ".ipynb_checkpoints", "node_modules"}
SELF = Path(__file__).resolve()
SKIP_FILES = {SELF, TERMS_FILE.resolve()}


def iter_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.resolve() not in SKIP_FILES:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help="additional terms, e.g. your GitHub user name")
    args = ap.parse_args()
    terms = list(args.extra)
    if TERMS_FILE.exists():
        terms += [t.strip() for t in TERMS_FILE.read_text(encoding="utf-8").splitlines()
                  if t.strip() and not t.startswith("#")]
    if not terms:
        raise SystemExit(f"No terms: create {TERMS_FILE.name} (one identifying term per line).")
    term_re = re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE)
    hits = []

    for p in iter_files():
        rel = p.relative_to(ROOT)
        if term_re.search(str(rel)):
            hits.append(f"file name: {rel}")
        if p.suffix not in TEXT_EXT or p.stat().st_size > 200_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if p.suffix == ".ipynb":
            try:
                nb = json.loads(text)
                n_out = sum(len(c.get("outputs", [])) for c in nb.get("cells", []))
                if n_out:
                    hits.append(f"{rel}: notebook has {n_out} cell outputs (clear them)")
            except json.JSONDecodeError:
                pass
        for ln, line in enumerate(text.splitlines(), 1):
            m = term_re.search(line)
            if m:
                hits.append(f"{rel}:{ln}: term '{m.group(0)}': {line.strip()[:100]}")
            for name, pat in PATTERNS.items():
                for mm in pat.finditer(line):
                    if name == "e-mail address" and mm.group(0).lower() in ALLOWED_EMAILS:
                        continue
                    hits.append(f"{rel}:{ln}: {name} '{mm.group(0)}'")

    if (ROOT / ".git").exists():
        try:
            authors = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%an <%ae>"],
                                     capture_output=True, text=True, check=True).stdout.split("\n")
            for a in sorted({a for a in authors if a.strip()}):
                if a != "Anonymous <anonymous@example.com>":
                    hits.append(f"git commit author: {a}  (recreate the history with an anonymous identity)")
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(TERMS_FILE)],
                             capture_output=True, text=True) if (ROOT / ".git").exists() else None
    if tracked is not None and tracked.returncode == 0:
        hits.append(f"{TERMS_FILE.name} is tracked by git: remove it with `git rm --cached` before pushing")

    if hits:
        print(f"{len(hits)} possible identifying item(s):")
        for h in hits:
            print("  -", h)
        print("\nNote: GPT-4o rationales in LIAR-CoT may mention politicians whose names match a term; "
              "such hits in data files can be ignored after checking them.")
        raise SystemExit(1)
    print("No identifying items found.")


if __name__ == "__main__":
    main()
