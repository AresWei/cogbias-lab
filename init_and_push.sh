#!/usr/bin/env bash
# One-shot: initialize git and push to GitHub.
# Usage: ./init_and_push.sh <github-username> <repo-name>

set -e

GH_USER="${1:-YOUR_USERNAME}"
REPO="${2:-cogbias-lab}"

echo "==> Initializing git repository"
git init -b main

echo "==> First commit"
git add .
git commit -m "Initial commit: CogBias-Lab framework

- 5 experiment templates (anchoring, conformity, framing, availability, cross-bias)
- Multi-agent infrastructure with token accountant
- 19 passing tests, 82% coverage
- CI workflow + research design docs"

echo "==> Setting remote"
git remote add origin "https://github.com/${GH_USER}/${REPO}.git"

echo ""
echo "Done! Now create the empty repo on GitHub:"
echo "  https://github.com/new"
echo ""
echo "Then run:"
echo "  git push -u origin main"
