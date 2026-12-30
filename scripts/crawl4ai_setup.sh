#!/usr/bin/env bash
# Download Playwright Chromium for Crawl4AI
# This can take 5-10 minutes on first run
set -euo pipefail
echo "Installing Playwright Chromium for Crawl4AI..."
uv run crawl4ai-setup
echo "Done."
