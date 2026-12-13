#!/usr/bin/env bash
set -euo pipefail

# Download released Stage-1 and Stage-2 weights from GitHub Releases and verify SHA-256.
# Usage:
#   REPO="PhenoixYANG/ICC-TLS-Cascade" TAG="v1.0.0" bash scripts/download_weights.sh [weights_dir]

REPO="${REPO:-PhenoixYANG/ICC-TLS-Cascade}"
TAG="${TAG:-v1.0.0}"
OUT_DIR="${1:-weights}"

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
mkdir -p "${OUT_DIR}"

echo "[1/3] Downloading Stage-1 and Stage-2 release assets from ${BASE_URL} ..."
curl -fL "${BASE_URL}/stage1_mpp1_best_model.pth" -o "${OUT_DIR}/stage1_mpp1_best_model.pth"
curl -fL "${BASE_URL}/stage2_mpp05_4fold_deploy.tar.gz" -o "${OUT_DIR}/stage2_mpp05_4fold_deploy.tar.gz"
curl -fL "${BASE_URL}/SHA256SUMS.txt" -o "${OUT_DIR}/SHA256SUMS.txt"

echo "[2/3] Verifying SHA-256 checksums ..."
(cd "${OUT_DIR}" && sha256sum -c SHA256SUMS.txt)

echo "[3/3] Extracting Stage-2 4-fold deployment bundle ..."
tar -xzf "${OUT_DIR}/stage2_mpp05_4fold_deploy.tar.gz" -C "${OUT_DIR}"
rm -f "${OUT_DIR}/stage2_mpp05_4fold_deploy.tar.gz"

echo "[OK] Weights ready in ${OUT_DIR}:"
ls -lh "${OUT_DIR}/stage1_mpp1_best_model.pth" "${OUT_DIR}/stage2_deploy/"
