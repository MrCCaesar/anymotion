#!/usr/bin/env bash
# Download third-party browser libraries into web/vendor/ and verify SHA-256 checksums.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/web/vendor"}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT/three" "$OUT/mujoco" "$OUT/ort"

fetch_tgz() {
  local url=$1 dst=$2; shift 2
  curl -fsSL "$url" -o "$TMP/pkg.tgz"
  tar -xzf "$TMP/pkg.tgz" -C "$TMP" "$@"
  for f in "$@"; do cp "$TMP/$f" "$dst/$(basename "$f")"; done
  rm -rf "$TMP/package" "$TMP/pkg.tgz"
}

fetch_tgz "https://registry.npmjs.org/three/-/three-0.159.0.tgz" "$OUT/three" package/LICENSE package/build/three.min.js
fetch_tgz "https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-3.16.0.tgz" "$OUT/mujoco" package/mujoco.js package/mujoco.wasm
curl -fsSL "https://raw.githubusercontent.com/google-deepmind/mujoco/3.16.0/LICENSE" -o "$OUT/mujoco/LICENSE"
fetch_tgz "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.20.1.tgz" "$OUT/ort" \
  package/dist/ort.wasm.min.js package/dist/ort-wasm-simd-threaded.mjs package/dist/ort-wasm-simd-threaded.wasm

cat > "$OUT/ort/LICENSE" <<'EOF'
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

(cd "$OUT" && sha256sum -c - <<'EOF'
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30  mujoco/LICENSE
5d5d89ddd0857a6518c628fa502d42f99d6dd67ca240182f1068cd30a45465ac  mujoco/mujoco.js
e05ac96db7f45bd46e76fed6e3469bf9204329e093344d742a18bca2cc0e230e  mujoco/mujoco.wasm
2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c  ort/LICENSE
e66568724f8848e57cc2a56e4bea3a5b86ce3ff81b2da11eac8ed7ab02b27bd4  ort/ort.wasm.min.js
745eb7c0ce6f18a6aa521971b2877babc7ffb27eecb58ab3bc6e5ef4692672e8  ort/ort-wasm-simd-threaded.mjs
207d02be4591c156b0a98f024f3d58005b5b04c92274d759fb390338c63559ea  ort/ort-wasm-simd-threaded.wasm
852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d  three/LICENSE
7b1c5d75b28d9de15042e2b374f83566d8c7146697af8fdeb4558b0fb528a585  three/three.min.js
EOF
)
echo "web/vendor ready at $OUT"
