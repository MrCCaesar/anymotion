# Third-Party Web Vendor Assets (`web/vendor/`)

> Prebuilt binaries in `web/vendor/` are excluded from `main` via `.gitignore`. Run [`scripts/fetch_web_vendor.sh`](../scripts/fetch_web_vendor.sh) to download and verify them before building the static site.

| Component | Version | Source | License | Files |
|---|---|---|---|---|
| three.js | 0.159.0 | npm `three@0.159.0` (last UMD bundle) | MIT (`vendor/three/LICENSE`) | `vendor/three/three.min.js` |
| MuJoCo JS/WASM | 3.16.0 | npm `@mujoco/mujoco@3.16.0` (single-thread build) | Apache-2.0 (`vendor/mujoco/LICENSE`) | `vendor/mujoco/mujoco.js`, `mujoco.wasm` |
| ONNX Runtime Web | 1.20.1 | npm `onnxruntime-web@1.20.1` (WASM backend) | MIT (`vendor/ort/LICENSE`) | `vendor/ort/ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm` |

SHA-256 Checksums:

```text
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30  mujoco/LICENSE
5d5d89ddd0857a6518c628fa502d42f99d6dd67ca240182f1068cd30a45465ac  mujoco/mujoco.js
e05ac96db7f45bd46e76fed6e3469bf9204329e093344d742a18bca2cc0e230e  mujoco/mujoco.wasm
2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c  ort/LICENSE
e66568724f8848e57cc2a56e4bea3a5b86ce3ff81b2da11eac8ed7ab02b27bd4  ort/ort.wasm.min.js
745eb7c0ce6f18a6aa521971b2877babc7ffb27eecb58ab3bc6e5ef4692672e8  ort/ort-wasm-simd-threaded.mjs
207d02be4591c156b0a98f024f3d58005b5b04c92274d759fb390338c63559ea  ort/ort-wasm-simd-threaded.wasm
852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d  three/LICENSE
7b1c5d75b28d9de15042e2b5c47146697af8fdeb4558b0fb528a585  three/three.min.js
```
