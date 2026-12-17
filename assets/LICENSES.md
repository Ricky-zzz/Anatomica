# Anatomica Third-Party Asset Licenses & Provenance

All 3D and texture assets used in Anatomica v2 follow **Option B** from [plan.md](../plan.md): **100% open-licensed assets only** (`CC-BY-4.0`, `MIT`, `CC0-1.0`, `OFL-1.1`). No academic-only or non-commercial datasets (such as `AlbedoMM`, `FFHQ-UV-Intrinsics`, or MPI `head_template.obj`) are included in the codebase or `assets/`.

Third-party binaries under `assets/third_party/` are gitignored and reproduced deterministically with:

```powershell
.venv\Scripts\python.exe scripts/fetch_third_party_assets.py
```

---

## 1. Base Parametric Head Model (`assets/flame/`)

| Asset | Local Path | Source | License | Usage |
|---|---|---|---|---|
| **FLAME 2023 Open** | `assets/flame/flame2023_Open.pkl` | [FLAME-Universe / MPI-IS](https://flame.is.tue.mpg.de/) (`https://github.com/TimoBolkart/FLAME-Universe`) | **CC-BY-4.0** | Base 5,023-vertex parametric head topology, shape/expression bases, and 5-joint LBS rig |
| **FLAME Vertex Masks** | `assets/flame/FLAME_masks.pkl` | [FLAME-Universe / MPI-IS](https://flame.is.tue.mpg.de/) | See `assets/flame/flamemask_readme` (public FLAME resource) | Semantic facial region vertex indices (face, lips, eyeballs, eyelids, nose, forehead, scalp, neck) |

**Required Citation (CC-BY-4.0):**
> T. Li, T. Bolkart, M. J. Black, H. Li, and J. Romero, *"Learning a model of facial shape and expression from 4D scans,"* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.

---

## 2. Anatomical Ocular & Oral Sub-Meshes (`assets/third_party/ict_facekit/`)

- **Upstream Repository:** `USC-ICT/ICT-FaceKit` (University of Southern California — Institute for Creative Technologies)
- **License:** **MIT License** (local copy: `assets/third_party/ict_facekit/LICENSE`)
- **Derived Runtime Attachments (`assets/flame/attachments/`, built by `scripts/fit_attachments.py`):** `eyelashes.npz`, `eye_occlusion.npz`, `lacrimal_meniscus.npz`, `teeth.npz`, `gums_tongue.npz` (fitted onto FLAME canonical space).

| File | Source URL | Size (bytes) | SHA-256 |
|---|---|---|---|
| `LICENSE` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/LICENSE` | 1,096 | `b20a78d8fc51657e14f3e00c8abb538d786ad00aa63210328c22565e583167e1` |
| `generic_neutral_mesh.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/generic_neutral_mesh.obj` | 2,555,599 | `eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9` |
| `ICTFaceModelMaterial.mtl` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/ICTFaceModelMaterial.mtl` | 1,391 | `9c2c6daf384a2d1f5536d330339a897a312f57d89587b9be31bec7fe7b37c297` |
| `vertex_indices.json` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/vertex_indices.json` | 164,052 | `4f9b35306299980dd46bee4a6b79bb95dfae1953693b74b35a64f7febfd081a5` |

---

## 3. Cloth / Clinical Shirt PBR Maps (`assets/third_party/polyhaven/cotton_jersey/`)

- **Upstream Source:** [Poly Haven — Cotton Jersey](https://polyhaven.com/a/cotton_jersey)
- **License:** **CC0 1.0 Universal (Public Domain)**
- **Planned Usage (Step 3):** Seamless fabric diffuse, normal, roughness, and ambient occlusion maps for the clinical t-shirt bust.

| File | Source URL | Size (bytes) | SHA-256 |
|---|---|---|---|
| `cotton_jersey_diff_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_diff_2k.png` | 22,809,359 | `56318041eea71a67fc45900885006c7f60555343d1786959e149f1bee6ec0ef3` |
| `cotton_jersey_nor_gl_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_nor_gl_2k.png` | 22,097,465 | `fea9a168b27ce3532b02c327ad7b61efa35a1e0f6abbd8c5ab7734ef3c24f053` |
| `cotton_jersey_rough_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_rough_2k.png` | 8,082,759 | `cdb70e71b0b0eab3792d98a862cf38ae5f5ac272bc102ceab0c29fd877195b91` |
| `cotton_jersey_ao_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_ao_2k.png` | 7,791,216 | `748861e3c76f6d2ef605f1a503ee95e316568ca21fd9e874d9155c9a1b95fc45` |

---

## 4. Hair, Eyebrows, Skin Detail & Shirt Assets (`assets/third_party/makehuman_cc0/`)

- **Upstream Source:** [MakeHuman Community Asset Packs](https://static.makehumancommunity.org/assets/assetpacks.html)
- **License:** **CC0 1.0 Universal (Public Domain)**
- **Usage Note:** Only CC0 asset packs from the MakeHuman Community asset library are downloaded (not AGPL MakeHuman application source code).

| Pack ID | Source Archive URL | Archive Size (bytes) | Archive SHA-256 | Extracted Scope & Local Path |
|---|---|---|---|---|
| `makehuman_system_assets_cc0` | `https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip` | 280,737,770 | `b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107` | Filtered to `hair/`, `eyebrows/`, `eyelashes/`, `skins/` (199 files) → `assets/third_party/makehuman_cc0/system/` |
| `eyebrows01_cc0` | `https://files.makehumancommunity.org/asset_packs/eyebrows01/eyebrows01_cc0.zip` | 11,477,790 | `5425891dce613bef85c7117f7843cd49d57d1fb28127e76d77d2a2eaccb4fe78` | Full pack (57 files) → `assets/third_party/makehuman_cc0/eyebrows01/` |
| `shirts01_cc0` | `https://files.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip` | 24,479,483 | `a5a723b0e84a109bb190fcfeac7f1de4138d875da3e30fe5b3340eac9f38bcd3` | Full pack (59 files) → `assets/third_party/makehuman_cc0/shirts01/` |

---

## 5. Vendored Web Assets (`src/web/vendor/`)

| Asset | Local Path | License | Notes |
|---|---|---|---|
| **Three.js r169** | `src/web/vendor/three/` | **MIT License** | `three.module.js`, `OrbitControls.js`, `GLTFLoader.js`, `BufferGeometryUtils.js` |
| **Three.js r169 `RoomEnvironment.js`** | `src/web/vendor/three/environments/RoomEnvironment.js` | **MIT License** | Source: `https://raw.githubusercontent.com/mrdoob/three.js/r169/examples/jsm/environments/RoomEnvironment.js` (3,606 bytes, SHA-256 `85869bdd22f7cf0b22e68dcefe6cb710480af0f5c901a76f7a7764fd07fc8014`) |
| **Geist Pixel Square** | `src/web/vendor/fonts/GeistPixel-Square.woff2` | **SIL Open Font License 1.1** | Vercel Geist Pixel UI display font |
