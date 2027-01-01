# Anatomica Third-Party Asset Licenses & Provenance

All 3D and texture assets used in Anatomica (Plan 1 / v2, Plan 2 / v3, and Plan 3 / v4) follow **Option B**: **100% open-licensed assets only** (`MIT`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`). No academic-only or non-commercial datasets (such as `AlbedoMM`, `FFHQ-UV-Intrinsics`, or MPI `head_template.obj`) are included in the codebase or `assets/`.

Third-party binaries under `assets/third_party/` are gitignored and reproduced deterministically with SHA-256 verification via:

```powershell
.venv\Scripts\python.exe scripts/fetch_third_party_assets.py
```

---

## 1. Base Studio 3D Head & FACS Morphable Model — Plan 2 / v3 (`assets/third_party/ict_facekit/`)

- **Upstream Repository:** [`USC-ICT/ICT-FaceKit`](https://github.com/USC-ICT/ICT-FaceKit) (University of Southern California — Institute for Creative Technologies)
- **License:** **MIT License** (local copies: `assets/third_party/ict_facekit/LICENSE`, `assets/third_party/ict_facekit/CREDITS.md`)
- **Compiled Runtime Pack:** `assets/ict/ict_model.npz` (built deterministically by `scripts/build_ict_model.py` from the 162 verified upstream files below: `26,719`-vertex neutral topology across 12 native materials, 53 FACS + 4 auxiliary blendshapes, and 100 Light-Stage identity shapes).
- **Legacy Plan 1 / v2 Derived Attachments (`assets/flame/attachments/`, built by `scripts/fit_attachments.py`):** `eyelashes.npz`, `eye_occlusion.npz`, `lacrimal_meniscus.npz`, `teeth.npz`, `gums_tongue.npz`.

### 1.1 Core Neutral Mesh, Material & Configuration (5 files)

| File | Source URL | Size (bytes) | SHA-256 |
|---|---|---|---|
| `LICENSE` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/LICENSE` | 1,096 | `b20a78d8fc51657e14f3e00c8abb538d786ad00aa63210328c22565e583167e1` |
| `CREDITS.md` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/CREDITS.md` | 209 | `6bd11505a39bea2636d4582dd7bbd4d616f6c6d6be5e75a1268bfe2240fc1c90` |
| `generic_neutral_mesh.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/generic_neutral_mesh.obj` | 2,555,599 | `eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9` |
| `ICTFaceModelMaterial.mtl` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/ICTFaceModelMaterial.mtl` | 1,391 | `9c2c6daf384a2d1f5536d330339a897a312f57d89587b9be31bec7fe7b37c297` |
| `vertex_indices.json` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/vertex_indices.json` | 164,052 | `4f9b35306299980dd46bee4a6b79bb95dfae1953693b74b35a64f7febfd081a5` |

### 1.2 Native FACS / ARKit & Auxiliary Ocular Expression Blendshapes (57 files: 53 FACS + 4 extra)

<details>
<summary>Expand all 57 expression `.obj` SHA-256 checksums (`browDown_L.obj` – `noseSneer_R.obj`, `PupilDilate_L/R.obj`, `cheekRaiser_L/R.obj`)</summary>

| File | Source URL | Size (bytes) | SHA-256 |
|---|---|---|---|
| `browDown_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/browDown_L.obj` | 2,557,185 | `d1dcd14fc085a9e258dec62a4bfe4a31d592cce5d8918a3892c20f480653f4c1` |
| `browDown_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/browDown_R.obj` | 2,557,221 | `66a2c72ab64999af168795f27182d011f52b90958c402d719d3ec8ff7d1c8939` |
| `browInnerUp_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/browInnerUp_L.obj` | 2,557,407 | `81fb1625794ea36fb13303234ce06cef798acfdbc489077e22ae195a705bc92e` |
| `browInnerUp_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/browInnerUp_R.obj` | 2,557,536 | `5e66b46cdad89fd1237273db2b885511688cf37636cedfdde432a4844c9109e7` |
| `browOuterUp_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/browOuterUp_L.obj` | 2,557,263 | `022d5342687e51351f4cad6dd1abd42c3bb1b752d0b235bdc7fc588ab0d79c90` |
| `browOuterUp_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/browOuterUp_R.obj` | 2,557,349 | `1e4722060538b274ed49ed872525d770b5bfd9262b7bce1b6310f49356f5b531` |
| `cheekPuff_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/cheekPuff_L.obj` | 2,557,393 | `f53fd2bdeb8e26d0db8a684ab9c095c6bb113b74575dec329facae2799ff18c6` |
| `cheekPuff_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/cheekPuff_R.obj` | 2,557,558 | `cd5b5d0f3a653a1fa31abeb65daf8fd6ffdf83a4d1bf22333a469b13b96fa801` |
| `cheekSquint_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/cheekSquint_L.obj` | 2,557,264 | `572fe87f2e0cdd0a7ff868b9173d0ff08ee2bc73bf94c17b603f6e5d5b8fbe26` |
| `cheekSquint_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/cheekSquint_R.obj` | 2,557,282 | `a9afa0aac432159e89eb54dbbb3139864b8cc1c4208c3c0e9c420d0d8050b99a` |
| `eyeBlink_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeBlink_L.obj` | 2,558,269 | `f5ed1c3072a400083b7d4f7f5cb3d73882b7ebb95c3232f957394db8cf7fe19e` |
| `eyeBlink_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeBlink_R.obj` | 2,558,238 | `d281ad0af03e89a70abf1214d52c295b3a279c9b35f6795938c4487f467ca003` |
| `eyeLookDown_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookDown_L.obj` | 2,556,857 | `e7da4fa6509af5da25fab1a34255889a68f06b90fd37f65c6c05e5bdbbe2f755` |
| `eyeLookDown_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookDown_R.obj` | 2,557,046 | `ac466de6decf619701f3ee7f80fa7371020d325084b41ad7f4b2840e232abf83` |
| `eyeLookIn_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookIn_L.obj` | 2,556,734 | `1e037332bc059a95d05fcb24728ae297a2d4d268ff0cf623d3647d2a4f86bd31` |
| `eyeLookIn_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookIn_R.obj` | 2,556,912 | `3d64db0e51ad28e76eff56217da401c5ee563b5e76a207cb192046465bbab14a` |
| `eyeLookOut_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookOut_L.obj` | 2,556,671 | `235739695136c40b7a2c3239a100ff75b7bfc271ae195aeb55330848c999c9c8` |
| `eyeLookOut_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookOut_R.obj` | 2,556,899 | `ac10dfa83ccaca7fd76fe96d74f8cbc80582e2ef914d1092827b54f88125650e` |
| `eyeLookUp_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookUp_L.obj` | 2,556,663 | `72ed342df43489a76e9d468df3ca7f48328f41c924af0c03d88fde9905d82848` |
| `eyeLookUp_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeLookUp_R.obj` | 2,556,887 | `d8ade1cab9f7f0c4ef6ec007f33e9c9df90a58c666b9aac5a784192cd389e899` |
| `eyeSquint_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeSquint_L.obj` | 2,557,184 | `ecb8244f083cf55fa9f0277427b8213315176a624d9ac3a09b533c7fbc68917e` |
| `eyeSquint_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeSquint_R.obj` | 2,557,220 | `0dffbbc651b9cdbc346ead32ba102051200c72ed8a93e7b33f07149e18390b8a` |
| `eyeWide_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeWide_L.obj` | 2,556,638 | `015a995b0f09783683f5575af7e4c939cd758d194d7ca2e8ffacb9ddbabf0078` |
| `eyeWide_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/eyeWide_R.obj` | 2,556,824 | `4b8207f6013a751ae35affba62cc70bd6b53e046bbe48e8fd5a150450a7789ed` |
| `jawForward.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/jawForward.obj` | 2,558,382 | `a0126b2926b69540f478e4c48f05e370868050e6c33718e53c2f17e190a3b239` |
| `jawLeft.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/jawLeft.obj` | 2,557,576 | `5af90cd941660fb0116948866414e4321035de754b7ebec787f8144445d2d9e9` |
| `jawOpen.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/jawOpen.obj` | 2,558,596 | `8d84355e10f48b05550980cee385bcd426f4797090da76a20de0535bb2f99f4a` |
| `jawRight.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/jawRight.obj` | 2,558,778 | `d719335ad69a8f18797501d4728910c7a467aecbbae260923192b1bf242eec97` |
| `mouthClose.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthClose.obj` | 2,558,396 | `4a44b94c269407cf1171483d87d99d2cbdea9c66242aabf2ad0f57cb785aa193` |
| `mouthDimple_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthDimple_L.obj` | 2,557,203 | `189f6e01adbf1e13147fe4d505d1f3006e5ce4590ae150064b810274093d29b0` |
| `mouthDimple_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthDimple_R.obj` | 2,557,190 | `4cf674b98d6d34a16fab462fbd9ecb2cb5e39ccaf3f50459b9ac7d59fbd6a215` |
| `mouthFrown_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthFrown_L.obj` | 2,557,212 | `1bfd720ad024e5805ac8472df170c2c96c09e817e02b66f916057d6e2d31ee9b` |
| `mouthFrown_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthFrown_R.obj` | 2,557,343 | `ae3da92fa1dc70010c6bec810338d740287c71b8730694c97876cab5af241f74` |
| `mouthFunnel.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthFunnel.obj` | 2,558,785 | `d4f1dba04c1af5fc37452c88cc54a72f1133296c26d9abe0f8adb74dc5c2577f` |
| `mouthLeft.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthLeft.obj` | 2,557,806 | `01fb69aa8ac07c5762719c9bb2eec5372652c9f1e73509a63d01e7e60e28b885` |
| `mouthLowerDown_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthLowerDown_L.obj` | 2,557,198 | `8847660d51e2a72f2bce6ce9add7d58abab1cef967420db83056891291c0b2de` |
| `mouthLowerDown_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthLowerDown_R.obj` | 2,557,217 | `b5143ed50d41c91d80ddc8b565f6274eaf514509ec6f895797db34ca92a85b68` |
| `mouthPress_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthPress_L.obj` | 2,557,371 | `de2bdaf2fa7199294ff7a281cd8f6647bf5ca9a6f84588bd7f7779fff4c61396` |
| `mouthPress_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthPress_R.obj` | 2,557,400 | `ca8d9973b3231e51b8b76d3e7af7f7f3432959b7c37148fc25e7c643252847b6` |
| `mouthPucker.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthPucker.obj` | 2,558,649 | `9929c31025667683809f70df7dce612f72e3acfc7f9e8acb939f6636509dbc5c` |
| `mouthRight.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthRight.obj` | 2,559,046 | `e3faaf5ed51715e77122d76e8187d5ba83ea9f54e15e29c52e64f26c52e66bda` |
| `mouthRollLower.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthRollLower.obj` | 2,558,326 | `1f577e1129eef4f9e9dc26aa739c6d0f15b27253dee89af3428db6816666e910` |
| `mouthRollUpper.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthRollUpper.obj` | 2,558,554 | `a69ec7407adfd6a5f4c818179bb4604d9e506c07671976f75ac33ef8f54a1bb0` |
| `mouthShrugLower.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthShrugLower.obj` | 2,558,293 | `1eedd7831b0408bdcbc9aefe23b11803c54f81da5fc9be1fe81fc7a5117c0b88` |
| `mouthShrugUpper.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthShrugUpper.obj` | 2,645,083 | `2bd3e3f1568366f2fd84717f0f63aee9f56eed4c303fc4f234aadd81d430032c` |
| `mouthSmile_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthSmile_L.obj` | 2,556,954 | `91794e73cef330f1c7d1f4541723544708536b39d5dd6ed35fd8f83f676b7af4` |
| `mouthSmile_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthSmile_R.obj` | 2,556,994 | `3fb3de3da9f8358edbb933a65ce6e44c25a2501f30dcb240daea725b68adac84` |
| `mouthStretch_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthStretch_L.obj` | 2,644,789 | `9187105730bad43023c63e2a91c979091b9289dd8fc1b587885412b8f7a3d2b7` |
| `mouthStretch_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthStretch_R.obj` | 2,556,437 | `d985452085a19d6b3da397ca2cd2f938d8e08761d2e684e87640f3639bdf5f6d` |
| `mouthUpperUp_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthUpperUp_L.obj` | 2,645,019 | `d49483aca6cbbb7a559edf4865aec62970560ddf3a0d34e5b208488bff59f722` |
| `mouthUpperUp_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/mouthUpperUp_R.obj` | 2,556,207 | `299e3da0f36ca80c0c74e51900b67bfe6bb5b0101aaf46ce30075064c26a7f02` |
| `noseSneer_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/noseSneer_L.obj` | 2,557,159 | `47c5d66ddc1ba146480f0e43b1084f439e0e7d2af31bcec3e6a3bffc420ffa4d` |
| `noseSneer_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/noseSneer_R.obj` | 2,557,058 | `c384c41331124b9cd4b99c1bbe8aef56318cae2b8db6ff0f573a7347ebbe8caa` |
| `PupilDilate_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/PupilDilate_L.obj` | 2,642,802 | `ab28968a231bb184b73e4103b6026f22bf2a2201d242b601326d121ee25d285c` |
| `PupilDilate_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/PupilDilate_R.obj` | 2,553,162 | `72a3ad704e509c22a004d279e0a1460e8abafcff0afe1eee5ef794302e42087c` |
| `cheekRaiser_L.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/cheekRaiser_L.obj` | 2,557,063 | `56596066c17425a0446f9ba5566cb574de306792dac8fb8bbe3d6420197e76c5` |
| `cheekRaiser_R.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/cheekRaiser_R.obj` | 2,557,174 | `475ba0a741e74e8343b3b912b90ee6d0fc657196a5b7aeb1c0b6620ddf3781be` |
</details>

### 1.3 Light-Stage Scanned Human Identity Shapes (100 files: `identity000.obj` – `identity099.obj`)

<details>
<summary>Expand all 100 identity `.obj` SHA-256 checksums (`identity000.obj` – `identity099.obj`)</summary>

| File | Source URL | Size (bytes) | SHA-256 |
|---|---|---|---|
| `identity000.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity000.obj` | 2,559,425 | `918160cf82d541336b4c367cf93199c9827832bde02511b8fbdf9019d6f1a773` |
| `identity001.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity001.obj` | 2,558,978 | `325115059deb6691cb2d55da07ae38bb08ce36e4ea146982f294a17513155b3b` |
| `identity002.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity002.obj` | 2,559,778 | `e140e8305cd5232def3b94331d08450a13f312e525130fca8eeaa653231decc3` |
| `identity003.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity003.obj` | 2,559,601 | `be3481a6bed8953a6d9dd7f811a04bc6d2ab94d1bd76ecfaa6d4cae87a450f9d` |
| `identity004.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity004.obj` | 2,559,142 | `a2f411cc763e881cff250eb23c04fe8375b63a05a7dfa0492422e3b943e8a01d` |
| `identity005.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity005.obj` | 2,559,787 | `274178eb33e33c555e6024535a51a62ee50050abd4f7014bbc7a4dc90a638c65` |
| `identity006.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity006.obj` | 2,559,268 | `c9ae0426ab88b49065c852148f7bcff8cb09253fbee068b78955bd76c19a3e0f` |
| `identity007.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity007.obj` | 2,559,156 | `ba38037151277b94e2b6b9b9800275d92d2c0aa8d61057b0718c9d7b90fffc44` |
| `identity008.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity008.obj` | 2,559,269 | `b03543b783a15c1d28c5a384cd93657eda915227756780f682bc7370cd94ce1d` |
| `identity009.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity009.obj` | 2,558,646 | `0cbb5ca5db9c61fa91df8d1c04b9b383b40d797032ca3f5a28a234d495e31b54` |
| `identity010.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity010.obj` | 2,559,280 | `7bd1c31b76428cfb4bf29a2ac38bc2711d8c254aec25bba7ebd7a9b7dc81ebc7` |
| `identity011.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity011.obj` | 2,559,530 | `68684bafa7e460ce7dd69c618a260143e6ecfa1254d0d49ec40202092a4b05f3` |
| `identity012.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity012.obj` | 2,559,442 | `b899f17f8727b903b36f9a879ec95427c4df93d415956a211745bf44ed2be2dd` |
| `identity013.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity013.obj` | 2,559,747 | `57a17eb9945a21c0a869dca4401964742c8d47e512d680fef94447aff826abc3` |
| `identity014.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity014.obj` | 2,559,520 | `8a1a490f6e695c9116b820a95137823282415fb20bb0362725bedf0a1c2d8bd3` |
| `identity015.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity015.obj` | 2,559,388 | `9f3da084848efabf5b898f72d3006db7442497a560185483358a8d4aefb8ac2d` |
| `identity016.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity016.obj` | 2,559,604 | `184d17ffd35e7796777bf6008e0f904810e3781b46b37f37f9a550f1969c2525` |
| `identity017.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity017.obj` | 2,559,398 | `5b55b7a104f561d5df44a9d0249f21bcf80890dd59666d777c2db9eccd128759` |
| `identity018.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity018.obj` | 2,559,320 | `8ae8dd9cb5c7173f49643974420261f10f0437a7636531a50c2ae9a2badaf9a3` |
| `identity019.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity019.obj` | 2,559,500 | `a22d531cddb3a0aaed12e6feddf45993f73545253d35642300dc4eca6438117a` |
| `identity020.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity020.obj` | 2,558,496 | `3cabf614779ef2e625dfd4323a8db70a174e80e20aa083cd4cd3310503a66f1d` |
| `identity021.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity021.obj` | 2,559,513 | `9ab18156977d76b6651868c68ddf5e3da529678606c9cc451cefe1bbc29cd4e5` |
| `identity022.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity022.obj` | 2,559,136 | `6d6d1fb2c7af1d8bf14b65c2f60aa3312b3c6ad5c5315218559f3f9dd16f4f73` |
| `identity023.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity023.obj` | 2,559,425 | `8b0e809b2b07c36eefaf5a4e6be9efed0ac0e3a8d1cc84130f112e12b188b457` |
| `identity024.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity024.obj` | 2,559,557 | `23f6b0c1ffa4395aae606a199aa29be6b10800e46fd05c804b5a79fd87f718ff` |
| `identity025.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity025.obj` | 2,558,955 | `93089be89ad88e7fe701dad51b07ecfa7eddfa81afaf13e27976bf97cc43a000` |
| `identity026.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity026.obj` | 2,559,520 | `66c02f3e68e7e298b5e0938003df67a804bf0b153342acaa9ec19e63a7043896` |
| `identity027.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity027.obj` | 2,559,452 | `d652ae8402706cd0eafa78b3745dea8435c496ca8585fe7300718e992b8fe690` |
| `identity028.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity028.obj` | 2,558,839 | `9857adc057878d3d6f54a058e373a4ce471f77ccd49497008e2700c9d89e3d98` |
| `identity029.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity029.obj` | 2,559,532 | `cf5c15dcf37e3d8973be8c86696894d1a8f902ba80cca28d3fda5cff87a70f09` |
| `identity030.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity030.obj` | 2,559,442 | `ed70813c94cbbbf57b417016c760f2da44406da63d2b4bbbf8eb55711478c75c` |
| `identity031.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity031.obj` | 2,559,664 | `c45f199b1e6dca582513863acb625ed1e2b61b5646098cc29d042db071e57ef2` |
| `identity032.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity032.obj` | 2,559,436 | `b15d9d537ac8bf0408f321dc16fdd825fb1f52eb771e0d5201f75c02c94301c6` |
| `identity033.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity033.obj` | 2,558,789 | `3dec9b7de7830d43eb7e7239469c07b0d02a7a61614565ae880182411a3931fb` |
| `identity034.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity034.obj` | 2,559,442 | `bdef7f09c2bd200e026eeaceec519683033d6967ec831e0f32a1d1fcadd47ae1` |
| `identity035.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity035.obj` | 2,559,549 | `f3ada8ae8bc42a604835d3752d6ac7d30d71652ea459560f9b8e528ae1e611df` |
| `identity036.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity036.obj` | 2,559,401 | `e18ae8cfc06d376584f9b12fc2dd6535f3784c37128b66ae49ec0bdc53babfa6` |
| `identity037.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity037.obj` | 2,558,790 | `e2a78ab5ea24dc03a2369e86086afca681373e7a33e84490a63749f54aae8f5f` |
| `identity038.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity038.obj` | 2,559,709 | `37080e0e0aef74921514d4fe6e4d9054fd49b317ab328bfed9ecf4452c8d39ab` |
| `identity039.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity039.obj` | 2,559,527 | `bc1e7dc17ea65e0acd7cec7a54c4fb16fbd1a15982c5eda853d4a409850da3b5` |
| `identity040.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity040.obj` | 2,559,255 | `904a520b80658b1a58605109d2a1a0ec765e326afa63a6b57ccdb7b37178fdeb` |
| `identity041.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity041.obj` | 2,559,423 | `b38ac35811e8ce84b517bbcc6769754004adae0207f25067c111f290a5f3283e` |
| `identity042.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity042.obj` | 2,559,565 | `19f9dcb5fdc1a29da1f61a86c00b2e5d29b6649d13bfe88ec9d737424b464cda` |
| `identity043.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity043.obj` | 2,558,955 | `65fbc36dfb2a3ebe9a77d2f895d0342e8537a9d8c61d202c3feef27d442c995c` |
| `identity044.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity044.obj` | 2,559,590 | `d1f69e1a428a9d68a536e53b65fc62db14f70feaadf2dd1374949a2e728aa543` |
| `identity045.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity045.obj` | 2,559,212 | `322357988af125bcf58141e4a90a3c1a475c0271013a2326e6ad610188415d2d` |
| `identity046.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity046.obj` | 2,559,286 | `694d4f4d4f4700f7e2c97cdc26f343259298328434943664f33616c699d93bc7` |
| `identity047.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity047.obj` | 2,559,570 | `1c7e6758628334115ceca708def3151e4e7d0a7641d67579d939c0d71b99aa92` |
| `identity048.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity048.obj` | 2,559,570 | `a75dcc8e295d06ef9df565dc1acb4bf6e0829963d552c9138587b141c8514958` |
| `identity049.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity049.obj` | 2,559,256 | `bd7238c27895a311f2b743535b3026d911a65039a858de89cc76f1922cabf21a` |
| `identity050.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity050.obj` | 2,559,437 | `8549f4a4a884cce460605acc2e1b0b3273759f38ae79eeb5712e4c14fe9e959f` |
| `identity051.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity051.obj` | 2,559,068 | `82dc080a3e3db45e916425305e9b4394046c4c4473f0bab7871720a69084a08e` |
| `identity052.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity052.obj` | 2,559,265 | `fbab456a6d5e24f9c51a5fb184775af67a39b5795588aef32dc486b1199d1a78` |
| `identity053.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity053.obj` | 2,559,092 | `3b43055487765ffbf6382bbcbe4715ce67e318fab131365fb300b9253426f174` |
| `identity054.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity054.obj` | 2,559,381 | `f3ca0b1e431571cf42f66ccfd214f9a7da7d202ca3543c762ce71be3f1a09ac1` |
| `identity055.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity055.obj` | 2,559,534 | `2541899c09da268e71a6f016b549e61ca24d2f4155d118b523b0556ec9102b86` |
| `identity056.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity056.obj` | 2,559,431 | `f2efa2690a737fe4ea1e722dc0c2dfe0befbbf847a0feba37bc8c364ae1cf11c` |
| `identity057.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity057.obj` | 2,559,718 | `054ce6afa96c165b738c83e3a06beb21b8dd6cb2df6a3c110627878b09ff006c` |
| `identity058.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity058.obj` | 2,558,868 | `d6c74d031636be8474e1ec2476095df688618e805cc4a561f08dd771761f0620` |
| `identity059.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity059.obj` | 2,559,547 | `9c1686ae731f54d4935a231e411fc1e42d118024bf9a66806586df4ffa8cf17e` |
| `identity060.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity060.obj` | 2,559,065 | `636639e54c07651bd47d9f5835204c7416f04c06272620cfda388225ce4acf95` |
| `identity061.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity061.obj` | 2,559,424 | `be397c552e36997db58de5201f7eafee4e2727b010e34e200e721ff99d42f91f` |
| `identity062.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity062.obj` | 2,559,542 | `19fcb3c4fcf199fdea44a88c1785c5c319242e0a5b0440e7bf9633473dec888f` |
| `identity063.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity063.obj` | 2,559,675 | `cea787322714ae932330808d377bf65d5f4da7346a4727767e5f6c0461a84a87` |
| `identity064.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity064.obj` | 2,559,381 | `af88254d5c5787c63b9a69310c7cad1ed9bf9205411652e4aea785b7ea82b7ae` |
| `identity065.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity065.obj` | 2,559,045 | `8f3ba630ce276a87c65c6302cecd9352a57e80a24240be2786464384e39babbe` |
| `identity066.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity066.obj` | 2,559,575 | `010a5fc1bd8e5b3cc9631a6233fb7019edfb5390f8216bddda04b62cf7977046` |
| `identity067.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity067.obj` | 2,559,139 | `e9e831aacd500e9d0761b51e4d32ed5b82c75219006e62d8b7f7f566ebe66927` |
| `identity068.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity068.obj` | 2,559,758 | `d5a2214066683dc2140e277b8d6089814f1a80b6dbf8a7c6f9792c34d709fed7` |
| `identity069.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity069.obj` | 2,559,329 | `419c78440217fc4b2c0f130718536f2c1ef4ffc4710e4fa7367a680bbf78ed19` |
| `identity070.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity070.obj` | 2,559,575 | `d04d9686c1c69754d9c0e7bc09acf720b93e9496daf5502aacdae12442d88329` |
| `identity071.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity071.obj` | 2,558,968 | `42a5429e4e780550067662273284aa42fb17fd8be47b1abf8b6039e50202e5e7` |
| `identity072.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity072.obj` | 2,559,318 | `3f60cf1c31d8fa72f5fe6e1e4bf52862a18b851ab1538a4c925b6d38cf91a2ed` |
| `identity073.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity073.obj` | 2,558,876 | `916087dc9a8e28f19170f826b8071f5b2baa3ec8ba468a42f0880e6ed4427ba5` |
| `identity074.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity074.obj` | 2,559,297 | `c8120bc13eb35de329c2d0c206b5f86c4df4a07e1d36987a05e56cd8a5301316` |
| `identity075.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity075.obj` | 2,559,369 | `fe7678ed6e903b01b52d977eed4dcfcfa2e9ac5b4ae7949cc3a40249cebe3e0e` |
| `identity076.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity076.obj` | 2,558,888 | `f059cbad69acbd5d21f149c362df502165ac2edc234633c9f951d7ee16c18e44` |
| `identity077.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity077.obj` | 2,559,419 | `7d82c57e39e1f2e999e78f19a07ff7a407bdc1b22505b9519c26b54ec0d71bfb` |
| `identity078.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity078.obj` | 2,559,494 | `6e18e072ff5718950c215e13434599e21d89cc4ad419aeba9a8988682d051d08` |
| `identity079.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity079.obj` | 2,559,455 | `c78769be8238c1e6efa21c84a6149953b10ccc00be67028edf9c345ffde4c53d` |
| `identity080.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity080.obj` | 2,559,290 | `c24276693121f87bc47ffd081e4ea624136b7a9ee6186f8a1d4dd79c2c7fb25d` |
| `identity081.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity081.obj` | 2,559,583 | `ac84f6861264e7c8bbcd86a1bbc86e5d3ce1d9cdd98adff8ffef6a13e33986fb` |
| `identity082.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity082.obj` | 2,559,386 | `33d75dd5d86812bfa22f2360383f25a6ecac69be32ef07a6dedbf28c0433c98e` |
| `identity083.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity083.obj` | 2,559,207 | `6bbee0dfed711aa2336ae7614d821752d02e338da45d6f726f2cef1810699e87` |
| `identity084.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity084.obj` | 2,559,598 | `7db8e5df79cf7442c232a9184f04feebfb3618e48fcd2c348907a04e7b4485ad` |
| `identity085.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity085.obj` | 2,559,060 | `154f0743e1522e1c7f2b9b19cfb31dbc6fc0eadc46188c7097c2045864c81433` |
| `identity086.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity086.obj` | 2,559,467 | `c1b7da51297b6cf036cc30585bcc12db6ad00783823657cc7bc7472d98adbf68` |
| `identity087.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity087.obj` | 2,559,410 | `d5f123616f1628cfb1cf52faae2a8982d1533c8bf99282e219b682f27260382f` |
| `identity088.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity088.obj` | 2,559,477 | `82bb4bdc9c4870ee984327a57cc8b62dce704093dbab3e4270afb8112aaef116` |
| `identity089.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity089.obj` | 2,559,026 | `2d462a9844362cbf66b63794555b7aa63353daeec57960f2503540d7b3983e62` |
| `identity090.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity090.obj` | 2,559,361 | `05baa39fa4ed9378680b2ad9636facf0f18045bfc1fb2c437e85b9035fd2d3ef` |
| `identity091.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity091.obj` | 2,559,325 | `562e6c2e0f5fef6e8bba81c1049adef1d03cf01c55123029e3edcba861d91121` |
| `identity092.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity092.obj` | 2,559,442 | `a7ee20c22ba7be28de2eef5878a43decc65b9c215d4087188b690a87201e9103` |
| `identity093.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity093.obj` | 2,559,308 | `f7372bd3d4d7b1a107cb2fcc253b10deab0659d39ee1a883ac6352da5ee740ab` |
| `identity094.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity094.obj` | 2,559,483 | `ea34d4dcf1934141d6a24fe5fc97c97621e6c2fd36c608b7031d074ab866568b` |
| `identity095.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity095.obj` | 2,558,959 | `1ebee650c4db2b4b84fb0f677a1e3f72a565081524813f1c664d8c76367fa4c8` |
| `identity096.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity096.obj` | 2,559,461 | `1192407c0209709e6c8edd8dfd6e6d663d471f95a379f83ffc4bae47983d4bfa` |
| `identity097.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity097.obj` | 2,559,346 | `a3ba3be2427e8882eacaf658eb6e5781bcfa551bd743ffc753481d3b8bd58845` |
| `identity098.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity098.obj` | 2,559,357 | `b8a13585231b382c6d8bb5dd96cd4de5fa5542a8981d4cd63fe39f1c251a5b90` |
| `identity099.obj` | `https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/identity099.obj` | 2,559,425 | `6294bbed0197a06d091d1ad9f586c5f8d90fce4f580350a509749ae688472912` |
</details>

---

## 2. Legacy Plan 1 Base Parametric Head Model (`assets/flame/`)

| Asset | Local Path | Source | License | Usage |
|---|---|---|---|---|
| **FLAME 2023 Open** | `assets/flame/flame2023_Open.pkl` | [FLAME-Universe / MPI-IS](https://flame.is.tue.mpg.de/) (`https://github.com/TimoBolkart/FLAME-Universe`) | **CC-BY-4.0** | Plan 1 (v2) base 5,023-vertex parametric head topology, shape/expression bases, and 5-joint LBS rig |
| **FLAME Vertex Masks** | `assets/flame/FLAME_masks.pkl` | [FLAME-Universe / MPI-IS](https://flame.is.tue.mpg.de/) | See `assets/flame/flamemask_readme` (public FLAME resource) | Semantic facial region vertex indices (face, lips, eyeballs, eyelids, nose, forehead, scalp, neck) |

**Required Citation (CC-BY-4.0):**
> T. Li, T. Bolkart, M. J. Black, H. Li, and J. Romero, *"Learning a model of facial shape and expression from 4D scans,"* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.

---

## 3. Cloth / Clinical Shirt PBR Maps (`assets/third_party/polyhaven/cotton_jersey/`)

- **Upstream Source:** [Poly Haven — Cotton Jersey](https://polyhaven.com/a/cotton_jersey)
- **License:** **CC0 1.0 Universal (Public Domain)**
- **Usage:** Seamless fabric diffuse, normal, roughness, and ambient occlusion maps for the clinical t-shirt bust.

| File | Source URL | Size (bytes) | SHA-256 |
|---|---|---|---|
| `cotton_jersey_diff_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_diff_2k.png` | 22,809,359 | `56318041eea71a67fc45900885006c7f60555343d1786959e149f1bee6ec0ef3` |
| `cotton_jersey_nor_gl_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_nor_gl_2k.png` | 22,097,465 | `fea9a168b27ce3532b02c327ad7b61efa35a1e0f6abbd8c5ab7734ef3c24f053` |
| `cotton_jersey_rough_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_rough_2k.png` | 8,082,759 | `cdb70e71b0b0eab3792d98a862cf38ae5f5ac272bc102ceab0c29fd877195b91` |
| `cotton_jersey_ao_2k.png` | `https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_ao_2k.png` | 7,791,216 | `748861e3c76f6d2ef605f1a503ee95e316568ca21fd9e874d9155c9a1b95fc45` |

### 3.2 Studio Softbox HDRI (`assets/third_party/polyhaven/` & `src/web/vendor/env/`)

- **Upstream Source:** [Poly Haven — Studio Small 09](https://polyhaven.com/a/studio_small_09)
- **License:** **CC0 1.0 Universal (Public Domain)**
- **Usage:** Studio portrait softbox environment lighting (Plan 3 / v4 Dual Lighting `studio` mode).

| File | Source URL | Size (bytes) | Raw SHA-256 | Vendored Path | Vendored SHA-256 |
|---|---|---|---|---|---|
| `studio_small_09_1k.hdr` | `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr` | 1,615,248 | `e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45` | `src/web/vendor/env/studio_small_09_1k.hdr` | `e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45` |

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
| **Three.js r169 `RGBELoader.js`** | `src/web/vendor/three/loaders/RGBELoader.js` | **MIT License** | Source: `https://raw.githubusercontent.com/mrdoob/three.js/r169/examples/jsm/loaders/RGBELoader.js` (11,827 bytes, SHA-256 `6dbd6b14f7d86b57474c9261381e53bcba1ffeb76d9f248d5a097135fb4005c9`) |
| **Poly Haven Studio Softbox HDRI** | `src/web/vendor/env/studio_small_09_1k.hdr` | **CC0-1.0** | Source: `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr` (1,615,248 bytes, SHA-256 `e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45`) |
| **Geist Pixel Square** | `src/web/vendor/fonts/GeistPixel-Square.woff2` | **SIL Open Font License 1.1** | Vercel Geist Pixel UI display font |

---

## 6. Project-Authored Procedural Assets — Plan 3 / v4 (`scripts/blender/upgrade_v4_hair_and_beards.py`)

Generated deterministically via headless **Blender 5.3.1** (`--background --python scripts/blender/upgrade_v4_hair_and_beards.py`). Licensed **CC0-1.0 (Public Domain)**; derived meshes for the 7 legacy hairstyles and `hair_swept_medium` originate from CC0 MakeHuman Community assets (Section 4) fitted to MIT `USC-ICT/ICT-FaceKit` (Section 1).

| Asset Group | Local Path | License | Notes |
|---|---|---|---|
| **Procedural Multi-Strand Atlases** | `assets/ict/attachments/textures/hair_card_v4_{diffuse,normal,roughness}.png`, `beard_v4_{diffuse,normal,roughness}.png`, `hair_wavy_layered_{diffuse,normal,roughness}.png`, `beard_{short,goatee,full}_{diffuse,normal,roughness}.png` | **CC0-1.0** | 1024×1024 multi-strand RGBA diffuse, OpenGL tangent normal, and 3-channel RGB roughness (`R=strand_var`, `G=roughness`, `B=Kajiya-Kay shift jitter`), including per-style 1024×1024 individual-hair RGBA beard textures |
| **Upgraded Legacy Hairstyles (7)** | `assets/ict/attachments/hair_{long,bob,ponytail,short,curly,receding,infant_wispy}.npz` + `textures/hair_*_{diffuse,normal,roughness}.png` | **CC0-1.0** | Rebuilt with UV-seam-welded forehead/temple scalp-hug shrink-fit clamp, RGB border dilation, outer wispy flyaway card layer (`wisp_*`), and RGB roughness shift-jitter maps |
| **Flagship Portrait Hairstyles (2)** | `assets/ict/attachments/hair_{wavy_layered,swept_medium}.npz` + `textures/hair_swept_medium_{diffuse,normal,roughness}.png` | **CC0-1.0** | `hair_wavy_layered.npz` authored procedurally as 3-tier layered arched cards on ICT skull curvature; `hair_swept_medium.npz` derived from CC0 MakeHuman `short02` (`short02.obj` / `short02_diffuse.png`, Section 4) with UV-seam-welded scalp-hug, crown UV-seam mip padding, and wispy fringe cards |
| **Forehead/Temple Hair AO Masks (9)** | `assets/ict/skin/masks/hair_ao_{long,bob,ponytail,short,curly,receding,infant_wispy,wavy_layered,swept_medium}.png` | **CC0-1.0** | 2048×2048 `L` contact & directional raycast AO masks (strictly zero spill inside `cheek_ref.png`) |
| **Facial Hair / Beard Packs (4)** | `assets/ict/attachments/beard_{short,goatee,full}.npz` + `textures/beard_{short,goatee,full}_{diffuse,normal,roughness}.png` + `assets/ict/skin/masks/stubble_{light,full,goatee}.png` | **CC0-1.0** | Domain-split barycentric beard patches (mustache bound to maxilla upper lip; chin/jaw/sub-labial border & cheek fade bound to mandible) with per-style 1024×1024 individual-hair RGBA strand maps + 2048×2048 `L` follicle stubble underlays (zero spill inside `cheek_ref.png` or lips) |

---

## 7. Project-Authored Procedural Assets — Plan 3 / v4 Phase 3 (Micro-Detail Normals, Feathered Eyebrows & Draped Bust Collar)

All Phase 3 assets below are deterministically authored clean-room procedural assets (**CC0-1.0 Public Domain**), generated either by pure NumPy/Pillow (`scripts/build_v4_micro_details.py`) or headless **Blender 5.3.1** (`scripts/blender/upgrade_v4_eyebrows.py`, `scripts/blender/build_v4_bust_collar.py`) fitted to MIT `USC-ICT/ICT-FaceKit` (Section 1).

### 7.1 Tileable Browser Micro-Detail Normal Maps (`src/web/vendor/textures/`)

| File | Generator Script | Size (bytes) | SHA-256 | Notes |
|---|---|---|---|---|
| `skin_micro_pores_normal.png` | `scripts/build_v4_micro_details.py` | 216,558 | `736f4db8fa9ef219cafcaf46b79da1e6beba0218b7818555fd005ab2d38b9a80` | 512×512 seamless toroidal Worley/Voronoi cellular pore basins & micro-sulci OpenGL normal |
| `lip_micro_lines_normal.png` | `scripts/build_v4_micro_details.py` | 193,225 | `662514816e67409d4d87b845c82a2f49f58c77d3e54f1131eb1c57a712a1377a` | 512×512 seamless anisotropic vertical vermilion lip furrows & micro-pebble OpenGL normal |

### 7.2 Layered Feathered-Alpha Eyebrow Cards & Sculpted Draped Bust Collar (`assets/ict/attachments/`)

| File | Generator Script | Size (bytes) | SHA-256 | Notes |
|---|---|---|---|---|
| `eyebrow_female.npz` | `scripts/blender/upgrade_v4_eyebrows.py` | 124,694 | `a09ac80140eb631e95a12691d4bc23ed7b5d4666d0d6031aec317bc96c3d447b` | Double-layer contoured supraorbital ribbon (`V=4576, F=8568`, err `5.53e-7 cm`) |
| `eyebrow_male.npz` | `scripts/blender/upgrade_v4_eyebrows.py` | 125,229 | `c4c311171c99039786752e3dd17bda62dff31032b83a25f080242270811b89ed` | Double-layer contoured supraorbital ribbon (`V=4576, F=8568`, err `5.52e-7 cm`) |
| `eyebrow_child.npz` | `scripts/blender/upgrade_v4_eyebrows.py` | 124,135 | `edf1a7a2b21c8a30b099083dbde6f623e8fb4712c903b9906ceaeade3a0a379d` | Double-layer contoured supraorbital ribbon (`V=4576, F=8568`, err `5.41e-7 cm`) |
| `eyebrow_elderly.npz` | `scripts/blender/upgrade_v4_eyebrows.py` | 124,851 | `1465a5c3fb56b50c710d3afd3b6c1d5be54db96823cdeef16553d2bb1c4de495` | Double-layer contoured supraorbital ribbon (`V=4576, F=8568`, err `5.48e-7 cm`) |
| `textures/eyebrow_female_diffuse.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 355,307 | `29a3b4d08be7663a7e50fab43f22c04a9379276b4db71a97fc0ba07a0db386ef` | 1024×512 directional strand RGBA diffuse (neutral luminance for runtime tinting) |
| `textures/eyebrow_female_normal.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 488,724 | `25044bebe130a0c0ea80abf21d3000d6be23a29baa543e385bb94616779838cc` | 1024×512 cylindrical brow-strand OpenGL normal map |
| `textures/eyebrow_male_diffuse.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 399,707 | `06525fcc276dbb48940880fa0f03c50c4f10cd9fe0fcd4afb809dca41afed88a` | 1024×512 directional strand RGBA diffuse |
| `textures/eyebrow_male_normal.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 542,436 | `72bdb39a88c27b190462163220f450ddb401aa5652c65631e63cb1da023ad3a2` | 1024×512 cylindrical brow-strand OpenGL normal map |
| `textures/eyebrow_child_diffuse.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 333,528 | `88aed93590bfa15639726cce6340a0aa2aaf30a948ab7fde0aa2068221503921` | 1024×512 directional strand RGBA diffuse |
| `textures/eyebrow_child_normal.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 481,113 | `7567d4b8db22f35e84a93b4fe9296f5668fe7e731e3a64e9dfbfa4936a7eb2d4` | 1024×512 cylindrical brow-strand OpenGL normal map |
| `textures/eyebrow_elderly_diffuse.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 323,783 | `330e8f64096af6b4ef286e8c1331fc15c72b5f53ae2ca2264db1867bfd5c9282` | 1024×512 directional strand RGBA diffuse |
| `textures/eyebrow_elderly_normal.png` | `scripts/blender/upgrade_v4_eyebrows.py` | 466,182 | `bdbb48eb2e79e5b85579db957f78cc00bcb894d214f62d5cc8ac67eab113b899` | 1024×512 cylindrical brow-strand OpenGL normal map |
| `shirt_bust_v4.npz` | `scripts/blender/build_v4_bust_collar.py` | 156,983 | `bb6b46639941e13ab0b58257d77a558be1f7aaaa38a97b2d8529b47a71ba647c` | Manifold sculpted crew/soft-V clinical bust (~3 mm inward lip, drape folds, dual UV) |
| `textures/shirt_bust_v4_ao.png` | `scripts/blender/build_v4_bust_collar.py` | 79,123 | `c42cd60570f01b732671b24574623123d53208d64909cbb7cdc945ca45e1dd13` | 1024×1024 `L` BVH neck-to-collar contact AO + seam/drape shadow map (`TEXCOORD_1`) |
