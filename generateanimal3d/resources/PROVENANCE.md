# 外部依赖与使用范围

| 组件 | 固定版本／来源 | 本项目用途 |
|---|---|---|
| AnimalLift | 源码 `5d364cfc06d65e18cfa18f94a5883641075d862f`；权重 HF revision `259c869e248a0af3b407cdbe7ff753acc207b565` | 生成共同拓扑网格、颜色贴图与毛束；当前公开权重 CC BY-NC 2.0，仅研究验证 |
| MobileSAM | `ChaoningZhang/MobileSAM`，commit `f706ad9c4eb7f219c00d9050e46328518ffb65d2` | 根据框和点预测照片前景；原源码和权重已校验 Git blob |
| SSDLite320 | torchvision COCO `ssdlite320_mobilenet_v3_large_coco-a79551df.pth` | 提供猫狗目标框；来源 PyTorch 官方权重服务 |
| SkinTokens / TokenRig | `VAST-AI-Research/SkinTokens`，commit `273b691d35989d71cd17ff2895fdc735097b92d1`；MIT | 在固定骨架条件下预测模板蒙皮权重；不使用其生成骨架能力 |
| Fox | Khronos glTF Sample Assets，`Models/Fox/glTF-Binary/Fox.glb` | 骨架结构与 Survey/Walk/Run；模型 PixelMannen CC0；rig/animation tomkranis CC BY 4.0；glTF 转换 AsoboStudio/scurest CC BY 4.0 |
| Blender | 官方 portable 4.2.0 | 解码 AnimalLift 毛束，导出 TressFX 曲线 |
| Godot | Windows 官方 4.7.2 stable Vulkan | 捕获真实骨架驱动与毛发渲染 |
| TressFX Godot | v0.3.1；资源目录保留 LICENSE.md 和 README.md | 已有毛束的绑定、模拟和渲染；不是毛发生成模型 |
| glTF Validator | 原项目中的 Khronos gltf-validator npm 包，保留上游许可文件 | 检查静态和含动作 GLB，要求 0 errors / 0 warnings |

校验依据：

- AnimalLift `latest.pt` SHA256：`dc6d818b20b3b18f5aa27fe6f9f46a26619f593df43738df0f93e9cfbef1347d`。
- VAE safetensors SHA256：`a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815`。
- SSDLite320 SHA256：`a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2`。
- TokenRig 每次调用校验既有 `reports/weights-ready.json` 中的文件哈希。
- 每个任务复制 Fox 文件并保留 SHA256，完成阶段的全部产物由状态文件记录 SHA256。

模型安装与权重保留在 `/data/codex-research`；本项目通过配置引用，不复制到代码仓库。更换机器时需要重新准备这些依赖，`doctor` 检查配置路径是否存在。
