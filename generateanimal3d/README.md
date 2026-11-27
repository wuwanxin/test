# GenerateAnimal3D v0.2

服务器：`10.133.72.161:/data/wuwx/generateanimal3d`。

从猫狗照片生成可绑定角色的研究工作流。v0.2 接入独立类别识别、预设选择、粗体型检查和每套预设独立的骨架／蒙皮／动作路径。**没有合适方案就报错退出，不回退 Fox。**

## 当前匹配方式

1. **识别类别**：本地 torchvision SSDLite320 COCO 检测器先检查整图。没有动物分数达到 0.5 时，自动检查宽高分别为原图 85% 的中心区域，并将检测框映射回原图。多目标或类别预测接近时停止。可选 `species` 用于检查声明与检测是否一致。
2. **检查候选**：从任务冻结的预设注册表中查找该类别的已启用研究预设。无候选立即停止。
3. **生成网格**：AnimalLift 只接收分割后的图片，生成网格、UV 贴图、毛束；不接收骨架 JSON。
4. **匹配体型**：以 AnimalLift 固定坐标（Y 向上、X 为身体长轴）计算网格整体长高比、宽高比，检查配置范围。没有匹配或多个候选同时匹配均停止。
5. **执行选定方案**：每套骨架分别生成关节位置映射、调用 TokenRig 预测模板权重，再映射到该组角色，绑定毛根并导出配套动作。

这不是品种识别。`vinish_dachshund_v1` 表示参考资产来源和预设，不表示识别模型已判断照片是腊肠犬。整体长宽高也只是粗筛，不能证明腿长、膝关节或解剖匹配准确；配置范围是研究阈值，尚未通过大样本标定。

| 预设 | 使用范围 | 实际骨架 | 配套动作 |
|---|---|---|---|
| vinish_cat_v1 | 猫类别＋配置范围内的体型 | Vinish 波斯猫来源，32 节点 | Idle、Walk、Trot、Run、Sit、Meow |
| vinish_dachshund_v1 | 狗类别＋长身体候选范围 | Vinish 腊肠犬来源，31 节点 | Idle、Walk、Trot、Run、Sit、Bark |

两套骨架、TokenRig 模板权重与动作数据分别处理，不能混用。预设状态 `enabled_research` 只代表允许研究测试，不代表资产质量已通过交付验收。

## 使用

```sh
cd /data/wuwx/generateanimal3d
./bin/generateanimal3d doctor --config configs/server.json
./bin/generateanimal3d submit --config configs/server.json --spec configs/example-cat-dog.json --run
./bin/generateanimal3d status /data/wuwx/generateanimal3d/runs/<任务编号>
./bin/generateanimal3d resume /data/wuwx/generateanimal3d/runs/<任务编号>
```

任务示例：

```json
{
  "schema_version": 1,
  "profile": "auto",
  "subjects": [
    {"id": "pet", "photo": "/data/photos/pet.jpg"}
  ]
}
```

`species` 可省略，也可填 `auto`、`cat` 或 `dog`。每个任务支持 1～2 个角色。需要指定候选时可在角色中填 `preset`，但仍须通过类别识别和体型检查，不是强制覆盖。

图像预处理从 M01 的检测框自动裁出带留边的区域，交给 MobileSAM vit_t 分割。随后将遮罩映射回原图，保留最大连通前景，裁切、补白并缩放至 1024×1024。检测、分割和坐标变换分别记录。新任务仅从照片获取目标。旧版带 `segmentation_prompt` 的任务可查看历史结果，重新处理时提交无提示任务。

## 报错退出

| 错误码 | 含义 |
|---|---|
| RECOGNITION_UNCERTAIN | 没有足够置信度，或类别预测接近 |
| AMBIGUOUS_TARGET | 图中存在多个动物目标 |
| UNSUPPORTED_SPECIES | 检测到不支持的动物类别 |
| SPECIES_MISMATCH | 用户声明的类别与识别结果冲突 |
| NO_AVAILABLE_PRESET | 对应类别或指定候选没有启用预设 |
| MORPHOLOGY_MISMATCH | 生成网格不在候选体型范围内 |
| AMBIGUOUS_PRESET | 多个候选同时匹配，无法唯一选择 |
| PRESET_ASSET_INVALID | 预设文件缺失或与固定哈希不符 |
| LEGACY_TASK | 历史 v0.1 Fox 任务，需新建任务使用新策略 |

运行失败返回非零退出码，任务状态为 `failed`，并保存 `reports/routing-error.json` 和阶段日志。类别／匹配失败不自动重试，不改用其他骨架，不回退 Fox。GPU 暂不可用和超时仍只允许一次受限重试。

历史 Fox 实验产物保留，可通过 `status` 查看；v0.2 不会将旧任务自动迁移或重跑成另一套骨架。

## 产物与恢复

每个任务保存照片、预设注册表与参考 GLB 的副本及 SHA256。原图或冻结参考资产改变时拒绝继续。实现或产物变化会使对应阶段及后续阶段失效；任务锁、GPU 锁和原子状态写入支持中断后恢复。

```text
runs/<任务编号>/
  task.json / state.json               配置、计划、状态与错误码
  inputs/ / prepared/                  原图、分割结果与实际模型输入
  references/preset-registry.json      冻结的候选与筛选范围
  references/<预设>.glb                原始参考骨架与动作
  reports/recognition.json             类别、检测分数、目标框、候选
  reports/matching.json                网格比例、匹配项和选择结果
  bindings/<预设>/                    各自的骨架、TokenRig 输入／预测、验证日志
  contracts/subjects/<角色>/           每个角色所选骨架的 profile
  outputs/                            AnimalLift 网格、UV 贴图与毛束
  exports/<角色>/
    character_static.glb              网格、材质、骨架、蒙皮；无动作
    character.glb                     包含该预设配套动作的检查版
    binding.npz                       适配关节、权重和网格对应关系
    *.tfx / *.tfxbone                  模型毛束与目标骨架绑定
  render_request.json                 外部 Godot worker 任务
  render_result/                      截图、动作 GIF、实际骨骼变化证据
  reports/review.json / REPORT.md      结构检查与审阅报告
```

TokenRig 针对每套预设，在共同模板上预测一份权重；同预设的生成角色按共同顶点编号复用。它目前不对每只生成角色独立重新预测。关节定位仍采用整体尺寸匹配和几何回归规则，不能保证解剖准确或动作自然。

## Godot 渲染 worker

服务器当前没有已验证的 Vulkan 渲染环境，任务到渲染阶段进入 `waiting_worker`。Windows 需要官方 Godot 4.7 以上 Vulkan 版本、Pillow 和配置好的 SSH 密钥：

```powershell
python tools/render_worker.py `
  --host 10.133.72.161 `
  --job /data/wuwx/generateanimal3d/runs/<任务编号> `
  --godot C:/tools/Godot/Godot_console.exe `
  --work-dir D:/animal3d-worker
```

独立 Pillow 依赖目录可通过 `--pillow-dir` 指定。worker 读取所选方案的预览动作与实际骨骼名单，不再写死 24 根骨骼或 Fox 动作。上传后在服务器执行 `resume`，服务端验证请求、哈希、骨骼名单和真实骨骼变化，再生成总报告。

GLB 中的网格、PBR 材质、骨架、蒙皮和动作可供其他引擎导入；TressFX 毛束格式、灯光、模拟和渲染效果仍需对应引擎适配。固定帧率捕获不是性能基准。

## 视觉审阅与验证

可通过配置中的 `vision` 接入 OpenAI-compatible 视觉服务，凭据仅从环境变量读取。默认没有视觉服务，结构检查不代表身份还原或动画质量合格。成功任务仍标记 `completed_with_findings`，不自动批准交付。

```sh
/opt/conda/bin/python -m unittest discover -s tests -v
```

代码结构见 [ARCHITECTURE.md](ARCHITECTURE.md)，资产来源见 [resources/PROVENANCE.md](resources/PROVENANCE.md)。AnimalLift 公开权重的研究使用范围仍需遵守；Vinish 来源骨架与动作保留 CC BY 4.0 署名。

本轮真实照片、失败退出和恢复验收见 [v0.2 验收记录](acceptance/routing-v0.2/README.md)。

历史材料：[v0.1 说明](docs/README-v0.1.md)、[旧猫狗网格 Fox 对照](acceptance/old-assets-fox-20261127/README.md)。这些是历史实验，不代表当前默认骨架路线。
