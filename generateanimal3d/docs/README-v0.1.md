# GenerateAnimal3D：照片到可驱动四足角色的研究 Agent

部署位置：`10.133.72.161:/data/wuwx/generateanimal3d`。

输入猫狗照片，依次执行前景分割、AnimalLift 重建、共享骨架适配、TokenRig 蒙皮、毛束解码与绑定、GLB 导出、现成动作测试、Godot 渲染与检查。每个阶段保存产物、输入指纹、文件哈希、状态与日志，可以中断后恢复。

这是第一版研究实现。工作流编排和结构验收已经实现；视觉模型审阅提供接口，默认未连接服务，外观质量交由人工确认。自动返工仅允许对 GPU 暂不可用和超时做一次原阶段重试，几何或身份问题会留待审阅，不会无限重生成。

## 启动

服务器上直接使用，不需要激活任何模型环境：

```sh
cd /data/wuwx/generateanimal3d
./bin/generateanimal3d doctor --config configs/server.json
./bin/generateanimal3d submit --config configs/server.json --spec configs/example-cat-dog-prompted.json --run
./bin/generateanimal3d status /data/wuwx/generateanimal3d/runs/<任务编号>
./bin/generateanimal3d resume /data/wuwx/generateanimal3d/runs/<任务编号>
```

`submit` 会复制照片与预设动作，冻结任务配置。修改输入或骨架方案应创建新任务。`resume` 会验证已经完成的产物；文件损坏、实现代码改变时，从受影响阶段重新执行。`resume ... --until skinning` 可以停在某个阶段供检查。

GPU 只在配置允许的 0～3 号卡中选择，并检查空闲显存、使用进程锁。不会终止其他任务。AnimalLift、TokenRig 和 Blender 各自在已有的独立环境中运行，不修改其依赖。

## 输入任务

任务为 JSON，第一版每个任务支持 1～2 只猫或狗。例如：

```json
{
  "schema_version": 1,
  "profile": "animallift_fox_quadruped_v1",
  "subjects": [
    {"id": "my_dog", "species": "dog", "photo": "/data/photos/dog.jpg"}
  ]
}
```

默认用 COCO SSDLite 检测目标，再用 MobileSAM 预测遮罩。检测低于 0.5、存在多个高置信度目标时停止并报告需要提示。检测成功不等于遮罩质量合格，仍需看 `prepared/*.png`。

复杂照片可增加 `segmentation_prompt`，坐标使用原图像素：

```json
"segmentation_prompt": {
  "box": [100, 200, 900, 1000],
  "positive": [[500, 600]],
  "negative": [[850, 250]]
}
```

框表示宠物范围，正点在宠物身上，负点在要排除的背景上。遮罩仍由模型生成，后续只保留最大的连通前景。提示和处理记录都会保留，不进行姿态重画。原猫狗照片的复杂背景在自动模式下存在残留；完整验收采用 `example-cat-dog-prompted.json` 中公开记录的框／点。

## 渲染 worker

当前服务器没有可用的 Vulkan 渲染环境，因此生成与资产处理在服务器执行，渲染由单独的 Windows/Godot worker 执行。到渲染阶段，任务状态为 `waiting_worker`。

Windows 需要可用的 SSH 配置、Godot 4.7 以上的 Vulkan 版本、Pillow。同步此代码目录后执行：

```powershell
python tools/render_worker.py `
  --host 10.133.72.161 `
  --job /data/wuwx/generateanimal3d/runs/<任务编号> `
  --godot C:/tools/Godot/Godot_console.exe `
  --work-dir D:/animal3d-worker
```

现有 Python 若通过独立目录提供 Pillow，可加 `--pillow-dir <依赖目录>`。worker 拉取带哈希的项目包，执行固定的 Godot 捕获逻辑，上传逐帧截图、GIF、骨骼姿态与验证报告；服务端只在结果提交完整、请求编号和哈希吻合后接收。worker 只连接受信任的服务器，项目包包含 TressFX 原生库。

上传完成后，在服务器执行 `resume` 完成验收与报告。渲染是实际骨骼驱动身体和毛根；Survey、Walk、Run 来自公开 Fox 资产。程序不创建测试动作曲线，也不通过整体旋转冒充骨骼动画。固定帧率捕获不能作为运行帧率基准。

## 输出目录

```text
runs/<任务编号>/
  task.json                     原图来源、配置快照和执行计划
  state.json                    各阶段状态与受限返工记录
  inputs/                       原图、完整分割遮罩、模板蒙皮输入
  prepared/                     模型实际接收的白底图片
  outputs/                      AnimalLift 网格、UV 贴图、预测毛束
  contracts/                    骨架 profile 和共享关节回归器
  results/                      TokenRig 原始预测和共享蒙皮权重
  exports/<角色>/
    character_static.glb        网格、贴图、骨架、蒙皮，不含动作
    character.glb               含 Survey/Walk/Run 的检查版
    binding.npz                 导出前的绑定数据
    *.tfx / *.tfxbone           毛束几何与骨骼绑定
  render_request.json           等待 worker 的任务描述
  render_package.zip            可执行的 Godot 检查工程
  render_result/
    captures/                   网格、骨架、毛发、动作截图与姿态记录
    preview/                    survey.gif、walk.gif、run.gif
    worker-report.json          渲染和实际骨骼变化证据
  logs/                         各模型／工具的标准输出与错误
  reports/                      阶段检查、glTF 校验、审阅报告
  REPORT.md                     可阅读的总报告
```

GLB 中的网格、PBR 贴图、骨架、蒙皮和动作可供支持 glTF 的其他引擎导入。`.tfx/.tfxbone` 是 TressFX 格式，毛发渲染、灯光、碰撞和运动参数需要目标引擎的适配器。一个 GLB 不包含整个 Godot 渲染效果。

## 骨架与模型边界

当前固定结构为 `animallift_fox_quadruped_v1`：24 个节点，其中 22 个参与变形。AnimalLift 使用自己的统一拓扑生成外形、贴图与毛束，**不读取我们的骨架 JSON**。

生成后，以同一个关节回归器适配每只角色的绑定关节位置；名称、父子层级与关节方向保持一致。TokenRig 在标准模板上预测一份权重，再根据相同顶点编号复用到角色。毛根使用模板 UV 三角形与重心坐标，继承身体表面的蒙皮权重。

动画采用 Khronos Fox 现有 Survey、Walk、Run：旋转曲线与时间点保持原数据，髋部位置曲线按体型适配。当前方案不等于 AnimalLift 自带可用骨架／蒙皮，也不等于恢复了原生 SMAL 绑定。更换成没有相同拓扑的模型，需要新增独立适配流程，不能直接按顶点编号复制权重。

## 视觉审阅接口

可在**新任务**的配置中填写 OpenAI-compatible 视觉服务：

```json
"vision": {
  "endpoint": "http://127.0.0.1:8000/v1/chat/completions",
  "model": "your-vision-model",
  "api_key_env": "GANIMAL_VISION_API_KEY"
}
```

凭据仅从环境变量读取，不写入任务。启用此接口会把原图和生成截图交给指定服务，服务应由部署方选择。响应必须符合严格的 JSON 审阅格式，不能包含 shell 命令或执行动作。服务不可用或响应不合规时记录 `needs_review`。模型审阅仍不直接批准交付。

目前默认没有配置视觉服务；身份相似度、脚掌接触、局部压缩拉伸和毛发质感不能由结构检查证明。所有完成任务均使用 `completed_with_findings`，`quality_approved_for_delivery` 为 `false`。

## 测试和维护

```sh
/opt/conda/bin/python -m unittest discover -s tests -v
```

覆盖输入与路径约束、文件校验与恢复、进程锁、GPU 限制、超时清理、受限重试、视觉输出约束和过期渲染结果拒绝。模型适配器继续通过真实照片完整运行验收。

模型和资产版本、使用范围见 [resources/PROVENANCE.md](resources/PROVENANCE.md)。结构检查通过只说明文件可被加载、绑定与驱动，不表示生成效果已满足产品要求。

代码模块说明见 [ARCHITECTURE.md](ARCHITECTURE.md)，本次真实猫狗验收记录见 [acceptance/VALIDATION.md](acceptance/VALIDATION.md)。
