# Vinish 猫狗参考资产

从作者页面下载，保留原始 GLB。v0.2 已将两套来源分别接入预设选择、AnimalLift 骨架适配、TokenRig 模板蒙皮与动作导出，注册为研究预设，不代表变形质量已获交付批准。

| 目录 | 参考角色 | 实际 skin 关节数 | 实际动作 |
|---|---|---|---|
| cat-persian | Persian Cat，波斯猫 | 32 | Idle、Walk、Trot、Run、Sit、Meow |
| dog-dachshund | Dachshund，腊肠犬 | 31 | Idle、Walk、Trot、Run、Sit、Bark |

来源：[猫系列](https://vinish.dev/free-3d-models/cats)、[狗系列](https://vinish.dev/free-3d-models/dogs)。

两者关节名单相似，但猫比狗多一节尾骨（Tail6），不能直接声明为同一份骨架。`source.inventory.json` 保存初次下载时的 SHA256、原始变换、父子关系、逆绑定矩阵和动作轨道；其中集成状态字段是下载当时的记录。当前集成配置以 `configs/presets.json` 为准，各任务的适配 profile 在 `contracts/subjects/`，验收见 `acceptance/routing-v0.2/`。

适配需要保留：

- 骨架：关节名称、层级、初始位置与方向。
- 配套动作：保留与该骨架匹配的原动作，之后根据目标身体调整。
- 参考网格：用于检查关节与身体的关系、坐标和比例。
- 蒙皮和逆绑定数据：用于理解原始绑定；不能将其顶点权重按编号复制给不同拓扑的 AnimalLift 网格。
- 署名信息：原文件自带的作者、来源、许可保留不变。

颜色贴图与材质可用于查看参考角色，但当前不计划用它们覆盖 AnimalLift 生成的角色外观。生成角色的网格、贴图和毛束仍由 AnimalLift 产生。

## 署名

“Persian Cat” by vinish.dev (https://vinish.dev/free-3d-models/), CC BY 4.0.

“Dachshund” by vinish.dev (https://vinish.dev/free-3d-models/), CC BY 4.0.

许可：https://creativecommons.org/licenses/by/4.0/ 。本目录的 `source.glb` 为未经修改的下载原件；旁边的 inventory 是本项目生成的检查记录。尚未验证原动作的观感和适配后的变形质量。
