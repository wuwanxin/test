# GenerateAnimal3D

从单张宠物照片生成可驱动的自然四足猫狗角色。建模与绑骨交付角色资产包，动作制作与引擎渲染分别使用同一套 SMAL 骨架约定。服务器入口位于 `/data/wuwx/generateanimal3d`。

## 建模与绑骨

| 阶段 | 模块 | 输入与产物 |
|---|---|---|
| 照片预处理 | M01 输入校验与目标识别 | 原图 → SSDLite320 类别、目标框、分数和自动复检记录 |
| 照片预处理 | M02 图像预处理 | 原图和目标框 → MobileSAM 前景 RGBA、1024×1024 参考图和坐标变换 |
| 生成与精修 | M03 三维几何生成 | 参考图 → AnimalLift 身体 OBJ、颜色 PNG、毛发预测 NPZ |
| 生成与精修 | M04 犬种体型精修与几何检查 | 身体 OBJ 和已确认犬种 → GeoStyle 精修网格、顶点映射、位移、坐标变换和参数。犬种未知或没有对应配置时记录原因并保留原网格 |
| 骨架与蒙皮 | M05 骨架模板兼容检查 | 最终 OBJ 和模板 → 顶点、面顺序、绕序、每个面角 UV 及坐标检查 |
| 骨架与蒙皮 | M06 关节定位 | 最终顶点和 BARC 的 SMAL 关节回归器 → 35 关节、角色初始变换、逆绑定矩阵 |
| 骨架与蒙皮 | M07 身体蒙皮 | 最终网格和关节 → SMAL 模板权重或 UniRig 预测权重，可按区域混合，每顶点至多四个归一化影响 |
| 毛发适配 | M08 毛束解码与毛根适配 | 最终网格、AnimalLift 毛发参数和锚点模板 → Alembic 曲线和面角重心坐标。Blender 回读核对每组曲线及点位 |
| 角色导出 | M10 角色资产装配与导出 | 前面模块的产物和原始颜色 PNG → 绑定角色 GLB、骨架 profile、毛束与资产清单 |

M05 通过后，关节与蒙皮、毛发适配使用同一份最终网格。两条分支的结果在 M10 汇合。照片检测有歧义、类别不受支持或最终网格未通过兼容检查时，任务停止并记录原因。

## 运行

```sh
cd /data/wuwx/generateanimal3d
./bin/generateanimal3d doctor --config configs/server.json
./bin/generateanimal3d submit --config configs/server.json --spec configs/example-cat-dog.json --run
./bin/generateanimal3d status /data/wuwx/generateanimal3d/runs/<任务编号>
./bin/generateanimal3d resume /data/wuwx/generateanimal3d/runs/<任务编号>
```

每个任务接受一至两个角色。可选的 `species` 与模型识别结果交叉校验，`breed` 表示已确认的犬种。当前 `corgi` 配置使用独立训练的 LoRA 精修 480 步，应用两个后爪支点的离线校准，并在腰部和髋腿最多混入 50% 的 SMAL 模板权重。其他案例默认使用 SMAL 模板权重。

```json
{
  "schema_version": 1,
  "subjects": [
    {"id": "cat", "photo": "/data/photos/cat.jpg"},
    {"id": "corgi", "photo": "/data/photos/corgi.jpg", "species": "dog", "breed": "corgi"}
  ]
}
```

使用 `resume <任务目录> --until compatibility` 可以先检查网格与模板的兼容性。恢复时会核实已完成阶段的产物哈希，并重新执行有变更的阶段及其下游。

## 角色资产包

- `character.glb` 保存身体网格、原始颜色贴图、SMAL 骨架和蒙皮。
- `skeleton.profile.json` 保存角色初始骨架、父子关系和坐标约定。
- `hair.abc` 保存三维引导曲线，`hair-anchors.npz` 保存同一网格的毛根锚点，`hair.json` 记录曲线分组和坐标规则。
- `manifest.json` 记录文件哈希、网格及骨架标识。角色 GLB 和最终 OBJ 保持三角面及面角顺序一致，毛根锚点可按 GLB 三角面索引定位。

任务的中间产物在 `inputs/`、`prepared/` 和 `outputs/`，报告在 `reports/`，每个角色的资产包位于 `exports/<角色ID>/`。角色包是动画与渲染工作流的输入。

历史 v0.2 任务按其冻结的配置恢复。其预设、动作和 Godot worker 产物仍可在原任务目录查看。
