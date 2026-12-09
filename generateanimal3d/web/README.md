# 内网工作台

工作台的两个入口分别调用现有的 GenerateAnimal3D 工作流与 Wan 2.2 图生视频。浏览器直接打开中央模型视窗，可旋转、缩放和显示骨架。猫和狗的跑步动作按识别类别匹配。新生成的角色可下载 GLB 和毛束等配套资产。

「3D 角色」工作区依次包含「生成 3D 资产」「毛发」「动画」三页，共用当前角色。毛发页使用站姿查看与切换毛发；动画页选择和播放预置动作，沿用当前毛发显示状态。右侧「我的资产」列出当前浏览器生成成功的角色，进行中和失败的任务单独保留。

## 运行

在部署目录准备 FastAPI、Uvicorn、Pillow 和 python-multipart。将 Three.js 0.180.0 npm 包中的 `build/` 和 `examples/jsm/` 放到 `web-deps/three/`，保留许可证。可以通过 `GANIMAL_WEB_VENDOR` 指定其他本地路径。

```sh
sh web/start.sh
```

`GANIMAL_WEB_PORT` 默认是 18080。部署在反向代理后时，转发原始 Host，并允许至少 11 MB 的请求体。通过 `GET /health` 检查服务及主要依赖。队列与上传照片保存在 `web-runs/`，只允许一个服务进程访问该队列。已有 GPU 锁协调不同工作流的 GPU 使用。可用环境变量包括 `GANIMAL_WEB_DATA`、`GANIMAL_WEB_CONFIG`、`GANIMAL_VIDEO_PYTHON` 和 `GANIMAL_VIDEO_MODEL`。

在 `web-runs/samples/corgi/` 和 `web-runs/samples/longhair/` 中部署已获准展示的 `character.glb`、`generated.mp4`，以及各自的 `model-photo.jpg`、`video-photo.jpg`、`model-poster.jpg` 和 `video-poster.jpg`。同浏览器的任务历史通过会话 Cookie 隔离。

## 预置跑步动作

发布已验收的猫和柯基跑步版本时，在服务器本地执行以下命令。输入的工作流任务应是制作这两个动作时的参考角色任务。

```sh
python web/encode_motion.py studies/motion-preview-20261202 \
  studies/model-build-20261201/runs/job-20261201-140602-ce419b38 web-runs/motions
```

新生成的 GLB 使用独立动作轨道。浏览器核对 SMAL 版本、关节名称和层级，播放局部旋转并按角色自身的离地高度放置原地跑步循环。示例 GLB 仍可播放已烘焙的跑步片段。毛发使用回放时的蒙皮位置更新，下载的角色包继续沿用独立动作工作流。

## Three.js 毛发预览

角色导出后，`encode_groom.py` 用 Blender 读取 `hair.abc`，按 `hair-anchors.npz` 核对曲线根点和 GLB 三角面。按毛发组抽样并保存三角面索引、重心权重和局部曲线偏移，生成网页视图专用的 `web-hair.bin`。浏览器取蒙皮后三角面的三个顶点重新计算毛根和毛束方向，并沿用角色颜色贴图。这个二进制缓存随每个角色的 GLB 分开加载。

为已有示例生成缓存时，向编码器传入原始角色包和实际在网页播放的 GLB。带烘焙动作的 GLB 也须通过根点检查。

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python web/encode_groom.py -- /abs/asset-package /abs/character.glb /abs/web-hair.bin
```
