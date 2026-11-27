# SMAL 模板检查

这个实验检查 AnimalLift 原始 OBJ 的索引拓扑，计算角色的 35 个初始关节，并保存共有模板权重。也可以核对 AnimalML3D 的猫跑步源数据。输出的 NPZ 包含关节位置、父子索引和权重，可用于生成骨架叠加图。

运行需要 Python、NumPy 和 SciPy。

```sh
python experiments/smal/inspect_case.py \
  --mesh /path/to/longhair_mesh.obj \
  --barc-model /path/to/my_smpl_SMBLD_nbj_v3.pkl \
  --motion-archive /path/to/animals_smal_joints.zip \
  --output /path/to/longhair_smal_rest.npz
```

参数来源为 [BARC 发布的 SMAL 衍生模型](https://huggingface.co/spaces/runa91/barc_gradio/tree/main/data/smal_data)和 [AnimalML3D 动作数据](https://github.com/USRC-SEA/OmniMotionGPT#animalml3d-dataset)。动作压缩包可选。两项数据各自适用其发布条款。

该程序用于静态定位、权重和动作输入检查。动作解算、GLB 装配和 Godot 播放属于后续验证。
