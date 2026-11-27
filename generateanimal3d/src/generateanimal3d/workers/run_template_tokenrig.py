from pathlib import Path
import copy,json,os,random,sys,time,traceback,hashlib
from _context import B, BASE, CONFIG, ANIMALS
SOURCE=Path(CONFIG['tokenrig']['source'])
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
sys.path.insert(0,str(SOURCE));os.chdir(SOURCE)
(B/'results').mkdir(exist_ok=True)
report={'completed':False,'model':'SkinTokens / TokenRig','profile':CONFIG['binding_preset']['id'],
        'scope':'One skin prediction on shared canonical template, reused by identical vertex indices on both generated meshes.',
        'baseline_weights_used':False}
try:
    import numpy as np,torch
    from omegaconf import OmegaConf
    from src.model.tokenrig import TokenRig
    from src.rig_package.info.asset import Asset
    from src.tokenizer.spec import TokenizeInput
    data=np.load(B/'inputs/mesh_skeleton.npz')
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    assert torch.cuda.mem_get_info()[0]>4*1024**3
    ready=json.loads((SOURCE.parent/'reports/weights-ready.json').read_text());assert ready['passed']
    for item in ready['files']:
        with (SOURCE/item['file']).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        assert actual==item['sha256']
    started=time.time()
    ckpt=SOURCE/'experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt'
    checkpoint=torch.load(ckpt,map_location='cpu',weights_only=False)
    cfg=copy.deepcopy(checkpoint['hyper_parameters']['model_config'])
    if OmegaConf.is_config(cfg):cfg=OmegaConf.to_container(cfg,resolve=True)
    cfg['pretrained_vae']=str(SOURCE/'experiments/skin_vae_2_10_32768/last.ckpt')
    del checkpoint
    model=TokenRig.load_from_system_checkpoint(str(ckpt),model_config=cfg,strict=True).eval().cuda()
    asset=Asset.from_data(vertices=data['vertices'].copy(),faces=data['faces'].copy(),
                         vertex_normals=data['normals'].copy(),joints=data['joints'].copy(),
                         parents=data['parents'].copy(),joint_names=data['names'].tolist(),matrix_world=np.eye(4))
    original=set(asset.joint_names)
    transform=model.get_predict_transform();assert not transform.vertex_groups
    transform.apply(asset)
    assert set(asset.joint_names)==original and np.array_equal(asset.faces,data['faces'])
    token_input=TokenizeInput(joints=asset.joints,parents=asset.parents.tolist(),joint_names=asset.joint_names,cls=asset.cls)
    tokens=model.tokenizer.tokenize(token_input)
    decoded=model.tokenizer.detokenize(tokens)
    assert decoded.J==len(data['names']) and np.array_equal(decoded.parents,asset.parents)
    np.savez_compressed(B/'results/model_condition.npz',sampled_vertices=asset.sampled_vertices,
                        full_vertices=asset.vertices,input_joints=asset.joints,parents=asset.parents,names=np.array(asset.joint_names))
    report['load_and_prepare_s']=time.time()-started
    started=time.time();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result=model.generate(vertices=torch.tensor(asset.sampled_vertices,dtype=torch.float32,device='cuda'),
            normals=torch.tensor(asset.sampled_normals,dtype=torch.float32,device='cuda'),skeleton_tokens=tokens,
            max_length=2048,top_k=5,top_p=.95,temperature=1.,repetition_penalty=2.,num_return_sequences=1,num_beams=10,do_sample=True)
    torch.cuda.synchronize()
    assert result.skin_pred is not None
    ids=result.output_ids.detach().cpu().numpy();assert np.array_equal(ids[:len(tokens)],tokens)
    skin=result.skin_pred.detach().float().cpu().numpy()
    assert skin.shape==(len(asset.sampled_vertices),len(data['names'])) and np.isfinite(skin).all()
    np.savez_compressed(B/'results/predicted_weights.npz',sampled_vertices=asset.sampled_vertices,
        full_vertices=asset.vertices,weights=skin,column_names=np.array(asset.joint_names),parents=asset.parents)
    report.update(completed=True,prediction_seconds=time.time()-started,weight_shape=list(skin.shape),
                  bones=len(data['names']),peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                  source_revision='273b691d35989d71cd17ff2895fdc735097b92d1',gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
except Exception:
    report['error']=traceback.format_exc();traceback.print_exc()
finally:
    (B/'reports/tokenrig.json').write_text(json.dumps(report,indent=2))
    print('TOKENRIG_RESULT',json.dumps(report),flush=True)
if not report['completed']:sys.exit(1)
