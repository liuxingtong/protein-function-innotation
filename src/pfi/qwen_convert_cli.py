"""离线转换/审计本地 Qwen safetensors；默认只输出报告，不复制大权重文件。"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import torch

from .qwen_conversion import QwenSpec,hf_to_megatron,megatron_to_hf
from .shared_data import file_digest


def load_hf_weights(directory):
    """按 index 读取分片，拒绝重复键；无需实例化或运行语言模型。"""
    from safetensors.torch import load_file
    directory=Path(directory)
    index=directory/'model.safetensors.index.json'
    files=sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
    state={}
    for name in files:
        part=load_file(str(directory/name),device='cpu')
        if set(state)&set(part):
            raise ValueError('safetensors 分片出现重复参数')
        state.update(part)
    return state,files


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--export',action='store_true',help='额外写 TP1/2 各 rank 的转换权重')
    args=parser.parse_args(argv)
    torch.set_num_threads(4)
    model=Path(args.model);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    spec=QwenSpec.from_config(json.loads((model/'config.json').read_text()))
    state,files=load_hf_weights(model)
    report={'model':str(model.resolve()),'spec':asdict(spec),'torch':str(torch.__version__),
            'source_sha256':{name:file_digest(model/name) for name in ['config.json',*files]},
            'checks':[],'gpu_verified':False}
    for tp in (1,2):
        parts=[hf_to_megatron(state,spec,tp,r) for r in range(tp)]
        recovered=megatron_to_hf(parts,spec)
        expected={k:v for k,v in state.items() if not (spec.tied and k=='lm_head.weight')}
        if set(expected)!=set(recovered):
            raise ValueError('反向转换的键不完整')
        wrong=[key for key in expected if not torch.equal(expected[key],recovered[key])]
        if wrong:
            raise ValueError(f'权重拼回不一致：{wrong}')
        shapes=[{k:list(v.shape) for k,v in p.items()} for p in parts]
        report['checks'].append({'tp':tp,'exact_round_trip':True,'checked_keys':len(expected),'rank_shapes':shapes})
        if args.export:
            for rank,part in enumerate(parts):
                torch.save({'weights':part,'spec':asdict(spec),'tp':tp,'rank':rank},out/f'tp{tp}-rank{rank}.pt')
        del parts,recovered
        gc.collect()
    (out/'conversion-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},ensure_ascii=False))
    print('CPU_ROUND_TRIP_OK TP1 TP2; GPU numerical alignment pending',flush=True)


if __name__=='__main__':
    main()
