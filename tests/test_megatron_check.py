"""验收脚本本身的 CPU 边界测试，不代表真实 Core 内核验收。"""
from copy import deepcopy
import torch
from pfi.megatron_qwen_check import compare,step_and_restore
from pfi.megatron_qwen import MegatronQwenAdapter
from pfi.qwen_conversion import QwenSpec
from pfi.shared_llm import SharedProteinLLM
from test_megatron_adapter import GPTBoundary


def test_shared_model_adapter_step_restore_and_comparison(tmp_path):
    adapter=MegatronQwenAdapter(GPTBoundary(),QwenSpec(8,4,2,12,1,16),1)
    model=SharedProteinLLM(adapter,8,tokens=2,seed=11)
    data={'region_features':torch.randn(2,8),'input_ids':torch.tensor([[2,3,4],[2,5,0]]),
          'labels':torch.tensor([[-100,3,4],[-100,5,-100]]),
          'attention_mask':torch.tensor([[1,1,1],[1,1,0]])}
    result=step_and_restore(model,data,tmp_path/'checkpoint.pt')
    assert result['restore_max_abs']==0
    assert result['optimizer_restore_max_abs']==0
    assert all(x['passed'] for x in compare(result,result,1e-6,1e-6).values())
    bad=deepcopy(result);bad['prompt_grad']+=.1
    assert not compare(bad,result,1e-6,1e-6)['prompt_grad']['passed']


def test_comparison_reports_relative_error_and_failure_fraction_without_relaxing_gate():
    base={'valid_logits':torch.tensor([0.,1000.]),'loss':torch.tensor(1.),
          'prompt_grad':torch.tensor([1.,2.]),'translator_grad':{'weight':torch.tensor([1.,2.])},
          'updated_translator':{'weight':torch.tensor([1.,2.])}}
    actual=deepcopy(base);actual['valid_logits'][0]=.001
    report=compare(actual,base,1e-4,1e-3)['valid_logits']
    assert report['passed'] is False
    assert report['compared_elements']==2
    assert report['failed_elements']==1
    assert report['failed_fraction']==.5
    assert abs(report['relative_l2']-1e-6)<1e-10
