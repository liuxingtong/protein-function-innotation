"""兼容导入必须指向同一个实现，调试时不出现两份模型或损失。"""
def test_all_public_models_and_losses_share_one_implementation():
    import pfa.modeling as central
    from pfa import model,losses,shared_llm,megatron_qwen,prompt_experiment,experiments
    groups={model:['TinyEncoder','ESM2Encoder','TextTower','RegionPooler','MLPTranslator',
                   'QFormerTranslator','TinyDecoder','HFDecoder','MegatronDecoder',
                   'LocalizeHead','ProteinFunctionModel','build_encoder','build_decoder','build_translator'],
            losses:['annotation_ce','info_nce','span_bce','compute_loss'],
            shared_llm:['SharedProteinLLM','SharedObjective','local_contrastive'],
            megatron_qwen:['MegatronQwenAdapter','build_megatron_qwen','load_converted'],
            prompt_experiment:['PromptTranslator','shifted_labels','causal_token_nll'],
            experiments:['GroundingLocator']}
    for module,names in groups.items():
        for name in names:
            assert getattr(module,name) is getattr(central,name)


def test_shared_loss_uses_central_function_when_debugging(monkeypatch):
    import torch
    import pfa.modeling.shared as shared_module
    from pfa.shared_llm import SharedObjective
    from pfa.config import LossConfig
    cfg=LossConfig(contrastive_weight=0)
    # span_bce 的实现在 pfa.modeling.losses；SharedObjective 通过 from .losses
    # import 绑定到本地名字，因此打补丁要打在 shared 模块的引用上，旧入口才立即跟变。
    assert shared_module.span_bce is __import__('pfa.modeling.losses',fromlist=['x']).span_bce
    monkeypatch.setattr(shared_module,'span_bce',lambda *args:torch.tensor(7.))
    outputs={'nll_sum':torch.tensor([2.]),'nll_count':torch.tensor([1]),'loc_logits':torch.zeros(1,2)}
    batch={'region_mask':torch.ones(1,2),'supervision_mask':torch.ones(1,2,dtype=torch.bool),'protein_ids':['p']}
    loss,stats=SharedObjective(cfg)(outputs,batch)
    assert stats['loc']==7.
    assert loss.item()==5.5


def test_causal_token_loss_counts_only_supervised_next_tokens():
    import math
    import torch
    from pfa.modeling import causal_token_nll
    logits=torch.zeros(1,4,4,requires_grad=True)
    labels=torch.tensor([[-100,-100,2,-100]])
    sums,counts=causal_token_nll(logits,labels)
    assert counts.tolist()==[1]
    torch.testing.assert_close(sums,torch.tensor([math.log(4.)]))
    sums.sum().backward()
    assert logits.grad[0,1].abs().sum()>0
    assert logits.grad[0,[0,2,3]].abs().sum()==0
