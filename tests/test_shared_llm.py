"""使用随机初始化的小 Qwen 测接口，不下载权重、不当作效果实验。"""
import copy

import pytest
import torch
from torch.nn import functional as F
pytest.importorskip('transformers')
from transformers import Qwen2Config, Qwen2ForCausalLM


def backbone():
    torch.manual_seed(4)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2,
                                      num_key_value_heads=2, attention_dropout=0.))


def batch():
    return {'features': torch.randn(2, 5, 8),
            'feature_mask': torch.ones(2, 5, dtype=torch.bool),
            'region_mask': torch.tensor([[1., 0, 0, 0, 0], [0., 1, 0, 0, 0]]),
            'supervision_mask': torch.ones(2, 5, dtype=torch.bool),
            'input_ids': torch.tensor([[1, 2, 3, 4], [1, 2, 5, 0]]),
            'attention_mask': torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
            'labels': torch.tensor([[-100, -100, 3, 4], [-100, -100, 5, -100]]),
            'function_ids': torch.tensor([[6, 7, 0], [8, 9, 10]]),
            'function_mask': torch.tensor([[1, 1, 0], [1, 1, 1]]),
            'protein_ids': ['a', 'a'], 'text_keys': ['zinc', 'calcium']}


def test_frozen_baseline_only_translator_gets_gradients_and_lm_stays_eval():
    from pfa.shared_llm import SharedProteinLLM, SharedObjective
    from pfa.config import LossConfig
    model = SharedProteinLLM(backbone(), 8, tokens=2, seed=11)
    model.train()
    assert not model.llm.training
    cfg = LossConfig(contrastive_weight=0, localize_weight=0)
    loss, stats = SharedObjective(cfg)(model(batch()), batch())
    loss.backward()
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(name.startswith('translator.') for name in trainable)
    assert all(p.grad is None for p in model.llm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.translator.parameters())


def test_annotation_matches_old_teacher_forcing_nll():
    from pfa.shared_llm import SharedProteinLLM
    model = SharedProteinLLM(backbone(), 8, tokens=2, seed=11)
    data = batch()
    out = model(data)
    region = (data['features'] * data['region_mask'][..., None]).sum(1) / data['region_mask'].sum(1, keepdim=True)
    prompt = model.translator(region)
    inputs = torch.cat([prompt, model.llm.get_input_embeddings()(data['input_ids'])], 1)
    mask = torch.cat([torch.ones(2, 2), data['attention_mask']], 1)
    logits = model.llm(inputs_embeds=inputs, attention_mask=mask, use_cache=False).logits
    labels = torch.cat([torch.full((2, 2), -100), data['labels']], 1)
    old = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:], ignore_index=-100)
    torch.testing.assert_close(out['nll_sum'].sum() / out['nll_count'].sum(), old)
    assert out['nll_count'].tolist() == [2, 1]


def test_shared_localization_cannot_see_target_region():
    from pfa.shared_llm import SharedProteinLLM
    model = SharedProteinLLM(backbone(), 8, tokens=2, localization=True, seed=11).eval()
    data = batch()
    first = model.localize(data)['loc_logits']
    # 目标标签改变、甚至删除，都不能影响定位结果。
    data.pop('region_mask')
    data.pop('supervision_mask')
    second = model.localize(data)['loc_logits']
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first.shape == (2, 5)
    assert not hasattr(model, 'text_tower')


def test_hard_contrastive_uses_same_protein_different_functions():
    from pfa.shared_llm import local_contrastive
    z = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
    text = z.clone()
    value = local_contrastive(z, text, ['a', 'a', 'b'], ['zinc', 'calcium', 'other'], .1)
    # 只有前两项互为 hard negative，跨蛋白第三项不进入这个局部目标。
    expected = F.cross_entropy(torch.tensor([[10., 0.], [0., 10.]]), torch.arange(2))
    torch.testing.assert_close(value, expected)


def test_lora_adds_only_adapter_parameters_and_receives_gradients():
    pytest.importorskip('peft')
    from pfa.shared_llm import SharedProteinLLM
    model = SharedProteinLLM(backbone(), 8, tokens=2, lora_rank=2, seed=11)
    model.train()
    out = model(batch())
    (out['nll_sum'].sum()/out['nll_count'].sum()).backward()
    llm_trainable = [(n, p) for n, p in model.llm.named_parameters() if p.requires_grad]
    assert llm_trainable and all('lora_' in n for n, _ in llm_trainable)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for _, p in llm_trainable)


def test_joint_objective_updates_shared_localization_parameters():
    from pfa.shared_llm import SharedProteinLLM, SharedObjective
    from pfa.config import LossConfig
    model = SharedProteinLLM(backbone(), 8, tokens=2, localization=True, seed=11)
    data = batch()
    loss, stats = SharedObjective(LossConfig())(model(data), data)
    loss.backward()
    assert model.region_query.grad.abs().sum()>0
    assert model.residue_projection.weight.grad.abs().sum()>0
    assert stats['loc'] > 0 and stats['ctr'] > 0
    assert all(p.grad is None for p in model.llm.parameters())


def test_contrastive_region_is_llm_query_hidden_state():
    from pfa.shared_llm import SharedProteinLLM
    model = SharedProteinLLM(backbone(), 8, tokens=2, localization=True, seed=11).eval()
    data = batch()
    outputs = model(data)
    region = (data['features']*data['region_mask'][...,None]).sum(1)/data['region_mask'].sum(1,keepdim=True)
    prompt = model.translator(region)
    query = model.region_query.expand(2,-1,-1)
    embeds = model.llm.get_input_embeddings()(data['input_ids'])
    hidden = model.llm(inputs_embeds=torch.cat([prompt, query, embeds],1),
                       attention_mask=torch.cat([torch.ones(2,3),data['attention_mask']],1),
                       output_hidden_states=True,use_cache=False).hidden_states[-1]
    torch.testing.assert_close(outputs['region_repr'], hidden[:,2])


def test_free_generation_uses_instruction_not_reference_answer():
    from pfa.shared_llm import SharedProteinLLM
    model = SharedProteinLLM(backbone(), 8, tokens=2, seed=11).eval()
    data = batch()
    data['generation_ids'] = torch.tensor([[1,2],[1,2]])
    first = model.generate_annotation(data,max_new_tokens=2,pad_token_id=0,eos_token_id=31)
    data['input_ids'].fill_(20)
    data['labels'].fill_(21)
    second = model.generate_annotation(data,max_new_tokens=2,pad_token_id=0,eos_token_id=31)
    torch.testing.assert_close(first,second,rtol=0,atol=0)
