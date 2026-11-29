"""当前主线：共享 LLM 的提示翻译、双方向前向与三目标损失。

这是**唯一在用**的模型实现。两条后端路径都落到本文件：
  torch 后端     shared_recipe.build_recipe() 加载 HF Qwen → SharedProteinLLM
  megatron 后端  modeling/megatron.py 建 Core GPTModel → 同一个 SharedProteinLLM

建议阅读顺序：
  1. SharedProteinLLM.forward()：一批数据怎样走注释和定位两个方向。
  2. SharedProteinLLM.annotate()/localize()：区域→文字；文字→逐残基位置。
  3. SharedObjective.__call__()：三个 loss 怎样加起来。
  4. PromptTranslator.forward()：ESM 区域向量怎样变成几个 Qwen 提示向量。

形状读法：B=一批几条样本，L=蛋白长度，T=文字 token 数，K=蛋白提示数，
D=向量宽度，V=词表大小。[B,L,D] 就是每条蛋白、每个残基各有 D 个数字。

冻结基线要求 prompt_fp32=True：提示在 fp32 下算，autocast 只包住 LLM 前向。
关掉它会让 seed11 验证 NLL 从 2.29696 掉到 2.20924，无法与旧实验对齐。

旧架构（ProteinFunctionModel 等）已归档到 modeling/legacy.py，本文件不依赖它。
"""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .losses import causal_token_nll, span_bce, ranking_metrics

# ============================================================================
# 第一部分：当前共享 LLM 主线（建议先读）
# ============================================================================

class PromptTranslator(nn.Module):
    """把一个区域向量变成 K 个语言提示；仅这部分参数参与本实验的更新。"""
    def __init__(self, source_dim, target_dim, tokens):
        super().__init__()
        self.tokens, self.target_dim = tokens, target_dim
        self.net = nn.Sequential(nn.LayerNorm(source_dim), nn.Linear(source_dim, 256),
                                 nn.GELU(), nn.Linear(256, target_dim * tokens))
    def forward(self, x):
        return self.net(x).reshape(len(x), self.tokens, self.target_dim)

class AttentionRegionPooler(nn.Module):
    """给所选区域的每个残基打分，再加权汇总，保留 [B,D] 的 Translator 输入。

    score 初始为 0，所以初始权重均匀，训练后才逐渐学会重视哪些残基。
    return_weights=True 可查看 [B,L] 权重；区域外和 padding 的权重严格为 0。
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, features, mask, return_weights=False):
        """features 是逐残基特征，mask 指定允许读取的位置，空区域立即报错。"""
        if features.ndim != 3 or mask.shape != features.shape[:2]:
            raise ValueError('区域特征与掩码形状不匹配')
        selected = mask.bool()
        if not selected.any(1).all():
            raise ValueError('区域不能为空')
        safe = features.masked_fill(~selected.unsqueeze(-1), 0)
        logits = self.score(self.norm(safe)).squeeze(-1)
        weights = logits.masked_fill(~selected, -torch.inf).softmax(-1)
        pooled = (safe * weights.unsqueeze(-1)).sum(1)
        return (pooled, weights) if return_weights else pooled


class SharedProteinLLM(nn.Module):
    """把冻结的逐残基 ESM 特征接到同一个 HF 因果语言模型。"""
    def __init__(self, llm, source_dim, tokens=4, localization=False, lora_rank=0, seed=11,
                 prompt_fp32=True, region_pooling='mean'):
        super().__init__()
        self.llm = llm.requires_grad_(False)
        self.localization_enabled = localization
        self.lora_enabled = lora_rank > 0
        # 旧实验在 fp32 下算提示、只在 LLM 前向里用 bf16；保留该精度设置以便同种子对齐。
        self.prompt_fp32 = prompt_fp32
        if region_pooling not in ('mean', 'attention'):
            raise ValueError('region_pooling 只能是 mean 或 attention')
        self.region_pooling = region_pooling
        # 在加载 backbone 之后重新设种子，复用旧实验 Translator 的初始化顺序。
        torch.manual_seed(seed)
        self.translator = PromptTranslator(source_dim, llm.config.hidden_size, tokens)
        if region_pooling == 'attention':
            # 池化器不改变后续 Query/LoRA 的随机初始化顺序；旧均值模型没有新增参数。
            with torch.random.fork_rng(devices=[]):
                self.region_pooler = AttentionRegionPooler(source_dim)
        if localization:
            # region_query 是一个可学习的 <region> 连续向量，不需要改 Qwen 词表。
            self.region_query = nn.Parameter(torch.randn(1, 1, llm.config.hidden_size) * .02)
            self.residue_projection = nn.Linear(source_dim, llm.config.hidden_size)
        if self.lora_enabled:
            from peft import LoraConfig, get_peft_model
            self.llm = get_peft_model(self.llm, LoraConfig(
                r=lora_rank, lora_alpha=2*lora_rank, lora_dropout=0.,
                target_modules=['q_proj', 'v_proj'], bias='none', task_type='CAUSAL_LM'))
        self.llm.eval()

    def train(self, mode=True):
        """父模型进入训练模式时，冻结的 LLM 仍保持 eval；LoRA 模式允许适配器训练。"""
        super().train(mode)
        self.llm.train(mode if self.lora_enabled else False)
        return self

    def _prompt_context(self):
        """提示计算默认退回 fp32，与旧实验一致；autocast 只包住 LLM 前向。"""
        if not self.prompt_fp32 or not torch.is_autocast_enabled():
            return nullcontext()
        return torch.autocast(device_type='cuda', enabled=False)

    def _prompt(self, features, mask):
        """掩码均值：只汇总指定位置，再变成固定数量的提示向量。"""
        weights = mask.to(features.dtype).unsqueeze(-1)
        pooled = (features * weights).sum(1) / weights.sum(1).clamp_min(1)
        with self._prompt_context():
            return self.translator(pooled)

    def _region_prompt(self, batch):
        """优先使用已缓存好的区域均值，与旧实验的区域摘要保持同一计算方式。"""
        with self._prompt_context():
            if self.region_pooling == 'attention':
                mask = batch['region_mask'].bool() & batch['feature_mask'].bool()
                return self.translator(self.region_pooler(batch['features'], mask))
            if 'region_features' in batch:
                return self.translator(batch['region_features'])
            return self._prompt(batch['features'], batch['region_mask'])

    def annotate(self, batch):
        """区域提示 + 指令 + 参考答案；仅答案和 EOS 计算 next-token 损失。"""
        prompt = self._region_prompt(batch)
        if self.localization_enabled:
            # 联合阶段在已知区域提示后加 <region> query，其 LLM hidden 用作对比锚点。
            prompt = torch.cat([prompt, self.region_query.expand(len(prompt), -1, -1)], 1)
        embeds = self.llm.get_input_embeddings()(batch['input_ids'])
        inputs = torch.cat([prompt.to(embeds.dtype), embeds], 1)
        prefix = torch.ones(prompt.shape[:2], device=inputs.device, dtype=torch.long)
        mask = torch.cat([prefix, batch['attention_mask']], 1)
        result = self.llm(inputs_embeds=inputs, attention_mask=mask,
                          output_hidden_states=self.localization_enabled, use_cache=False)
        labels = torch.cat([torch.full(prefix.shape, -100, device=inputs.device, dtype=torch.long),
                            batch['labels']], 1)
        nll_sum, nll_count = causal_token_nll(result.logits, labels)
        output = {'nll_sum': nll_sum, 'nll_count': nll_count}
        if self.localization_enabled:
            output['region_repr'] = result.hidden_states[-1][:, prompt.shape[1]-1]
        return output

    @torch.no_grad()
    def generate_annotation(self, batch, max_new_tokens=48, pad_token_id=None, eos_token_id=None):
        """自由生成只使用蛋白区域和指令，不读取参考答案的 input_ids 或 labels。"""
        was_training = self.training
        self.eval()
        try:
            prompt = self._region_prompt(batch)
            if self.localization_enabled:
                prompt = torch.cat([prompt, self.region_query.expand(len(prompt), -1, -1)], 1)
            text = self.llm.get_input_embeddings()(batch['generation_ids'])
            inputs = torch.cat([prompt.to(text.dtype), text], 1)
            return self.llm.generate(inputs_embeds=inputs,
                attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device),
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=pad_token_id, eos_token_id=eos_token_id)
        finally:
            self.train(was_training)

    def localize(self, batch):
        """完整蛋白提示 + 已知功能文字 + <region>，预测每个残基属于该功能的概率。"""
        if not self.localization_enabled:
            raise ValueError('定位分支没有启用')
        # 此函数不读取 region_mask；完整蛋白提示对同蛋白的所有区域完全相同。
        prompt = self._prompt(batch['features'], batch['feature_mask'])
        text = self.llm.get_input_embeddings()(batch['function_ids'])
        query = self.region_query.expand(len(text), -1, -1).to(text.dtype)
        inputs = torch.cat([prompt.to(text.dtype), text, query], 1)
        ones = torch.ones(prompt.shape[:2], dtype=torch.long, device=text.device)
        mask = torch.cat([ones, batch['function_mask'], ones[:, :1]], 1)
        # query 放在 padding 后；显式位置编号让它紧跟真实功能文字，而非补齐字符。
        position = (mask.cumsum(1)-1).clamp_min(0)
        output = self.llm(inputs_embeds=inputs, attention_mask=mask, position_ids=position,
                          output_hidden_states=True, use_cache=False)
        hidden = output.hidden_states[-1]
        query_hidden = hidden[:, -1]
        residues = self.residue_projection(batch['features']).to(query_hidden.dtype)
        logits = torch.einsum('bld,bd->bl', residues, query_hidden) / math.sqrt(residues.shape[-1])
        text_hidden = hidden[:, prompt.shape[1]:-1]
        weights = batch['function_mask'].unsqueeze(-1).to(text_hidden.dtype)
        text_repr = (text_hidden*weights).sum(1)/weights.sum(1).clamp_min(1)
        return {'loc_logits': logits, 'text_repr': text_repr}

    def forward(self, batch):
        """由损失配置决定是否运行定位；两个方向复用 self.llm 和 Translator。"""
        output = self.annotate(batch)
        if self.localization_enabled:
            output.update(self.localize(batch))
        return output


def local_contrastive(region, text, protein_ids, text_keys, temperature=.07):
    """只用同蛋白、不同功能描述作 hard negatives；没有对照的样本不贡献此项。"""
    logits = F.normalize(region.float(), dim=-1) @ F.normalize(text.float(), dim=-1).T / temperature
    n = len(protein_ids)
    negative = torch.tensor([[protein_ids[i] == protein_ids[j] and text_keys[i] != text_keys[j]
                             for j in range(n)] for i in range(n)], device=logits.device)
    active = negative.any(1)
    if not active.any():
        return logits.sum()*0
    allowed = negative | torch.eye(n, device=logits.device, dtype=torch.bool)
    target = torch.arange(n, device=logits.device)[active]
    return .5*(F.cross_entropy(logits.masked_fill(~allowed, -torch.inf)[active], target)
               + F.cross_entropy(logits.T.masked_fill(~allowed.T, -torch.inf)[active], target))


class SharedObjective:
    """生成用真实 token NLL；定位用已知残基标签；局部对比可独立开启。"""
    def __init__(self, cfg):
        self.cfg = cfg
        if cfg.cycle_weight:
            raise ValueError('共享 LLM 配方不启用 cycle')

    def __call__(self, outputs, batch, cfg=None):
        cfg = self.cfg
        nll, count = outputs['nll_sum'].sum(), outputs['nll_count'].sum()
        ce = nll / count.clamp_min(1)
        loc = ctr = ce.new_zeros(())
        if cfg.localize_weight:
            loc = span_bce(outputs['loc_logits'], batch['region_mask'], batch['supervision_mask'])
        if cfg.contrastive_weight:
            ctr = local_contrastive(outputs['region_repr'], outputs['text_repr'],
                                    batch['protein_ids'], batch['text_keys'], cfg.temperature)
        loss = cfg.ce_weight*ce + cfg.localize_weight*loc + cfg.contrastive_weight*ctr
        size = len(batch['protein_ids'])
        stats = {'loss': float(loss.detach()), 'ce': float(ce.detach()),
                 'loc': float(loc.detach()), 'ctr': float(ctr.detach()),
                 'nll_per_sample': float(nll.detach())/size,
                 'tokens_per_sample': float(count)/size}
        if cfg.localize_weight:
            # 只累积原始分数与标签；AP/hit@k 是排序指标，必须等所有批次合并后再算。
            # 组标识（protein_id）要一起带着：不同蛋白的残基不能混在一起排序。
            known = batch['supervision_mask'].bool()
            logits = outputs['loc_logits'].detach().float()
            stats['_loc_scores'] = logits[known].cpu()
            stats['_loc_truth'] = batch['region_mask'].bool()[known].cpu()
            per_sample = known.sum(1).tolist()
            stats['_loc_groups'] = [pid for pid, c in zip(batch['protein_ids'], per_sample)
                                    for _ in range(int(c))]
        return loss, stats

    def weight(self, batch):
        """累积梯度按有效答案 token 数加权，保留旧生成实验的 token 均值语义。"""
        return int((batch['labels'] != -100).sum())

    def finalize(self, stats):
        """各卡归约后，用总 NLL/总 token 得到可与旧实验比较的 token_nll。"""
        stats = dict(stats)
        nll = stats.pop('nll_per_sample', 0.)
        count = stats.pop('tokens_per_sample', 0.)
        if count:
            stats['token_nll'] = nll/count
        scores, truth = stats.pop('_loc_scores', None), stats.pop('_loc_truth', None)
        groups = stats.pop('_loc_groups', None)
        if scores is not None and truth is not None and len(scores):
            # Trainer 里 accumulate 把每批张量收集成 list，这里按顺序拼回一条长向量。
            flat_s = torch.cat([t.flatten() for t in scores])
            flat_t = torch.cat([t.flatten() for t in truth])
            # accumulate 用 extend 把每批的组 id 摊平成一个扁平字符串列表，
            # 不能再按 "每批一个元素" 去两层遍历（否则会把 pid 逐字符拆开）。
            flat_g = None
            if isinstance(groups, list) and groups and not isinstance(groups[0], list):
                if len(groups) == flat_s.numel():
                    flat_g = groups
            elif isinstance(groups, list):
                flat_g = [g for part in groups for g in part]
                if len(flat_g) != flat_s.numel():
                    flat_g = None
            stats.update(ranking_metrics(flat_s, flat_t, flat_g))
        return stats

