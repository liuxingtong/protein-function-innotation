import torch
from pfi.prompt_experiment import mismatched_indices, shifted_labels, PromptTranslator

def test_mismatch_excludes_same_protein_and_same_text():
    indices=mismatched_indices(['a','b','c','d'],['x','y','x','y'],11)
    assert sorted(indices)==list(range(4))
    for i,j in enumerate(indices):
        assert ['a','b','c','d'][i]!=['a','b','c','d'][j]
        assert ['x','y','x','y'][i]!=['x','y','x','y'][j]

def test_shifted_target_ignores_prompt_and_padding():
    labels=shifted_labels(torch.tensor([[3,4,5,0]]),torch.tensor([[1,1,1,0]]),2)
    assert labels.tolist()==[[-100,-100,-100,4,5,-100]]

def test_translator_receives_gradient():
    model=PromptTranslator(8,12,2)
    x=model(torch.ones(3,8))
    assert x.shape==(3,2,12)
    x.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
