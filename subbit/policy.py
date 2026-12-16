"""Reference policy. Load all 500 tensors and explicitly run FP32 arithmetic."""
import torch
from safetensors.torch import load_file
from .assets import auxiliary,checkpoint
from .observations import collect,normalise


def prepare(root,cfg,device):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.configs.policies import PreTrainedConfig
    from transformers.modeling_utils import no_init_weights
    file = checkpoint(root)
    model_dir,processor = auxiliary(root)
    data = collect(root,cfg)
    spec = PreTrainedConfig.from_pretrained(str(model_dir))
    if (spec.chunk_size,spec.n_action_steps,spec.num_steps,spec.num_vlm_layers)!=(50,10,10,16):
        raise ValueError('Unexpected SmolVLA configuration')
    spec.device = str(device)
    spec.load_vlm_weights = False
    spec.vlm_model_name = str(processor.resolve())
    with no_init_weights():
        policy = SmolVLAPolicy(spec)
    policy.load_state_dict(load_file(file),strict=True)
    policy.requires_grad_(False).float().eval().to(device)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    stats = normalise(data,model_dir,tokenizer,cfg['seed'])
    return policy, data, stats


@torch.no_grad()
def predict(policy,item,device):
    policy.reset()
    batch = {k:v.to(device) for k,v in item['batch'].items()}
    action = policy.predict_action_chunk(batch, noise=item['noise'].to(device).clone())
    if action.shape != (1,50,7) or not torch.isfinite(action).all():
        raise ValueError("Invalid action chunk")
    return action[0].float().cpu()
