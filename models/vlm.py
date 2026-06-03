import torch
from torch import nn
from transformers import GPT2LMHeadModel

class VisionLanguageProjector(nn.Module):
    def __init__(self, vision_dim, text_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vision_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim)
        )
        
    def forward(self, x):
        return self.net(x)

class SeeMoreVLM(nn.Module):
    def __init__(self, vision_encoder, language_model_name="gpt2"):
        super().__init__()
        self.vision_encoder = vision_encoder 
        self.language_model = GPT2LMHeadModel.from_pretrained(language_model_name)
        vision_dim = vision_encoder.class_embedding.size(-1)
        self.projector = VisionLanguageProjector(vision_dim, self.language_model.config.hidden_size)
        
    def forward(self, images, input_ids, attention_mask=None):
        image_features = self.vision_encoder.get_features(images) 
        visual_embeds = self.projector(image_features) 
        
        text_embeds = self.language_model.transformer.wte(input_ids)
        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)

        if attention_mask is not None:
            visual_attention = torch.ones(
                attention_mask.size(0),
                visual_embeds.size(1),
                dtype=attention_mask.dtype,
                device=attention_mask.device
            )
            attention_mask = torch.cat([visual_attention, attention_mask], dim=1)
        
        outputs = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        return outputs.logits
