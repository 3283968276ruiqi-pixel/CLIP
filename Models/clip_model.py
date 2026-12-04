import torch
import torch.nn as nn
class CLIP(nn.Module):
    def __init__(self):
        super().__init__()

        self.image_encoder = PatchEmbedding(
            image_size=224,
            patch_size=16,
            in_channels=3,
            embed_dim=768
        )

        self.text_encoder = TokenEmbedding(
            vocab_size=10000,
            embed_dim=512,
            context_length=77
        )

        self.logit_scale = nn.Parameter(
            torch.tensor(1 / 0.07).log()
        )

    def forward(self, images, token_ids):
        image_features = self.image_encoder(images)
        text_features = self.text_encoder(token_ids)

        image_features = image_features / image_features.norm(
            dim=-1, keepdim=True
        )
        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        )

        logits_per_image = (
            self.logit_scale.exp()
            * image_features @ text_features.T
        )

        logits_per_text = logits_per_image.T

        return logits_per_image, logits_per_text
                    
