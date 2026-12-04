
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, image_size, patch_size, in_channels, embed_dim):
        super().__init__()

        self.patch_embed = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.class_embedding = nn.Parameter(
            torch.randn(1, 1, embed_dim)
        )

        self.positional_embedding = nn.Parameter(
            torch.randn(
                1,
                (image_size // patch_size) ** 2 + 1,
                embed_dim
            )
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=12,
                dim_feedforward=embed_dim * 4,
                batch_first=True
            ),
            num_layers=12
        )

        self.ln_post = nn.LayerNorm(embed_dim)
        self.projection = nn.Parameter(
            torch.randn(embed_dim, 256)
        )

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        class_token = self.class_embedding.expand(
            x.shape[0], -1, -1
        )
        x = torch.cat([class_token, x], dim=1)

        x += self.positional_embedding
        x = self.transformer(x)

        x = x[:, 0, :]
        x = self.ln_post(x)
        x = x @ self.projection

        return x
