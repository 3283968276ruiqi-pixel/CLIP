
import torch
import torch.nn as nn


def build_causal_mask(context_length):
    mask = torch.triu(
        torch.ones(context_length, context_length),
        diagonal=1
    )

    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, context_length):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim
        )

        self.positional_embedding = nn.Parameter(
            torch.randn(1, context_length, embed_dim)
        )

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                dim_feedforward=embed_dim * 4,
                batch_first=True
            ),
            num_layers=12
        )

        self.ln_final = nn.LayerNorm(embed_dim)
        self.text_projection = nn.Parameter(
            torch.randn(embed_dim, 256)
        )

    def forward(self, x):
        token_ids = x

        x = self.embedding(x)
        x = x + self.positional_embedding[:, :x.shape[1], :]

        mask = build_causal_mask(x.shape[1]).to(x.device)
        x = self.transformer(x, mask=mask)

        eot_positions = (token_ids == 99).int().argmax(dim=1)
        x = x[torch.arange(x.shape[0]), eot_positions]

        x = self.ln_final(x)
        x = x @ self.text_projection

        return x
