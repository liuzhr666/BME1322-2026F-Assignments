"""Three randomly initialized classifiers matched to the specified parameter budget."""
import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self, widths):
        super().__init__()
        ops, cin = [], 3
        for i, cout in enumerate(widths):
            for _ in range(2):
                ops.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                            nn.BatchNorm2d(cout), nn.ReLU()])
                cin = cout
            if i < 2:
                ops.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*ops)
        self.head = nn.Linear(cin, 7)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(-2, -1)))


class Encoder(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.before_attention = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.before_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Linear(2*dim, dim))

    def forward(self, x, weights):
        norm = self.before_attention(x)
        a, w = self.attention(norm, norm, norm, need_weights=weights, average_attn_weights=True)
        x = x + a
        return x + self.mlp(self.before_mlp(x)), w


class ViT(nn.Module):
    def __init__(self, dim, depth, heads, patch, position):
        super().__init__()
        self.embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1+(28//patch)**2, dim))
        self.layers = nn.ModuleList(Encoder(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 7)
        nn.init.trunc_normal_(self.pos_embed, std=.02)
        nn.init.trunc_normal_(self.cls, std=.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=.02)
                nn.init.zeros_(layer.bias)
        if not position:
            self.pos_embed.detach().zero_()
            self.pos_embed.requires_grad_(False)

    def forward(self, x, return_attention=False):
        patches = self.embed(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(len(x), -1, -1), patches), 1) + self.pos_embed
        attention = []
        for layer in self.layers:
            x, w = layer(x, return_attention)
            if return_attention:
                attention.append(w)
        logits = self.head(self.norm(x)[:, 0])
        return (logits, attention) if return_attention else logits


def config(name, wide=False, position=True):
    return {"mlp": dict(name=name, hidden=512 if wide else 256),
            "cnn": dict(name=name, widths=[48, 96, 192]),
            "vit": dict(name=name, dim=128, depth=4, heads=4, patch=4, position=position)}[name]


def build(cfg):
    name = cfg["name"]
    kw = {k: v for k, v in cfg.items() if k != "name"}
    if name == "cnn":
        return CNN(**kw)
    if name == "vit":
        return ViT(**kw)
    if name != "mlp":
        raise ValueError(name)
    h = kw["hidden"]
    return nn.Sequential(nn.Flatten(), nn.Linear(2352, h), nn.BatchNorm1d(h), nn.ReLU(),
                         nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, 7))
