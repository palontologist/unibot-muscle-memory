"""Muscle Memory: a Looped Transformer motor policy for UniBot-V1.

Same thesis as LoopedInstinctModel, applied to actuation instead of tool
routing: one shared block, iterated `num_loops` times, so "depth" is a
compute dial rather than a pile of parameters. Each pass refines the action
chunk the way the instinct model refined its heuristic — iterative
squeezing of a motor plan out of observation tokens.

Token sequence fed to the looped trunk:

    [ACT] [LANG...] [PROPRIO x H] [VISION patches, optional]

Outputs:
    action chunk: (action_chunk_size, 16) = 7 left joints + 7 right joints
                  + left gripper + right gripper, in normalized units
    confidence:   scalar in (0, 1) — the instinct gate. High = reflex
                  (execute the full chunk), low = replan early / more loops.

Parameter budget at defaults (no vision): ~0.4M.
"""

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.instinct_model import TransformerBlock  # noqa: E402

# action/state layout shared with the LeRobot G1_Dex1 datasets
STATE_DIM = 16  # 7 left + 7 right joints, 2 grippers


def hash_tokens(text: str, vocab_size: int, max_tokens: int) -> list[int]:
    """Deterministic word-hash tokenization (no external tokenizer).

    Same string always maps to the same token ids, on any machine, so the
    checkpoint stays portable to the eval robot.
    """
    words = "".join(c if c.isalnum() else " " for c in text.lower()).split()
    ids = []
    for w in words[:max_tokens]:
        h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "big")
        ids.append(h % vocab_size)
    while len(ids) < max_tokens:
        ids.append(0)  # pad id
    return ids


class MuscleMemoryPolicy(nn.Module):
    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = STATE_DIM,
        action_chunk_size: int = 8,
        proprio_horizon: int = 4,  # frames of state history, incl. current
        lang_vocab: int = 4096,
        lang_max_tokens: int = 12,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_loops: int = 4,
        use_vision: bool = False,
        num_cameras: int = 2,
        image_size: int = 128,
        patch_size: int = 16,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_chunk_size = action_chunk_size
        self.proprio_horizon = proprio_horizon
        self.lang_vocab = lang_vocab
        self.lang_max_tokens = lang_max_tokens
        self.use_vision = use_vision
        self.num_cameras = num_cameras
        self.image_size = image_size
        self.patch_size = patch_size

        self.lang_embed = nn.Embedding(lang_vocab + 1, embed_dim, padding_idx=0)

        # one token per stacked proprio frame (proprio_horizon incl. current)
        self.proprio_embed = nn.Linear(state_dim, embed_dim)
        self.proprio_pos = nn.Embedding(proprio_horizon, embed_dim)

        if use_vision:
            num_patches = (image_size // patch_size) ** 2
            self.vision_proj = nn.Linear(3 * patch_size * patch_size, embed_dim)
            self.vision_cam_embed = nn.Embedding(num_cameras, embed_dim)
            self.vision_pos = nn.Embedding(num_patches, embed_dim)

        self.act_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.act_query, std=0.02)

        # THE looped trunk: a single block reused num_loops times
        self.looped_block = TransformerBlock(embed_dim, num_heads)
        self.loop_embed = nn.Embedding(num_loops, embed_dim)
        self.ln_final = nn.LayerNorm(embed_dim)

        self.action_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, action_chunk_size * action_dim),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def _tokens(self, lang_ids, proprio, frames=None):
        B = proprio.shape[0]
        device = proprio.device

        parts = [self.act_query.expand(B, -1, -1)]

        lang = self.lang_embed(lang_ids)  # (B, L, D)
        parts.append(lang)

        prop = self.proprio_embed(proprio)  # (B, H, D)
        prop = prop + self.proprio_pos.weight
        parts.append(prop)

        if self.use_vision:
            # Vision is a supporting tool: if frames are unavailable, degrade
            # gracefully to a proprio/language reflex (zero visual tokens) rather
            # than breaking the control loop.
            if frames is None:
                frames = torch.zeros(
                    B, self.num_cameras, 3, self.image_size, self.image_size,
                    device=device, dtype=prop.dtype,
                )
            # frames: (B, num_cameras, 3, image_size, image_size) in [0,1]
            p = self.patch_size
            patches = frames.unfold(3, p, p).unfold(4, p, p)  # (B,C,3,hp,wp,p,p)
            hp, wp = patches.shape[3], patches.shape[4]
            patches = patches.permute(0, 1, 3, 4, 2, 5, 6).reshape(
                B, self.num_cameras, hp * wp, 3 * p * p
            )
            v = self.vision_proj(patches)
            cam_idx = torch.arange(self.num_cameras, device=device)
            v = v + self.vision_cam_embed(cam_idx)[None, :, None, :]
            v = v + self.vision_pos.weight[None, None]
            parts.append(v.reshape(B, self.num_cameras * hp * wp, -1))

        return torch.cat(parts, dim=1)

    def forward(self, lang_ids, proprio, frames=None, extra_loops: int = 0):
        """extra_loops lets the gate spend more refinement on low-confidence
        situations at inference — deliberation as a runtime knob."""
        x = self._tokens(lang_ids, proprio, frames)

        num_loops = self.loop_embed.num_embeddings + extra_loops
        for i in range(num_loops):
            x = x + self.loop_embed.weight[min(i, self.loop_embed.num_embeddings - 1)]
            x = self.looped_block(x)

        act_token = self.ln_final(x[:, 0])  # [ACT] query token
        chunk = self.action_head(act_token).view(
            -1, self.action_chunk_size, self.action_dim
        )
        confidence = self.confidence_head(act_token)
        return chunk, confidence

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = MuscleMemoryPolicy()
    print(f"MuscleMemoryPolicy (no vision): {model.count_params():,} params")

    lang = torch.randint(1, 4096, (2, 12))
    prop = torch.randn(2, 4, 16)
    chunk, conf = model(lang, prop)
    print(f"chunk: {tuple(chunk.shape)}  confidence: {conf.flatten().tolist()}")

    vis_model = MuscleMemoryPolicy(use_vision=True)
    frames = torch.rand(2, 2, 3, 128, 128)
    chunk, conf = vis_model(lang, prop, frames)
    print(f"with vision: {vis_model.count_params():,} params, chunk {tuple(chunk.shape)}")
