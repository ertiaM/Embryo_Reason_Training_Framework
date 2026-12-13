# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn.functional as F

from ...extras.constants import IGNORE_INDEX


def teaching_forcing_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    think_end_id: int,
    answer_end_ids: list[int],
    answer_weight: float = 1.0,
) -> torch.Tensor:
    """Average each example's mean thinking CE + answer_weight * mean answer CE.

    Thinking includes </think>. Answer includes everything after </think>,
    including whitespace, answer tags and the assistant EOS. Prompt and padding
    labels must be IGNORE_INDEX. Only complete, single-turn train_v11 targets are
    supported; malformed/truncated targets raise instead of changing objectives.
    """
    labels = labels.to(logits.device)
    targets = labels[:, 1:]
    valid = targets.ne(IGNORE_INDEX)
    ends = targets.eq(think_end_id)
    if not torch.all(ends.sum(-1) == 1):
        raise ValueError(
            "`teaching_forcing` requires exactly one supervised </think> per example; check cutoff_len/data."
        )

    # The closing thinking token itself belongs to thinking, not answer.
    answer_mask = valid & (ends.cumsum(-1) - ends.long()).gt(0)
    think_mask = valid & ~answer_mask
    if not torch.all(think_mask.any(-1) & answer_mask.any(-1)):
        raise ValueError("`teaching_forcing` requires nonempty thinking and answer spans; check cutoff_len.")

    # Detect an answer truncated after </think> as well as a truncated thinking.
    width = len(answer_end_ids)
    if width == 0 or targets.size(-1) < width:
        raise ValueError("`teaching_forcing` requires a complete </answer> tag; check cutoff_len.")
    closing = targets.new_tensor(answer_end_ids)
    matches = targets.unfold(-1, width, 1).eq(closing).all(-1)
    matches &= answer_mask.unfold(-1, width, 1).all(-1)
    if not torch.all(matches.sum(-1) == 1):
        raise ValueError(
            "`teaching_forcing` requires exactly one complete </answer> after </think>; check cutoff_len/data."
        )

    # Cast only supervised logits to fp32 (video/prompt tokens can be very long).
    token_losses = F.cross_entropy(logits[:, :-1][valid].float(), targets[valid], reduction="none")
    row_ids = torch.arange(targets.size(0), device=targets.device)[:, None].expand_as(targets)[valid]
    think_tokens = think_mask[valid]
    answer_tokens = answer_mask[valid]
    think_sums = token_losses.new_zeros(targets.size(0)).scatter_add(0, row_ids, token_losses * think_tokens)
    answer_sums = token_losses.new_zeros(targets.size(0)).scatter_add(0, row_ids, token_losses * answer_tokens)
    return (think_sums / think_mask.sum(-1) + answer_weight * answer_sums / answer_mask.sum(-1)).mean()
