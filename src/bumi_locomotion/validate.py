"""Check gait reward behavior on the CPU without starting a simulator."""

import torch

from .reward_math import (
    normalized_exp_progress,
    normalized_exp_vector_progress,
    scheduled_contact_score,
)


def main() -> None:
    commands = torch.tensor([0.15, 0.40, -0.40, 0.75])
    stationary = torch.zeros_like(commands)
    perfect = torch.ones_like(commands)
    torch.testing.assert_close(normalized_exp_progress(stationary, commands, 0.35), stationary)
    torch.testing.assert_close(normalized_exp_progress(commands, commands, 0.35), perfect)
    torch.testing.assert_close(normalized_exp_progress(-commands, commands, 0.35), stationary)

    forward = torch.tensor([[0.40, 0.0]])
    lateral = torch.tensor([[0.0, 0.40]])
    torch.testing.assert_close(normalized_exp_vector_progress(forward, forward, 0.35), torch.ones(1))
    torch.testing.assert_close(normalized_exp_vector_progress(lateral, forward, 0.35), torch.zeros(1))

    phase = torch.tensor([0.0, 0.25, 0.50, 0.75])
    left_contact = torch.tensor([1.0, 1.0, 1.0, 0.0])
    right_contact = torch.tensor([1.0, 0.0, 1.0, 1.0])
    torch.testing.assert_close(scheduled_contact_score(left_contact, right_contact, phase), perfect)
    torch.testing.assert_close(scheduled_contact_score(stationary, stationary, phase), stationary)
    torch.testing.assert_close(
        scheduled_contact_score(perfect, perfect, phase),
        torch.tensor([1.0, 0.0, 1.0, 0.0]),
    )
    print("Passed all CPU checks for velocity tracking and alternating foot contacts.")


if __name__ == "__main__":
    main()
