"""
Manual action sender for the DistCenter environment.

This script lets you input simple actions manually (as three fractions for
plane, truck, and ship modes) and observes how the environment responds
with the next state and reward.

Example input:
    0.10 0.312 0.12

Meaning:
- Order 10% of baseline inventory by plane (arrives in 2 days)
- Order 31.2% of baseline inventory by truck (arrives in 7 days)
- Order 12% of baseline inventory by ship (arrives in 14 days)

Notes:
- Fractions are applied to every part (if there are multiple parts). If your
  environment has a single part (as in the default data), each number maps to
  that part directly.
"""

from __future__ import annotations

import sys
import os
import numpy as np


# Ensure we can import from local package directories when executed directly
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from envs.dist_center import DistCenter


def safe_reset(env) -> np.ndarray:
    """Call env.reset() and return just the observation.

    Some envs may return (obs, info). This helper normalizes to just obs.
    """
    reset_out = env.reset()
    if isinstance(reset_out, tuple) and len(reset_out) >= 1:
        return reset_out[0]
    return reset_out


def main() -> None:
    # Create a single-DC environment using the provided data files.
    # You can change the DC name or CSVs if desired.
    env = DistCenter(
        name="Charlotte",
        invt_path="data/starting_invt_brake_pads.csv",
        order_path="data/incoming_orders.csv",
    )

    # Initial observation (state vector: normalized inventory + pending refills)
    obs = safe_reset(env)

    # Number of parts in this DC. Actions are given per part per mode.
    num_parts = len(env.init_invt_quantities)

    print("Manual input mode for DistCenter (Charlotte)")
    print("- Enter three non-negative fractions: 'plane truck ship' (e.g., 0.1 0.312 0.12)")
    print("- Type 'q' to quit")
    print()

    while True:
        try:
            user = input("Enter actions (plane truck ship) or 'q': ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user.lower() in {"q", "quit", "exit"}:
            print("Goodbye.")
            break

        parts = user.split()
        if len(parts) != 3:
            print("Please enter exactly three numbers, e.g.: 0.1 0.312 0.12")
            continue

        try:
            plane_f, truck_f, ship_f = (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError:
            print("Could not parse numbers. Example: 0.1 0.312 0.12")
            continue

        if plane_f < 0 or truck_f < 0 or ship_f < 0:
            print("Fractions must be non-negative.")
            continue

        # Build per-part vectors for each transport mode by repeating the same
        # fraction across all parts (ultra-simple control input).
        plane_vec = np.full(num_parts, plane_f, dtype=np.float64)
        truck_vec = np.full(num_parts, truck_f, dtype=np.float64)
        ship_vec = np.full(num_parts, ship_f, dtype=np.float64)

        # Send the action to the environment. The environment interprets:
        # - plane_vec as orders arriving in 2 days
        # - truck_vec as orders arriving in 7 days
        # - ship_vec as orders arriving in 14 days
        next_obs, reward, done, truncated, step = env.step([plane_vec, truck_vec, ship_vec])

        # For quick feedback, show reward and termination flags
        print(f"Step {step} | Reward: {reward:.3f} | Done: {done} | Truncated: {truncated}")

        # Show a compact snapshot of inventory health (normalized per-part)
        norm_invt = env.invt.get_invt_quantities() / env.init_invt_quantities
        print(f"Normalized inventory (per-part): {np.round(norm_invt, 3)}")

        # Optionally show the first few values of the state vector
        print("State (first 10 elements):", np.round(next_obs[:10], 3))
        print()

        # Update current observation (not strictly required for manual control,
        # but useful if you want to inspect it outside of env.step outputs)
        obs = next_obs

        # Auto-reset if the episode ended
        if done or truncated:
            print("Environment ended (done or truncated). Resetting...\n")
            obs = safe_reset(env)


if __name__ == "__main__":
    main()


