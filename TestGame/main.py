"""
TestGame: Interactive day-by-day controller for the DistCenter environment.

Features
- Three sliders (Plane / Truck / Ship) with ranges [0.0 .. 1.0]
- "NEXT DAY" button that advances the environment by one step using the
  slider values as order fractions for all parts
- Live inventory plot and demand display

How to run
    python TestGame/main.py
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pygame

# Allow importing project modules when run directly
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from envs.dist_center import DistCenter
from TestGame.widgets import Slider, Button
from common.models import ModelA2C
import torch
from TestGame.plotter import PlotPanel


def safe_reset(env):
    """Normalize env.reset() return shape to just the observation."""
    out = env.reset()
    if isinstance(out, tuple) and len(out) >= 1:
        return out[0]
    return out


def main() -> None:
    # Pygame setup
    pygame.init()
    WIDTH, HEIGHT = 1280, 800  # expanded window size
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('TestGame - Interactive DistCenter Controller')
    clock = pygame.time.Clock()
    FPS = 30

    # Colors
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (230, 230, 230)
    GREEN = (70, 170, 70)

    # Environment
    env = DistCenter(
        name="Charlotte",
        invt_path="data/starting_invt_brake_pads.csv",
        order_path="data/incoming_orders.csv",
    )
    obs = safe_reset(env) #initialize the observation.
    num_parts = len(env.init_invt_quantities) #number of item types in the environment. (inventory.py trong folder env)

    # UI layout
    left_panel_w = 420
    top_margin = 20
    slider_w = left_panel_w - 60
    slider_x = 30
    slider_h = 12
    slider_gap = 70
    base_y = top_margin + 20

    # Sliders
    plane_slider = Slider(x=slider_x, y=base_y + 0 * slider_gap, w=slider_w, h=slider_h, init_val=0.10, label='Plane (2 days)')
    truck_slider = Slider(x=slider_x, y=base_y + 1 * slider_gap, w=slider_w, h=slider_h, init_val=0.10, label='Truck (7 days)')
    ship_slider = Slider(x=slider_x, y=base_y + 2 * slider_gap, w=slider_w, h=slider_h, init_val=0.10, label='Ship (14 days)')

    # NEXT DAY button
    button = Button(x=slider_x, y=base_y + 3 * slider_gap + 10, w=200, h=44, text='NEXT DAY', color=GREEN)

    # Plot panel (right side)
    plot_rect = pygame.Rect(left_panel_w + 20, 20, WIDTH - (left_panel_w + 40), HEIGHT - 40)
    plot_panel = PlotPanel(rect=plot_rect)

    # History buffers (manual mode)
    invt_hist = []   # store normalized inventory for the first part (manual)
    demand_hist = [] # store demand for the first part (manual or bot A when comparing)
    today_demand = 0.0

    font = pygame.font.SysFont('courier', 18, True)

    # Bot models and comparison state (no CHOOSE BOT; only COMPARE BOT)
    bot_interval_ms = 100
    bot_device = 'cpu'
    bot_model = None  # Model A
    compare_model = None  # Model B
    # Dedicated environments for both bots so the main env remains manual
    botA_env = DistCenter(name="Charlotte", invt_path="data/starting_invt_brake_pads.csv", order_path="data/incoming_orders.csv")
    botB_env = DistCenter(name="Charlotte", invt_path="data/starting_invt_brake_pads.csv", order_path="data/incoming_orders.csv")
    botA_obs = safe_reset(botA_env)
    botB_obs = safe_reset(botB_env)
    comp_hist_a: list[float] = []  # inventory history for Model A
    comp_hist_b: list[float] = []  # inventory history for Model B
    bot_reward_total = 0.0
    compare_reward_total = 0.0
    compare_running = False
    last_bot_step_ticks = 0
    compare_button = Button(x=slider_x + 220, y=base_y + 3 * slider_gap + 10, w=200, h=44, text='COMPARE BOT', color=(220, 160, 120))

    # Auto-load both bots from provided paths (enable comparison immediately)
    try:
        BOT_A_PATH = r"C:\1_Local_Folder\Code\Capstone\DATNIMDEPTRAI\supply_chain_reinforcement_learning\saves\best\best_+1977.900_3692000.dat"
        model_dict_a = torch.load(BOT_A_PATH, map_location=bot_device)
        bot_model = ModelA2C(botA_env.observation_space.shape[0], botA_env.action_space.shape[0]).to(bot_device)
        bot_model.load_state_dict(model_dict_a)
        bot_model.eval()
        print("Loaded Model A:", BOT_A_PATH)
    except Exception as e:
        print("Failed to load Model A:", e)
        bot_model = None

    try:
        BOT_B_PATH = r"C:\1_Local_Folder\Code\Capstone\DATNIMDEPTRAI\supply_chain_reinforcement_learning\saves\best\best_+2178.800_4720000.dat"
        model_dict_b = torch.load(BOT_B_PATH, map_location=bot_device)
        compare_model = ModelA2C(botB_env.observation_space.shape[0], botB_env.action_space.shape[0]).to(bot_device)
        compare_model.load_state_dict(model_dict_b)
        compare_model.eval()
        print("Loaded Model B:", BOT_B_PATH)
    except Exception as e:
        print("Failed to load Model B:", e)
        compare_model = None

    # Start the step timer now that (possibly) both are loaded
    last_bot_step_ticks = pygame.time.get_ticks()

    running = True
    while running:
        clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            plane_slider.handle_event(event)
            truck_slider.handle_event(event)
            ship_slider.handle_event(event)
            if button.handle_event(event):
                # Capture today's demand before stepping (incoming_orders[0])
                if env.incoming_orders.shape[0] > 0:
                    today_vec = env.incoming_orders[0]
                    if isinstance(today_vec, np.ndarray) and today_vec.size > 0:
                        today_demand = float(today_vec[0])
                    else:
                        today_demand = float(today_vec)
                else:
                    today_demand = 0.0

                # Build action vectors by repeating slider values across all parts
                plane_vec = np.full(num_parts, plane_slider.value, dtype=np.float64)
                truck_vec = np.full(num_parts, truck_slider.value, dtype=np.float64)
                ship_vec  = np.full(num_parts,  ship_slider.value, dtype=np.float64)

                # Advance one day
                obs, reward, done, truncated, _ = env.step([plane_vec, truck_vec, ship_vec])

                # Update inventory history (normalized for part 0)
                norm_invt = env.invt.get_invt_quantities() / env.init_invt_quantities
                invt_hist.append(float(norm_invt[0]))
                demand_hist.append(today_demand)

                # Game over if ended
                if done or truncated:
                    running = False

            # Start/stop comparison from CURRENT STATE
            if compare_button.handle_event(event):
                if not (bot_model and compare_model):
                    print("Models not loaded; cannot start comparison.")
                else:
                    # Copy current manual env state into both bot envs
                    def copy_env_state(src: DistCenter, dst: DistCenter) -> None:
                        for part in dst.invt.invt_records.keys():
                            if part in src.invt.invt_records:
                                dst.invt.invt_records[part]['qty'] = src.invt.invt_records[part]['qty']
                        dst.pending_refill_orders = np.array(src.pending_refill_orders, copy=True)
                        dst.incoming_orders = np.array(src.incoming_orders, copy=True)
                        dst.previous_orders = np.array(src.previous_orders, copy=True)
                        dst.invt_history = np.array(src.invt_history, copy=True)
                        dst.step_count = int(src.step_count)
                        dst.min_stop_val = float(src.min_stop_val)
                        dst.max_stop_val = float(src.max_stop_val)
                    copy_env_state(env, botA_env)
                    copy_env_state(env, botB_env)
                    botA_obs = botA_env.observation()
                    botB_obs = botB_env.observation()
                    comp_hist_a.clear()
                    comp_hist_b.clear()
                    bot_reward_total = 0.0
                    compare_reward_total = 0.0
                    compare_running = True
                    last_bot_step_ticks = pygame.time.get_ticks()

        # Draw UI
        screen.fill(WHITE)
        # Left panel background
        pygame.draw.rect(screen, GRAY, pygame.Rect(0, 0, left_panel_w, HEIGHT))

        # Draw sliders and labels
        plane_slider.draw(screen)
        truck_slider.draw(screen)
        ship_slider.draw(screen)

        # Draw buttons
        button.draw(screen)
        compare_button.draw(screen)

        # Demand and inventory info (left panel)
        y_info = button.rect.bottom + 20
        screen.blit(font.render(f"Today demand (part 0): {today_demand:.0f}", True, BLACK), (30, y_info))
        y_info += 28
        if invt_hist:
            # Show normalized and absolute qty for part 0
            abs_qty = env.invt.get_invt_quantities()[0]
            screen.blit(font.render(f"Last invt (part 0): {invt_hist[-1]:.3f}  |  qty={abs_qty:.0f}", True, BLACK), (30, y_info))

        # Plot panel rendering (normalize demand by baseline qty)
        baseline_qty = float(env.init_invt_quantities[0]) if len(env.init_invt_quantities) > 0 else 1.0
        if compare_running:
            plot_panel.draw(
                screen,
                invt_hist_a=comp_hist_a,
                demand_hist=demand_hist,
                baseline_qty=baseline_qty,
                invt_hist_b=comp_hist_b,
                legend_a='Model A',
                legend_b='Model B',
            )
        else:
            plot_panel.draw(
                screen,
                invt_hist_a=invt_hist,
                demand_hist=demand_hist,
                baseline_qty=baseline_qty,
                invt_hist_b=None,
                legend_a='Manual/Env',
                legend_b=None,
            )

        # Display total rewards when comparing
        y_info += 28
        if compare_running:
            screen.blit(font.render(f"Model A total reward: {bot_reward_total:.1f}", True, BLACK), (30, y_info))
            y_info += 24
            screen.blit(font.render(f"Model B total reward: {compare_reward_total:.1f}", True, BLACK), (30, y_info))

        # Auto-step both bots when comparing
        if running and compare_running and bot_model is not None and compare_model is not None:
            now_ticks = pygame.time.get_ticks()
            if now_ticks - last_bot_step_ticks >= bot_interval_ms:
                last_bot_step_ticks = now_ticks
                # Model A action
                obs_v = torch.FloatTensor([botA_obs]).to(bot_device)
                with torch.no_grad():
                    mu_v, var_v, _ = bot_model(obs_v)
                mu = mu_v.data.cpu().numpy()
                sigma = torch.sqrt(var_v).data.cpu().numpy()
                action = np.random.normal(mu, sigma)
                action = np.clip(action, 0, 1)
                # The env expects 3 per-part vectors; if action is flat, split evenly
                # Here we broadcast the first 3 values across all parts
                plane_val = float(action[0][0]) if action.ndim == 2 else float(action[0])
                truck_val = float(action[0][1]) if action.ndim == 2 and action.shape[1] > 1 else plane_val
                ship_val  = float(action[0][2]) if action.ndim == 2 and action.shape[1] > 2 else plane_val
                plane_slider.set_value(plane_val)
                truck_slider.set_value(truck_val)
                ship_slider.set_value(ship_val)
                plane_vec = np.full(num_parts, plane_slider.value, dtype=np.float64)
                truck_vec = np.full(num_parts, truck_slider.value, dtype=np.float64)
                ship_vec  = np.full(num_parts,  ship_slider.value, dtype=np.float64)
                # Record today's demand before step (from bot A env)
                if botA_env.incoming_orders.shape[0] > 0:
                    today_vec = botA_env.incoming_orders[0]
                    if isinstance(today_vec, np.ndarray) and today_vec.size > 0:
                        today_demand = float(today_vec[0])
                    else:
                        today_demand = float(today_vec)
                else:
                    today_demand = 0.0
                botA_obs, reward, done, truncated, _ = botA_env.step([plane_vec, truck_vec, ship_vec])
                bot_reward_total += float(reward)
                norm_invt = botA_env.invt.get_invt_quantities() / botA_env.init_invt_quantities
                comp_hist_a.append(float(norm_invt[0]))
                demand_hist.append(today_demand)
                # Model B action and step
                obs_v_b = torch.FloatTensor([botB_obs]).to(bot_device)
                with torch.no_grad():
                    mu_v_b, var_v_b, _ = compare_model(obs_v_b)
                mu_b = mu_v_b.data.cpu().numpy()
                sigma_b = torch.sqrt(var_v_b).data.cpu().numpy()
                action_b = np.random.normal(mu_b, sigma_b)
                action_b = np.clip(action_b, 0, 1)
                plane_val_b = float(action_b[0][0]) if action_b.ndim == 2 else float(action_b[0])
                truck_val_b = float(action_b[0][1]) if action_b.ndim == 2 and action_b.shape[1] > 1 else plane_val_b
                ship_val_b  = float(action_b[0][2]) if action_b.ndim == 2 and action_b.shape[1] > 2 else plane_val_b
                plane_vec_b = np.full(num_parts, plane_val_b, dtype=np.float64)
                truck_vec_b = np.full(num_parts, truck_val_b, dtype=np.float64)
                ship_vec_b  = np.full(num_parts,  ship_val_b, dtype=np.float64)
                botB_obs, reward_b, done_b, truncated_b, _ = botB_env.step([plane_vec_b, truck_vec_b, ship_vec_b])
                compare_reward_total += float(reward_b)
                norm_invt_b = botB_env.invt.get_invt_quantities() / botB_env.init_invt_quantities
                comp_hist_b.append(float(norm_invt_b[0]))
                if done or truncated or done_b or truncated_b:
                    compare_running = False

        pygame.display.flip()

    pygame.quit()


if __name__ == '__main__':
    main()


