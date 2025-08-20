"""
Main (manual only): sliders + NEXT DAY + plot.

- Three sliders (Plane/Truck/Ship) in [0..1]
- NEXT DAY advances the DistCenter environment by one day
- Right panel plots inventory (normalized 0..2) and demand (normalized by baseline)

Run:
    python TestGame/main_manual.py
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
from TestGame.plotter import PlotPanel


def safe_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) >= 1:
        return out[0]
    return out 
#safe_reset(env): returns just the observation whether reset() yields obs or (obs, info)

def main() -> None:
    # Pygame setup
    pygame.init()
    WIDTH, HEIGHT = 1200, 760
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('TestGame - Manual Controller')
    clock = pygame.time.Clock()
    FPS = 30


    # Colors
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (230, 230, 230)
    GREEN = (70, 170, 70)

    # Environment (manual)
    env = DistCenter(
        name="Charlotte",
        invt_path="data/starting_invt_brake_pads.csv",
        order_path="data/incoming_orders.csv",
    )
    #Env: DistCenter("Charlotte", data/starting_invt_brake_pads.csv, data/incoming_orders.csv).

    obs = safe_reset(env) #initialize the observation.
    num_parts = len(env.init_invt_quantities) #number of item types in the environment. (inventory.py trong folder env)

    # UI layout
    left_panel_w = 420
    slider_x = 30
    slider_w = left_panel_w - 60
    slider_h = 12
    slider_gap = 70
    base_y = 40

    # Sliders (fractions of baseline inventory)
    plane_slider = Slider(x=slider_x, y=base_y + 0 * slider_gap, w=slider_w, h=slider_h, init_val=0.10, label='Plane (2 days)')
    truck_slider = Slider(x=slider_x, y=base_y + 1 * slider_gap, w=slider_w, h=slider_h, init_val=0.10, label='Truck (7 days)')
    ship_slider  = Slider(x=slider_x, y=base_y + 2 * slider_gap, w=slider_w, h=slider_h, init_val=0.10, label='Ship (14 days)')

    # NEXT DAY button
    next_btn = Button(x=slider_x, y=base_y + 3 * slider_gap + 10, w=200, h=44, text='NEXT DAY', color=GREEN)

    # Plot panel (right side)
    plot_rect = pygame.Rect(left_panel_w + 20, 20, WIDTH - (left_panel_w + 40), HEIGHT - 40)
    plot_panel = PlotPanel(rect=plot_rect)

    # Histories
    invt_hist: list[float] = []    # normalized inventory (part 0)
    demand_hist: list[float] = []  # demand (part 0)
    today_demand = 0.0
    font = pygame.font.SysFont('courier', 18, True)

    running = True
    while running:
        clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            plane_slider.handle_event(event)
            truck_slider.handle_event(event)
            ship_slider.handle_event(event)
            if next_btn.handle_event(event):
                # Read today's demand (part 0) before advancing
                if env.incoming_orders.shape[0] > 0:
                    dvec = env.incoming_orders[0] #Incoming order được gen ra từ env
                    today_demand = float(dvec[0] if isinstance(dvec, np.ndarray) and dvec.size > 0 else dvec)
                else:
                    today_demand = 0.0

                # Broadcast slider values across all parts
                plane_vec = np.full(num_parts, plane_slider.value, dtype=np.float64)
                truck_vec = np.full(num_parts, truck_slider.value, dtype=np.float64)
                ship_vec  = np.full(num_parts,  ship_slider.value, dtype=np.float64)

                # Advance one day
                obs, reward, done, truncated, _ = env.step([plane_vec, truck_vec, ship_vec]) #Call env.step([plan_vec, truck_vec, ship_vec]) sẽ call env.step([plane_vec, truck_vec, ship_vec])

                # Update histories (normalized inventory for part 0)
                norm_invt = env.invt.get_invt_quantities() / env.init_invt_quantities
                invt_hist.append(float(norm_invt[0]))
                demand_hist.append(today_demand)

                if done or truncated:
                    running = False

        # Draw UI
        screen.fill(WHITE)
        pygame.draw.rect(screen, GRAY, pygame.Rect(0, 0, left_panel_w, HEIGHT))
        plane_slider.draw(screen)
        truck_slider.draw(screen)
        ship_slider.draw(screen)
        next_btn.draw(screen)

        # HUD text
        y_info = next_btn.rect.bottom + 20
        screen.blit(font.render(f"Today demand (part 0): {today_demand:.0f}", True, BLACK), (30, y_info))
        y_info += 28
        if invt_hist:
            abs_qty = env.invt.get_invt_quantities()[0]
            screen.blit(font.render(f"Last invt (part 0): {invt_hist[-1]:.3f}  |  qty={abs_qty:.0f}", True, BLACK), (30, y_info))

        # Plot (demand normalized by baseline qty)
        baseline_qty = float(env.init_invt_quantities[0]) if len(env.init_invt_quantities) > 0 else 1.0
        plot_panel.draw(screen, invt_hist_a=invt_hist, demand_hist=demand_hist, baseline_qty=baseline_qty)

        pygame.display.flip()

    pygame.quit()


if __name__ == '__main__':
    main()


