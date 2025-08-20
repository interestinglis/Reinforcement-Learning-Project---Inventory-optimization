from __future__ import annotations

import pygame
import numpy as np


class PlotPanel:
    """Minimal line plotter for two series (inventory and demand) with ticks.

    - Shows only the latest window of points to avoid squeezing as history grows
    - Draws numeric axes ticks for readability
    - Demand is normalized by baseline quantity to be directly comparable to
      inventory (both on 0..2 left axis)
    """

    def __init__(self, rect: pygame.Rect, window_size: int = 120):
        self.rect = rect
        self.font = pygame.font.SysFont('courier', 16, True)
        self.small = pygame.font.SysFont('courier', 14, False)
        self.window_size = window_size  # number of most recent points to display

    def draw(
        self,
        surface: pygame.Surface,
        invt_hist_a: list[float],
        demand_hist: list[float],
        baseline_qty: float,
        invt_hist_b: list[float] | None = None,
        legend_a: str = 'Model A',
        legend_b: str | None = None,
    ) -> None:
        # Panel background
        pygame.draw.rect(surface, (245, 245, 245), self.rect)
        pygame.draw.rect(surface, (0, 0, 0), self.rect, 2)

        # Titles
        title = self.font.render('Inventory (normalized) and Demand (part 0)', True, (0, 0, 0))
        surface.blit(title, (self.rect.x + 8, self.rect.y + 6))

        # Drawing area
        # generous padding so labels are not clipped by window
        pad_l, pad_r, pad_t, pad_b = 60, 60, 38, 30
        area = pygame.Rect(
            self.rect.x + pad_l,
            self.rect.y + pad_t,
            self.rect.w - (pad_l + pad_r),
            self.rect.h - (pad_t + pad_b),
        )

        # Axes background
        pygame.draw.rect(surface, (235, 235, 235), area)
        # Axes lines (left y, bottom x, right y)
        pygame.draw.line(surface, (0, 0, 0), (area.left, area.bottom), (area.right, area.bottom), 1)
        pygame.draw.line(surface, (0, 0, 0), (area.left, area.top), (area.left, area.bottom), 1)
        pygame.draw.line(surface, (0, 0, 0), (area.right, area.top), (area.right, area.bottom), 1)

        # Nothing to plot yet
        if len(invt_hist_a) == 0 and not (invt_hist_b and len(invt_hist_b) > 0):
            return

        # Window the histories to avoid over-plotting
        n_total = max(len(invt_hist_a), len(invt_hist_b) if invt_hist_b else 0)
        start_idx = max(0, n_total - self.window_size)
        invt_a = np.asarray(invt_hist_a[start_idx:], dtype=np.float32)
        invt_b = np.asarray(invt_hist_b[start_idx:], dtype=np.float32) if invt_hist_b else None
        demand = np.asarray(demand_hist[start_idx:], dtype=np.float32) if demand_hist else np.zeros_like(invt_a)
        n = max(len(invt_a), len(invt_b) if invt_b is not None else 0)
        xs = np.linspace(0, 1, max(2, n))

        # Inventory y-range: use a fixed, readable range 0..2
        invt_a_clamped = np.clip(invt_a, 0.0, 2.0)
        invt_a_norm = invt_a_clamped / 2.0  # 0..1 for plotting against left axis
        invt_b_norm = None
        if invt_b is not None and invt_b.size > 0:
            invt_b_clamped = np.clip(invt_b, 0.0, 2.0)
            invt_b_norm = invt_b_clamped / 2.0

        # Demand normalized by baseline inventory to match inventory scale
        if baseline_qty is None or baseline_qty <= 0:
            baseline_qty = 1.0
        dem_norm_raw = demand / float(baseline_qty)
        dem_norm_raw = np.nan_to_num(dem_norm_raw, nan=0.0, posinf=0.0, neginf=0.0)
        dem_norm_clamped = np.clip(dem_norm_raw, 0.0, 2.0)
        dem_norm = dem_norm_clamped / 2.0  # 0..1

        def to_screen_points(y_values: np.ndarray) -> list[tuple[int, int]]:
            pts = []
            for i, x in enumerate(xs):
                px = int(area.left + x * area.w)
                py = int(area.bottom - y_values[min(i, len(y_values) - 1)] * area.h)
                pts.append((px, py))
            return pts

        # Grid + Y ticks (left: both invt and demand, normalized 0..2)
        y_ticks_left = [0.0, 0.5, 1.0, 1.5, 2.0]
        for y in y_ticks_left:
            py = int(area.bottom - (y / 2.0) * area.h)
            pygame.draw.line(surface, (210, 210, 210), (area.left, py), (area.right, py), 1)
            txt = self.small.render(f"{y:>.1f}", True, (0, 0, 0))
            surface.blit(txt, (area.left - 36, py - 8))
        # Right axis is not used now to avoid confusion; everything uses left axis

        # X ticks (indices: show start, mid, end)
        x_tick_positions = [0, max(0, n - 1) // 2, max(0, n - 1)]
        x_tick_labels = [str(start_idx), str(start_idx + x_tick_positions[1]), str(start_idx + x_tick_positions[2])]
        for rel_idx, label in zip(x_tick_positions, x_tick_labels):
            x_frac = 0.0 if n <= 1 else (rel_idx / (n - 1))
            px = int(area.left + x_frac * area.w)
            pygame.draw.line(surface, (0, 0, 0), (px, area.bottom), (px, area.bottom + 4), 1)
            txt = self.small.render(label, True, (0, 0, 0))
            surface.blit(txt, (px - 10, area.bottom + 6))

        # Plot inventory (green=A, orange=B) and demand (blue)
        invt_pts_a = to_screen_points(invt_a_norm)
        dem_pts = to_screen_points(dem_norm)
        if len(invt_pts_a) >= 2:
            pygame.draw.lines(surface, (60, 160, 60), False, invt_pts_a, 2)
        if invt_b_norm is not None:
            invt_pts_b = to_screen_points(invt_b_norm)
            if len(invt_pts_b) >= 2:
                pygame.draw.lines(surface, (220, 140, 60), False, invt_pts_b, 2)
        if len(dem_pts) >= 2:
            pygame.draw.lines(surface, (60, 60, 180), False, dem_pts, 2)

        # Legends
        legend_invt_a = self.small.render(f'{legend_a} invt (0..2)', True, (60, 160, 60))
        surface.blit(legend_invt_a, (area.left + 6, area.top + 6))
        if legend_b and invt_b_norm is not None:
            legend_invt_b = self.small.render(f'{legend_b} invt (0..2)', True, (220, 140, 60))
            surface.blit(legend_invt_b, (area.left + 6, area.top + 26))
            legend_dem = self.small.render('Demand (normalized by baseline 0..2)', True, (60, 60, 180))
            surface.blit(legend_dem, (area.left + 6, area.top + 46))
        else:
            legend_dem = self.small.render('Demand (normalized by baseline 0..2)', True, (60, 60, 180))
            surface.blit(legend_dem, (area.left + 6, area.top + 26))


