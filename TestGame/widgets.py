from __future__ import annotations

import pygame


class Slider:
    """Horizontal slider with 0..1 range and label."""

    def __init__(self, x: int, y: int, w: int, h: int, init_val: float = 0.0, label: str = ""):
        self.rect = pygame.Rect(x, y, w, h)
        self.knob_w = 12
        self.knob_rect = pygame.Rect(x, y - 6, self.knob_w, h + 12)
        self.value = max(0.0, min(1.0, float(init_val)))
        self.dragging = False
        self.label = label
        self.font = pygame.font.SysFont('courier', 16, True)

        # Initialize knob position based on value
        self._sync_knob_to_value()

    def _sync_knob_to_value(self) -> None:
        self.knob_rect.x = int(self.rect.x + self.value * (self.rect.w - self.knob_w))

    def _sync_value_to_knob(self) -> None:
        rel = (self.knob_rect.x - self.rect.x) / max(1, (self.rect.w - self.knob_w))
        self.value = max(0.0, min(1.0, rel))

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.knob_rect.collidepoint(event.pos) or self.rect.collidepoint(event.pos):
                self.dragging = True
                # Jump knob to click position within track
                self.knob_rect.x = max(self.rect.x, min(event.pos[0] - self.knob_w // 2, self.rect.right - self.knob_w))
                self._sync_value_to_knob()
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.knob_rect.x = max(self.rect.x, min(event.pos[0] - self.knob_w // 2, self.rect.right - self.knob_w))
            self._sync_value_to_knob()

    def draw(self, surface: pygame.Surface) -> None:
        # Draw track
        pygame.draw.rect(surface, (180, 180, 180), self.rect, border_radius=4)
        # Draw fill up to knob
        fill_rect = pygame.Rect(self.rect.x, self.rect.y, self.knob_rect.x - self.rect.x + self.knob_w // 2, self.rect.h)
        pygame.draw.rect(surface, (100, 180, 100), fill_rect, border_radius=4)
        # Draw knob
        pygame.draw.rect(surface, (60, 60, 60), self.knob_rect, border_radius=4)
        # Label and value
        label_surf = self.font.render(f"{self.label}: {self.value:.3f}", True, (0, 0, 0))
        surface.blit(label_surf, (self.rect.x, self.rect.bottom + 6))

    def set_value(self, value: float) -> None:
        """Programmatically set slider value and move knob accordingly."""
        self.value = max(0.0, min(1.0, float(value)))
        self._sync_knob_to_value()


class Button:
    def __init__(self, x: int, y: int, w: int, h: int, text: str, color=(70, 170, 70)):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.color = color
        self.font = pygame.font.SysFont('courier', 18, True)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, self.color, self.rect, border_radius=6)
        pygame.draw.rect(surface, (0, 0, 0), self.rect, 2, border_radius=6)
        text_surf = self.font.render(self.text, True, (0, 0, 0))
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)


