"""DearPyGUI 2.1.1 native theming modeled on ContinuousRefinement's appearance system."""

from __future__ import annotations

import dearpygui.dearpygui as dpg


PALETTES: dict[str, dict[str, tuple[int, int, int]]] = {
    "W1z4rD Cyan": {
        "bg": (7, 11, 18),
        "child": (11, 17, 28),
        "accent": (56, 232, 255),
        "text": (232, 242, 252),
    },
    "Radial Lime (CR)": {
        "bg": (8, 11, 8),
        "child": (13, 19, 13),
        "accent": (184, 247, 46),
        "text": (239, 244, 233),
    },
    "Tactical Amber": {
        "bg": (14, 10, 8),
        "child": (22, 16, 12),
        "accent": (255, 162, 66),
        "text": (248, 238, 228),
    },
}


def _mix(base: tuple[int, int, int], tint: tuple[int, int, int], weight: float) -> tuple[int, int, int]:
    return tuple(round(a + (b - a) * weight) for a, b in zip(base, tint))  # type: ignore[return-value]


class CockpitThemeManager:
    """Builds and swaps global + semantic button themes cleanly in DearPyGUI 2.1.1."""

    def __init__(self) -> None:
        self.global_theme: int | str | None = None
        self.btn_primary: int | str | None = None
        self.btn_success: int | str | None = None
        self.btn_warning: int | str | None = None
        self.btn_danger: int | str | None = None
        self.current_name: str = "W1z4rD Cyan"

    def apply(self, name: str = "W1z4rD Cyan") -> None:
        pal = PALETTES.get(name, PALETTES["W1z4rD Cyan"])
        edge, child, accent, text = pal["bg"], pal["child"], pal["accent"], pal["text"]
        tint = lambda w: _mix(edge, accent, w)

        colors = {
            "WindowBg": edge,
            "ChildBg": (*child, 235),
            "PopupBg": tint(0.08),
            "Text": text,
            "TextDisabled": _mix(edge, text, 0.52),
            "Border": tint(0.24),
            "Separator": tint(0.22),
            "TitleBg": tint(0.05),
            "TitleBgActive": tint(0.12),
            "Button": tint(0.14),
            "ButtonHovered": tint(0.26),
            "ButtonActive": tint(0.38),
            "FrameBg": tint(0.08),
            "FrameBgHovered": tint(0.17),
            "FrameBgActive": tint(0.25),
            "Tab": tint(0.07),
            "TabHovered": tint(0.24),
            "TabActive": tint(0.19),
            "CheckMark": accent,
            "SliderGrab": tint(0.70),
            "SliderGrabActive": accent,
            "Header": tint(0.14),
            "HeaderHovered": tint(0.26),
            "HeaderActive": tint(0.36),
            "TableHeaderBg": tint(0.12),
            "TableBorderStrong": tint(0.24),
            "TableBorderLight": tint(0.12),
            "ScrollbarBg": tint(0.04),
            "ScrollbarGrab": tint(0.22),
            "ScrollbarGrabHovered": tint(0.35),
            "ScrollbarGrabActive": tint(0.50),
            "PlotHistogram": accent,
            "PlotLines": accent,
        }

        with dpg.theme() as theme:
            with dpg.theme_component(dpg.mvAll):
                for cname, col in colors.items():
                    const = getattr(dpg, "mvThemeCol_" + cname, None)
                    if const is not None:
                        dpg.add_theme_color(const, col)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 6)
                dpg.add_theme_style(dpg.mvStyleVar_TabRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 12, 10)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 5)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 7)

        dpg.bind_theme(theme)
        if self.global_theme is not None and dpg.does_item_exist(self.global_theme):
            dpg.delete_item(self.global_theme)
        self.global_theme = theme
        self.current_name = name

        # Create/refresh semantic button themes
        self._rebuild_button_themes(accent)

    def _make_btn_theme(self, bg: tuple[int, int, int], hover: tuple[int, int, int],
                        active: tuple[int, int, int], fg: tuple[int, int, int]) -> int | str:
        with dpg.theme() as t:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, bg)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, hover)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, active)
                dpg.add_theme_color(dpg.mvThemeCol_Text, fg)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 10, 6)
        return t

    def _rebuild_button_themes(self, accent: tuple[int, int, int]) -> None:
        for attr in ("btn_primary", "btn_success", "btn_warning", "btn_danger"):
            old = getattr(self, attr)
            if old is not None and dpg.does_item_exist(old):
                dpg.delete_item(old)
        self.btn_primary = self._make_btn_theme(
            _mix((10, 18, 26), accent, 0.85),
            accent,
            _mix((255, 255, 255), accent, 0.7),
            (6, 12, 18),
        )
        self.btn_success = self._make_btn_theme((22, 130, 88), (32, 168, 114), (48, 200, 140), (242, 255, 248))
        self.btn_warning = self._make_btn_theme((168, 108, 24), (205, 134, 34), (235, 160, 50), (255, 250, 240))
        self.btn_danger = self._make_btn_theme((158, 36, 48), (196, 48, 62), (225, 68, 82), (255, 242, 244))
