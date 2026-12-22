"""Look of the search window, shared with PARACUDA-NG.

The palettes are those of PARACUDA-NG's ``paracuda_theme.py`` (Sharad Kumar
Gupta, MIT licence), and the theme chosen there is used here too. Controls are
drawn as smooth rounded shapes instead of ttk's bevelled ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#   WIN  window     CARD panel          LINE border        BNR  banner / headings
#   PRI  primary button, PRI2 hover     ACT  other button, ACT2 hover
#   INF  info text  MUT  muted text     SEL  selection     THDR table heading
#   ODD  striped table row              TXT  text, where it differs from BNR
PALETTES: dict[str, dict[str, str]] = {
    "Ocean": {
        "WIN": "#EFF4FC", "CARD": "#FFFFFF", "LINE": "#C8D8EE", "BNR": "#1B3A6B",
        "PRI": "#1A56DB", "PRI2": "#1446C0", "ACT": "#E8EDF8", "ACT2": "#D0DCF2",
        "INF": "#1E40AF", "MUT": "#6B7280", "SEL": "#BFDBFE", "THDR": "#DDE8F5",
        "ODD": "#F5F8FD", "ACCENT": "#3B82F6",
    },
    "Slate": {
        "WIN": "#EEF1F4", "CARD": "#FFFFFF", "LINE": "#CBD3DB", "BNR": "#2C3E50",
        "PRI": "#3B6EA5", "PRI2": "#335F8F", "ACT": "#E6EBF0", "ACT2": "#D3DBE4",
        "INF": "#2C5282", "MUT": "#6B7280", "SEL": "#C6D6E6", "THDR": "#DCE3EA",
        "ODD": "#F4F6F8", "ACCENT": "#5B8DC0",
    },
    "Forest": {
        "WIN": "#EEF5EE", "CARD": "#FFFFFF", "LINE": "#C4DBC4", "BNR": "#1E4620",
        "PRI": "#2E7D32", "PRI2": "#276B2A", "ACT": "#E4F0E4", "ACT2": "#D0E4D0",
        "INF": "#2E5E2E", "MUT": "#6B7280", "SEL": "#BFE0C0", "THDR": "#D9EAD9",
        "ODD": "#F4F9F4", "ACCENT": "#4CAF50",
    },
    "Light-Contrast": {
        "WIN": "#F5F5F5", "CARD": "#FFFFFF", "LINE": "#9AA0A6", "BNR": "#111827",
        "PRI": "#1D4ED8", "PRI2": "#163FB0", "ACT": "#E5E7EB", "ACT2": "#D1D5DB",
        "INF": "#1E3A8A", "MUT": "#374151", "SEL": "#BFDBFE", "THDR": "#E5E7EB",
        "ODD": "#F3F4F6", "ACCENT": "#2563EB",
    },
    "Dark": {
        "WIN": "#1E232B", "CARD": "#2A303B", "LINE": "#3C4551", "BNR": "#0F1116",
        "PRI": "#3B82F6", "PRI2": "#2F6FE0", "ACT": "#333B47", "ACT2": "#3E4855",
        "INF": "#93C5FD", "MUT": "#9AA4B2", "SEL": "#3B5480", "THDR": "#333B47",
        "ODD": "#242A33", "ACCENT": "#60A5FA", "TXT": "#E6EAF2",
    },
}  # fmt: skip
DEFAULT = "Ocean"
SETTINGS = Path.home() / ".paracuda" / "settings.json"


def get_palette(name: str | None = None) -> dict[str, str]:
    """A palette by name, or the one chosen in PARACUDA-NG (else Ocean)."""
    if name is None:
        try:
            name = json.loads(SETTINGS.read_text("utf-8")).get("theme")
        except (OSError, ValueError, AttributeError):
            name = None
        if name not in PALETTES:
            name = DEFAULT
    if name not in PALETTES:
        raise ValueError(f"Unknown theme {name!r}. Choose from {list(PALETTES)}")
    palette = PALETTES[name]
    return {"TXT": palette["BNR"], **palette}


class Theme:
    """Applies a palette to ttk and draws the images that the controls use."""

    def __init__(self, root, palette: dict[str, str]) -> None:
        from tkinter import font, ttk

        self.root, self.colors = root, palette
        self.scale = root.winfo_fpixels("1i") / 96
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self._images: list[Any] = []  # tkinter does not keep images alive itself
        family = "Segoe UI"
        if family not in font.families(root):
            family = font.nametofont("TkDefaultFont", root=root).actual("family")
        self.fonts = {
            "normal": (family, 10),
            "bold": (family, 10, "bold"),
            "head": (family, 11, "bold"),
            "small": (family, 9),
            "title": (family, 15, "bold"),
        }
        self._configure()

    def px(self, size: float) -> int:
        """Pixels on this screen for a size designed at 96 dpi."""
        return round(size * self.scale)

    # -- Images -------------------------------------------------------------

    def _shape(self, size: tuple[int, int], back: str, draw, grow: int = 0) -> Any:
        """Image drawn at four times its size and reduced, for smooth edges.

        It is opaque, on the colour ``back`` that surrounds it, because Tk draws
        transparent images very slowly. Tk fills a control by repeating the
        middle of its image, so ``grow`` widens that middle to need few repeats.
        """
        from PIL import Image, ImageDraw, ImageTk

        width, height = (self.px(s) for s in size)
        zoom = 4
        image = Image.new("RGB", (width * zoom, height * zoom), back)
        draw(ImageDraw.Draw(image), width * zoom, height * zoom, zoom * self.scale)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        if grow:
            x, y = width // 2, height // 2
            wide = Image.new("RGB", (width + grow, height))
            wide.paste(image.crop((0, 0, x, height)), (0, 0))
            wide.paste(image.crop((x, 0, x + 1, height)).resize((grow, height)), (x, 0))
            wide.paste(image.crop((x, 0, width, height)), (x + grow, 0))
            image = Image.new("RGB", (width + grow, height + grow))
            image.paste(wide.crop((0, 0, width + grow, y)), (0, 0))
            image.paste(
                wide.crop((0, y, width + grow, y + 1)).resize((width + grow, grow)),
                (0, y),
            )
            image.paste(wide.crop((0, y, width + grow, height)), (0, y + grow))
        photo = ImageTk.PhotoImage(image, master=self.root)
        self._images.append(photo)
        return photo

    def _box(
        self,
        fill: str,
        line: str | None = None,
        radius: float = 7,
        weight: float = 1,
        back: str | None = None,
        grow: int = 200,
    ) -> Any:
        def draw(pen, w, h, unit):
            pen.rounded_rectangle(
                (0, 0, w - 1, h - 1), radius * unit, fill=fill,
                outline=line or fill, width=round(weight * unit),
            )  # fmt: skip

        return self._shape((28, 28), back or self.colors["CARD"], draw, grow)

    def circle(self, fill: str, line: str | None = None) -> Any:
        """Disc behind a step number."""

        def draw(pen, w, h, unit):
            pen.ellipse(
                (1, 1, w - 2, h - 2),
                fill=fill,
                outline=line or fill,
                width=round(1.5 * unit),
            )

        return self._shape((26, 26), self.colors["WIN"], draw)

    def _check(self, on: bool, disc: bool) -> Any:
        c = self.colors

        def draw(pen, w, h, unit):
            box = (unit, unit, w - unit, h - unit)
            fill, line = (c["PRI"], c["PRI"]) if on else (c["CARD"], c["MUT"])
            width = round(1.3 * unit)
            if disc:
                pen.ellipse(box, fill=fill, outline=line, width=width)
                if on:
                    r = w * 0.17
                    pen.ellipse(
                        (w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r), fill="white"
                    )
            else:
                pen.rounded_rectangle(
                    box, 3.5 * unit, fill=fill, outline=line, width=width
                )
                if on:
                    tick = [
                        (w * 0.27, h * 0.52),
                        (w * 0.44, h * 0.69),
                        (w * 0.74, h * 0.34),
                    ]
                    pen.line(tick, fill="white", width=round(1.9 * unit), joint="curve")

        return self._shape((16, 16), c["CARD"], draw)

    def _chevron(self) -> Any:
        def draw(pen, w, h, unit):
            points = [(w * 0.25, h * 0.4), (w * 0.5, h * 0.64), (w * 0.75, h * 0.4)]
            pen.line(
                points, fill=self.colors["MUT"], width=round(1.6 * unit), joint="curve"
            )

        return self._shape((18, 18), self.colors["CARD"], draw)

    # -- Styles -------------------------------------------------------------

    def _element(self, name: str, image: Any, *states: Any, border: int = 9) -> None:
        # Without a width and height, Tk would make every control image-sized.
        edge = self.px(border)
        self.style.element_create(
            name, "image", image, *states, border=edge, sticky="nsew",
            width=2 * edge, height=2 * edge,
        )  # fmt: skip

    def _button(
        self, style: str, fill: str, hover: str, text: str, line: str | None
    ) -> None:
        c, st = self.colors, self.style
        self._element(
            f"{style}.shape",
            self._box(fill, line),
            ("disabled", self._box(c["ACT"], c["ACT"])),
            ("pressed", self._box(hover, line)),
            ("active", self._box(hover, line)),
            ("focus", self._box(fill, c["ACCENT"], weight=2)),
        )
        label = [(f"{style}.label", {"sticky": "nsew"})]
        padding = [(f"{style}.padding", {"sticky": "nsew", "children": label})]
        st.layout(style, [(f"{style}.shape", {"sticky": "nsew", "children": padding})])
        st.configure(style, foreground=text, anchor="center", borderwidth=0)
        st.map(style, foreground=[("disabled", c["MUT"])], background=[])

    def _configure(self) -> None:
        c, st, f, px = self.colors, self.style, self.fonts, self.px
        win, card, text, muted = c["WIN"], c["CARD"], c["TXT"], c["MUT"]
        self.root.configure(background=win)
        st.configure(
            ".", background=win, foreground=text, font=f["normal"], borderwidth=0
        )

        self._element(
            "Card.shape",
            self._box(card, c["LINE"], radius=9, back=win, grow=500),
            border=11,
        )
        st.layout("Card.TFrame", [("Card.shape", {"sticky": "nsew"})])
        st.configure("Card.TFrame", background=win)
        st.configure("Panel.TFrame", background=card)
        for prefix, back in (("", win), ("Card.", card)):
            st.configure(f"{prefix}TLabel", background=back, foreground=text)
            st.configure(
                f"{prefix}Muted.TLabel",
                background=back,
                foreground=muted,
                font=f["small"],
            )
            st.configure(
                f"{prefix}Head.TLabel", background=back, foreground=text, font=f["head"]
            )
        st.configure(
            "Info.TLabel", background=card, foreground=c["INF"], font=f["small"]
        )

        # Card-coloured backgrounds: every one of these controls sits on a card.
        self._button("Primary.TButton", c["PRI"], c["PRI2"], "white", None)
        st.configure(
            "Primary.TButton", font=f["bold"], padding=(px(12), px(3)), background=card
        )
        self._button("TButton", c["ACT"], c["ACT2"], text, c["LINE"])
        st.configure("TButton", font=f["bold"], padding=(px(8), px(2)), background=card)

        self._element(
            "Field.shape",
            self._box(card, c["LINE"]),
            ("focus", self._box(card, c["PRI"], weight=1.6)),
        )
        area = {"sticky": "nsew"}
        st.layout(
            "TEntry",
            [("Field.shape", {"sticky": "nsew", "children": [
                ("Entry.padding", {"sticky": "nsew", "children": [("Entry.textarea", area)]})]})],
        )  # fmt: skip
        st.element_create("Chevron.downarrow", "image", self._chevron())
        st.layout(
            "TCombobox",
            [("Field.shape", {"sticky": "nsew", "children": [
                ("Chevron.downarrow", {"side": "right", "sticky": ""}),
                ("Combobox.padding", {"expand": True, "sticky": "nsew", "children": [
                    ("Combobox.textarea", area)]})]})],
        )  # fmt: skip
        for style in ("TEntry", "TCombobox"):
            st.configure(
                style, background=card, foreground=text, insertcolor=text,
                fieldbackground=card, padding=(px(3), px(1)),
                selectbackground=c["SEL"], selectforeground=text,
            )  # fmt: skip
            st.map(
                style, background=[], fieldbackground=[], bordercolor=[],
                foreground=[("disabled", muted)],
                selectbackground=[("!focus", card)], selectforeground=[("!focus", text)],
            )  # fmt: skip
        popup = "*TCombobox*Listbox."
        for option, value in {
            "background": card, "foreground": text, "font": f["normal"],
            "selectBackground": c["PRI"], "selectForeground": "white",
            "relief": "flat", "borderWidth": 0, "highlightThickness": 0,
        }.items():  # fmt: skip
            self.root.option_add(popup + option, value)

        for style, disc in (("TCheckbutton", False), ("TRadiobutton", True)):
            mark = f"{style}.mark"
            st.element_create(
                mark,
                "image",
                self._check(False, disc),
                ("selected", self._check(True, disc)),
            )
            st.layout(
                style,
                [(mark, {"side": "left", "sticky": ""}),
                 (f"{style}.padding", {"side": "left", "sticky": "nsew", "children": [
                     (f"{style}.label", {"sticky": "nsew"})]})],
            )  # fmt: skip
            st.configure(
                style, background=card, foreground=text, padding=(px(7), px(3))
            )
            st.map(style, background=[], foreground=[("disabled", muted)])

        st.configure(
            "Treeview", background=card, fieldbackground=card, foreground=text,
            borderwidth=0, relief="flat", rowheight=px(28),
        )  # fmt: skip
        st.layout("Treeview", [("Treeview.treearea", {"sticky": "nsew"})])
        st.configure(
            "Treeview.Heading", background=c["THDR"], foreground=text, font=f["bold"],
            relief="flat", borderwidth=0, padding=(px(6), px(6)),
        )  # fmt: skip
        st.map("Treeview.Heading", background=[("active", c["ACT2"])])
        st.map(
            "Treeview",
            background=[("selected", c["SEL"])],
            foreground=[("selected", text)],
        )

        # A slim bar without arrows.
        thumb, active = self._scroll_thumb(c["LINE"]), self._scroll_thumb(muted)
        st.element_create(
            "Slim.thumb", "image", thumb, ("active", active),
            border=(0, px(5)), sticky="nsew",
        )  # fmt: skip
        st.layout(
            "Vertical.TScrollbar",
            [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
                ("Slim.thumb", {"expand": True, "sticky": "nsew"})]})],
        )  # fmt: skip
        st.configure(
            "Vertical.TScrollbar", troughcolor=card, background=card,
            bordercolor=card, lightcolor=card, darkcolor=card, relief="flat",
        )  # fmt: skip
        st.map("Vertical.TScrollbar", background=[])

        for option in ("background", "lightcolor", "darkcolor"):
            st.configure("TProgressbar", **{option: c["PRI"]})
        st.configure(
            "TProgressbar",
            troughcolor=c["THDR"],
            bordercolor=c["THDR"],
            thickness=px(6),
        )

    def _scroll_thumb(self, color: str) -> Any:
        def draw(pen, w, h, unit):
            pen.rounded_rectangle(
                (2 * unit, 0, w - 2 * unit, h - 1), 3 * unit, fill=color
            )

        return self._shape((11, 24), self.colors["CARD"], draw)
