"""A window that guides the user from a rough idea to data ready for modelling."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .client import EcosisClient, _default_client
from .dataset import Dataset
from .exceptions import EcosisError
from .paracuda import list_properties
from .spectra import SpectraData
from .theme import Theme, get_palette

PREVIEW_SIZE = 50
LARGE = 5000  # spectra; above this, loading everything is slow

# (label in the window, search() argument, name of the filter in the API)
FILTERS = (
    ("Theme", "theme", "Theme"),
    ("Genus", "genus", "Latin Genus"),
    ("Species", "species", "Latin Species"),
    ("Common name", "common_name", "Common Name"),
    ("Organization", "organization", "ecosis.organization"),
)
STEPS = ("Describe", "Choose dataset", "Choose spectra", "Prepare for PARACUDA-NG")
AUTO_NAMES = "S001, S002, ..."
AS_MEASURED = "As measured"


def ecosis_data_search(
    text: str = "",
    *,
    client: EcosisClient | None = None,
    theme: str | None = None,
) -> SpectraData | None:
    """Find and load EcoSIS data step by step in a window.

    1. Describe what you want with words and filters. The filter lists only
       offer values that still match something.
    2. Choose one of the matching datasets.
    3. Preview its spectra, and load all or some of them.
    4. If you like, save a file that PARACUDA-NG can load for modelling.

    The call waits until the window closes. It returns the loaded
    :class:`SpectraData`, or None if nothing was loaded, and prints the code
    that does the same without the window.

    Parameters
    ----------
    text
        Words to start the search with.
    client
        Client to use instead of the shared default one.
    theme
        ``"Ocean"``, ``"Slate"``, ``"Forest"``, ``"Light-Contrast"`` or
        ``"Dark"``. By default, the theme chosen in PARACUDA-NG.

    >>> data = ecosis.ecosis_data_search()
    """
    palette = get_palette(theme)
    root = _open_root()
    window = _Window(root, client or _default_client(), text, palette)
    try:
        root.mainloop()
    finally:
        window.close()
    if window.result is not None:
        print(f"Loaded {window.result!r}\nTo do this again without the window:")
        print(f"    data = {window.code}")
        if window.export_code:
            print(f"    {window.export_code}")
    return window.result


def _open_root():
    """Create the tkinter root window, or explain why that is impossible."""
    instead = "Use ecosis.search() and ecosis.get_spectra() instead."
    try:
        import tkinter as tk
    except ImportError as exc:
        raise EcosisError(
            f"The search window needs tkinter, which this Python lacks. {instead}"
        ) from exc
    for attempt in range(5):
        try:
            return tk.Tk()
        except tk.TclError as exc:
            # On Windows, Tk now and then fails to read its own start-up files
            # when windows are opened repeatedly; trying again then works.
            if attempt == 4 or "display" in str(exc):
                reason = str(exc).strip().splitlines()[0]
                raise EcosisError(
                    f"The search window could not be opened ({reason}). {instead}"
                ) from exc
            time.sleep(0.1)


class _Window:
    """State and widgets of the search window."""

    def __init__(
        self,
        root,
        client: EcosisClient,
        text: str = "",
        palette: dict[str, str] | None = None,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root, self.client = root, client
        self.result: SpectraData | None = None
        self.code = ""
        self.export_code = ""
        self.closed = False

        self.found = pd.DataFrame()
        self.options: dict[str, list[str]] = {arg: [] for _, arg, _ in FILTERS}
        self.query: dict[str, Any] | None = None
        self.dataset_id: str | None = None
        self.info: Dataset | None = None
        self.all_records: list[dict[str, Any]] = []
        self.matching: int | None = None

        # Workers only see the queue, never tkinter objects, which are not thread-safe.
        self._replies: queue.Queue = queue.Queue()
        self._waiting: dict[str, tuple[int, Any]] = {}
        self._token = 0
        self._search_timer: str | None = None

        root.title("EcoSIS Data Search")
        root.protocol("WM_DELETE_WINDOW", root.quit)
        self.theme = Theme(root, palette or get_palette())
        self.colors, self.px = self.theme.colors, self.theme.px
        width = min(self.px(1080), root.winfo_screenwidth() - 40)
        height = min(self.px(760), root.winfo_screenheight() - 100)
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, self.px(860)), min(height, self.px(600)))

        self._build(text)
        self._show(0)
        self._poll_timer = root.after(50, self._poll)
        self.search()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.root.after_cancel(self._poll_timer)
            self.root.destroy()

    # -- Background work ----------------------------------------------------

    def _run(self, job: str, work, done) -> None:
        """Run ``work()`` off the main thread, then ``done(result, error)``.

        Starting a job again makes the reply to the earlier one be ignored.
        """
        self._token += 1
        token, replies = self._token, self._replies
        self._waiting[job] = (token, done)

        def worker() -> None:
            try:
                reply = (job, token, work(), None)
            except Exception as exc:  # shown to the user in the status line
                reply = (job, token, None, exc)
            replies.put(reply)

        threading.Thread(target=worker, daemon=True).start()
        self.progress.pack(side="right", padx=self.px(16))
        self.progress.start(12)

    def _forget(self, job: str) -> None:
        self._waiting.pop(job, None)
        if not self._waiting:
            self.progress.stop()
            self.progress.pack_forget()

    def _poll(self) -> None:
        while not self._replies.empty():
            job, token, result, error = self._replies.get()
            if self._waiting.get(job, (None,))[0] == token:
                done = self._waiting[job][1]
                self._forget(job)
                done(result, error)
        self._poll_timer = self.root.after(50, self._poll)

    # -- Layout -------------------------------------------------------------

    def _build(self, text: str) -> None:
        tk, ttk, root, px, c = self.tk, self.ttk, self.root, self.px, self.colors
        self._build_banner()
        self._build_steps()

        # Packed before the pages so that they stay visible in a small window.
        status = tk.Frame(root, background=c["THDR"], height=px(26))
        status.pack(side="bottom", fill="x")
        status.pack_propagate(False)
        tk.Frame(status, background=c["PRI"], width=px(4)).pack(side="left", fill="y")
        self.status = tk.StringVar(root)
        tk.Label(
            status, textvariable=self.status, font=self.theme.fonts["small"],
            background=c["THDR"], foreground=c["TXT"], anchor="w",
        ).pack(side="left", padx=px(12))  # fmt: skip
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=px(120))

        bar = ttk.Frame(root, style="Panel.TFrame", padding=(px(20), px(10)))
        bar.pack(side="bottom", fill="x")
        tk.Frame(root, background=c["LINE"], height=1).pack(side="bottom", fill="x")
        self.next_button = ttk.Button(bar, style="Primary.TButton", command=self.next)
        self.next_button.pack(side="right")
        self.back_button = ttk.Button(bar, text="←  Back", command=self.back)
        self.back_button.pack(side="left")

        body = ttk.Frame(root, padding=(px(20), 0, px(20), px(14)))
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.pages = [ttk.Frame(body) for _ in STEPS]
        for page in self.pages:
            page.grid(row=0, column=0, sticky="nsew")
        self._build_describe(self.pages[0], text)
        self._build_datasets(self.pages[1])
        self._build_spectra(self.pages[2])
        self._build_paracuda(self.pages[3])

    def _build_banner(self) -> None:
        tk, px, c, fonts = self.tk, self.px, self.colors, self.theme.fonts
        banner = tk.Frame(self.root, background=c["BNR"])
        banner.pack(fill="x")
        tk.Frame(banner, background=c["ACCENT"], width=px(6)).pack(
            side="left", fill="y"
        )
        words = tk.Frame(banner, background=c["BNR"])
        words.pack(side="left", padx=px(18), pady=px(10))
        for line, font, color in (
            ("EcoSIS  Data Search", "title", "#FFFFFF"),
            (
                "Find spectra, load them, and prepare them for PARACUDA-NG",
                "small",
                "#A9C1DE",
            ),
        ):
            tk.Label(
                words,
                text=line,
                font=fonts[font],
                background=c["BNR"],
                foreground=color,
            ).pack(anchor="w")
        tk.Label(
            banner, text="ecosis.org", font=fonts["small"],
            background=c["BNR"], foreground="#A9C1DE",
        ).pack(side="right", padx=px(20))  # fmt: skip

    def _build_steps(self) -> None:
        """Numbered discs joined by lines: done, current, and still to come."""
        tk, ttk, px, c = self.tk, self.ttk, self.px, self.colors
        self.discs = {
            "done": (self.theme.circle(c["SEL"]), c["TXT"]),
            "current": (self.theme.circle(c["PRI"]), "white"),
            "ahead": (self.theme.circle(c["CARD"], c["LINE"]), c["MUT"]),
        }
        row = ttk.Frame(self.root, padding=(px(20), px(14)))
        row.pack(fill="x")
        self.step_labels = []
        for number, name in enumerate(STEPS, start=1):
            if number > 1:
                line = tk.Frame(row, background=c["LINE"], height=px(2))
                line.pack(side="left", fill="x", expand=True, padx=px(12))
            disc = tk.Label(
                row, text=number, compound="center", font=self.theme.fonts["bold"],
                background=c["WIN"], borderwidth=0, padx=0, pady=0,
            )  # fmt: skip
            disc.pack(side="left")
            label = ttk.Label(row, text=name)
            label.pack(side="left", padx=(px(8), 0))
            self.step_labels.append((disc, label))

    def _card(self, parent, heading: str = "", pad: int = 16, **grid):
        """White rounded panel; returns the frame to put things in."""
        ttk, px = self.ttk, self.px
        card = ttk.Frame(parent, style="Card.TFrame", padding=px(pad))
        card.grid(sticky="nsew", **grid)
        if heading:
            label = ttk.Label(card, text=heading, style="Card.Head.TLabel")
            label.pack(anchor="w", pady=(0, px(8)))
        inside = ttk.Frame(card, style="Panel.TFrame")
        inside.pack(fill="both", expand=True)
        return inside

    def _label(self, parent, text: str = "", muted: bool = False, **options):
        style = "Card.Muted.TLabel" if muted else "Card.TLabel"
        return self.ttk.Label(parent, text=text, style=style, **options)

    def _build_describe(self, page, text: str) -> None:
        tk, ttk, px = self.tk, self.ttk, self.px
        page.columnconfigure(0, weight=1)
        card = self._card(page, "What are you looking for?", pad=22, row=0, column=0)
        card.columnconfigure(1, weight=1)
        self._label(
            card,
            "Fill in what you remember. "
            "Each choice shortens the other lists to what still fits. "
            "Numbers in brackets count matching datasets.",
            muted=True,
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, px(12)))

        self.text = tk.StringVar(self.root, value=text)
        self._label(card, "Words").grid(row=1, column=0, sticky="w")
        entry = ttk.Entry(card, textvariable=self.text)
        entry.grid(row=1, column=1, sticky="ew", padx=(px(18), 0), pady=px(6))
        entry.focus_set()
        self.text.trace_add("write", lambda *_: self._search_soon())

        self.choices, self.boxes, self.available = {}, {}, {}
        for row, (label, arg, _) in enumerate(FILTERS, start=2):
            self._label(card, label).grid(row=row, column=0, sticky="w")
            choice = tk.StringVar(self.root)
            box = ttk.Combobox(card, textvariable=choice, height=15)
            box.configure(postcommand=lambda a=arg: self._narrow(a))
            box.grid(row=row, column=1, sticky="ew", padx=(px(18), 0), pady=px(6))
            box.bind("<<ComboboxSelected>>", lambda _: self.search())
            box.bind("<Return>", lambda _: self.search())
            box.bind("<FocusOut>", lambda _: self._search_soon())
            self.choices[arg], self.boxes[arg] = choice, box
            available = self._label(card, muted=True, width=13)
            available.grid(row=row, column=2, sticky="w", padx=(px(12), 0))
            self.available[arg] = available

        last = ttk.Frame(card, style="Panel.TFrame")
        last.grid(row=9, column=1, sticky="ew", padx=(px(18), 0), pady=(px(8), 0))
        ttk.Button(last, text="Clear all", command=self.clear).pack(side="right")
        self._label(
            last,
            "Tip: type part of a name, then open the list to see what fits.",
            muted=True,
        ).pack(side="left")

    def _scrolled(self, parent, widget) -> None:
        bar = self.ttk.Scrollbar(parent, command=widget.yview)
        widget.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y", padx=(self.px(4), 0))
        widget.pack(side="left", fill="both", expand=True)

    def _table(self, parent, columns: dict[str, tuple[str, int, str]]):
        """Table from {name: (heading, width, alignment)}; the first one stretches."""
        table = self.ttk.Treeview(
            parent,
            columns=list(columns),
            show="headings",
            selectmode="browse",
            height=4,
        )
        for i, (name, (heading, width, anchor)) in enumerate(columns.items()):
            table.heading(name, text=heading, anchor=anchor)
            table.column(name, width=self.px(width), anchor=anchor, stretch=i == 0)
        table.tag_configure("odd", background=self.colors["ODD"])
        self._scrolled(parent, table)
        return table

    def _build_datasets(self, page) -> None:
        tk, px, c = self.tk, self.px, self.colors
        page.rowconfigure(0, weight=3)
        page.rowconfigure(1, weight=2)
        page.columnconfigure(0, weight=1)

        inside = self._card(page, pad=12, row=0, column=0)
        self.table = self._table(
            inside,
            {
                "title": ("Dataset", 580, "w"),
                "n_spectra": ("Spectra", 90, "e"),
                "organization": ("Organization", 260, "w"),
            },
        )
        for name in ("title", "n_spectra", "organization"):
            self.table.heading(name, command=lambda n=name: self._sort_table(n))
        self.table.bind("<<TreeviewSelect>>", lambda _: self._dataset_selected())
        self.table.bind("<Double-1>", self._table_double_click)

        inside = self._card(page, pad=14, row=1, column=0, pady=(px(12), 0))
        self.details = tk.Text(
            inside, height=6, wrap="word", relief="flat", borderwidth=0,
            highlightthickness=0, font=self.theme.fonts["normal"], state="disabled",
            background=c["CARD"], foreground=c["TXT"], spacing2=px(2), cursor="arrow",
        )  # fmt: skip
        self.details.tag_configure("bold", font=self.theme.fonts["bold"])
        self.details.tag_configure(
            "head", font=self.theme.fonts["head"], foreground=c["TXT"], spacing3=px(4)
        )
        self._scrolled(inside, self.details)

    def _build_spectra(self, page) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        tk, ttk, px = self.tk, self.ttk, self.px
        page.columnconfigure(1, weight=1)
        page.rowconfigure(1, weight=1)
        self.heading = ttk.Label(page, style="Head.TLabel", wraplength=px(1000))
        self.heading.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, px(8)))

        form = self._card(page, "Filter", row=1, column=0, padx=(0, px(12)))
        self._label(form, "Keep only spectra where").pack(anchor="w")
        self.column = tk.StringVar(self.root)
        self.column_box = ttk.Combobox(
            form, textvariable=self.column, state="readonly", width=28, height=20
        )
        self.column_box.pack(anchor="w", pady=px(4))
        self.column_box.bind("<<ComboboxSelected>>", lambda _: self._column_selected())
        self._label(form, "is exactly").pack(anchor="w")
        self.value = tk.StringVar(self.root)
        self.value_box = ttk.Combobox(
            form, textvariable=self.value, width=28, height=20
        )
        self.value_box.pack(anchor="w", pady=px(4))
        self.value_box.bind("<<ComboboxSelected>>", lambda _: self.preview())
        self.value_box.bind("<Return>", lambda _: self.preview())
        self._label(
            form,
            f"The list shows values from the first {PREVIEW_SIZE} spectra. "
            "You can type others; capitals matter.",
            muted=True,
            wraplength=px(235),
        ).pack(anchor="w")
        buttons = ttk.Frame(form, style="Panel.TFrame")
        buttons.pack(anchor="w", pady=(px(8), px(20)))
        ttk.Button(buttons, text="Apply", command=self.preview).pack(side="left")
        ttk.Button(buttons, text="Remove", command=self._remove_filter).pack(
            side="left", padx=px(8)
        )

        ttk.Label(form, text="How many?", style="Card.Head.TLabel").pack(
            anchor="w", pady=(0, px(4))
        )
        self.amount = tk.StringVar(self.root, value="all")
        self.all_button = ttk.Radiobutton(
            form, text="All", variable=self.amount, value="all"
        )
        self.all_button.pack(anchor="w")
        first = ttk.Frame(form, style="Panel.TFrame")
        first.pack(anchor="w")
        ttk.Radiobutton(
            first, text="Only the first", variable=self.amount, value="first"
        ).pack(side="left")
        self.limit = tk.StringVar(self.root, value="100")
        entry = ttk.Entry(first, textvariable=self.limit, width=7)
        entry.pack(side="left", padx=px(4))
        entry.bind("<FocusIn>", lambda _: self.amount.set("first"))
        self.warning = self._label(form, muted=True, wraplength=px(235))
        self.warning.pack(anchor="w", pady=(px(6), 0))

        plot = self._card(page, pad=10, row=1, column=1)
        self.figure = Figure(
            figsize=(5, 3.4), dpi=108 * self.theme.scale, layout="constrained"
        )
        self.canvas = FigureCanvasTkAgg(self.figure, plot)
        widget = self.canvas.get_tk_widget()
        widget.configure(highlightthickness=0, borderwidth=0, background="white")
        widget.pack(fill="both", expand=True)

        self.code_text = self._code_line(page, row=2)
        for variable in (self.amount, self.limit):
            variable.trace_add("write", lambda *_: self._update_code())

    def _code_line(self, page, row: int):
        """Read-only line with the equivalent code and a button to copy it."""
        ttk, px = self.ttk, self.px
        code = self._card(
            page, pad=10, row=row, column=0, columnspan=2, pady=(px(12), 0)
        )
        text = self.tk.StringVar(self.root)
        self._label(code, "Same in code").pack(side="left")
        ttk.Button(code, text="Copy", command=lambda: self._copy(text)).pack(
            side="right"
        )
        ttk.Entry(code, textvariable=text, state="readonly").pack(
            side="left", fill="x", expand=True, padx=px(10)
        )
        return text

    def _build_paracuda(self, page) -> None:
        tk, ttk, px = self.tk, self.ttk, self.px
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        self.loaded = ttk.Label(page, style="Head.TLabel", wraplength=px(1000))
        self.loaded.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, px(8)))

        left = self._card(
            page, "Properties to model", row=1, column=0, padx=(0, px(12))
        )
        self._label(
            left,
            "Click to choose. The list shows every numeric column, so it can include "
            "plot numbers or coordinates that make no sense to predict.",
            muted=True,
            wraplength=px(620),
        ).pack(anchor="w", pady=(0, px(8)))
        holder = ttk.Frame(left, style="Panel.TFrame")
        holder.pack(fill="both", expand=True)
        self.properties = self._table(
            holder,
            {
                "name": ("Property", 260, "w"),
                "n": ("Samples", 80, "e"),
                "min": ("Min", 85, "e"),
                "mean": ("Mean", 85, "e"),
                "max": ("Max", 85, "e"),
            },
        )
        self.properties.bind("<ButtonRelease-1>", self._property_clicked)
        self.properties.bind("<space>", lambda _: self._toggle(self.properties.focus()))

        right = self._card(page, "Format", row=1, column=1)
        self._label(right, "Sample names from").pack(anchor="w")
        self.names = tk.StringVar(self.root, value=AUTO_NAMES)
        self.names_box = ttk.Combobox(
            right, textvariable=self.names, state="readonly", width=28, height=20
        )
        self.names_box.pack(anchor="w", pady=(px(4), px(10)))
        self._label(right, "Wavelengths (nm)").pack(anchor="w")
        span = ttk.Frame(right, style="Panel.TFrame")
        span.pack(anchor="w", pady=(px(4), px(10)))
        self.low, self.high = tk.StringVar(self.root), tk.StringVar(self.root)
        ttk.Entry(span, textvariable=self.low, width=9).pack(side="left")
        self._label(span, "to").pack(side="left", padx=px(8))
        ttk.Entry(span, textvariable=self.high, width=9).pack(side="left")
        self._label(right, "One band every (nm)").pack(anchor="w")
        self.every = tk.StringVar(self.root, value=AS_MEASURED)
        ttk.Combobox(
            right, textvariable=self.every, width=28, values=(AS_MEASURED, 1, 5, 10, 20)
        ).pack(anchor="w", pady=(px(4), px(10)))
        self.drop = tk.BooleanVar(self.root, value=True)
        ttk.Checkbutton(
            right, text="Leave out samples with no value", variable=self.drop
        ).pack(anchor="w")
        self.scale_note = ttk.Label(right, style="Info.TLabel", wraplength=px(235))
        self.scale_note.pack(anchor="w", pady=(px(8), px(14)))
        self.save_button = ttk.Button(
            right, text="Save for PARACUDA-NG...", command=self._ask_and_export
        )
        self.save_button.pack(anchor="w", fill="x")

        self.export_text = self._code_line(page, row=2)
        for variable in (self.names, self.low, self.high, self.every, self.drop):
            variable.trace_add("write", lambda *_: self._update_export_code())

    # -- Navigation ---------------------------------------------------------

    def _show(self, step: int) -> None:
        self.step = step
        self.pages[step].tkraise()
        for i, (disc, label) in enumerate(self.step_labels):
            state = "done" if i < step else "current" if i == step else "ahead"
            image, color = self.discs[state]
            disc.configure(image=image, foreground=color)
            label.configure(style="Head.TLabel" if i == step else "Muted.TLabel")
        self._update_buttons()

    def _update_buttons(self) -> None:
        loading = "load" in self._waiting
        text, ready = [
            (
                f"Show {len(self.found):,} dataset{'' if len(self.found) == 1 else 's'}  →",
                len(self.found) > 0 and "search" not in self._waiting,
            ),
            ("Preview spectra  →", self.dataset_id is not None),
            ("Load data  →", self.matching not in (None, 0) and not loading),
            ("Finish", "export" not in self._waiting),
        ][self.step]
        self.next_button.configure(text=text)
        self.next_button.state(["!disabled" if ready else "disabled"])
        can_go_back = self.step > 0 and not {"load", "export"} & set(self._waiting)
        self.back_button.state(["!disabled" if can_go_back else "disabled"])

    def next(self) -> None:
        if self.step == 0:
            query = self._read_query()
            if query is None:
                return
            if query != self.query:  # typed but not searched yet
                self.search()
                return
            self._show(1)
            self.status.set("Click a dataset to read about it.")
        elif self.step == 1:
            self._open_dataset()
        elif self.step == 2:
            self.load()
        else:
            self.root.quit()

    def back(self) -> None:
        self._forget("open")
        self._forget("preview")
        self.status.set("")
        if self.step == 3:
            self.result, self.code, self.export_code = None, "", ""
        self._show(self.step - 1)
        if self.step == 0:
            self._report_matches()

    # -- Step 1: describe ---------------------------------------------------

    @staticmethod
    def _plain(choice: str) -> str:
        """Remove the count that the lists add: "acer (33)" -> "acer"."""
        head, bracket, tail = choice.rpartition(" (")
        return head if bracket and tail.rstrip(")").isdigit() else choice

    def _read_query(self) -> dict[str, Any] | None:
        """Arguments for ``search``, or None if a filter value does not exist."""
        query: dict[str, Any] = {"text": self.text.get().strip()}
        for label, arg, _ in FILTERS:
            choice = self.choices[arg].get()
            if not choice.strip():
                continue
            known = {
                self._plain(o).strip().lower(): self._plain(o)
                for o in self.options[arg]
            }
            value = known.get(self._plain(choice).strip().lower())
            if value is None:
                self.status.set(
                    f"{label}: no match for “{choice.strip()}” with the other "
                    "choices. Open the list to see what fits."
                )
                return None
            query[arg] = value
        return query

    def _search_soon(self) -> None:
        if self._search_timer:
            self.root.after_cancel(self._search_timer)
        self._search_timer = self.root.after(400, self._search_if_changed)

    def _search_if_changed(self) -> None:
        self._search_timer = None
        query = self._read_query()
        if query is not None and query != self.query:
            self.search()

    def search(self) -> None:
        first = self.query is None
        query = {"text": self.text.get().strip()} if first else self._read_query()
        if query is None:
            return
        self.query = query
        client = self.client

        def work():
            filters = {name: query[arg] for _, arg, name in FILTERS if arg in query}
            return client.search(**query), client.facets(query["text"], filters=filters)

        self._run("search", work, self._searched)
        self.status.set("Searching...")
        for label in self.available.values():
            label.configure(text="updating...")
        self._update_buttons()

    def _searched(self, result, error) -> None:
        if error:
            self.found = pd.DataFrame()
            self.query = {}  # so that the next attempt is not seen as unchanged
            for label in self.available.values():
                label.configure(text="")
            self.status.set(f"Search failed: {error}")
            self._update_buttons()
            return
        self.found, facets = result
        for _, arg, name in FILTERS:
            counts = facets.get(name, pd.Series(dtype="int64"))
            self.options[arg] = [f"{v} ({n})" for v, n in counts.items()]
            self.available[arg].configure(text=f"{len(counts):,} available")
            self._refresh_open_list(arg)
        self.dataset_id = None
        self._fill_table()
        self._report_matches()
        self._update_buttons()

    def _report_matches(self) -> None:
        n = len(self.found)
        self.status.set(
            f"{n:,} matching dataset{'' if n == 1 else 's'}."
            if n
            else "Nothing matches. Remove a word or a filter."
        )

    def _narrow(self, arg: str) -> None:
        """Offer the values that contain what has been typed."""
        typed = self._plain(self.choices[arg].get()).strip().lower()
        options = self.options[arg]
        exact = any(self._plain(o).lower() == typed for o in options)
        shown = options if exact else [o for o in options if typed in o.lower()]
        self.boxes[arg]["values"] = shown

    def _refresh_open_list(self, arg: str) -> None:
        """Update a list that was opened before the search finished."""
        popup = f"{self.boxes[arg]}.popdown"
        call = self.root.tk.call
        if int(call("winfo", "exists", popup)) and int(call("winfo", "ismapped", popup)):
            call("ttk::combobox::Post", str(self.boxes[arg]))

    def clear(self) -> None:
        self.text.set("")
        for choice in self.choices.values():
            choice.set("")
        self.search()

    # -- Step 2: datasets ---------------------------------------------------

    def _fill_table(self) -> None:
        self.table.delete(*self.table.get_children())
        for i, (key, row) in enumerate(self.found.iterrows()):
            count = f"{row['n_spectra']:,}" if pd.notna(row["n_spectra"]) else ""
            values = (row["title"], count, row["organization"] or "")
            self.table.insert(
                "", "end", iid=key, values=values, tags=("odd",) if i % 2 else ()
            )
        self._write_details([])

    def _sort_table(self, column: str) -> None:
        if self.found.empty:
            return
        ascending = column != "n_spectra"
        self.found = self.found.sort_values(
            column,
            ascending=ascending,
            key=None if column == "n_spectra" else lambda s: s.str.lower(),
        )
        for position, key in enumerate(self.found.index):
            self.table.move(key, "", position)
            self.table.item(key, tags=("odd",) if position % 2 else ())

    def _dataset_selected(self) -> None:
        selected = self.table.selection()
        if not selected:
            return
        self.dataset_id = selected[0]
        row = self.found.loc[self.dataset_id]
        self._write_details(
            [
                (f"{row['title']}\n", "head"),
                (f"{row['description'] or 'No description.'}\n\n", ""),
                ("Themes: ", "bold"),
                (f"{', '.join(row['theme'])}\n", ""),
                ("Keywords: ", "bold"),
                (", ".join(row["keywords"]), ""),
            ]
        )
        self.status.set("")
        self._update_buttons()

    def _table_double_click(self, event) -> None:
        if self.table.identify_row(event.y) and self.dataset_id:
            self._open_dataset()

    def _write_details(self, parts: list[tuple[str, str]]) -> None:
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        for text, tag in parts:
            self.details.insert("end", text, tag)
        self.details.configure(state="disabled")

    def _open_dataset(self) -> None:
        client, key = self.client, self.dataset_id
        self._run("open", lambda: client.get_dataset(key), self._opened)
        self.status.set("Opening the dataset...")

    def _opened(self, info, error) -> None:
        if error:
            self.status.set(f"Could not open the dataset: {error}")
            return
        self.info = info
        self.heading.configure(text=info.title)
        self.column.set("")
        self.value.set("")
        self.column_box["values"] = self.value_box["values"] = ()
        self.all_records = []
        self.amount.set("first" if info.n_spectra > LARGE else "all")
        self.limit.set("1000" if info.n_spectra > LARGE else "100")
        self._show(2)
        self.preview()

    # -- Step 3: spectra ----------------------------------------------------

    def _filters(self) -> dict[str, str]:
        column, value = self.column.get(), self.value.get().strip()
        return {column: value} if column and value else {}

    def preview(self) -> None:
        client, info, filters = self.client, self.info, self._filters()
        self.matching = None
        self._run(
            "preview",
            lambda: client._spectra_page(info, filters, PREVIEW_SIZE),
            self._previewed,
        )
        self.status.set("Fetching a preview...")
        self._update_code()
        self._update_buttons()

    def _previewed(self, page, error) -> None:
        self.figure.clear()
        if error:
            self.status.set(f"Preview failed: {error}")
            self.canvas.draw_idle()
            return
        self.matching, records = page["total"], page["items"]
        if not self._filters():
            self.all_records = records
            skip = ("_id", "ecosis", "datapoints")
            names = dict.fromkeys(k for r in records for k in r if k not in skip)
            self.column_box["values"] = sorted(names, key=str.lower)

        self.all_button.configure(text=f"All ({self.matching:,})")
        self.warning.configure(
            text=f"Loading all {self.matching:,} can take several minutes."
            if self.matching > LARGE
            else ""
        )
        if not records:
            self.status.set("No spectra match this filter.")
        else:
            self.status.set(
                f"Preview: the first {len(records):,} of {self.matching:,} spectra."
            )
            self._draw(records)
        self.canvas.draw_idle()
        self._update_code()
        self._update_buttons()

    def _draw(self, records: list[dict[str, Any]]) -> None:
        """Preview plot, coloured by the chosen column where that is readable."""
        self.figure.clear()
        try:
            data = SpectraData.from_records(records, dataset=self.info)
            column = self.column.get().replace("\ufeff", "").strip()
            values = data.metadata.get(column)
            readable = values is not None and (
                1 < values.nunique() <= 8
                or (pd.api.types.is_numeric_dtype(values) and values.nunique() > 8)
            )
            data.plot(
                ax=self.figure.add_subplot(), color_by=column if readable else None
            )
        except Exception as exc:  # a plot problem must not prevent loading
            self.figure.clear()
            self.status.set(f"No preview plot: {exc}")
        self.canvas.draw_idle()

    def _column_selected(self) -> None:
        column = self.column.get()
        values = {
            str(r[column]) for r in self.all_records if r.get(column) not in (None, "")
        }

        def order(value: str):
            try:
                return 0, float(value), value
            except ValueError:
                return 1, 0.0, value.lower()

        self.value_box["values"] = sorted(values, key=order)
        had_value = bool(self.value.get())
        self.value.set("")
        if had_value:
            self.preview()
        else:
            self._draw(self.all_records)

    def _remove_filter(self) -> None:
        self.column.set("")
        self.value.set("")
        self.preview()

    def _arguments(self) -> dict[str, Any]:
        """Options for ``get_spectra``; raises ValueError for a bad number."""
        arguments: dict[str, Any] = {}
        if self.amount.get() == "first":
            limit = int(self.limit.get().replace(",", ""))
            if limit < 1:
                raise ValueError
            arguments["limit"] = limit
        if self._filters():
            arguments["filters"] = self._filters()
        return arguments

    def _update_code(self) -> None:
        if self.info is None:
            return
        try:
            arguments = self._arguments()
        except ValueError:
            self.code_text.set("")
            return
        options = "".join(f", {k}={v!r}" for k, v in arguments.items())
        self.code_text.set(f"ecosis.get_spectra({self.info.name!r}{options})")

    def _copy(self, text) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text.get())
        self.status.set("Copied.")

    def load(self) -> None:
        try:
            arguments = self._arguments()
        except ValueError:
            self.status.set("“Only the first” needs a whole number above 0.")
            return
        client, info = self.client, self.info
        self._update_code()
        self.code = self.code_text.get()
        self._run("load", lambda: client.get_spectra(info, **arguments), self._loaded)
        self.status.set("Loading the spectra...")
        self._update_buttons()

    def _loaded(self, data, error) -> None:
        if error:
            self.status.set(f"Loading failed: {error}")
            self._update_buttons()
            return
        self.result = data
        self._show_loaded(data)

    # -- Step 4: PARACUDA-NG ------------------------------------------------

    def _show_loaded(self, data: SpectraData) -> None:
        w = data.wavelengths
        self.loaded.configure(
            text=f"Loaded {len(data):,} spectra with {len(w):,} bands from {self.info.title}"
        )
        self.chosen: set[str] = set()
        self.properties.delete(*self.properties.get_children())
        # Item ids are positions: column names can contain any character.
        self.candidates = list_properties(data)
        for i, (name, row) in enumerate(self.candidates.iterrows()):
            numbers = [f"{row[k]:.4g}" for k in ("min", "mean", "max")]
            values = (f"☐  {name}", f"{int(row['n']):,}", *numbers)
            tags = ("odd",) if i % 2 else ()
            self.properties.insert("", "end", iid=str(i), values=values, tags=tags)
        self.names_box["values"] = (AUTO_NAMES, *map(str, data.metadata.columns))
        self.names.set(AUTO_NAMES)
        self.low.set(f"{max(w[0], 350):g}" if len(w) else "")
        self.high.set(f"{min(w[-1], 14500):g}" if len(w) else "")
        self.every.set(AS_MEASURED)
        self.drop.set(True)
        self.scale_note.configure(
            text={
                1.0: "Values are already 0-1, as PARACUDA-NG expects.",
                100.0: "Values look like percent and will be divided by 100.",
                10000.0: "Values look scaled by 10,000 and will be divided by it.",
            }[data.scale]
        )
        self.export_code = ""
        self._update_export_code()
        self._show(3)
        self.status.set(
            "The data are loaded. Choose properties to save a PARACUDA-NG file, or Finish."
            if len(self.candidates)
            else "The data are loaded. This dataset has no numeric property to model."
        )

    def _property_clicked(self, event) -> None:
        if self.properties.identify_region(event.x, event.y) == "cell":
            self._toggle(self.properties.identify_row(event.y))

    def _toggle(self, item: str) -> None:
        if not item:
            return
        name = self.candidates.index[int(item)]
        self.chosen ^= {name}
        mark = "☑" if name in self.chosen else "☐"
        self.properties.set(item, "name", f"{mark}  {name}")
        self._update_export_code()

    def _export_options(self) -> dict[str, Any]:
        """Options for ``to_paracuda``; ValueError says what to correct."""
        if not self.chosen:
            raise ValueError("Choose at least one property to model.")
        options: dict[str, Any] = {
            "properties": [p for p in self.candidates.index if p in self.chosen]
        }
        if self.names.get() != AUTO_NAMES:
            options["names"] = self.names.get()
        try:
            low, high = float(self.low.get()), float(self.high.get())
        except ValueError:
            raise ValueError("The wavelength range needs two numbers.") from None
        if low >= high:
            raise ValueError("The first wavelength must be below the second.")
        w = self.result.wavelengths
        if low > w[0] or high < w[-1]:
            options["wavelengths"] = (low, high)
        if self.every.get().strip() != AS_MEASURED:
            try:
                options["step"] = float(self.every.get())
            except ValueError:
                raise ValueError("“One band every” needs a number.") from None
            if options["step"] <= 0:
                raise ValueError("“One band every” must be above 0.")
        if not self.drop.get():
            options["drop_missing"] = False
        return options

    def _update_export_code(self, path: str = "paracuda_input.xlsx") -> None:
        if self.result is None:
            return
        try:
            options = self._export_options()
        except ValueError:
            self.export_text.set("")
        else:
            arguments = "".join(f", {k}={v!r}" for k, v in options.items())
            self.export_text.set(f"data.to_paracuda({path!r}{arguments})")
        self.save_button.state(["!disabled" if self.chosen else "disabled"])

    def _ask_and_export(self) -> None:
        from tkinter import filedialog

        try:
            self._export_options()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        # Excel files of this size take minutes to write and to open.
        large = self.result.spectra.size > 3_000_000
        kinds = [("Excel workbook", "*.xlsx"), ("CSV file", "*.csv")]
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save for PARACUDA-NG",
            initialfile=f"{self.info.name[:60].strip('-')}_paracuda",
            defaultextension=".csv" if large else ".xlsx",
            filetypes=kinds[::-1] if large else kinds,
        )
        if path:
            self.export(path)

    def export(self, path: str) -> None:
        try:
            options = self._export_options()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        data = self.result
        self._update_export_code(path)
        code = self.export_text.get()
        self._run(
            "export",
            lambda: (
                path,
                code,
                data.to_paracuda(path, **options).shape,
                len(options["properties"]),
            ),
            self._exported,
        )
        self.save_button.state(["disabled"])
        self.status.set("Saving...")
        self._update_buttons()

    def _exported(self, result, error) -> None:
        self.save_button.state(["!disabled"])
        self._update_buttons()
        if error:
            self.status.set(f"Could not save: {error}")
            return
        path, self.export_code, (rows, columns), n = result
        self.status.set(
            f"Saved {Path(path).name}: {rows:,} samples, {n} "
            f"propert{'y' if n == 1 else 'ies'}, {columns - n - 1:,} bands. "
            "Open it in PARACUDA-NG with Load Excel."
        )
