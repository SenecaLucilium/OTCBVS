import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from .batch import run_batch
from .dataset import Dataset
from .export import encode_annotations
from .pipeline import Augmenter, Plan, Step, profile
from .transforms import TRANSFORMS


def box_preview(image, annotations, classes, size):
    display = Image.fromarray(image).convert("RGB")
    display.thumbnail(size, Image.Resampling.LANCZOS)
    scale_x = display.width / image.shape[1]
    scale_y = display.height / image.shape[0]
    colors = ("#8ef9ad", "#ffd477", "#8edaff", "#ffabd8")
    draw = ImageDraw.Draw(display)
    for item in annotations or ():
        box = item.box
        coordinates = (box.x1 * scale_x, box.y1 * scale_y, max(box.x1 * scale_x, box.x2 * scale_x - 1), max(box.y1 * scale_y, box.y2 * scale_y - 1))
        color = colors[classes.index(item.label) % len(colors)]
        draw.rectangle(coordinates, outline=color, width=2)
    return ImageTk.PhotoImage(display)


class TransformPicker(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.enabled = {"flip_horizontal"}
        self.values = {item.name: {parameter.name: tk.StringVar(value=parameter.default) for parameter in item.parameters} for item in TRANSFORMS}
        self.probabilities = {item.name: tk.StringVar(value=item.probability) for item in TRANSFORMS}
        ttk.Label(self, text="Алгоритмы").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.listing = ttk.Treeview(self, columns=("use", "name"), show="headings", height=14, selectmode="browse")
        self.listing.heading("use", text="Вкл.")
        self.listing.heading("name", text="Преобразование")
        self.listing.column("use", width=48, stretch=False, anchor="center")
        self.listing.column("name", width=265)
        for item in TRANSFORMS:
            self.listing.insert("", "end", iid=item.name, values=("✓" if item.name in self.enabled else "", item.label))
        self.listing.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.listing.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.listing.configure(yscrollcommand=scroll.set)
        self.listing.bind("<<TreeviewSelect>>", self.edit_parameters)
        self.listing.bind("<Double-1>", self.toggle_clicked)
        self.listing.bind("<space>", self.toggle_selected)
        buttons = ttk.Frame(self)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)
        ttk.Button(buttons, text="Вкл. / выкл.", command=self.toggle_selected).pack(side="left")
        ttk.Button(buttons, text="Все", command=lambda: self.select_all(True)).pack(side="left", padx=4)
        ttk.Button(buttons, text="Очистить", command=lambda: self.select_all(False)).pack(side="left")
        self.editor = ttk.LabelFrame(self, text="Параметры", padding=7)
        self.editor.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.editor.columnconfigure(1, weight=1)
        self.listing.selection_set("flip_horizontal")
        self.listing.see("flip_horizontal")
        self.edit_parameters()

    def edit_parameters(self, event=None):
        for widget in self.editor.winfo_children():
            widget.destroy()
        selected = self.listing.selection()
        if not selected:
            return
        name = selected[0]
        item = next(transform for transform in TRANSFORMS if transform.name == name)
        ttk.Label(self.editor, text="Вероятность (пакет)").grid(row=0, column=0, sticky="w")
        ttk.Entry(self.editor, textvariable=self.probabilities[name], width=10).grid(row=0, column=1, sticky="ew", padx=(5, 0))
        for row, parameter in enumerate(item.parameters, 1):
            ttk.Label(self.editor, text=parameter.label).grid(row=row, column=0, sticky="w", pady=1)
            value = self.values[name][parameter.name]
            if parameter.choices:
                field = ttk.Combobox(self.editor, textvariable=value, values=parameter.choices, state="readonly", width=10)
            else:
                field = ttk.Entry(self.editor, textvariable=value, width=10)
                ttk.Label(self.editor, text=f"{parameter.minimum}…{parameter.maximum}").grid(row=row, column=2, sticky="w", padx=(4, 0))
            field.grid(row=row, column=1, sticky="ew", padx=(5, 0), pady=1)

    def toggle_clicked(self, event):
        name = self.listing.identify_row(event.y)
        if name:
            self.toggle(name)

    def toggle_selected(self, event=None):
        for name in self.listing.selection():
            self.toggle(name)
        return "break"

    def toggle(self, name):
        if name in self.enabled:
            self.enabled.remove(name)
        else:
            self.enabled.add(name)
        self.listing.set(name, "use", "✓" if name in self.enabled else "")

    def select_all(self, enabled):
        self.enabled = {item.name for item in TRANSFORMS} if enabled else set()
        for item in TRANSFORMS:
            self.listing.set(item.name, "use", "✓" if enabled else "")

    def plan(self, preview):
        steps = []
        for item in TRANSFORMS:
            if item.name in self.enabled:
                values = {key: variable.get() for key, variable in self.values[item.name].items()}
                probability = 1.0 if preview else float(self.probabilities[item.name].get())
                steps.append(Step(item.name, values, probability))
        if not steps:
            raise ValueError("Выберите хотя бы один алгоритм")
        return Plan(tuple(steps)).resolved()


class Application:
    def __init__(self, root, source=None):
        self.root = root
        self.dataset = None
        self.busy = False
        self.messages = queue.Queue()
        self.images = {}
        self.path = tk.StringVar(value="Выберите папку с classes.txt")
        self.frame = tk.StringVar()
        self.seed = tk.StringVar(value="42")
        self.copies = tk.StringVar(value="1")
        self.destination = tk.StringVar()
        self.mode = tk.StringVar(value="Полный набор")
        self.status = tk.StringVar(value="Ожидание датасета")
        root.title("OTCBVS · Аугментация RGB и ИК")
        root.minsize(1010, 730)
        root.geometry("1240x890")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        header = ttk.Frame(root, padding=(12, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        self.open_button = ttk.Button(header, text="Открыть датасет…", command=self.choose_dataset)
        self.open_button.grid(row=0, column=0, sticky="w")
        ttk.Label(header, textvariable=self.path, wraplength=700).grid(row=0, column=1, padx=10, sticky="w")
        ttk.Label(header, text="Seed").grid(row=0, column=2, padx=(8, 4))
        ttk.Entry(header, textvariable=self.seed, width=16).grid(row=0, column=3)
        content = ttk.Panedwindow(root, orient="horizontal")
        content.grid(row=1, column=0, sticky="nsew", padx=12)
        self.picker = TransformPicker(content)
        content.add(self.picker, weight=0)
        notebook = ttk.Notebook(content)
        content.add(notebook, weight=1)
        self.build_preview(notebook)
        self.build_batch(notebook)
        ttk.Label(root, textvariable=self.status, padding=(12, 7)).grid(row=2, column=0, sticky="ew")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(70, self.poll)
        if source is not None:
            try:
                self.open_dataset(source)
            except (OSError, ValueError) as error:
                root.after_idle(lambda message=str(error): messagebox.showerror("Датасет", message))

    def build_preview(self, notebook):
        tab = ttk.Frame(notebook, padding=8)
        notebook.add(tab, text="Одна пара")
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)
        controls = ttk.Frame(tab)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Кадр").grid(row=0, column=0, padx=(0, 6))
        self.frame_picker = ttk.Combobox(controls, textvariable=self.frame)
        self.frame_picker.grid(row=0, column=1, sticky="ew")
        self.preview_button = ttk.Button(controls, text="Применить выбранные", command=self.start_preview)
        self.preview_button.grid(row=0, column=2, padx=(6, 0))
        previews = ttk.Frame(tab)
        self.preview_area = previews
        previews.grid(row=1, column=0, sticky="nsew")
        previews.columnconfigure((0, 1), weight=1, uniform="image")
        self.panels = {}
        for row, modality in enumerate(("rgb", "ir")):
            for column, stage in enumerate(("source", "result")):
                title = f"{modality.upper()} · {'исходное' if stage == 'source' else 'результат'}"
                pane = ttk.LabelFrame(previews, text=title, padding=3)
                pane.grid(row=row, column=column, sticky="nsew", padx=2, pady=2)
                panel = ttk.Label(pane, text="—", anchor="center")
                panel.pack(fill="both", expand=True)
                self.panels[stage, modality] = panel
        texts = ttk.Notebook(tab)
        self.preview_texts = texts
        texts.grid(row=2, column=0, sticky="nsew", pady=(5, 0))
        self.annotation_widgets = {modality: self.text_tab(texts, f"{modality.upper()} · TXT", 6) for modality in ("rgb", "ir")}
        self.preview_events = self.text_tab(texts, "Журнал", 6)

    def build_batch(self, notebook):
        tab = ttk.Frame(notebook, padding=10)
        notebook.add(tab, text="Массовая обработка")
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(4, weight=1)
        ttk.Label(tab, text="Профиль").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(tab, textvariable=self.mode, values=("Полный набор", "Только геометрия", "Без аугментации", "Выбранные алгоритмы"), state="readonly").grid(row=0, column=1, columnspan=2, sticky="ew", padx=5)
        ttk.Label(tab, text="Копий на кадр").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(tab, from_=1, to=9999, textvariable=self.copies, width=8).grid(row=1, column=1, sticky="w", padx=5)
        ttk.Label(tab, text="Папка результата").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.destination).grid(row=2, column=1, sticky="ew", padx=5)
        ttk.Button(tab, text="Выбрать…", command=self.choose_destination).grid(row=2, column=2, sticky="e")
        self.batch_button = ttk.Button(tab, text="Запустить", command=self.start_batch)
        self.batch_button.grid(row=3, column=0, sticky="w", pady=8)
        self.progress = ttk.Progressbar(tab, mode="determinate")
        self.progress.grid(row=3, column=1, columnspan=2, sticky="ew", padx=5)
        self.batch_log = tk.Text(tab, height=12, wrap="word", state="disabled")
        self.batch_log.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=5)

    @staticmethod
    def text_tab(notebook, title, height):
        tab = ttk.Frame(notebook)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        text = tk.Text(tab, height=height, wrap="none", state="disabled")
        vertical = ttk.Scrollbar(tab, orient="vertical", command=text.yview)
        horizontal = ttk.Scrollbar(tab, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        text.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        notebook.add(tab, text=title)
        return text

    @staticmethod
    def set_text(widget, content):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def close(self):
        if self.busy:
            messagebox.showinfo("OTCBVS", "Дождитесь завершения обработки.")
        else:
            self.root.destroy()

    def choose_dataset(self):
        selected = filedialog.askdirectory(title="Папка датасета")
        if selected:
            try:
                self.open_dataset(Path(selected))
            except (OSError, ValueError) as error:
                messagebox.showerror("Датасет", str(error))

    def open_dataset(self, source):
        self.dataset = Dataset(source)
        self.path.set(str(self.dataset.root))
        self.frame_picker.configure(values=tuple(self.dataset.frames))
        self.frame.set(next(iter(self.dataset.frames)))
        self.destination.set(str(self.dataset.root.with_name(f"{self.dataset.root.name}_aug")))
        for panel in self.panels.values():
            panel.configure(image="", text="—")
        self.images.clear()
        for widget in (*self.annotation_widgets.values(), self.preview_events):
            self.set_text(widget, "")
        self.status.set(f"Найдено кадров: {len(self.dataset.frames)}")

    def choose_destination(self):
        initial = self.destination.get().strip()
        target = filedialog.asksaveasfilename(title="Имя новой папки результата", initialfile=Path(initial).name)
        if target:
            self.destination.set(target)

    def launch(self, job, kind):
        if self.busy:
            return
        self.busy = True
        for button in (self.open_button, self.preview_button, self.batch_button):
            button.configure(state="disabled")
        self.status.set("Обработка…")

        def work():
            try:
                self.messages.put((kind, job()))
            except Exception as error:
                self.messages.put(("error", str(error)))

        threading.Thread(target=work, daemon=True).start()

    def start_preview(self):
        try:
            dataset = self.dataset
            if dataset is None:
                raise ValueError("Сначала откройте датасет")
            pair_id = self.frame.get().strip()
            plan = self.picker.plan(preview=True)
            seed = int(self.seed.get())
        except ValueError as error:
            messagebox.showerror("Предпросмотр", str(error))
            return

        def preview():
            source = dataset.load(pair_id)
            return source, Augmenter(dataset).run(pair_id, plan, seed)

        self.launch(preview, "preview")

    def start_batch(self):
        try:
            dataset = self.dataset
            if dataset is None:
                raise ValueError("Сначала откройте датасет")
            modes = {"Без аугментации": "none", "Только геометрия": "geometry", "Полный набор": "full"}
            mode = modes.get(self.mode.get())
            plan = profile(mode) if mode else self.picker.plan(preview=False)
            seed, copies = int(self.seed.get()), int(self.copies.get())
            raw_path = self.destination.get().strip()
            if not raw_path:
                raise ValueError("Укажите папку результата")
            destination = Path(raw_path)
        except ValueError as error:
            messagebox.showerror("Массовая обработка", str(error))
            return

        def progress(done, total, pair_id):
            if done == total or done % max(1, total // 100) == 0:
                self.messages.put(("progress", (done, total, pair_id)))

        self.progress.configure(value=0)
        self.set_text(self.batch_log, "Сохранение в " + str(destination))
        self.launch(lambda: (destination, run_batch(dataset, destination, plan, seed, copies, progress)), "batch")

    def show_preview(self, source, generated):
        width = max(160, min(410, (self.preview_area.winfo_width() - 24) // 2))
        height = max(100, min(270, (self.root.winfo_height() - 295) // 2))
        for stage, sample in (("source", source), ("result", generated.sample)):
            for modality in ("rgb", "ir"):
                panel = self.panels[stage, modality]
                if modality not in sample.images:
                    panel.configure(image="", text="Нет кадра")
                    self.images.pop((stage, modality), None)
                    continue
                image = box_preview(sample.images[modality], sample.annotations[modality], self.dataset.classes, (width, height))
                self.images[stage, modality] = image
                panel.configure(image=image, text="")
        for modality, widget in self.annotation_widgets.items():
            items = generated.sample.annotations.get(modality)
            text = "Аннотация отсутствует." if items is None else encode_annotations(items)
            self.set_text(widget, text or "Файл пуст: в кадре нет объектов.")
        if "rgb" not in generated.sample.images and self.preview_texts.index("current") == 0:
            self.preview_texts.select(self.annotation_widgets["ir"].master)
        lines = []
        for event in generated.events:
            modalities = ", ".join(event["affected"]) or "без изменений"
            count = f"; отброшено {event['dropped']} из {event['considered']}" if event["considered"] else ""
            lines.append(f"{event['name']}: {modalities}{count} {event['note']}".rstrip())
        self.set_text(self.preview_events, "\n".join(lines))
        self.status.set(f"Готово: {source.key.pair_id}")

    def poll(self):
        while not self.messages.empty():
            kind, result = self.messages.get_nowait()
            if kind == "progress":
                done, total, pair_id = result
                self.progress.configure(maximum=total, value=done)
                self.status.set(f"{done} / {total} · {pair_id}")
                continue
            self.busy = False
            for button in (self.open_button, self.preview_button, self.batch_button):
                button.configure(state="normal")
            if kind == "error":
                self.status.set("Обработка остановлена")
                messagebox.showerror("Ошибка", result)
            elif kind == "preview":
                self.show_preview(*result)
            elif kind == "batch":
                destination, summary = result
                text = f"Папка: {destination}\nКадров: {summary['frames']}\nОтброшено рамок: {summary['dropped']} из {summary['considered']} ({summary['drop_fraction']:.2%})\nПогрешность обратного импорта: {summary['max_coordinate_error_px']:.6g} px"
                self.set_text(self.batch_log, text)
                self.status.set("Массовая обработка завершена")
        self.root.after(70, self.poll)


def launch(source=None):
    root = tk.Tk()
    Application(root, source)
    root.mainloop()
