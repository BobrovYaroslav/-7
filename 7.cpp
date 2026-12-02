import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


DATA_DIR = Path(__file__).resolve().parent.parent / "5" / "external_sort_project"
DEFAULT_FILES = ("data_sorted.txt", "sorted_python.csv", "data.csv")
CHUNK_SIZE = 50_000
SAMPLE_SIZE = 50_000

ALIASES = {
    "id": {"id", "ид", "идентификатор"},
    "last_name": {"last_name", "surname", "фамилия"},
    "first_name": {"first_name", "имя"},
    "age": {"age", "возраст"},
    "city": {"city", "город"},
    "salary": {"salary", "зарплата", "заработная плата"},
}

df_display = pd.DataFrame()
city_stats = pd.DataFrame()
dataset_stats = {}
current_chart = "age"
source_var = None
city_var = None
status_var = None
root = None
canvas = None
fig = None
city_combo = None
metric_labels = {}
load_button = None
loading = False


def _normalize_columns(frame):
    """Map the input headers from folder 5 to the dashboard's expected names."""
    rename = {}
    for column in frame.columns:
        normalized = str(column).strip().lower().replace("\ufeff", "")
        for canonical, aliases in ALIASES.items():
            if normalized in aliases:
                rename[column] = canonical
                break
    frame = frame.rename(columns=rename)
    required = {"age", "city", "salary"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "В файле не найдены обязательные столбцы: "
            + ", ".join(sorted(missing))
            + ". Ожидаются id, last_name, first_name, age, city, salary."
        )
    return frame


def load_dataset(path):
    """Read the potentially large folder-5 CSV in chunks and keep a chart sample."""
    sample = None
    aggregates = {}
    total_count = 0
    age_sum = 0.0
    salary_sum = 0.0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, encoding="utf-8-sig"):
        chunk = _normalize_columns(chunk)
        chunk["age"] = pd.to_numeric(chunk["age"], errors="coerce")
        chunk["salary"] = pd.to_numeric(chunk["salary"], errors="coerce")
        chunk = chunk.dropna(subset=["age", "salary"])
        if chunk.empty:
            continue
        chunk["city"] = chunk["city"].fillna("Не указан").astype(str)

        total_count += len(chunk)
        age_sum += float(chunk["age"].sum())
        salary_sum += float(chunk["salary"].sum())

        grouped = chunk.groupby("city", observed=True).agg(
            count=("age", "size"),
            age_sum=("age", "sum"),
            salary_sum=("salary", "sum"),
        )
        for city, values in grouped.iterrows():
            current = aggregates.setdefault(
                city, {"count": 0, "age_sum": 0.0, "salary_sum": 0.0}
            )
            current["count"] += int(values["count"])
            current["age_sum"] += float(values["age_sum"])
            current["salary_sum"] += float(values["salary_sum"])

        sample_chunk = chunk[["age", "salary", "city"]]
        if len(sample_chunk) > SAMPLE_SIZE:
            sample_chunk = sample_chunk.sample(n=SAMPLE_SIZE, random_state=42)
        sample = (
            sample_chunk.reset_index(drop=True)
            if sample is None
            else pd.concat([sample, sample_chunk], ignore_index=True)
        )
        if len(sample) > SAMPLE_SIZE:
            sample = sample.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)

    if total_count == 0:
        raise ValueError("В выбранном файле не найдено строк с корректными возрастом и зарплатой.")

    cities = pd.DataFrame.from_dict(aggregates, orient="index")
    cities.index.name = "city"
    cities = cities.reset_index()
    cities["average_salary"] = cities["salary_sum"] / cities["count"]
    cities = cities.sort_values("average_salary", ascending=False)

    stats = {
        "count": total_count,
        "age_sum": age_sum,
        "salary_sum": salary_sum,
        "sample_count": len(sample),
        "city_count": len(cities),
    }
    return sample, cities, stats


def _filtered_sample():
    if df_display.empty:
        return df_display
    selected_city = city_var.get()
    if selected_city != "Все города":
        return df_display[df_display["city"] == selected_city]
    return df_display


def _update_metrics():
    selected_city = city_var.get()
    if selected_city == "Все города":
        count = dataset_stats.get("count", 0)
        age_total = dataset_stats.get("age_sum", 0.0)
        salary_total = dataset_stats.get("salary_sum", 0.0)
        city_count = dataset_stats.get("city_count", 0)
    else:
        row = city_stats[city_stats["city"] == selected_city]
        if row.empty:
            count = 0
            age_total = salary_total = 0.0
        else:
            item = row.iloc[0]
            count = int(item["count"])
            age_total = float(item["age_sum"])
            salary_total = float(item["salary_sum"])
        city_count = 1 if count else 0

    metric_labels["records"].config(text=f"{count:,}")
    metric_labels["age"].config(text=f"{age_total / count:.1f}" if count else "—")
    metric_labels["salary"].config(
        text=f"{salary_total / count:,.0f}" if count else "—"
    )
    metric_labels["cities"].config(text=str(city_count))


def _draw_chart(chart):
    global current_chart
    current_chart = chart
    if not dataset_stats:
        return

    data = _filtered_sample()
    if data.empty:
        messagebox.showwarning("Нет данных", "Для выбранного фильтра нет строк.")
        return

    fig.clear()
    ax = fig.add_subplot(111)
    selected_city = city_var.get()
    city_note = "" if selected_city == "Все города" else f" — {selected_city}"

    if chart == "age":
        sns.histplot(data=data, x="age", bins=25, color="#3478c8", ax=ax)
        ax.set(title=f"Распределение по возрасту{city_note}", xlabel="Возраст", ylabel="Количество")
    elif chart == "salary":
        cities = city_stats
        if selected_city != "Все города":
            cities = cities[cities["city"] == selected_city]
        sns.barplot(data=cities, x="city", y="average_salary", color="#38a169", ax=ax)
        ax.set(title="Средняя зарплата по городам", xlabel="Город", ylabel="Средняя зарплата")
        ax.tick_params(axis="x", rotation=25)
    elif chart == "scatter":
        sns.scatterplot(
            data=data,
            x="age",
            y="salary",
            hue="city",
            alpha=0.65,
            s=24,
            ax=ax,
        )
        ax.set(title=f"Возраст и зарплата{city_note}", xlabel="Возраст", ylabel="Зарплата")
        ax.legend(title="Город")
    elif chart == "heatmap":
        correlations = data[["age", "salary"]].corr()
        sns.heatmap(
            correlations,
            annot=True,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
        )
        ax.set_title(f"Корреляция показателей{city_note}")

    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    canvas.draw_idle()


def on_filter_change(*_):
    _update_metrics()
    _draw_chart(current_chart)


def _load_complete(path, result=None, error=None):
    global df_display, city_stats, dataset_stats, loading
    loading = False
    load_button.config(state=tk.NORMAL)
    if error is not None:
        status_var.set("Не удалось загрузить файл")
        messagebox.showerror("Ошибка загрузки", str(error))
        return

    df_display, city_stats, dataset_stats = result
    cities = ["Все города"] + city_stats["city"].astype(str).tolist()
    city_combo["values"] = cities
    if city_var.get() not in cities:
        city_var.set("Все города")
    source_var.set(str(path))
    _update_metrics()
    _draw_chart(current_chart)
    status_var.set(
        f"Загружено {dataset_stats['count']:,} записей; "
        f"графики построены по выборке {dataset_stats['sample_count']:,} строк"
    )


def load_file(path):
    global loading
    if loading:
        return
    path = Path(path)
    if not path.is_file():
        messagebox.showwarning("Файл не найден", f"Не найден файл:\n{path}")
        return

    loading = True
    load_button.config(state=tk.DISABLED)
    status_var.set("Загрузка данных из файла...")

    def worker():
        try:
            result = load_dataset(path)
            root.after(0, lambda result=result: _load_complete(path, result=result))
        except Exception as exc:
            root.after(0, lambda exc=exc: _load_complete(path, error=exc))

    threading.Thread(target=worker, daemon=True).start()


def choose_file():
    path = filedialog.askopenfilename(
        title="Выберите результат сортировки из папки 5",
        initialdir=str(DATA_DIR if DATA_DIR.exists() else Path.home()),
        filetypes=[("CSV и TXT", "*.csv *.txt"), ("Все файлы", "*.*")],
    )
    if path:
        load_file(path)


def refresh_data():
    path = source_var.get()
    if path and Path(path).is_file():
        load_file(path)
        return
    for filename in DEFAULT_FILES:
        candidate = DATA_DIR / filename
        if candidate.is_file():
            load_file(candidate)
            return
    messagebox.showinfo(
        "Нет данных",
        "В папке 5 пока не найден результат сортировки. "
        "Сначала запустите сортировку, затем выберите файл data_sorted.txt.",
    )


def export_plot():
    path = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")],
    )
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")
        messagebox.showinfo("Экспорт", f"График сохранён:\n{path}")


def main():
    global root, canvas, fig, source_var, city_var, status_var, city_combo, load_button
    global metric_labels

    root = tk.Tk()
    root.title("Дашборд — результаты сортировки из папки 5")
    root.geometry("1180x780")
    root.minsize(900, 600)
    root.configure(bg="#f1f4f8")

    source_var = tk.StringVar()
    city_var = tk.StringVar(value="Все города")
    status_var = tk.StringVar(value=f"Источник данных: {DATA_DIR}")

    toolbar = tk.Frame(root, bg="#e3eaf2")
    toolbar.pack(fill=tk.X, padx=8, pady=8)
    load_button = tk.Button(toolbar, text="Выбрать файл…", command=choose_file)
    load_button.pack(side=tk.LEFT, padx=4, pady=5)
    tk.Button(toolbar, text="Обновить данные", command=refresh_data).pack(
        side=tk.LEFT, padx=4
    )
    tk.Button(toolbar, text="Экспорт графика", command=export_plot).pack(
        side=tk.RIGHT, padx=4
    )
    tk.Label(
        toolbar,
        textvariable=source_var,
        bg="#e3eaf2",
        anchor=tk.W,
    ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

    content = tk.Frame(root, bg="#f1f4f8")
    content.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

    sidebar = tk.Frame(content, bg="white", width=190, relief=tk.GROOVE, bd=1)
    sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
    sidebar.pack_propagate(False)
    tk.Label(sidebar, text="Фильтр", font=("Arial", 12, "bold"), bg="white").pack(
        anchor=tk.W, padx=10, pady=(12, 4)
    )
    tk.Label(sidebar, text="Город:", bg="white").pack(anchor=tk.W, padx=10)
    city_combo = ttk.Combobox(
        sidebar, textvariable=city_var, values=["Все города"], state="readonly"
    )
    city_combo.pack(fill=tk.X, padx=10, pady=(3, 10))
    city_combo.bind("<<ComboboxSelected>>", on_filter_change)
    tk.Label(
        sidebar,
        text="Загрузка выполняется блоками, поэтому большие CSV-файлы не загружаются целиком.",
        bg="white",
        wraplength=165,
        justify=tk.LEFT,
    ).pack(anchor=tk.W, padx=10, pady=8)
    tk.Label(
        sidebar,
        text=f"По умолчанию ищется:\n{DATA_DIR}\\data_sorted.txt",
        bg="white",
        wraplength=165,
        justify=tk.LEFT,
        fg="#555",
    ).pack(anchor=tk.W, padx=10, pady=8)

    main_area = tk.Frame(content, bg="#f1f4f8")
    main_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
    cards = tk.Frame(main_area, bg="#f1f4f8")
    cards.pack(fill=tk.X, pady=(0, 8))
    metric_labels = {}
    for key, title in (
        ("records", "Записей"),
        ("age", "Средний возраст"),
        ("salary", "Средняя зарплата"),
        ("cities", "Городов"),
    ):
        card = tk.Frame(cards, bg="white", bd=1, relief=tk.GROOVE)
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        tk.Label(card, text=title, bg="white", fg="#52606d").pack(pady=(8, 2))
        value = tk.Label(card, text="—", bg="white", font=("Arial", 16, "bold"))
        value.pack(pady=(0, 8))
        metric_labels[key] = value

    chart_controls = tk.Frame(main_area, bg="#f1f4f8")
    chart_controls.pack(fill=tk.X, pady=(0, 5))
    for label, chart in (
        ("Возраст", "age"),
        ("Зарплата по городам", "salary"),
        ("Возраст / зарплата", "scatter"),
        ("Корреляция", "heatmap"),
    ):
        tk.Button(
            chart_controls,
            text=label,
            command=lambda name=chart: _draw_chart(name),
        ).pack(side=tk.LEFT, padx=3)

    plot_frame = tk.Frame(main_area, bg="white", relief=tk.SUNKEN, bd=1)
    plot_frame.pack(fill=tk.BOTH, expand=True)
    fig = plt.figure(figsize=(9, 5.5), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    NavigationToolbar2Tk(canvas, plot_frame).update()
    status = tk.Label(root, textvariable=status_var, anchor=tk.W, bg="#e3eaf2")
    status.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(0, 6))

    startup_file = next(
        (DATA_DIR / filename for filename in DEFAULT_FILES if (DATA_DIR / filename).is_file()),
        None,
    )
    if startup_file:
        root.after(100, lambda: load_file(startup_file))
    else:
        status_var.set("Файл не найден автоматически — выберите CSV из папки 5.")

    root.mainloop()


if __name__ == "__main__":
    main()
