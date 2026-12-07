"""Format the project's saved metrics for the submission report."""
import csv
import json


def md_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in [headers, ("---",) * len(headers), *rows]
    )


def h(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return h(value * 100, 2) + "%"


def render_tables(out):
    def read(name):
        return json.loads((out / f"{name}.json").read_text(encoding="utf-8"))

    offline, benchmark, update = (read(name) for name in ("offline", "benchmark", "update"))
    result = ["# Таблицы полного прогона"]
    result.append("## Временное разбиение\n\n" + md_table(
        ("Период", "Начало", "Конец, исключая", "Снимок", "Всего", "Готово", "Исключено"),
        [(key, row["start_day"], row["end_day_exclusive"], row["label_cutoff_day"],
          row["total"], row["ready"], row["excluded_immature"]) for key, row in offline["splits"].items()],
    ))
    model_rows = []
    for kind, scores in offline["test"].items():
        all_scores = scores["all"]
        model_rows.append((kind, h(offline["validation_mae_h"][kind]), all_scores["n"],
                           h(all_scores["mae_h"]), all_scores["under_n"],
                           h(all_scores["under_mean_all_h"]), h(all_scores["under_mean_when_under_h"]),
                           pct(all_scores["coverage"]), h(all_scores["interval_mean_width_h"])))
    result.append("## Модели\n\n" + md_table(
        ("Модель", "MAE valid, ч", "N test", "MAE test, ч", "Недооценок",
         "Недооценка на заказ, ч", "Недооценка при промахе, ч", "Покрытие", "Ширина, ч"), model_rows,
    ))
    result.append("## Срезы выбранной модели\n\n" + md_table(
        ("Срез", "N", "MAE, ч", "Недооценок", "Недооценка на заказ, ч", "Покрытие", "Ширина, ч"),
        [(name, row["n"], h(row["mae_h"]), row["under_n"], h(row["under_mean_all_h"]),
          pct(row["coverage"]), h(row["interval_mean_width_h"]))
         for name, row in offline["test"][offline["selected"]].items() if row["n"]],
    ))
    result.append("## Замеры до и после\n\n" + md_table(
        ("Вариант", "Медиана HTTP, мс", "p95 HTTP, мс", "p95 от подачи, мс",
         "Медиана модели, мс", "p95 модели, мс", "Пик Python, байт", "Комплект, байт",
         "N", "Ошибки", "Успешных запросов/с, минимум"),
        [(name, h(row["http"]["median_ms"]), h(row["http"]["p95_ms"]),
          h(row["from_schedule"]["p95_ms"]), h(row["model"]["median_ms"], 6),
          h(row["model"]["p95_ms"], 6), row["model_python_peak_bytes"], row["bundle_bytes"],
          row["n"], row["errors"], min(t["successful_rps"] for t in row["trials"]))
         for name, row in benchmark["variants"].items()],
    ))
    cohorts = {}
    with (out / "maturity.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            summary = cohorts.setdefault(row["snapshot_day"], [0, 0, 0])
            for i, field in enumerate(("n", "ready_labels", "scored")):
                summary[i] += int(row[field])
    result.append("## Зрелость в потоке\n\n" + md_table(
        ("Снимок, день", "Заказов", "Готовых меток", "В знаменателе MAE"),
        [(day, *counts) for day, counts in cohorts.items()],
    ))
    result.append("## Ворота обновления\n\n" + md_table(
        ("Проверка", "Результат"),
        [(name, "прошла" if passed else "отказ") for name, passed in update["checks"].items()],
    ))
    (out / "tables.md").write_text("\n\n".join(result) + "\n", encoding="utf-8")
