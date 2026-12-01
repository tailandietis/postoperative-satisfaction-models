import argparse
import json
from pathlib import Path
import re

import joblib
import sklearn

from analysis import FILENAME, SPECS, compare, equations, load_groups, repeat_ranges

HERE = Path(__file__).resolve().parent


def build_notebook():
    parts = re.split(r"^# %% (\w+)\s*$", (HERE / "analysis.py").read_text(encoding="utf-8"), flags=re.M)
    source = dict(zip(parts[1::2], parts[2::2]))
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "source": text.strip(),
                      "execution_count": None, "outputs": []})

    md("""# Прогнозирование удовлетворённости после операции

Для петли (1) и геля (0) сравниваются логистическая регрессия, случайный лес и градиентный бустинг. Положительный класс — удовлетворена (1).""")
    md("""## 1. Данные и модели

Из Excel берутся три исходных признака для каждой операции. Логистическая регрессия использует стандартизацию внутри обучающего фолда. Для ансамблей глубина деревьев и минимальный размер листа ограничены. Настройки моделей и порог 0,5 фиксированы для сравнения.""")
    code(source["imports"] + "\n" + source["data"] + '\ngroups = load_groups(Path("/content") / FILENAME)')
    md("""## 2. Схема проверки

Применяется пятикратная стратифицированная перекрёстная проверка с группировкой одинаковых векторов признаков. Используются первые десять разбиений, начиная с seed 42, в которых присутствуют оба класса в каждом фолде обеих операций. Качество прогнозов на выбор разбиений не влияет. Все три модели получают одинаковые фолды. Основные матрицы строятся по первому допустимому разбиению. Внешней выборки в анализе нет.""")
    code(source["evaluation"] + "\nsummary, repeats, audit, fitted = compare(groups)")
    md("""## 3. Метрики и матрицы ошибок

В матрицах строки — фактический класс, столбцы — прогноз. Порядок классов 0, 1. Чувствительность — доля распознанных удовлетворённых, специфичность — доля распознанных неудовлетворённых. F1 — гармоническое среднее precision и recall. Дополнительно приведены F1 для класса 0 и среднее чувствительности и специфичности.""")
    code("""for operation, spec in SPECS.items():
    print(f"{operation} — {spec['name']}")
    rows = summary.query("operation == @operation and variant == 'main'").set_index("model")
    print(rows[["sensitivity", "specificity", "f1", "f1_class_0", "balanced_accuracy"]].round(3).to_string())
    for model, row in rows.iterrows():
        print(model)
        matrix = pd.DataFrame([[row.tn, row.fp], [row.fn, row.tp]], dtype=int,
                              index=["Факт 0", "Факт 1"], columns=["Прогноз 0", "Прогноз 1"])
        print(matrix.to_string())
print("Основное разбиение:", repeats["seed"].iloc[0])""")
    md("""## 4. Устойчивость оценок и диагностическая проверка

Минимум и максимум по десяти разбиениям показывают разброс результатов внутри этой базы. Дополнительно сопоставляются диапазоны AR для петли и BC для геля по классам. Строка «ablation» показывает логистическую регрессию без соответствующего признака на тех же фолдах. «baseline» прогнозирует класс 1 для всех наблюдений.

Для интерпретации качества важно подтвердить, что AR и BC были измерены до операции и что признаки для прежнего анализа выбирались независимо от проверочных данных.""")
    code(source["results"] + """
print(audit.to_string(index=False))
print(repeat_ranges(repeats).to_string())
print(summary.query("variant != 'main'").round(3).to_string(index=False))""")
    md("""## 5. Итоговые уравнения

Коэффициенты логистической регрессии получены при обучении на полной группе и приведены в исходных единицах. Вероятность класса 1 вычисляется как 1 / (1 + exp(−z)).""")
    code('print("\\n".join(equations(fitted)))')
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02}"
        if cell["cell_type"] == "code":
            compile(cell["source"], cell["id"], "exec")
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}


def main(source):
    summary, repeats, audit, fitted = compare(load_groups(source))
    summary.to_csv(HERE / "metrics.csv", index=False, encoding="utf-8-sig")
    repeats.to_csv(HERE / "metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(HERE / "feature_audit.csv", index=False, encoding="utf-8-sig")
    joblib.dump({"sklearn_version": sklearn.__version__, "specs": SPECS, "models": fitted},
                HERE / "models.joblib", compress=3)
    (HERE / "comparison_colab.ipynb").write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(repeat_ranges(repeats).to_string())
    print(audit.to_string(index=False))
    print("\n".join(equations(fitted)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", type=Path, default=HERE / FILENAME)
    main(parser.parse_args().source)
