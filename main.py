"""Прогон показных фраз и подсчёт BLEU на тестовых парах.

Загрузка дообученной модели, запись текста и рисунка каждого кейса, подсчёт одного общего BLEU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# рисунок пишется в файл, окно не открывается
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sacrebleu.metrics import BLEU
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
PAIRS = ROOT / "data" / "pairs.tsv"
DEMO = ROOT / "data" / "demo.tsv"
# веса, которые сохранил train.py
MODEL_DIR = ROOT / "model"
OUT = ROOT / "output"
# та же длина, что при обучении: до 64 частей слова
MAX_LENGTH = 64
# имя файла кейса и заголовок на рисунке
TITLES = {
    "chai": "Чай",
    "kran": "Кран",
    "zhargon": "Скоуп",
    "zayavki": "Заявки",
    "zayavka": "Заявка",
    "pravki": "Чужие правки",
    "neznayu": "Не знаю",
    "prorabotka": "Проработка",
    "katok": "Каток",
    "perenos": "Перенос",
}
# столбцы рисунка: доля совпавших кусков из 1, 2, 3 и 4 слов подряд
BAR_LABELS = ["1 слово", "2 слова", "3 слова", "4 слова"]
# знаки препинания считаются отдельными словами; балл один на весь тест
CORPUS = BLEU(tokenize="intl")
# балл одной фразы; длины кусков, которых во фразе нет, в среднее не входят
SENTENCE = BLEU(tokenize="intl", effective_order=True)


def read_split(path: Path, split: str) -> list[tuple[str, str]]:
    """Читает пары одного разбиения.

    Args:
        path: Таблица с разбиением и двумя формулировками.
        split: Имя доли.

    Returns:
        Пары обычной и корпоративной фразы.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        # доля, обычная фраза и корпоративная: колонки разделены табуляцией
        kind, plain, corporate = line.split("\t")
        if kind == split:
            rows.append((plain, corporate))
    return rows


def read_demo(path: Path) -> list[tuple[str, str, str, str]]:
    """Читает десять показных кейсов.

    Args:
        path: Таблица кейсов.

    Returns:
        Имя, направление, вход и эталон.
    """
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        # имя, направление, вход и эталон
        name, direction, source, target = line.split("\t")
        # первая строка таблицы — названия колонок, не кейс
        if name == "name":
            continue
        cases.append((name, direction, source, target))
    return cases


def translate(model, tokenizer, direction: str, text: str) -> str:
    """Переводит одну фразу в заданном направлении.

    Args:
        model: Дообученная модель.
        tokenizer: Токенизатор этой модели.
        direction: Куда переводить, корпоративный или обычный.
        text: Исходная фраза.

    Returns:
        Одно предложение перевода.
    """
    # тот же префикс, что на обучении: он выбирает направление
    prompt = f"на {direction}: {text}"
    # фраза превращается в номера частей слова, лишнее обрезается
    encoded = tokenizer(prompt, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
    # номера переносим туда же, где лежат веса, на видеокарту
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    # перевод без подсчёта градиента: веса не меняются
    with torch.inference_mode():
        tokens = model.generate(
            **encoded,
            max_new_tokens=MAX_LENGTH,
            # поиск по лучам, без случайной выборки
            num_beams=8,
            do_sample=False,
            # законченный вариант не тянем до предела длины
            early_stopping=True,
            # короткий повтор входа проигрывает более полной формулировке
            length_penalty=1.3,
        )
    # служебные метки словаря убираем, остаётся одно предложение
    return tokenizer.decode(tokens[0], skip_special_tokens=True).strip()


def draw(path: Path, title: str, precisions: list[float]) -> None:
    """Рисует точность совпадения одного, двух, трёх и четырёх слов подряд.

    Args:
        path: Куда сохранить рисунок.
        title: Подпись рисунка.
        precisions: Четыре точности из BLEU этой фразы, в процентах.

    Returns:
        Ничего.
    """
    # из балла фразы берём четыре точности; если какой-то нет, столбец нулевой
    values = [float(item) for item in precisions[:4]]
    while len(values) < 4:
        values.append(0.0)
    # в этом шрифте есть кириллица
    plt.rcParams["font.family"] = "DejaVu Sans"
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    bars = axis.bar(BAR_LABELS, values, color="#3d6f9c", width=0.62)
    # запас сверху, чтобы число над самым высоким столбцом не обрезалось
    axis.set_ylim(0, 115)
    axis.set_ylabel("Точность, %")
    axis.set_title(title)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{value:.1f}",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    # фигуру закрываем, иначе они копятся от кейса к кейсу
    plt.close(figure)


def write_case(name: str, title: str, direction: str, source: str, reference: str, hypothesis: str) -> None:
    """Пишет текст одного кейса и рисунок к нему.

    Args:
        name: Имя файлов без расширения.
        title: Заголовок кейса.
        direction: Куда переводили.
        source: Входная фраза.
        reference: Эталон.
        hypothesis: Перевод модели.

    Returns:
        Ничего.
    """
    # балл этой фразы против одного эталона; из него же четыре точности для рисунка
    score = SENTENCE.sentence_score(hypothesis, [reference])
    lines = [
        title,
        "",
        f"Вход: {source}",
        f"Направление: на {direction}",
        f"Перевод: {hypothesis}",
        f"Эталон: {reference}",
        f"BLEU: {score.score:.2f}",
    ]
    (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    draw(OUT / f"{name}.png", title, list(score.precisions))


def corpus_bleu(model, tokenizer, pairs: list[tuple[str, str]]) -> float:
    """Считает один BLEU по обоим направлениям тестовых пар.

    Args:
        model: Дообученная модель.
        tokenizer: Токенизатор этой модели.
        pairs: Обычная фраза и корпоративная.

    Returns:
        Сводный BLEU теста.
    """
    hypotheses = []
    references = []
    for plain, corporate in pairs:
        # обычную фразу переводим в корпоративный регистр и сверяем с корпоративной
        hypotheses.append(translate(model, tokenizer, "корпоративный", plain))
        references.append(corporate)
        # корпоративную переводим обратно и сверяем с обычной
        hypotheses.append(translate(model, tokenizer, "обычный", corporate))
        references.append(plain)
    # один балл по всем переводам; эталоны передаются общим списком
    return CORPUS.corpus_score(hypotheses, [references]).score


def main() -> None:
    """Запускает десять кейсов и печать BLEU теста.

    Returns:
        Ничего.
    """
    # чтобы кириллица в консоли читалась как есть
    sys.stdout.reconfigure(encoding="utf-8")
    if not torch.cuda.is_available():
        raise SystemExit("Видеокарта не видна.")
    if not MODEL_DIR.exists():
        raise SystemExit("Модель не найдена. Сначала нужен train.py.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to("cuda")
    # веса не меняем, только переводим
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    # показные фразы в обучение не входили: для каждой текст кейса и рисунок
    for name, direction, source, reference in read_demo(DEMO):
        hypothesis = translate(model, tokenizer, direction, source)
        write_case(name, TITLES[name], direction, source, reference, hypothesis)
    # общий балл по тестовой доле корпуса, не по показным фразам
    score = corpus_bleu(model, tokenizer, read_split(PAIRS, "test"))
    line = f"BLEU теста: {score:.2f}"
    print(line)
    (OUT / "bleu.txt").write_text(line + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
