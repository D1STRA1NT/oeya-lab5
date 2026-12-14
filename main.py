"""Прогоняет показные фразы и считает BLEU на тестовых парах.

Показные фразы в обучение не входили. По ним видно, перенёсся ли сдвиг регистра на новые слова и остался ли на месте факт. Рядом считается один BLEU теста: оба направления всех тестовых пар входят в одну сумму. Эталон в паре один, поэтому другая верная формулировка того же смысла совпадает с ним слабо и балл получается низким.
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
MODEL_DIR = ROOT / "model"
OUT = ROOT / "output"
# потолок частей слова, общий для дообучения и перевода
MAX_LENGTH = 64
TITLES = {
    "chai": "Чай",
    "kran": "Кран",
    "zhargon": "Скоуп",
    "zayavki": "Заявки",
    "zayavka": "Заявка",
    "pravki": "Чужие правки",
    "neznayu": "Не знаю",
    "prorabotka": "Проработка",
    "login": "Логин",
    "perenos": "Перенос",
}
BAR_LABELS = ["1 слово", "2 слова", "3 слова", "4 слова"]
# куски из 1–4 слов подряд; запятая, точка и вопрос считаются отдельными словами
# ноль совпадений заменяется малым числом; длина без кусков в среднее не входит
CORPUS = BLEU(tokenize="intl")
# у одной короткой фразы отсутствующая длина не обнуляет балл
SENTENCE = BLEU(tokenize="intl", effective_order=True)


def read_split(path: Path, split: str) -> list[tuple[str, str]]:
    """Читает пары одной доли корпуса.

    Для сводного балла берётся тест. Эти формулировки в обучении не повторялись, балл измеряет перенос сдвига.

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
        kind, plain, corporate = line.split("\t")
        if kind == split:
            rows.append((plain, corporate))
    return rows


def read_demo(path: Path) -> list[tuple[str, str, str, str]]:
    """Читает показные кейсы, которые в обучение не входили.

    У кейса есть имя файла, сторона перевода, вход и один эталон. По этому эталону считаются BLEU фразы и четыре точности на рисунке.

    Args:
        path: Таблица кейсов.

    Returns:
        Имя, направление, вход и эталон.
    """
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, direction, source, target = line.split("\t")
        # строка с именами столбцов в кейсы не входит
        if name == "name":
            continue
        cases.append((name, direction, source, target))
    return cases


def translate(model, tokenizer, direction: str, text: str) -> str:
    """Переводит одно предложение в заданную сторону регистра.

    Префикс тот же, что при обучении: по нему выбирается канцелярит или обычная речь. Поиск по лучам держит несколько продолжений и оставляет более вероятное. Случайного выбора нет, повтор того же входа даёт тот же текст. Чуть более длинная формулировка предпочтительнее короткого повтора входа.

    Args:
        model: Дообученная модель.
        tokenizer: Токенизатор этой модели.
        direction: Куда переводить, корпоративный или обычный.
        text: Исходная фраза.

    Returns:
        Одно предложение перевода.
    """
    # префикс стороны, как в учебных примерах
    prompt = f"на {direction}: {text}"
    # та же нарезка и тот же потолок длины, что при обучении
    encoded = tokenizer(prompt, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    # перевод без подсчёта градиента: веса уже выбраны обучением
    with torch.inference_mode():
        tokens = model.generate(
            **encoded,
            max_new_tokens=MAX_LENGTH,
            # поиск по восьми лучам, без случайной выборки
            num_beams=8,
            do_sample=False,
            early_stopping=True,
            # короткий повтор входа проигрывает более полной формулировке
            length_penalty=1.3,
        )
    # служебные куски начала и конца в предложение не входят
    return tokenizer.decode(tokens[0], skip_special_tokens=True).strip()


def draw(path: Path, title: str, precisions: list[float]) -> None:
    """Рисует точность совпадения одного, двух, трёх и четырёх слов подряд.

    Столбцы — четыре точности BLEU этой фразы, в процентах. Короткий кусок считает общие слова, длинный требует, чтобы те же слова стояли подряд. Если кусков такой длины во фразе нет, столбец нулевой: в сам балл эта длина не входит.

    Args:
        path: Куда сохранить рисунок.
        title: Подпись рисунка.
        precisions: Четыре точности из BLEU этой фразы, в процентах.

    Returns:
        Ничего.
    """
    values = [float(item) for item in precisions[:4]]
    # недостающая длина рисуется нулём: во фразе не набралось столько слов подряд
    while len(values) < 4:
        values.append(0.0)
    # шрифт с кириллицей для подписей
    plt.rcParams["font.family"] = "DejaVu Sans"
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    bars = axis.bar(BAR_LABELS, values, color="#3d6f9c", width=0.62)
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
    plt.close(figure)


def write_case(name: str, title: str, direction: str, source: str, reference: str, hypothesis: str) -> None:
    """Пишет текст одного показного перевода и рисунок к нему.

    В тексте вход, сторона, перевод, единственный эталон и BLEU этой фразы. Рисунок показывает, на какой длине куска совпадение с эталоном падает.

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

    Каждая пара даёт два перевода: в канцелярит и обратно. Совпадения всех строк складываются в одну сумму, по отдельным фразам балл не усредняется. Показные файлы в эту сумму не входят.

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
        # туда и обратно, эталон — вторая формулировка той же пары
        hypotheses.append(translate(model, tokenizer, "корпоративный", plain))
        references.append(corporate)
        hypotheses.append(translate(model, tokenizer, "обычный", corporate))
        references.append(plain)
    return CORPUS.corpus_score(hypotheses, [references]).score


def main() -> None:
    """Запускает показные кейсы и печать BLEU теста.

    Грузится уже дообученная модель, эпоха с меньшей ошибкой на проверке. Сначала разбор показных фраз с рисунками, затем один балл по тестовой доле.

    Returns:
        Ничего.
    """
    sys.stdout.reconfigure(encoding="utf-8")
    if not torch.cuda.is_available():
        raise SystemExit("Видеокарта не видна.")
    if not MODEL_DIR.exists():
        raise SystemExit("Модель не найдена. Сначала нужен train.py.")
    # эпоха, выбранная по проверке, и та же нарезка на части
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to("cuda")
    # веса не меняются, идёт только перевод
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    # показные фразы в обучение не входили: текст кейса и рисунок точностей
    for name, direction, source, reference in read_demo(DEMO):
        hypothesis = translate(model, tokenizer, direction, source)
        write_case(name, TITLES[name], direction, source, reference, hypothesis)
    # тест целиком, оба направления, одним баллом
    score = corpus_bleu(model, tokenizer, read_split(PAIRS, "test"))
    line = f"BLEU теста: {score:.2f}"
    print(line)
    (OUT / "bleu.txt").write_text(line + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
