"""Дообучает готовую модель перевода между обычной речью и корпоративным регистром.

Перевод идёт одним предложением внутри русского языка. Обычная формулировка и канцелярит называют один факт: имя, число и срок остаются, меняется способ сказать. Исходная модель переписывает русскую фразу другими словами. Дообучение сдвигает регистр на своих парах и сохраняет эпоху с меньшей ошибкой на проверке.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "pairs.tsv"
# исходная модель переписывает русскую фразу, дообучение сдвигает регистр
MODEL_NAME = "cointegrated/rut5-small"
# потолок частей слова: предложения в корпусе короткие
MAX_LENGTH = 64


class PairSet(Dataset):
    """Пары «фраза с префиксом направления — цель», нарезанные на части слова.

    Фраза режется на части слова, отдельные леммы не считаются. Шаг обучения сближает части входа с частями цели, и сдвиг регистра выучивается как такое переписывание.

    Args:
        rows: Исходная фраза с префиксом и целевая формулировка.
        tokenizer: Токенизатор готовой модели.
    """

    def __init__(self, rows: list[tuple[str, str]], tokenizer) -> None:
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        """Возвращает число примеров в доле.

        Обучение и проверка идут отдельно. Эпоха выбирается по ошибке на проверке, тестовые пары в эти доли не входят.

        Returns:
            Сколько примеров в этой доле.
        """
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        """Нарезает одну пару на части слова для шага обучения.

        Во входе уже стоит префикс стороны. Цель — та же мысль другим регистром. Фраза длиннее потолка обрезается.

        Args:
            index: Номер примера.

        Returns:
            Номера частей входа, маска настоящих частей и номера частей цели.
        """
        source, target = self.rows[index]
        # цель режется отдельно: ошибка считается по её частям
        encoded = self.tokenizer(
            source,
            text_target=target,
            max_length=MAX_LENGTH,
            truncation=True,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["labels"],
        }


def read_split(path: Path, split: str) -> list[tuple[str, str]]:
    """Читает пары одной доли корпуса.

    В строке имя доли, обычная фраза и та же мысль канцеляритом. Обучение и проверка отделены от теста, тестовые формулировки здесь не повторяются. Балл потом измеряет перенос сдвига на новые фразы.

    Args:
        path: Таблица с разбиением и двумя формулировками.
        split: Имя доли: обучение или проверка.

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


def build_examples(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Делает из каждой пары два примера, в канцелярит и обратно.

    Префикс называет сторону перевода. Прямой пример задаёт канцелярит, обратный — обычную речь. Факт в обеих целях один.

    Args:
        pairs: Обычная фраза и корпоративная.

    Returns:
        Фраза с префиксом направления и цель.
    """
    examples = []
    for plain, corporate in pairs:
        # оба направления из одной пары: регистр меняется, факт остаётся
        examples.append((f"на корпоративный: {plain}", corporate))
        examples.append((f"на обычный: {corporate}", plain))
    return examples


def train() -> None:
    """Учит модель и сохраняет эпоху с меньшей ошибкой на проверке.

    Один и тот же сдвиг регистра повторён в корпусе на разных словах, поэтому он переносится на новую фразу. Скорость обучения небольшая, порция короткая, на веса наложен штраф, частая заготовка не запоминается дословно. На проверке считается ошибка переписывания. Текст перевода и BLEU считаются уже по сохранённой модели.

    Returns:
        Ничего.
    """
    if not torch.cuda.is_available():
        raise SystemExit("Видеокарта не видна.")
    print(torch.cuda.get_device_name(0))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    # тест в обучение не берётся, каждое направление идёт отдельным примером
    train_rows = build_examples(read_split(DATA, "train"))
    valid_rows = build_examples(read_split(DATA, "valid"))
    destination = ROOT / "model"
    args = Seq2SeqTrainingArguments(
        output_dir=str(ROOT / "build"),
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        # скорость обучения небольшая, пары не запоминаются дословно
        learning_rate=1e-4,
        adam_epsilon=1e-6,
        # штраф за большие веса
        weight_decay=0.01,
        # небольшой разгон скорости в начале
        warmup_steps=0.05,
        num_train_epochs=16,
        # полная точность чисел: половинная точность на этой карте срывает градиент
        fp16=False,
        # ошибка на проверке считается в конце каждой эпохи
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        # из эпох остаётся та, где ошибка на проверке меньше
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
        dataloader_num_workers=0,
        # на проверке считается ошибка переписывания, готовый текст здесь не пишется
        predict_with_generate=False,
        # повтор запуска идёт тем же ходом
        seed=42,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=PairSet(train_rows, tokenizer),
        eval_dataset=PairSet(valid_rows, tokenizer),
        processing_class=tokenizer,
        # короткие фразы в порции дополняются пустыми частями до одной длины
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True),
    )
    trainer.train()
    # на диск кладётся эпоха с меньшей ошибкой на проверке и её нарезка на части
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    print(f"модель сохранена: {destination}")


def main() -> None:
    """Запускает дообучение на видеокарте.

    Печатает имя видеокарты, на которой идёт дообучение.

    Returns:
        Ничего.
    """
    sys.stdout.reconfigure(encoding="utf-8")
    train()


if __name__ == "__main__":
    main()
