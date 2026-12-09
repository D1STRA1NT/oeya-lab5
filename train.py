"""Дообучение готовой модели перевода между обычной речью и корпоративным регистром.

Чтение пар, обучение на обоих направлениях и сохранение модели для примеров.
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
# модель уже умеет переписывать русскую фразу, здесь она учит сдвиг регистра
MODEL_NAME = "cointegrated/rut5-small"
# части слова короче целого слова: токенизатор режет фразу ими, не по словам. 64 таких частей остаётся, остальное обрезается
MAX_LENGTH = 64


class PairSet(Dataset):
    """Пары «фраза с префиксом направления — цель», нарезанные токенизатором.

    Args:
        rows: Исходная фраза и цель.
        tokenizer: Токенизатор готовой модели.
    """

    def __init__(self, rows: list[tuple[str, str]], tokenizer) -> None:
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        """Возвращает число примеров.

        Returns:
            Сколько примеров в этой доле.
        """
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        """Нарезает одну пару на части слова.

        Args:
            index: Номер примера.

        Returns:
            Номера частей исходной фразы и цели.
        """
        source, target = self.rows[index]
        # исходная фраза и цель кодируются вместе: по цели потом считается ошибка
        encoded = self.tokenizer(
            source,
            text_target=target,
            max_length=MAX_LENGTH,
            truncation=True,
        )
        # номера частей фразы, где части настоящие, а где добивка, и номера частей цели
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["labels"],
        }


def read_split(path: Path, split: str) -> list[tuple[str, str]]:
    """Читает пары одного разбиения.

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
        # доля, обычная фраза и корпоративная: колонки разделены табуляцией
        kind, plain, corporate = line.split("\t")
        if kind == split:
            rows.append((plain, corporate))
    return rows


def build_examples(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Делает из каждой пары два примера, туда и обратно.

    Args:
        pairs: Обычная фраза и корпоративная.

    Returns:
        Фраза с префиксом направления и цель.
    """
    examples = []
    for plain, corporate in pairs:
        # префикс задаёт направление, цель — вторая формулировка той же мысли
        examples.append((f"на корпоративный: {plain}", corporate))
        examples.append((f"на обычный: {corporate}", plain))
    return examples


def train() -> None:
    """Учит модель и сохраняет эпоху с меньшей ошибкой на проверке.

    Returns:
        Ничего.
    """
    # без видеокарты обучение не запускаем
    if not torch.cuda.is_available():
        raise SystemExit("Видеокарта не видна.")
    print(torch.cuda.get_device_name(0))
    # словарь и веса берём готовыми, с нуля модель не учим
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    # из каждой пары два примера: в корпоративный регистр и обратно
    train_rows = build_examples(read_split(DATA, "train"))
    valid_rows = build_examples(read_split(DATA, "valid"))
    # сюда попадёт лучшая эпоха; черновики эпох пишутся в build
    destination = ROOT / "model"
    args = Seq2SeqTrainingArguments(
        output_dir=str(ROOT / "build"),
        # за один шаг берём четыре пары, и на обучении, и на проверке
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-4,
        # сглаживание шага, чтобы деление не срывалось на очень малых числах
        adam_epsilon=1e-6,
        # штраф за большие веса
        weight_decay=0.01,
        # первые 5% шагов скорость растёт от нуля до заданной
        warmup_steps=0.05,
        num_train_epochs=16,
        # полная точность: половинная на этой карте срывает градиент
        fp16=False,
        # в конце каждой эпохи считаем ошибку на проверке и сохраняем веса
        eval_strategy="epoch",
        save_strategy="epoch",
        # из сохранённых эпох на диске остаётся одна
        save_total_limit=1,
        # после обучения в память возвращается эпоха с меньшей ошибкой
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # ход обучения печатается каждые 25 шагов
        logging_steps=25,
        # в консоль пишем сами, во внешние журналы ничего не отправляем
        report_to="none",
        # примеры читает тот же процесс, отдельные процессы не поднимаем
        dataloader_num_workers=0,
        # на проверке нужна ошибка, готовые переводы не собираем
        predict_with_generate=False,
        # порядок примеров при повторном запуске тот же
        seed=42,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=PairSet(train_rows, tokenizer),
        eval_dataset=PairSet(valid_rows, tokenizer),
        processing_class=tokenizer,
        # короткие фразы в одной порции дополняются до общей длины
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True),
    )
    trainer.train()
    # на диск кладётся эпоха с меньшей ошибкой на проверке, не последняя
    trainer.save_model(str(destination))
    # словарь сохраняем рядом с весами, иначе фразу не на что нарезать
    tokenizer.save_pretrained(destination)
    print(f"модель сохранена: {destination}")


def main() -> None:
    """Запускает дообучение.

    Returns:
        Ничего.
    """
    # чтобы кириллица в консоли читалась как есть
    sys.stdout.reconfigure(encoding="utf-8")
    train()


if __name__ == "__main__":
    main()
