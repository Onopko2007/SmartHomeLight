"""
Модуль для работы с данными: загрузка/сохранение логов, генерация фейковых данных,
подготовка данных для модели и преобразование в формат истории.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd


class DataProcessor:
    """Работа с логами: загрузка/сохранение, генерация фейковых данных, подготовка для модели."""

    def __init__(self, logs_path: Path):
        self.logs_path = logs_path

    # ========== ОСНОВНЫЕ МЕТОДЫ ДЛЯ РАБОТЫ С JSON ==========

    def load_logs(self) -> pd.DataFrame:
        """Загружает логи из JSON-файла в DataFrame."""
        if not self.logs_path.exists() or self.logs_path.stat().st_size == 0:
            return pd.DataFrame()

        with self.logs_path.open("r", encoding="utf-8") as f:
            data: List[Dict[str, Any]] = json.load(f)

        df = pd.DataFrame(data)
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"])
        return df

    def save_logs(self, df: pd.DataFrame) -> None:
        """Сохраняет DataFrame в JSON-файл."""
        df_to_save = df.copy()
        if "datetime" in df_to_save.columns:
            df_to_save["datetime"] = df_to_save["datetime"].astype(str)

        records: List[Dict[str, Any]] = df_to_save.to_dict(orient="records")
        with self.logs_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    # ========== ГЕНЕРАЦИЯ ТЕСТОВЫХ ДАННЫХ ==========

    def generate_fake_logs(self, n_days: int = 7, seed: Optional[int] = 42) -> pd.DataFrame:
        """
        Генерация синтетических логов за n_days по часам.

        Признаки:
          - datetime
          - day_of_week
          - hour
          - is_weekend
          - is_home
          - is_light_on
        """
        rng = np.random.default_rng(seed)

        date_range = pd.date_range(
            start="2026-01-01 00:00:00",
            periods=n_days * 24,
            freq="h",
        )

        df = pd.DataFrame({"datetime": date_range})
        df["day_of_week"] = df["datetime"].dt.weekday
        df["hour"] = df["datetime"].dt.hour
        df["is_weekend"] = df["day_of_week"] >= 5

        # присутствие человека
        df["is_home"] = True
        mask_worktime = (~df["is_weekend"]) & (df["hour"].between(8, 17))
        df.loc[mask_worktime, "is_home"] = False

        # вероятность включения света
        base_prob = 0.1
        prob = np.full(len(df), base_prob, dtype=float)

        morning_mask = df["hour"].between(6, 8)
        evening_mask = df["hour"].between(18, 23)
        at_home_mask = df["is_home"]

        prob[morning_mask & at_home_mask] = 0.8
        prob[evening_mask & at_home_mask] = 0.9

        df["is_light_on"] = rng.binomial(1, prob).astype(bool)

        return df

    # ========== ПОДГОТОВКА ДАННЫХ ДЛЯ МОДЕЛИ ==========

    def prepare_for_model(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Преобразует DataFrame в формат, понятный модели LightPredictor.

        Args:
            df: DataFrame с колонками datetime, is_light_on, is_home

        Returns:
            Список словарей для model_trainer.py
            Каждый словарь содержит:
            - datetime (datetime)
            - action (str: "on" или "off")
            - person_present (bool)
        """
        if df.empty:
            return []

        history = []
        for _, row in df.iterrows():
            record = {
                "datetime": row["datetime"],
                "action": "on" if row["is_light_on"] else "off",
                "person_present": bool(row["is_home"])
            }
            history.append(record)

        return history

    # ========== МЕТОДЫ ДЛЯ РАБОТЫ С ТЕКУЩИМ СОСТОЯНИЕМ ==========

    def add_light_action(self, action: str, person_present: bool = True) -> None:
        """
        Добавляет новое действие (включение/выключение) в логи.

        Args:
            action: "on" или "off"
            person_present: был ли человек в момент действия
        """
        df = self.load_logs()

        new_record = pd.DataFrame([{
            "datetime": datetime.now(),
            "is_light_on": (action == "on"),
            "is_home": person_present
        }])

        # Добавляем дополнительные колонки, если их нет
        if df.empty:
            new_record["day_of_week"] = new_record["datetime"].dt.weekday
            new_record["hour"] = new_record["datetime"].dt.hour
            new_record["is_weekend"] = new_record["day_of_week"] >= 5
        else:
            new_record["day_of_week"] = new_record["datetime"].dt.weekday
            new_record["hour"] = new_record["datetime"].dt.hour
            new_record["is_weekend"] = new_record["day_of_week"] >= 5

        df = pd.concat([df, new_record], ignore_index=True)
        self.save_logs(df)

    def get_current_state(self) -> Dict[str, Any]:
        """
        Возвращает текущее состояние светильника на основе последней записи.

        Returns:
            Словарь с ключами:
            - is_light_on: bool
            - last_action_time: str
            - last_action: str
        """
        df = self.load_logs()
        if df.empty:
            return {
                "is_light_on": False,
                "last_action_time": None,
                "last_action": None
            }

        last_row = df.iloc[-1]

        return {
            "is_light_on": bool(last_row["is_light_on"]),
            "last_action_time": last_row["datetime"].strftime("%Y-%m-%d %H:%M:%S"),
            "last_action": "on" if last_row["is_light_on"] else "off"
        }

    # ========== СТАТИСТИЧЕСКИЕ МЕТОДЫ ==========

    def get_statistics(self) -> Dict[str, Any]:
        """
        Возвращает статистику по логам для отображения админу.

        Returns:
            Словарь со статистикой:
            - total_records: общее количество записей
            - total_on: количество включений
            - total_off: количество выключений
            - on_percentage: процент времени с включённым светом
            - avg_on_by_hour: среднее включений по часам
            - avg_on_by_day: среднее включений по дням недели
        """
        df = self.load_logs()
        if df.empty:
            return {
                "total_records": 0,
                "total_on": 0,
                "total_off": 0,
                "on_percentage": 0.0,
                "avg_on_by_hour": [0] * 24,
                "avg_on_by_day": [0] * 7
            }

        total = len(df)
        total_on = df["is_light_on"].sum()

        # Среднее включений по часам
        avg_on_by_hour = df.groupby("hour")["is_light_on"].mean().fillna(0).tolist()
        while len(avg_on_by_hour) < 24:
            avg_on_by_hour.append(0)

        # Среднее включений по дням недели
        avg_on_by_day = df.groupby("day_of_week")["is_light_on"].mean().fillna(0).tolist()
        while len(avg_on_by_day) < 7:
            avg_on_by_day.append(0)

        return {
            "total_records": total,
            "total_on": int(total_on),
            "total_off": total - int(total_on),
            "on_percentage": round(total_on / total * 100, 2) if total > 0 else 0,
            "avg_on_by_hour": avg_on_by_hour,
            "avg_on_by_day": avg_on_by_day
        }

    # ========== ОЧИСТКА ДАННЫХ ==========

    def clear_logs(self) -> None:
        """Очищает все логи (удаляет файл)."""
        if self.logs_path.exists():
            self.logs_path.unlink()

        # Создаём пустой файл
        self.save_logs(pd.DataFrame())

    def get_history_for_model(self) -> List[Dict[str, Any]]:
        """
        Удобный метод: загружает логи и сразу возвращает их в формате для модели.
        """
        df = self.load_logs()
        return self.prepare_for_model(df)


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
if __name__ == "__main__":
    from pathlib import Path

    # Создаём экземпляр
    processor = DataProcessor(Path("data/logs.json"))

    # Генерируем фейковые данные
    print("Генерация фейковых логов...")
    fake_df = processor.generate_fake_logs(n_days=7)
    processor.save_logs(fake_df)

    # Загружаем логи
    df = processor.load_logs()
    print(f"Загружено записей: {len(df)}")

    # Получаем статистику
    stats = processor.get_statistics()
    print(f"\nСтатистика:")
    print(f"  - Включений: {stats['total_on']}")
    print(f"  - Выключений: {stats['total_off']}")
    print(f"  - Процент включений: {stats['on_percentage']}%")

    # Подготавливаем данные для модели
    history = processor.get_history_for_model()
    print(f"\nПодготовлено записей для модели: {len(history)}")

    # Добавляем новое действие
    print("\nДобавляем новое действие...")
    processor.add_light_action("on", person_present=True)

    # Проверяем текущее состояние
    state = processor.get_current_state()
    print(f"Текущее состояние: {'ВКЛЮЧЕН' if state['is_light_on'] else 'ВЫКЛЮЧЕН'}")