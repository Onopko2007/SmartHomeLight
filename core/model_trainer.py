"""
Модуль для обучения и прогнозирования модели освещения.
Реализует интерфейс ITrainable.
"""

import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple


# ========== ИНТЕРФЕЙС ==========
class ITrainable(ABC):
    """Интерфейс для обучаемых моделей"""

    @abstractmethod
    def train(self, history_data: List[Dict[str, Any]]) -> None:
        """Обучение модели на исторических данных"""
        pass

    @abstractmethod
    def predict(self, features: Dict[str, Any]) -> bool:
        """Предсказание на основе признаков"""
        pass

    @abstractmethod
    def predict_proba(self, features: Dict[str, Any]) -> float:
        """Вероятность предсказания (0-1)"""
        pass

    @abstractmethod
    def get_accuracy(self) -> float:
        """Возвращает точность модели (0-1)"""
        pass

    @abstractmethod
    def save_model(self, filepath: str) -> None:
        """Сохраняет модель в файл"""
        pass

    @abstractmethod
    def load_model(self, filepath: str) -> bool:
        """Загружает модель из файла"""
        pass


# ========== РЕАЛИЗАЦИЯ МОДЕЛИ ==========
class LightPredictor(ITrainable):
    """
    Модель прогнозирования включения света.
    Использует логистическую регрессию из scikit-learn.

    Признаки:
    - hour: час суток (0-23)
    - day_of_week: день недели (0-6, где 0 = понедельник)
    - person_present: присутствие человека (0 или 1)
    """

    def __init__(self):
        self.model = None
        self._accuracy = 0.0
        self._trained = False
        self._feature_names = ["hour", "day_of_week", "person_present"]

        # Дополнительные метрики
        self._confusion_matrix = None
        self._training_samples_count = 0

    def _extract_features(self, history_data: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Извлекает признаки и целевые переменные из истории.

        Args:
            history_data: список записей, каждая содержит:
                - hour (int)
                - day_of_week (int)
                - person_present (bool)
                - action (str: "on" или "off")

        Returns:
            X: массив признаков (n_samples, 3)
            y: массив целевых переменных (1 = включить, 0 = выключить)
        """
        X = []
        y = []

        for record in history_data:
            # Признаки
            features = [
                record.get("hour", 0),
                record.get("day_of_week", 0),
                1 if record.get("person_present", False) else 0
            ]
            X.append(features)

            # Целевая переменная
            action = record.get("action", "off")
            y.append(1 if action == "on" else 0)

        return np.array(X), np.array(y)

    def train(self, history_data: List[Dict[str, Any]]) -> None:
        """
        Обучение модели на исторических данных.

        Args:
            history_data: список записей о включениях/выключениях
        """
        if len(history_data) < 10:
            print(f"Предупреждение: недостаточно данных для обучения (нужно минимум 10, получено {len(history_data)})")
            self._trained = False
            return

        # Извлекаем признаки и цели
        X, y = self._extract_features(history_data)
        self._training_samples_count = len(X)

        # Создаём и обучаем модель
        self.model = LogisticRegression(
            C=1.0,  # регуляризация
            max_iter=1000,  # максимальное число итераций
            random_state=42,  # для воспроизводимости
            class_weight="balanced"  # балансировка классов
        )

        self.model.fit(X, y)

        # Вычисляем точность на обучающей выборке
        y_pred = self.model.predict(X)
        self._accuracy = accuracy_score(y, y_pred)
        self._confusion_matrix = confusion_matrix(y, y_pred)

        self._trained = True
        print(f"Модель обучена на {len(X)} записях. Точность: {self._accuracy:.2%}")
        print(f"Матрица ошибок:\n{self._confusion_matrix}")

    def predict(self, features: Dict[str, Any]) -> bool:
        """
        Предсказание: должен ли гореть свет.

        Args:
            features: словарь с ключами:
                - hour (int)
                - day_of_week (int)
                - person_present (bool)

        Returns:
            True - свет должен быть включён
            False - свет должен быть выключен
        """
        if not self._trained or self.model is None:
            # Если модель не обучена, используем эвристику:
            # свет включаем, если человек присутствует И (утро 6-10 ИЛИ вечер 17-22)
            hour = features.get("hour", 0)
            person = features.get("person_present", False)
            if person:
                return (6 <= hour <= 10) or (17 <= hour <= 22)
            return False

        # Преобразуем признаки в массив
        X = np.array([[
            features.get("hour", 0),
            features.get("day_of_week", 0),
            1 if features.get("person_present", False) else 0
        ]])

        prediction = self.model.predict(X)[0]
        return bool(prediction)

    def predict_proba(self, features: Dict[str, Any]) -> float:
        """
        Возвращает вероятность включения света (от 0 до 1).

        Args:
            features: словарь с признаками

        Returns:
            float: вероятность включения (0-1)
        """
        if not self._trained or self.model is None:
            # Эвристическая вероятность
            hour = features.get("hour", 0)
            person = features.get("person_present", False)
            if not person:
                return 0.1
            if 6 <= hour <= 10:
                return 0.8
            if 17 <= hour <= 22:
                return 0.85
            return 0.3

        X = np.array([[
            features.get("hour", 0),
            features.get("day_of_week", 0),
            1 if features.get("person_present", False) else 0
        ]])

        proba = self.model.predict_proba(X)[0]
        # proba[0] - вероятность класса 0 (выключить)
        # proba[1] - вероятность класса 1 (включить)
        return float(proba[1])

    def get_accuracy(self) -> float:
        """Возвращает точность модели (0-1)"""
        return self._accuracy

    def get_confusion_matrix(self) -> np.ndarray:
        """Возвращает матрицу ошибок"""
        return self._confusion_matrix

    def is_trained(self) -> bool:
        """Проверяет, обучена ли модель"""
        return self._trained

    def get_training_samples_count(self) -> int:
        """Возвращает количество образцов, на которых обучена модель"""
        return self._training_samples_count

    def save_model(self, filepath: str) -> None:
        """Сохраняет модель в файл (pickle)"""
        if self.model is None:
            print("Модель не обучена, сохранять нечего")
            return

        # Создаём директорию, если её нет
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        state = {
            "model": self.model,
            "accuracy": self._accuracy,
            "trained": self._trained,
            "samples_count": self._training_samples_count,
            "confusion_matrix": self._confusion_matrix.tolist() if self._confusion_matrix is not None else None
        }

        with open(filepath, "wb") as f:
            pickle.dump(state, f)

        print(f"Модель сохранена в {filepath}")

    def load_model(self, filepath: str) -> bool:
        """Загружает модель из файла (pickle)"""
        if not os.path.exists(filepath):
            print(f"Файл {filepath} не найден")
            return False

        try:
            with open(filepath, "rb") as f:
                state = pickle.load(f)

            self.model = state["model"]
            self._accuracy = state["accuracy"]
            self._trained = state["trained"]
            self._training_samples_count = state.get("samples_count", 0)

            cm = state.get("confusion_matrix")
            if cm:
                self._confusion_matrix = np.array(cm)

            print(f"Модель загружена из {filepath}. Точность: {self._accuracy:.2%}")
            return True

        except Exception as e:
            print(f"Ошибка при загрузке модели: {e}")
            return False


# ========== КЛАСС ДЛЯ ГЕНЕРАЦИИ ПРИЗНАКОВ ИЗ ИСТОРИИ ==========
class FeatureExtractor:
    """
    Класс для извлечения признаков из сырой истории.
    """

    @staticmethod
    def prepare_training_data(history_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Преобразует сырые записи истории в формат для обучения.

        Args:
            history_records: список записей с ключами:
                - datetime (datetime)
                - action (str)
                - person_present (bool)

        Returns:
            список словарей с признаками
        """
        features_list = []

        for record in history_records:
            dt = record.get("datetime")
            if dt is None:
                continue

            features = {
                "hour": dt.hour,
                "day_of_week": dt.weekday(),
                "person_present": record.get("person_present", False),
                "action": record.get("action", "off")
            }
            features_list.append(features)

        return features_list

    @staticmethod
    def prepare_prediction_features(hour: int, day_of_week: int, person_present: bool) -> Dict[str, Any]:
        """
        Подготавливает признаки для предсказания.

        Args:
            hour: час суток (0-23)
            day_of_week: день недели (0-6)
            person_present: присутствие человека

        Returns:
            словарь с признаками
        """
        return {
            "hour": hour,
            "day_of_week": day_of_week,
            "person_present": person_present
        }


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
if __name__ == "__main__":
    import datetime

    # Создаём тестовую историю
    test_history = []

    # Добавляем включения (утром и вечером)
    for hour in [7, 8, 9, 18, 19, 20, 21]:
        test_history.append({
            "datetime": datetime.datetime(2025, 1, 1, hour, 0),
            "action": "on",
            "person_present": True
        })

    # Добавляем выключения (днём и ночью)
    for hour in [10, 11, 12, 13, 14, 15, 16, 17, 22, 23]:
        test_history.append({
            "datetime": datetime.datetime(2025, 1, 1, hour, 0),
            "action": "off",
            "person_present": False
        })

    # Подготавливаем данные для обучения
    extractor = FeatureExtractor()
    training_data = extractor.prepare_training_data(test_history)

    # Создаём и обучаем модель
    predictor = LightPredictor()
    predictor.train(training_data)

    # Тестируем предсказания
    test_cases = [
        (7, True, "утро, есть человек"),
        (7, False, "утро, нет человека"),
        (14, True, "день, есть человек"),
        (20, True, "вечер, есть человек"),
        (23, True, "ночь, есть человек")
    ]

    print("\n" + "=" * 50)
    print("ТЕСТИРОВАНИЕ ПРЕДСКАЗАНИЙ")
    print("=" * 50)

    for hour, person, desc in test_cases:
        features = extractor.prepare_prediction_features(hour, 0, person)
        pred = predictor.predict(features)
        proba = predictor.predict_proba(features)

        status = "🟢 ВКЛЮЧИТЬ" if pred else "🔴 ВЫКЛЮЧИТЬ"
        print(f"{desc}: {status} (вероятность: {proba:.2%})")

    # Сохраняем модель
    predictor.save_model("data/model_state.pkl")