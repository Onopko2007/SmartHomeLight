"""
Модуль управления светом.
Содержит абстрактный класс и две реализации:
- RuleBasedLightController (простой, на правилах)
- ModelBasedLightController (с использованием обученной модели)
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pathlib import Path
import json


class AbstractLightController(ABC):
    """Абстрактный контроллер света (требование: абстрактный класс)."""

    @abstractmethod
    def predict_light_state(self, features: Dict[str, Any]) -> bool:
        """Вернуть, должен ли быть включен свет (True/False) по признакам."""
        pass

    @abstractmethod
    def get_confidence(self, features: Dict[str, Any]) -> float:
        """Вернуть уверенность в предсказании (0-1)."""
        pass

    @abstractmethod
    def save_state(self, filepath: str) -> None:
        """Сохранить состояние контроллера (настройки)."""
        pass

    @abstractmethod
    def load_state(self, filepath: str) -> bool:
        """Загрузить состояние контроллера (настройки)."""
        pass


# ========== РЕАЛИЗАЦИЯ 1: ПРАВИЛА ==========
class RuleBasedLightController(AbstractLightController):
    """
    Простая реализация контроллера света на основе правил.
    """

    def __init__(self, evening_hour: int = 18, morning_hour: int = 7):
        self.evening_hour = evening_hour
        self.morning_hour = morning_hour
        self._settings = {
            "type": "rule_based",
            "evening_hour": evening_hour,
            "morning_hour": morning_hour
        }

    def predict_light_state(self, features: Dict[str, Any]) -> bool:
        """
        Правила:
        - если человек дома И (час >= evening_hour ИЛИ час <= morning_hour) -> включить
        - иначе выключить
        """
        hour = features.get("hour", 0)
        is_home = features.get("is_home", False)

        if not is_home:
            return False

        # Вечер: после evening_hour, ночь: до morning_hour
        is_evening_or_night = hour >= self.evening_hour or hour <= self.morning_hour
        return is_evening_or_night

    def get_confidence(self, features: Dict[str, Any]) -> float:
        """
        Для правила уверенность всегда 0.7 (можно настроить).
        """
        hour = features.get("hour", 0)
        is_home = features.get("is_home", False)

        if not is_home:
            return 0.9  # уверен, что выключить
        if hour >= self.evening_hour or hour <= self.morning_hour:
            return 0.8
        return 0.6

    def save_state(self, filepath: str) -> None:
        """Сохраняет настройки контроллера в JSON."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self._settings, f, ensure_ascii=False, indent=2)

    def load_state(self, filepath: str) -> bool:
        """Загружает настройки контроллера из JSON."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.evening_hour = data.get("evening_hour", 18)
            self.morning_hour = data.get("morning_hour", 7)
            self._settings = data
            return True
        except Exception:
            return False


# ========== РЕАЛИЗАЦИЯ 2: С ИСПОЛЬЗОВАНИЕМ МОДЕЛИ ==========
class ModelBasedLightController(AbstractLightController):
    """
    Контроллер, использующий обученную модель (LightPredictor).
    """

    def __init__(self, model=None):
        """
        Args:
            model: экземпляр LightPredictor (или другой модели с интерфейсом ITrainable)
        """
        self._model = model
        self._threshold = 0.5  # порог срабатывания (0-1)
        self._auto_mode = True  # True - авто, False - ручной
        self._manual_state = False  # ручное состояние, если auto_mode = False
        self._settings = {
            "type": "model_based",
            "threshold": 0.5,
            "auto_mode": True
        }

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, value):
        self._model = value

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float):
        self._threshold = max(0.0, min(1.0, value))  # ограничиваем от 0 до 1

    @property
    def auto_mode(self) -> bool:
        return self._auto_mode

    @auto_mode.setter
    def auto_mode(self, value: bool):
        self._auto_mode = value

    def predict_light_state(self, features: Dict[str, Any]) -> bool:
        """
        Возвращает предсказание света.
        Если модель не загружена, использует эвристику.
        """
        if self._auto_mode:
            # Автоматический режим: используем модель
            if self._model is not None and hasattr(self._model, "predict"):
                return self._model.predict(features)
            else:
                # Эвристика-заглушка (как в RuleBased)
                return self._heuristic_predict(features)
        else:
            # Ручной режим: возвращаем сохранённое ручное состояние
            return self._manual_state

    def get_confidence(self, features: Dict[str, Any]) -> float:
        """
        Возвращает уверенность модели в предсказании.
        Если модель не загружена, возвращает условную уверенность.
        """
        if self._model is not None and hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(features)
        else:
            # Эвристическая уверенность
            hour = features.get("hour", 0)
            is_home = features.get("is_home", False)

            if not is_home:
                return 0.85
            if 6 <= hour <= 10 or 17 <= hour <= 22:
                return 0.75
            return 0.55

    def _heuristic_predict(self, features: Dict[str, Any]) -> bool:
        """Эвристика-заглушка, когда нет модели."""
        hour = features.get("hour", 0)
        is_home = features.get("is_home", False)

        if not is_home:
            return False
        return (6 <= hour <= 10) or (17 <= hour <= 22)

    def set_manual_state(self, state: bool) -> None:
        """Устанавливает ручное состояние света."""
        self._manual_state = state

    def save_state(self, filepath: str) -> None:
        """Сохраняет настройки контроллера в JSON."""
        self._settings.update({
            "threshold": self._threshold,
            "auto_mode": self._auto_mode,
            "manual_state": self._manual_state
        })
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self._settings, f, ensure_ascii=False, indent=2)

    def load_state(self, filepath: str) -> bool:
        """Загружает настройки контроллера из JSON."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._threshold = data.get("threshold", 0.5)
            self._auto_mode = data.get("auto_mode", True)
            self._manual_state = data.get("manual_state", False)
            self._settings.update(data)
            return True
        except Exception:
            return False


# ========== ФАБРИКА КОНТРОЛЛЕРОВ ==========
class LightControllerFactory:
    """
    Фабрика для создания контроллеров света.
    Позволяет удобно переключаться между типами.
    """

    @staticmethod
    def create(controller_type: str, **kwargs) -> AbstractLightController:
        """
        Создаёт контроллер указанного типа.

        Args:
            controller_type: "rule_based" или "model_based"
            **kwargs: параметры для контроллера (evening_hour, morning_hour, model, etc.)

        Returns:
            AbstractLightController
        """
        if controller_type == "rule_based":
            return RuleBasedLightController(
                evening_hour=kwargs.get("evening_hour", 18),
                morning_hour=kwargs.get("morning_hour", 7)
            )
        elif controller_type == "model_based":
            controller = ModelBasedLightController(model=kwargs.get("model"))
            controller.threshold = kwargs.get("threshold", 0.5)
            controller.auto_mode = kwargs.get("auto_mode", True)
            return controller
        else:
            raise ValueError(f"Неизвестный тип контроллера: {controller_type}")


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
if __name__ == "__main__":
    from model_trainer import LightPredictor, FeatureExtractor

    # Создаём и обучаем модель
    model = LightPredictor()

    # Генерируем тестовые данные (упрощённо)
    test_history = []
    import datetime

    for hour in [7, 8, 9, 18, 19, 20, 21]:
        test_history.append({
            "datetime": datetime.datetime(2025, 1, 1, hour, 0),
            "action": "on",
            "person_present": True
        })
    for hour in [10, 11, 12, 13, 14, 15, 16, 17, 22, 23]:
        test_history.append({
            "datetime": datetime.datetime(2025, 1, 1, hour, 0),
            "action": "off",
            "person_present": False
        })

    extractor = FeatureExtractor()
    training_data = extractor.prepare_training_data(test_history)
    model.train(training_data)

    # === Тестируем RuleBasedController ===
    print("=" * 50)
    print("RuleBasedLightController")
    print("=" * 50)

    rule_controller = LightControllerFactory.create("rule_based", evening_hour=18)

    test_cases = [
        {"hour": 8, "is_home": True},
        {"hour": 8, "is_home": False},
        {"hour": 14, "is_home": True},
        {"hour": 20, "is_home": True},
        {"hour": 20, "is_home": False},
    ]

    for features in test_cases:
        pred = rule_controller.predict_light_state(features)
        print(f"  {features} -> {'🟢 ВКЛ' if pred else '🔴 ВЫКЛ'}")

    # === Тестируем ModelBasedController ===
    print("\n" + "=" * 50)
    print("ModelBasedLightController")
    print("=" * 50)

    model_controller = LightControllerFactory.create(
        "model_based",
        model=model,
        threshold=0.5,
        auto_mode=True
    )

    for features in test_cases:
        pred = model_controller.predict_light_state(features)
        conf = model_controller.get_confidence(features)
        print(f"  {features} -> {'🟢 ВКЛ' if pred else '🔴 ВЫКЛ'} (уверенность: {conf:.2%})")

    # === Ручной режим ===
    print("\n" + "=" * 50)
    print("Ручной режим (auto_mode=False)")
    print("=" * 50)

    model_controller.auto_mode = False
    model_controller.set_manual_state(True)

    for features in test_cases:
        pred = model_controller.predict_light_state(features)
        print(f"  {features} -> {'🟢 ВКЛ' if pred else '🔴 ВЫКЛ'} (ручной режим: включено)")

    # Сохраняем состояние контроллера
    model_controller.save_state("data/controller_state.json")
    print("\nСостояние контроллера сохранено в data/controller_state.json")