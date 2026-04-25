"""
Модуль для управления настройками приложения.
Поддерживает загрузку/сохранение JSON, валидацию значений и уведомления.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Callable, List
from datetime import datetime


class SettingsManager:
    """
    Чтение/запись настроек в JSON.
    Поддерживает:
    - значения по умолчанию
    - валидацию типов и диапазонов
    - подписку на изменения (callback)
    - историю изменений
    """

    # Значения по умолчанию для всех настроек
    DEFAULT_SETTINGS = {
        # Настройки контроллера
        "controller_type": "model_based",  # "rule_based" или "model_based"
        "auto_mode": True,  # автоматический режим
        "threshold": 0.5,  # порог срабатывания (0-1)

        # Настройки RuleBased контроллера
        "evening_hour": 18,  # час начала вечера (0-23)
        "morning_hour": 7,  # час окончания утра (0-23)

        # Настройки интерфейса
        "theme": "light",  # "light" или "dark"
        "language": "ru",  # "ru" или "en"
        "refresh_interval": 5,  # интервал обновления (секунд)

        # Настройки данных
        "history_days": 30,  # сколько дней хранить историю
        "auto_save": True,  # автосохранение логов
        "fake_data_on_start": False,  # генерировать фейковые данные при запуске

        # Системные настройки
        "logs_path": "data/logs.json",  # путь к логам
        "model_path": "data/model_state.pkl",  # путь к модели
        "controller_state_path": "data/controller_state.json"  # путь к состоянию контроллера
    }

    def __init__(self, settings_path: Path):
        self.settings_path = settings_path
        self._callbacks: Dict[str, List[Callable]] = {}
        self._settings_cache: Optional[Dict[str, Any]] = None
        self._history: List[Dict[str, Any]] = []  # история изменений

    # ========== ОСНОВНЫЕ МЕТОДЫ ==========

    def load_settings(self) -> Dict[str, Any]:
        """
        Загружает настройки из JSON-файла.
        Если файла нет или он повреждён, возвращает значения по умолчанию.
        """
        if not self.settings_path.exists() or self.settings_path.stat().st_size == 0:
            self._settings_cache = self.DEFAULT_SETTINGS.copy()
            return self._settings_cache

        try:
            with self.settings_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            # Объединяем с дефолтными настройками (чтобы новые ключи появились)
            self._settings_cache = {**self.DEFAULT_SETTINGS, **loaded}
            return self._settings_cache
        except json.JSONDecodeError:
            self._settings_cache = self.DEFAULT_SETTINGS.copy()
            return self._settings_cache

    def save_settings(self, settings: Dict[str, Any]) -> None:
        """Сохраняет настройки в JSON-файл."""
        # Фильтруем только валидные ключи
        valid_settings = {
            k: v for k, v in settings.items()
            if k in self.DEFAULT_SETTINGS
        }

        # Валидируем значения
        self._validate_settings(valid_settings)

        # Добавляем временную метку
        valid_settings["last_updated"] = datetime.now().isoformat()

        with self.settings_path.open("w", encoding="utf-8") as f:
            json.dump(valid_settings, f, ensure_ascii=False, indent=2)

        self._settings_cache = {**self._settings_cache, **valid_settings} if self._settings_cache else valid_settings

        # Уведомляем подписчиков об изменениях
        for key in valid_settings:
            if key in self._callbacks:
                for callback in self._callbacks[key]:
                    callback(valid_settings[key])

    # ========== МЕТОДЫ ДЛЯ РАБОТЫ С ОТДЕЛЬНЫМИ НАСТРОЙКАМИ ==========

    def get_setting(self, key: str, default: Any = None) -> Any:
        """
        Получает значение настройки по ключу.
        Если ключа нет, возвращает default или значение из DEFAULT_SETTINGS.
        """
        settings = self.load_settings()
        if key in settings:
            return settings[key]
        if default is not None:
            return default
        return self.DEFAULT_SETTINGS.get(key)

    def set_setting(self, key: str, value: Any) -> bool:
        """
        Устанавливает значение настройки и сохраняет.
        Возвращает True, если значение изменилось.
        """
        current = self.get_setting(key)
        if current == value:
            return False

        # Валидируем значение
        self._validate_single_setting(key, value)

        settings = self.load_settings()
        settings[key] = value
        self.save_settings(settings)

        # Добавляем в историю
        self._add_to_history(key, current, value)

        return True

    def get_all_settings(self) -> Dict[str, Any]:
        """Возвращает все настройки."""
        return self.load_settings()

    def reset_to_defaults(self) -> None:
        """Сбрасывает все настройки к значениям по умолчанию."""
        self.save_settings(self.DEFAULT_SETTINGS.copy())
        self._settings_cache = self.DEFAULT_SETTINGS.copy()

    # ========== ПОДПИСКА НА ИЗМЕНЕНИЯ ==========

    def subscribe(self, key: str, callback: Callable[[Any], None]) -> None:
        """
        Подписаться на изменения настройки.

        Args:
            key: имя настройки
            callback: функция, принимающая новое значение
        """
        if key not in self._callbacks:
            self._callbacks[key] = []
        self._callbacks[key].append(callback)

    def unsubscribe(self, key: str, callback: Callable[[Any], None]) -> None:
        """Отписаться от изменений настройки."""
        if key in self._callbacks and callback in self._callbacks[key]:
            self._callbacks[key].remove(callback)

    # ========== ВАЛИДАЦИЯ ==========

    def _validate_settings(self, settings: Dict[str, Any]) -> None:
        """Валидирует все настройки."""
        for key, value in settings.items():
            self._validate_single_setting(key, value)

    def _validate_single_setting(self, key: str, value: Any) -> None:
        """Валидирует одну настройку. Выбрасывает ValueError при ошибке."""

        if key == "controller_type":
            if value not in ["rule_based", "model_based"]:
                raise ValueError(f"controller_type должен быть 'rule_based' или 'model_based', получено {value}")

        elif key == "auto_mode":
            if not isinstance(value, bool):
                raise ValueError(f"auto_mode должен быть bool, получено {type(value)}")

        elif key == "threshold":
            if not isinstance(value, (int, float)) or not (0 <= value <= 1):
                raise ValueError(f"threshold должен быть от 0 до 1, получено {value}")

        elif key in ["evening_hour", "morning_hour"]:
            if not isinstance(value, int) or not (0 <= value <= 23):
                raise ValueError(f"{key} должен быть целым числом от 0 до 23, получено {value}")

        elif key == "theme":
            if value not in ["light", "dark"]:
                raise ValueError(f"theme должен быть 'light' или 'dark', получено {value}")

        elif key == "language":
            if value not in ["ru", "en"]:
                raise ValueError(f"language должен быть 'ru' или 'en', получено {value}")

        elif key == "refresh_interval":
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"refresh_interval должен быть >= 1, получено {value}")

        elif key == "history_days":
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"history_days должен быть >= 1, получено {value}")

        elif key in ["auto_save", "fake_data_on_start"]:
            if not isinstance(value, bool):
                raise ValueError(f"{key} должен быть bool, получено {type(value)}")

    # ========== ИСТОРИЯ ИЗМЕНЕНИЙ ==========

    def _add_to_history(self, key: str, old_value: Any, new_value: Any) -> None:
        """Добавляет запись в историю изменений."""
        self._history.append({
            "timestamp": datetime.now().isoformat(),
            "key": key,
            "old_value": old_value,
            "new_value": new_value
        })
        # Ограничиваем историю 100 записями
        if len(self._history) > 100:
            self._history = self._history[-100:]

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Возвращает последние изменения настроек."""
        return self._history[-limit:]

    def export_history(self, filepath: Path) -> None:
        """Экспортирует историю изменений в JSON-файл."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self._history, f, ensure_ascii=False, indent=2)

    # ========== ДЛЯ КОНТРОЛЛЕРА ==========

    def get_controller_config(self) -> Dict[str, Any]:
        """
        Возвращает конфигурацию для контроллера света.
        Удобный метод для интеграции с light_controller.
        """
        settings = self.load_settings()
        return {
            "controller_type": settings.get("controller_type", "model_based"),
            "auto_mode": settings.get("auto_mode", True),
            "threshold": settings.get("threshold", 0.5),
            "evening_hour": settings.get("evening_hour", 18),
            "morning_hour": settings.get("morning_hour", 7)
        }

    def get_ui_config(self) -> Dict[str, Any]:
        """
        Возвращает конфигурацию для интерфейса.
        """
        settings = self.load_settings()
        return {
            "theme": settings.get("theme", "light"),
            "language": settings.get("language", "ru"),
            "refresh_interval": settings.get("refresh_interval", 5)
        }

    def get_data_config(self) -> Dict[str, Any]:
        """
        Возвращает конфигурацию для работы с данными.
        """
        settings = self.load_settings()
        return {
            "history_days": settings.get("history_days", 30),
            "auto_save": settings.get("auto_save", True),
            "fake_data_on_start": settings.get("fake_data_on_start", False),
            "logs_path": settings.get("logs_path", "data/logs.json"),
            "model_path": settings.get("model_path", "data/model_state.pkl"),
            "controller_state_path": settings.get("controller_state_path", "data/controller_state.json")
        }


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
if __name__ == "__main__":
    from pathlib import Path

    # Создаём менеджер настроек
    settings_mgr = SettingsManager(Path("data/settings.json"))

    # Загружаем настройки
    settings = settings_mgr.load_settings()
    print("Текущие настройки:")
    for key, value in settings.items():
        print(f"  {key}: {value}")


    # Подписываемся на изменения
    def on_threshold_change(new_value):
        print(f"⚠️ Порог срабатывания изменён на {new_value}")


    settings_mgr.subscribe("threshold", on_threshold_change)

    # Меняем настройку
    settings_mgr.set_setting("threshold", 0.7)
    settings_mgr.set_setting("theme", "dark")
    settings_mgr.set_setting("language", "en")

    # Получаем конфигурацию для контроллера
    controller_config = settings_mgr.get_controller_config()
    print(f"\nКонфигурация контроллера: {controller_config}")

    # История изменений
    print("\nИстория изменений:")
    for entry in settings_mgr.get_history():
        print(f"  {entry['timestamp']}: {entry['key']} = {entry['old_value']} -> {entry['new_value']}")

    # Сброс к настройкам по умолчанию
    # settings_mgr.reset_to_defaults()