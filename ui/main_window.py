"""
Главное окно пользователя (Жилец).
Функции:
- Просмотр текущего прогноза света
- Ручное управление светом
- Выбор режима (автоматический / ручной)
- Статистика текущего дня
- История действий пользователя
- Обратная связь для обучения модели
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QColor, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QComboBox,
    QCheckBox,
    QSpacerItem,
    QSizePolicy,
    QFrame,
    QGroupBox,
    QGridLayout,
    QMessageBox,
    QProgressBar,
    QSplitter
)

from core.data_processor import DataProcessor
from core.model_trainer import LightPredictor
from core.settings_manager import SettingsManager


class LampWidget(QFrame):
    """Виджет-лампочка, меняет цвет при вкл/выкл."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(120, 120)
        self.setFrameShape(QFrame.StyledPanel)
        self._is_on = False
        self._update_color()

    def set_on(self, is_on: bool):
        self._is_on = is_on
        self._update_color()

    def _update_color(self):
        if self._is_on:
            color = QColor("#ffeb3b")  # жёлтый
            glow = "border: 4px solid #f39c12;"
        else:
            color = QColor("#7f8c8d")  # серый
            glow = "border: 2px solid #bdc3c7;"

        self.setStyleSheet(f"""
            background-color: {color.name()};
            border-radius: 60px;
            {glow}
        """)


class MainWindow(QMainWindow):
    def __init__(self, username: str = "Жилец", parent=None):
        super().__init__(parent)

        self.username = username

        self.setWindowTitle(f"Умный дом: {username}")
        self.resize(1100, 700)
        self.setMinimumSize(900, 600)

        self._setup_styles()
        self._setup_paths()
        self._setup_components()
        self._load_settings()

        self._setup_ui()
        self._load_todays_stats()
        self._load_user_actions()

        # Таймер для автоматического обновления
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_prediction)
        self.timer.start(5000)  # обновление каждые 5 секунд

        self.statusBar().showMessage("Готово")
        self.update_prediction()

    def _setup_styles(self):
        """Настройка стилей."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f4f8;
            }
            QLabel {
                color: #2c3e50;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border-radius: 5px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1c5980;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #bdc3c7;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #bdc3c7;
                height: 6px;
                background: #ecf0f1;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #3498db;
                width: 16px;
                height: 16px;
                margin: -5px 0;
                border-radius: 8px;
            }
        """)

    def _setup_paths(self):
        current_dir = Path(__file__).resolve().parent
        project_root = current_dir.parent
        data_dir = project_root / "data"
        data_dir.mkdir(exist_ok=True)

        # Основные пути
        self.logs_path = data_dir / "logs.json"
        self.model_path = data_dir / "model_state.pkl"
        self.settings_path = data_dir / "settings.json"

        # Пути для пользовательских действий
        self.user_actions_path = data_dir / "user_actions.json"
        self.admin_logs_path = data_dir / "admin_logs.json"

        # Пути для аутентификации
        self.auth_log_path = data_dir / "auth_log.json"
        self.last_user_path = data_dir / "last_user.json"

    def _setup_components(self):
        """Инициализация компонентов."""
        self.data_processor = DataProcessor(self.logs_path)
        self.model_trainer = LightPredictor()
        self.settings_manager = SettingsManager(self.settings_path)

        # Загружаем модель, если есть
        if self.model_path.exists():
            try:
                self.model_trainer.load_model(str(self.model_path))
            except:
                pass

        # Память по часам (переопределения пользователя)
        settings = self.settings_manager.load_settings()
        overrides_raw = settings.get("hour_overrides", {})
        self.hour_overrides = {}
        for key_str, value in overrides_raw.items():
            try:
                day_str, hour_str = key_str.split("_")
                self.hour_overrides[(int(day_str), int(hour_str))] = bool(value)
            except ValueError:
                continue

    def _load_settings(self):
        """Загрузка настроек."""
        settings = self.settings_manager.load_settings()
        self.threshold = float(settings.get("threshold", 0.5))
        self.auto_mode = bool(settings.get("auto_mode", True))
        self.refresh_interval = settings.get("refresh_interval", 5)

        # Обновляем таймер
        if hasattr(self, 'timer'):
            self.timer.setInterval(self.refresh_interval * 1000)

    def _setup_ui(self):
        """Настройка интерфейса."""
        central = QWidget()
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(20)
        central.setLayout(main_layout)
        self.setCentralWidget(central)

        # ========== ЛЕВАЯ ПАНЕЛЬ (Датчики) ==========
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(15)

        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)

        # Заголовок
        lbl_title = QLabel("🏠 Датчики и параметры")
        lbl_title.setFont(title_font)
        left_layout.addWidget(lbl_title)

        # Время
        time_group = QGroupBox("Время суток")
        time_layout = QVBoxLayout(time_group)

        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(23 * 60 + 59)
        self.time_slider.setValue(18 * 60)
        self.time_slider.valueChanged.connect(self._on_sensors_changed)
        time_layout.addWidget(self.time_slider)

        self.time_label = QLabel("Время: 18:00")
        self.time_label.setFont(QFont("Arial", 12, QFont.Bold))
        time_layout.addWidget(self.time_label)

        left_layout.addWidget(time_group)

        # День недели
        day_group = QGroupBox("День недели")
        day_layout = QVBoxLayout(day_group)

        self.day_combo = QComboBox()
        self.day_combo.addItems(["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"])
        self.day_combo.currentIndexChanged.connect(self._on_sensors_changed)
        day_layout.addWidget(self.day_combo)

        left_layout.addWidget(day_group)

        # Присутствие
        presence_group = QGroupBox("Присутствие")
        presence_layout = QVBoxLayout(presence_group)

        self.presence_checkbox = QCheckBox("✅ Человек дома")
        self.presence_checkbox.setChecked(True)
        self.presence_checkbox.stateChanged.connect(self._on_sensors_changed)
        presence_layout.addWidget(self.presence_checkbox)

        left_layout.addWidget(presence_group)

        # Освещённость
        light_group = QGroupBox("Освещённость (датчик)")
        light_layout = QVBoxLayout(light_group)

        self.light_slider = QSlider(Qt.Horizontal)
        self.light_slider.setMinimum(0)
        self.light_slider.setMaximum(100)
        self.light_slider.setValue(30)
        self.light_slider.valueChanged.connect(self._on_sensors_changed)
        light_layout.addWidget(self.light_slider)

        self.light_label = QLabel("☀️ Освещённость: 30%")
        light_layout.addWidget(self.light_label)

        left_layout.addWidget(light_group)

        left_layout.addStretch()

        # ========== ЦЕНТРАЛЬНАЯ ПАНЕЛЬ (Свет и прогноз) ==========
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setSpacing(20)

        # Заголовок
        lbl_status = QLabel("💡 Статус освещения")
        lbl_status.setFont(title_font)
        lbl_status.setAlignment(Qt.AlignCenter)
        center_layout.addWidget(lbl_status)

        # Лампочка
        lamp_container = QHBoxLayout()
        lamp_container.addStretch()
        self.lamp_widget = LampWidget()
        lamp_container.addWidget(self.lamp_widget)
        lamp_container.addStretch()
        center_layout.addLayout(lamp_container)

        # Режим управления
        mode_group = QGroupBox("Режим управления")
        mode_layout = QVBoxLayout(mode_group)

        self.auto_mode_checkbox = QCheckBox("🤖 Автоматический режим (по прогнозу модели)")
        self.auto_mode_checkbox.setChecked(self.auto_mode)
        self.auto_mode_checkbox.toggled.connect(self._on_auto_mode_toggled)
        mode_layout.addWidget(self.auto_mode_checkbox)

        # Ручное управление
        manual_layout = QHBoxLayout()
        self.btn_manual_on = QPushButton("🔘 ВКЛЮЧИТЬ СВЕТ")
        self.btn_manual_on.clicked.connect(lambda: self._set_manual_light(True))
        self.btn_manual_on.setStyleSheet("background-color: #27ae60;")
        self.btn_manual_off = QPushButton("⚫ ВЫКЛЮЧИТЬ СВЕТ")
        self.btn_manual_off.clicked.connect(lambda: self._set_manual_light(False))
        self.btn_manual_off.setStyleSheet("background-color: #e74c3c;")
        manual_layout.addWidget(self.btn_manual_on)
        manual_layout.addWidget(self.btn_manual_off)
        mode_layout.addLayout(manual_layout)

        center_layout.addWidget(mode_group)

        # Прогноз модели
        self.prediction_label = QLabel("Прогноз модели загружается...")
        self.prediction_label.setFont(QFont("Arial", 12))
        self.prediction_label.setWordWrap(True)
        self.prediction_label.setAlignment(Qt.AlignCenter)
        self.prediction_label.setStyleSheet("padding: 10px; background-color: #ecf0f1; border-radius: 8px;")
        center_layout.addWidget(self.prediction_label)

        # Кнопка обратной связи
        self.btn_feedback = QPushButton("❌ Модель ошиблась")
        self.btn_feedback.clicked.connect(self._on_feedback_clicked)
        self.btn_feedback.setStyleSheet("background-color: #f39c12;")
        center_layout.addWidget(self.btn_feedback)

        # Статистика текущего дня
        self.stats_label = QLabel("📊 Статистика сегодня: --")
        self.stats_label.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        center_layout.addWidget(self.stats_label)

        center_layout.addStretch()

        # ========== ПРАВАЯ ПАНЕЛЬ (Информация) ==========
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(15)

        # Информация о системе
        info_group = QGroupBox("ℹ️ О системе")
        info_layout = QVBoxLayout(info_group)

        self.model_status_label = QLabel("Модель: ❌ Не обучена")
        info_layout.addWidget(self.model_status_label)

        self.threshold_label = QLabel(f"Порог срабатывания: {self.threshold:.2f}")
        info_layout.addWidget(self.threshold_label)

        self.accuracy_label = QLabel("Точность модели: --")
        info_layout.addWidget(self.accuracy_label)

        right_layout.addWidget(info_group)

        # История действий пользователя
        actions_group = QGroupBox("📝 Последние действия")
        actions_layout = QVBoxLayout(actions_group)

        self.actions_list = QLabel("Пока нет действий")
        self.actions_list.setWordWrap(True)
        self.actions_list.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        actions_layout.addWidget(self.actions_list)

        right_layout.addWidget(actions_group)

        # Кнопки быстрых действий
        quick_group = QGroupBox("⚡ Быстрые действия")
        quick_layout = QVBoxLayout(quick_group)

        self.btn_clear_feedback = QPushButton("Сбросить обратную связь")
        self.btn_clear_feedback.clicked.connect(self._clear_feedback)
        quick_layout.addWidget(self.btn_clear_feedback)

        self.btn_refresh_stats = QPushButton("Обновить статистику")
        self.btn_refresh_stats.clicked.connect(self._load_todays_stats)
        quick_layout.addWidget(self.btn_refresh_stats)

        right_layout.addWidget(quick_group)

        right_layout.addStretch()

        # Добавляем панели в основной layout
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([300, 400, 300])

        main_layout.addWidget(splitter)

        # Обновляем статус
        self._update_model_status()

    # ========== Логика датчиков и прогноза ==========

    def _get_current_features(self) -> Dict[str, Any]:
        """Получение текущих значений датчиков."""
        minutes = self.time_slider.value()
        hour = minutes // 60
        minute = minutes % 60

        self.time_label.setText(f"Время: {hour:02d}:{minute:02d}")

        day_index = self.day_combo.currentIndex()
        is_weekend = day_index >= 5

        is_home = self.presence_checkbox.isChecked()
        self.presence_checkbox.setText("✅ Человек дома" if is_home else "❌ Человек не дома")

        light_level = self.light_slider.value()
        self.light_label.setText(f"☀️ Освещённость: {light_level}%")

        features = {
            "hour": hour,
            "day_of_week": day_index,
            "is_weekend": int(is_weekend),
            "is_home": int(is_home),
            "person_present": is_home,
            "light_level": light_level,
        }
        return features

    def _get_prediction(self, features: Dict[str, Any]) -> tuple:
        """
        Получение предсказания модели.
        Returns: (should_be_on, probability)
        """
        hour = features["hour"]
        day_of_week = features["day_of_week"]
        is_home = features["is_home"]

        # Проверяем переопределение пользователя
        key = (day_of_week, hour)
        if key in self.hour_overrides:
            is_on = self.hour_overrides[key]
            prob = 0.99 if is_on else 0.01
            return is_on, prob

        # Если модель не обучена, используем эвристику
        if not self.model_trainer.is_trained():
            if not is_home:
                prob = 0.05
            elif 23 <= hour or hour < 6:
                prob = 0.95
            elif 18 <= hour < 23:
                prob = 0.85
            elif 10 <= hour < 17:
                prob = 0.1
            else:
                prob = 0.3
        else:
            try:
                # Используем модель
                pred_features = {
                    "hour": hour,
                    "day_of_week": day_of_week,
                    "person_present": is_home
                }
                prob = self.model_trainer.predict_proba(pred_features)
            except:
                prob = 0.5

        is_on = prob >= self.threshold
        return is_on, prob

    def update_prediction(self):
        """Обновляет прогноз и состояние лампочки."""
        features = self._get_current_features()
        should_be_on, prob = self._get_prediction(features)

        # Обновляем лампочку
        if self.auto_mode_checkbox.isChecked():
            # Автоматический режим - следуем прогнозу
            self.lamp_widget.set_on(should_be_on)
            self.prediction_label.setText(
                f"🤖 Прогноз модели:\n"
                f"Свет должен быть {'ВКЛЮЧЕН' if should_be_on else 'ВЫКЛЮЧЕН'}\n"
                f"(вероятность: {prob * 100:.1f}%, порог: {self.threshold:.2f})"
            )
        else:
            # Ручной режим - сохраняем текущее состояние
            current_on = self.lamp_widget._is_on
            self.prediction_label.setText(
                f"🧑‍💻 Ручной режим управления\n"
                f"Прогноз модели: {'ВКЛ' if should_be_on else 'ВЫКЛ'} (вероятность {prob * 100:.1f}%)\n"
                f"Текущее состояние: {'ВКЛЮЧЕН' if current_on else 'ВЫКЛЮЧЕН'}"
            )

        # Обновляем точность модели
        self._update_model_accuracy()

    def _set_manual_light(self, turn_on: bool):
        """Ручное управление светом."""
        if not self.auto_mode_checkbox.isChecked():
            self.lamp_widget.set_on(turn_on)
            self._log_user_action(f"Ручное {'включение' if turn_on else 'выключение'} света")
            self.statusBar().showMessage(f"Свет {'включён' if turn_on else 'выключен'} вручную", 3000)
        else:
            QMessageBox.information(self, "Автоматический режим",
                                    "Сейчас активен автоматический режим.\n"
                                    "Отключите его, чтобы управлять светом вручную.")

    def _on_auto_mode_toggled(self, checked: bool):
        """Переключение режима авто/ручной."""
        self.auto_mode = checked
        self._log_user_action(f"Режим управления: {'автоматический' if checked else 'ручной'}")

        # Обновляем настройки
        settings = self.settings_manager.load_settings()
        settings["auto_mode"] = self.auto_mode
        self.settings_manager.save_settings(settings)

        self.statusBar().showMessage(f"Автоматический режим {'включён' if checked else 'выключен'}", 3000)
        self.update_prediction()

    def _on_sensors_changed(self):
        """Обработчик изменения датчиков."""
        self.update_prediction()

    def _on_feedback_clicked(self):
        """Обработка обратной связи от пользователя."""
        try:
            features = self._get_current_features()
            should_be_on, prob = self._get_prediction(features)

            # Спрашиваем у пользователя, какое состояние должно быть
            reply = QMessageBox.question(
                self,
                "Обратная связь",
                f"Как должно быть сейчас?\n\n"
                f"Модель предлагает: {'ВКЛЮЧИТЬ' if should_be_on else 'ВЫКЛЮЧИТЬ'} свет (вероятность {prob * 100:.1f}%)\n\n"
                f"Какой вариант правильный?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes
            )

            correct_on = (reply == QMessageBox.Yes)

            # Сохраняем переопределение для этого часа/дня
            key = (features["day_of_week"], features["hour"])
            self.hour_overrides[key] = correct_on

            # Сохраняем в настройки
            overrides_to_save = {
                f"{k[0]}_{k[1]}": bool(v) for k, v in self.hour_overrides.items()
            }
            settings = self.settings_manager.load_settings()
            settings["hour_overrides"] = overrides_to_save
            self.settings_manager.save_settings(settings)

            # Добавляем запись в историю
            self._add_to_history(features, correct_on)

            # Логируем действие
            self._log_user_action(f"Обратная связь: свет должен быть {'ВКЛ' if correct_on else 'ВЫКЛ'}")

            # Переобучаем модель
            self._retrain_model()

            self.statusBar().showMessage("Спасибо! Модель переобучена с учётом вашего выбора.", 5000)
            self.update_prediction()

        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось обработать обратную связь:\n{str(e)}")

    def _add_to_history(self, features: Dict[str, Any], is_light_on: bool):
        """Добавляет запись в историю."""
        df = self.data_processor.load_logs()

        if df.empty:
            df = pd.DataFrame(columns=[
                "datetime", "day_of_week", "hour", "is_weekend", "is_home", "is_light_on"
            ])

        now = datetime.now()
        new_row = {
            "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "day_of_week": features["day_of_week"],
            "hour": features["hour"],
            "is_weekend": 1 if features["is_weekend"] else 0,
            "is_home": 1 if features["is_home"] else 0,
            "is_light_on": 1 if is_light_on else 0,
        }

        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        self.data_processor.save_logs(df)

    def _retrain_model(self):
        """Переобучение модели на текущей истории."""
        df = self.data_processor.load_logs()

        if df.empty or len(df) < 10:
            self.statusBar().showMessage("Недостаточно данных для обучения (нужно минимум 10 записей)", 5000)
            return

        try:
            history = self.data_processor.get_history_for_model()
            from core.model_trainer import FeatureExtractor
            extractor = FeatureExtractor()
            training_data = extractor.prepare_training_data(history)
            self.model_trainer.train(training_data)
            self.model_trainer.save_model(str(self.model_path))

            self._update_model_status()
            self._log_user_action("Модель переобучена")
            self.statusBar().showMessage(f"Модель переобучена! Точность: {self.model_trainer.get_accuracy():.2%}", 5000)

        except Exception as e:
            self.statusBar().showMessage(f"Ошибка обучения: {str(e)}", 5000)

    def _update_model_status(self):
        """Обновляет статус модели в интерфейсе."""
        if self.model_trainer.is_trained():
            self.model_status_label.setText(f"Модель: ✅ Обучена (точность: {self.model_trainer.get_accuracy():.1%})")
        else:
            self.model_status_label.setText("Модель: ❌ Не обучена")

    def _update_model_accuracy(self):
        """Обновляет отображение точности модели."""
        if self.model_trainer.is_trained():
            acc = self.model_trainer.get_accuracy()
            self.accuracy_label.setText(f"Точность модели: {acc:.1%}")
        else:
            self.accuracy_label.setText("Точность модели: --")

        self.threshold_label.setText(f"Порог срабатывания: {self.threshold:.2f}")

    def _load_todays_stats(self):
        """Загружает статистику за сегодня."""
        df = self.data_processor.load_logs()

        if df.empty:
            self.stats_label.setText("📊 Статистика сегодня: нет данных")
            return

        today = datetime.now().strftime("%Y-%m-%d")
        if "datetime" in df.columns:
            df["datetime_parsed"] = pd.to_datetime(df["datetime"])
            today_mask = df["datetime_parsed"].dt.strftime("%Y-%m-%d") == today
            today_df = df[today_mask]
        else:
            today_df = df.tail(24)

        total_on = today_df["is_light_on"].sum() if "is_light_on" in today_df.columns else 0
        total_records = len(today_df)

        self.stats_label.setText(
            f"📊 Статистика сегодня: свет включён {int(total_on)} раз из {total_records} "
            f"({total_on / total_records * 100:.0f}% времени)" if total_records > 0 else "Нет данных"
        )

    def _load_user_actions(self):
        """Загружает историю действий пользователя."""
        if self.user_actions_path.exists():
            try:
                import json
                with open(self.user_actions_path, "r", encoding="utf-8") as f:
                    actions = json.load(f)

                if actions:
                    last_actions = actions[-5:]  # последние 5
                    text = "\n".join([f"• {a['time']}: {a['action']}" for a in last_actions])
                    self.actions_list.setText(text)
                else:
                    self.actions_list.setText("Пока нет действий")
            except:
                self.actions_list.setText("Пока нет действий")

    def _log_user_action(self, action: str):
        """Логирует действие пользователя."""
        import json

        actions = []
        if self.user_actions_path.exists():
            try:
                with open(self.user_actions_path, "r", encoding="utf-8") as f:
                    actions = json.load(f)
            except:
                actions = []

        actions.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "date": datetime.now().strftime("%Y-%m-%d"),
            "action": action
        })

        # Ограничиваем количество записей
        if len(actions) > 50:
            actions = actions[-50:]

        with open(self.user_actions_path, "w", encoding="utf-8") as f:
            json.dump(actions, f, ensure_ascii=False, indent=2)

        self._load_user_actions()

    def _clear_feedback(self):
        """Сброс обратной связи (удаление переопределений)."""
        reply = QMessageBox.question(
            self,
            "Сброс обратной связи",
            "Вы уверены, что хотите сбросить все ваши переопределения?\n"
            "Модель вернётся к поведению по умолчанию.",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.hour_overrides = {}
            settings = self.settings_manager.load_settings()
            settings["hour_overrides"] = {}
            self.settings_manager.save_settings(settings)
            self._log_user_action("Сброс обратной связи")
            self.statusBar().showMessage("Обратная связь сброшена", 3000)
            self.update_prediction()

    def closeEvent(self, event):
        """Обработчик закрытия окна."""
        reply = QMessageBox.question(
            self,
            "Выход",
            "Вы уверены, что хотите выйти?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self._log_user_action("Выход из системы")
            event.accept()
        else:
            event.ignore()


def run_app():
    app = QApplication(sys.argv)
    window = MainWindow(username="Жилец")
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run_app()