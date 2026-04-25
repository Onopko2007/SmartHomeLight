"""
Окно настроек и управления системой.
Позволяет:
- настраивать параметры контроллера (порог, часы, режим)
- просматривать историю включений/выключений
- обучать модель
- очищать логи
- просматривать статистику
"""

from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QFormLayout,
    QComboBox,
    QCheckBox,
    QSlider,
    QTabWidget,
    QWidget,
    QTableWidget,
    QTableWidgetItem,
    QGroupBox,
    QGridLayout,
    QSpinBox,
    QMessageBox,
    QHeaderView
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor

import pandas as pd
from typing import Optional, Any


class SettingsWindow(QDialog):
    """
    Окно параметров и управления системой.

    Args:
        parent: родительский виджет
        settings_manager: менеджер настроек (SettingsManager)
        data_processor: процессор данных (DataProcessor)
        model_trainer: модель для обучения (LightPredictor)
        controller: контроллер света (для передачи настроек)
    """

    def __init__(self, parent=None, settings_manager=None, data_processor=None,
                 model_trainer=None, controller=None):
        super().__init__(parent)

        self.settings_manager = settings_manager
        self.data_processor = data_processor
        self.model_trainer = model_trainer
        self.controller = controller

        self.setWindowTitle("Настройки и управление")
        self.resize(800, 700)
        self.setMinimumSize(750, 600)

        self._setup_ui()
        self._load_settings()
        self._update_statistics()
        self._load_logs_table()

    def _setup_ui(self):
        """Настройка интерфейса."""
        main_layout = QVBoxLayout()

        # ========== Вкладки ==========
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #bdc3c7;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #ecf0f1;
                padding: 8px 16px;
                margin: 2px;
                border-radius: 5px;
            }
            QTabBar::tab:selected {
                background-color: #3498db;
                color: white;
            }
        """)

        # Вкладка 1: Основные настройки
        self.settings_tab = QWidget()
        self._setup_settings_tab()
        self.tab_widget.addTab(self.settings_tab, "⚙️ Основные настройки")

        # Вкладка 2: История (логи)
        self.logs_tab = QWidget()
        self._setup_logs_tab()
        self.tab_widget.addTab(self.logs_tab, "📜 История событий")

        # Вкладка 3: Статистика и обучение
        self.stats_tab = QWidget()
        self._setup_stats_tab()
        self.tab_widget.addTab(self.stats_tab, "📊 Статистика и обучение")

        main_layout.addWidget(self.tab_widget)

        # ========== Кнопки внизу ==========
        button_layout = QHBoxLayout()

        self.btn_save = QPushButton("💾 Сохранить настройки")
        self.btn_save.clicked.connect(self._save_settings)
        self.btn_save.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                font-size: 14px;
                padding: 8px 20px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #229954;
            }
        """)

        self.btn_cancel = QPushButton("✖ Закрыть")
        self.btn_cancel.clicked.connect(self.close)
        self.btn_cancel.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                font-size: 14px;
                padding: 8px 20px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)

        button_layout.addStretch()
        button_layout.addWidget(self.btn_save)
        button_layout.addWidget(self.btn_cancel)
        button_layout.addStretch()

        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)

    def _setup_settings_tab(self):
        """Настройка вкладки с параметрами."""
        layout = QVBoxLayout(self.settings_tab)

        # ========== Группа: Тип контроллера ==========
        controller_group = QGroupBox("Тип контроллера")
        controller_layout = QVBoxLayout(controller_group)

        self.controller_combo = QComboBox()
        self.controller_combo.addItems(["🌿 rule_based (правила)", "🤖 model_based (искусственный интеллект)"])
        controller_layout.addWidget(self.controller_combo)

        layout.addWidget(controller_group)

        # ========== Группа: Настройки RuleBased ==========
        self.rule_group = QGroupBox("Настройки RuleBased контроллера")
        rule_layout = QFormLayout(self.rule_group)

        self.evening_hour_spin = QSpinBox()
        self.evening_hour_spin.setRange(0, 23)
        self.evening_hour_spin.setSuffix(" ч")
        rule_layout.addRow("Вечерний час (включение):", self.evening_hour_spin)

        self.morning_hour_spin = QSpinBox()
        self.morning_hour_spin.setRange(0, 23)
        self.morning_hour_spin.setSuffix(" ч")
        rule_layout.addRow("Утренний час (выключение):", self.morning_hour_spin)

        layout.addWidget(self.rule_group)

        # ========== Группа: Настройки ModelBased ==========
        self.model_group = QGroupBox("Настройки ModelBased контроллера")
        model_layout = QFormLayout(self.model_group)

        # Автоматический режим
        self.auto_mode_check = QCheckBox("Автоматический режим (вкл/выкл по прогнозу)")
        model_layout.addRow(self.auto_mode_check)

        # Порог срабатывания
        threshold_layout = QHBoxLayout()
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0, 100)
        self.threshold_slider.setValue(50)
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)

        self.threshold_label = QLabel("0.50")
        threshold_layout.addWidget(self.threshold_slider)
        threshold_layout.addWidget(self.threshold_label)
        model_layout.addRow("Порог срабатывания (0-1):", threshold_layout)

        layout.addWidget(self.model_group)

        # ========== Группа: Интерфейс ==========
        ui_group = QGroupBox("Настройки интерфейса")
        ui_layout = QFormLayout(ui_group)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Светлая", "Тёмная"])
        ui_layout.addRow("Тема оформления:", self.theme_combo)

        self.language_combo = QComboBox()
        self.language_combo.addItems(["Русский", "English"])
        ui_layout.addRow("Язык:", self.language_combo)

        self.refresh_spin = QSpinBox()
        self.refresh_spin.setRange(1, 60)
        self.refresh_spin.setSuffix(" с")
        ui_layout.addRow("Интервал обновления:", self.refresh_spin)

        layout.addWidget(ui_group)

        # ========== Группа: Данные ==========
        data_group = QGroupBox("Настройки данных")
        data_layout = QFormLayout(data_group)

        self.auto_save_check = QCheckBox("Автосохранение логов")
        data_layout.addRow(self.auto_save_check)

        self.fake_data_check = QCheckBox("Генерировать тестовые данные при запуске")
        data_layout.addRow(self.fake_data_check)

        self.history_days_spin = QSpinBox()
        self.history_days_spin.setRange(1, 365)
        self.history_days_spin.setSuffix(" дней")
        data_layout.addRow("Хранить историю (дней):", self.history_days_spin)

        layout.addWidget(data_group)

        layout.addStretch()

        # Связываем переключение типа контроллера
        self.controller_combo.currentIndexChanged.connect(self._on_controller_type_changed)

    def _setup_logs_tab(self):
        """Настройка вкладки с историей."""
        layout = QVBoxLayout(self.logs_tab)

        # Кнопки управления логами
        btn_layout = QHBoxLayout()

        self.btn_refresh_logs = QPushButton("🔄 Обновить")
        self.btn_refresh_logs.clicked.connect(self._load_logs_table)
        btn_layout.addWidget(self.btn_refresh_logs)

        self.btn_clear_logs = QPushButton("🗑 Очистить логи")
        self.btn_clear_logs.clicked.connect(self._clear_logs)
        self.btn_clear_logs.setStyleSheet("background-color: #e74c3c; color: white;")
        btn_layout.addWidget(self.btn_clear_logs)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # Таблица логов
        self.logs_table = QTableWidget()
        self.logs_table.setAlternatingRowColors(True)
        self.logs_table.setStyleSheet("""
            QTableWidget {
                gridline-color: #bdc3c7;
                font-size: 12px;
            }
            QTableWidget::item:selected {
                background-color: #3498db;
                color: white;
            }
        """)
        layout.addWidget(self.logs_table)

        # Статистика по логам
        self.logs_stats_label = QLabel("")
        self.logs_stats_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        layout.addWidget(self.logs_stats_label)

    def _setup_stats_tab(self):
        """Настройка вкладки со статистикой и обучением."""
        layout = QVBoxLayout(self.stats_tab)

        # ========== Группа: Модель ==========
        model_group = QGroupBox("Состояние модели")
        model_layout = QGridLayout(model_group)

        self.model_status_label = QLabel("Статус: Не обучена")
        self.model_status_label.setStyleSheet("font-weight: bold;")
        model_layout.addWidget(self.model_status_label, 0, 0)

        self.model_accuracy_label = QLabel("Точность: --")
        model_layout.addWidget(self.model_accuracy_label, 0, 1)

        self.training_samples_label = QLabel("Образцов: --")
        model_layout.addWidget(self.training_samples_label, 1, 0)

        self.btn_train_model = QPushButton("🔄 Обучить модель")
        self.btn_train_model.clicked.connect(self._train_model)
        self.btn_train_model.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                font-size: 14px;
                padding: 8px;
                border-radius: 5px;
            }
        """)
        model_layout.addWidget(self.btn_train_model, 1, 1)

        layout.addWidget(model_group)

        # ========== Группа: Статистика системы ==========
        stats_group = QGroupBox("Общая статистика")
        stats_layout = QGridLayout(stats_group)

        self.total_records_label = QLabel("Всего записей: --")
        stats_layout.addWidget(self.total_records_label, 0, 0)

        self.total_on_label = QLabel("Включений: --")
        stats_layout.addWidget(self.total_on_label, 0, 1)

        self.total_off_label = QLabel("Выключений: --")
        stats_layout.addWidget(self.total_off_label, 0, 2)

        self.on_percentage_label = QLabel("Процент включений: --")
        stats_layout.addWidget(self.on_percentage_label, 1, 0)

        layout.addWidget(stats_group)

        layout.addStretch()

    def _on_controller_type_changed(self, index: int):
        """Обработчик изменения типа контроллера."""
        is_model_based = (index == 1)  # model_based
        self.model_group.setEnabled(is_model_based)
        self.rule_group.setEnabled(not is_model_based)

    def _on_threshold_changed(self, value: int):
        """Обработчик изменения порога."""
        threshold = value / 100.0
        self.threshold_label.setText(f"{threshold:.2f}")

    def _load_settings(self):
        """Загружает настройки из SettingsManager."""
        if self.settings_manager is None:
            return

        settings = self.settings_manager.load_settings()

        # Тип контроллера
        controller_type = settings.get("controller_type", "model_based")
        self.controller_combo.setCurrentIndex(1 if controller_type == "model_based" else 0)

        # RuleBased настройки
        self.evening_hour_spin.setValue(settings.get("evening_hour", 18))
        self.morning_hour_spin.setValue(settings.get("morning_hour", 7))

        # ModelBased настройки
        self.auto_mode_check.setChecked(settings.get("auto_mode", True))
        threshold = settings.get("threshold", 0.5)
        self.threshold_slider.setValue(int(threshold * 100))

        # Интерфейс
        theme = settings.get("theme", "light")
        self.theme_combo.setCurrentIndex(0 if theme == "light" else 1)

        language = settings.get("language", "ru")
        self.language_combo.setCurrentIndex(0 if language == "ru" else 1)

        self.refresh_spin.setValue(settings.get("refresh_interval", 5))

        # Данные
        self.auto_save_check.setChecked(settings.get("auto_save", True))
        self.fake_data_check.setChecked(settings.get("fake_data_on_start", False))
        self.history_days_spin.setValue(settings.get("history_days", 30))

        # Обновляем видимость групп
        self._on_controller_type_changed(self.controller_combo.currentIndex())

    def _save_settings(self):
        """Сохраняет настройки в SettingsManager и обновляет контроллер."""
        if self.settings_manager is None:
            QMessageBox.warning(self, "Ошибка", "SettingsManager не подключён")
            return

        # Собираем настройки
        settings = {
            "controller_type": "model_based" if self.controller_combo.currentIndex() == 1 else "rule_based",
            "evening_hour": self.evening_hour_spin.value(),
            "morning_hour": self.morning_hour_spin.value(),
            "auto_mode": self.auto_mode_check.isChecked(),
            "threshold": self.threshold_slider.value() / 100.0,
            "theme": "dark" if self.theme_combo.currentIndex() == 1 else "light",
            "language": "en" if self.language_combo.currentIndex() == 1 else "ru",
            "refresh_interval": self.refresh_spin.value(),
            "auto_save": self.auto_save_check.isChecked(),
            "fake_data_on_start": self.fake_data_check.isChecked(),
            "history_days": self.history_days_spin.value()
        }

        self.settings_manager.save_settings(settings)

        # Обновляем контроллер
        if self.controller:
            self.controller.auto_mode = settings["auto_mode"]
            self.controller.threshold = settings["threshold"]

        QMessageBox.information(self, "Успех", "Настройки сохранены!")

    def _load_logs_table(self):
        """Загружает логи в таблицу."""
        if self.data_processor is None:
            return

        df = self.data_processor.load_logs()

        if df.empty:
            self.logs_table.setRowCount(0)
            self.logs_table.setColumnCount(0)
            self.logs_stats_label.setText("Нет записей в истории")
            return

        # Показываем последние 100 записей
        df = df.tail(100)

        self.logs_table.setColumnCount(4)
        self.logs_table.setHorizontalHeaderLabels(["Дата/Время", "Час", "Присутствие", "Действие"])

        self.logs_table.setRowCount(len(df))

        for i, row in df.iterrows():
            # Дата/Время
            dt_str = row["datetime"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(row["datetime"], "strftime") else str(
                row["datetime"])
            self.logs_table.setItem(i, 0, QTableWidgetItem(dt_str))

            # Час
            hour = row["datetime"].hour if hasattr(row["datetime"], "hour") else 0
            self.logs_table.setItem(i, 1, QTableWidgetItem(str(hour)))

            # Присутствие
            is_home = "🏠 Дома" if row.get("is_home", False) else "🚪 Нет"
            self.logs_table.setItem(i, 2, QTableWidgetItem(is_home))

            # Действие
            action = "🟢 ВКЛ" if row.get("is_light_on", False) else "🔴 ВЫКЛ"
            action_item = QTableWidgetItem(action)
            action_item.setForeground(QColor("#27ae60") if row.get("is_light_on", False) else QColor("#e74c3c"))
            self.logs_table.setItem(i, 3, action_item)

        self.logs_table.resizeColumnsToContents()

        # Статистика
        stats = self.data_processor.get_statistics()
        self.logs_stats_label.setText(f"Всего записей: {stats['total_records']} | "
                                      f"Включений: {stats['total_on']} | "
                                      f"Выключений: {stats['total_off']} | "
                                      f"% включений: {stats['on_percentage']}%")

    def _clear_logs(self):
        """Очищает все логи."""
        if self.data_processor is None:
            return

        reply = QMessageBox.question(self, "Подтверждение",
                                     "Вы уверены, что хотите очистить всю историю?",
                                     QMessageBox.Yes | QMessageBox.No)

        if reply == QMessageBox.Yes:
            self.data_processor.clear_logs()
            self._load_logs_table()
            self._update_statistics()
            QMessageBox.information(self, "Успех", "История очищена")

    def _train_model(self):
        """Обучает модель на истории."""
        if self.model_trainer is None:
            QMessageBox.warning(self, "Ошибка", "Модель не подключена")
            return

        if self.data_processor is None:
            QMessageBox.warning(self, "Ошибка", "DataProcessor не подключён")
            return

        # Загружаем историю
        history = self.data_processor.get_history_for_model()

        if len(history) < 10:
            QMessageBox.warning(self, "Предупреждение",
                                f"Недостаточно данных для обучения (нужно минимум 10, получено {len(history)})")
            return

        # Обучаем модель
        try:
            from core.model_trainer import FeatureExtractor
            extractor = FeatureExtractor()
            training_data = extractor.prepare_training_data(history)
            self.model_trainer.train(training_data)

            # Сохраняем модель
            self.model_trainer.save_model("data/model_state.pkl")

            # Обновляем отображение
            self._update_statistics()

            QMessageBox.information(self, "Успех",
                                    f"Модель обучена на {len(history)} записях\n"
                                    f"Точность: {self.model_trainer.get_accuracy():.2%}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка при обучении модели:\n{str(e)}")

    def _update_statistics(self):
        """Обновляет отображение статистики."""
        # Статистика модели
        if self.model_trainer and self.model_trainer.is_trained():
            self.model_status_label.setText("Статус: ✅ Обучена")
            self.model_status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
            self.model_accuracy_label.setText(f"Точность: {self.model_trainer.get_accuracy():.2%}")
            self.training_samples_label.setText(f"Образцов: {self.model_trainer.get_training_samples_count()}")
        else:
            self.model_status_label.setText("Статус: ❌ Не обучена")
            self.model_status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
            self.model_accuracy_label.setText("Точность: --")
            self.training_samples_label.setText("Образцов: --")

        # Статистика системы
        if self.data_processor:
            stats = self.data_processor.get_statistics()
            self.total_records_label.setText(f"Всего записей: {stats['total_records']}")
            self.total_on_label.setText(f"Включений: {stats['total_on']}")
            self.total_off_label.setText(f"Выключений: {stats['total_off']}")
            self.on_percentage_label.setText(f"Процент включений: {stats['on_percentage']}%")


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    from pathlib import Path
    from core.settings_manager import SettingsManager
    from core.data_processor import DataProcessor
    from core.model_trainer import LightPredictor
    from core.light_controller import LightControllerFactory

    app = QApplication(sys.argv)

    # Создаём компоненты
    settings_mgr = SettingsManager(Path("data/settings.json"))
    data_processor = DataProcessor(Path("data/logs.json"))
    model_trainer = LightPredictor()
    controller = LightControllerFactory.create("model_based", model=model_trainer)

    # Генерируем тестовые данные (опционально)
    if not data_processor.load_logs().empty:
        data_processor.generate_fake_logs(n_days=7)

    # Создаём и показываем окно
    window = SettingsWindow(
        parent=None,
        settings_manager=settings_mgr,
        data_processor=data_processor,
        model_trainer=model_trainer,
        controller=controller
    )
    window.show()

    sys.exit(app.exec_())