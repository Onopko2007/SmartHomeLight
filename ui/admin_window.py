"""
Окно администратора (Инженер) для управления системой.
"""

from pathlib import Path
import datetime
import json

import pandas as pd
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QCheckBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QMessageBox,
    QGridLayout,
    QTabWidget,
    QGroupBox,
    QFormLayout,
    QSpinBox,
    QProgressBar,
    QFileDialog
)

from core.data_processor import DataProcessor
from core.model_trainer import LightPredictor
from core.settings_manager import SettingsManager


class AdminWindow(QMainWindow):
    def __init__(self, project_root: Path, username: str = "Инженер", parent=None):
        super().__init__(parent)

        self.username = username
        self.project_root = project_root

        self.setWindowTitle(f"Умный дом: Инженер - {username}")
        self.resize(1100, 750)
        self.setMinimumSize(900, 600)

        self._setup_styles()
        self._setup_paths()
        self._setup_components()
        self._setup_ui()
        self._load_settings()
        self._load_logs_to_table()
        self._update_statistics()

        self._log_action("Вход в систему (Инженер)")

    def _setup_styles(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #f5f7fa; }
            QLabel { color: #2c3e50; }
            QPushButton {
                background-color: #3498db;
                color: white;
                border-radius: 5px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #2980b9; }
            QPushButton:disabled { background-color: #bdc3c7; }
            QTableWidget {
                gridline-color: #bdc3c7;
                background-color: white;
            }
            QTableWidget::item:selected {
                background-color: #3498db;
                color: white;
            }
            QTabWidget::pane {
                border: 1px solid #bdc3c7;
                border-radius: 5px;
                background-color: white;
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
            QGroupBox {
                font-weight: bold;
                border: 1px solid #bdc3c7;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 10px;
            }
        """)

    def _setup_paths(self):
        data_dir = self.project_root / "data"
        data_dir.mkdir(exist_ok=True)

        self.logs_path = data_dir / "logs.json"
        self.model_path = data_dir / "model_state.pkl"
        self.settings_path = data_dir / "settings.json"
        self.admin_logs_path = data_dir / "admin_logs.json"
        self.users_path = data_dir / "users.json"

    def _setup_components(self):
        self.data_processor = DataProcessor(self.logs_path)
        self.model_trainer = LightPredictor()
        self.settings_manager = SettingsManager(self.settings_path)

        if self.model_path.exists():
            try:
                self.model_trainer.load_model(str(self.model_path))
                print(f"Модель загружена из {self.model_path}")
            except Exception as e:
                print(f"Ошибка загрузки модели: {e}")

        settings = self.settings_manager.load_settings()
        self.threshold = float(settings.get("threshold", 0.5))
        self.auto_mode = bool(settings.get("auto_mode", True))
        self._load_users()

    def _load_users(self):
        if self.users_path.exists():
            try:
                with open(self.users_path, "r", encoding="utf-8") as f:
                    self.users = json.load(f)
                return
            except:
                pass

        self.users = {
            "user": {"password": "1111", "name": "Жилец"},
            "admin": {"password": "2222", "name": "Инженер"},
            "analyst": {"password": "3333", "name": "Аналитик"}
        }
        self._save_users()

    def _save_users(self):
        with open(self.users_path, "w", encoding="utf-8") as f:
            json.dump(self.users, f, ensure_ascii=False, indent=2)

    def _log_action(self, action: str):
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "username": self.username,
            "action": action
        }

        logs = []
        if self.admin_logs_path.exists():
            try:
                with open(self.admin_logs_path, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            except:
                pass

        logs.append(log_entry)
        if len(logs) > 500:
            logs = logs[-500:]

        with open(self.admin_logs_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

    def _setup_ui(self):
        central = QWidget()
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Верхняя панель
        top_layout = QHBoxLayout()
        title_label = QLabel("⚙️ Панель управления инженера")
        title_label.setFont(QFont("Arial", 16, QFont.Bold))
        top_layout.addWidget(title_label)
        top_layout.addStretch()
        self.status_indicator = QLabel("🟢 Система активна")
        self.status_indicator.setStyleSheet("color: #27ae60; font-weight: bold;")
        top_layout.addWidget(self.status_indicator)
        self.btn_logout = QPushButton("🚪 Выйти")
        self.btn_logout.clicked.connect(self.close)
        top_layout.addWidget(self.btn_logout)
        main_layout.addLayout(top_layout)

        # Вкладки
        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self._create_settings_tab(), "⚙️ Основные настройки")
        self.tab_widget.addTab(self._create_data_tab(), "📊 Данные и обучение")
        self.tab_widget.addTab(self._create_stats_tab(), "📈 Статистика")
        self.tab_widget.addTab(self._create_users_tab(), "👥 Пользователи")
        self.tab_widget.addTab(self._create_logs_tab(), "📜 Системные логи")
        main_layout.addWidget(self.tab_widget)

        central.setLayout(main_layout)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Готов")

    def _create_settings_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(20)

        # Порог срабатывания
        threshold_group = QGroupBox("Порог срабатывания модели")
        threshold_layout = QVBoxLayout(threshold_group)
        desc_label = QLabel("Определяет, насколько уверенной должна быть модель, чтобы включить свет")
        desc_label.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        threshold_layout.addWidget(desc_label)

        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(0)
        self.threshold_slider.setMaximum(100)
        self.threshold_slider.setValue(int(self.threshold * 100))
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        threshold_layout.addWidget(self.threshold_slider)

        self.threshold_label = QLabel(f"Текущий порог: {self.threshold:.2f}")
        self.threshold_label.setFont(QFont("Arial", 12, QFont.Bold))
        threshold_layout.addWidget(self.threshold_label)
        layout.addWidget(threshold_group)

        # Режим работы
        mode_group = QGroupBox("Режим работы")
        mode_layout = QVBoxLayout(mode_group)
        self.auto_checkbox = QCheckBox("Автоматический режим включения света")
        self.auto_checkbox.setChecked(self.auto_mode)
        self.auto_checkbox.stateChanged.connect(self._on_auto_mode_changed)
        mode_layout.addWidget(self.auto_checkbox)
        layout.addWidget(mode_group)

        # Интервал обновления
        refresh_group = QGroupBox("Интервал обновления")
        refresh_layout = QFormLayout(refresh_group)
        self.refresh_spin = QSpinBox()
        self.refresh_spin.setRange(1, 60)
        self.refresh_spin.setSuffix(" сек")
        self.refresh_spin.setValue(5)
        refresh_layout.addRow("Интервал обновления данных:", self.refresh_spin)
        layout.addWidget(refresh_group)

        layout.addStretch()
        return tab

    def _create_data_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Кнопки
        btn_layout = QHBoxLayout()
        self.btn_refresh = QPushButton("🔄 Обновить историю")
        self.btn_refresh.clicked.connect(self._load_logs_to_table)
        btn_layout.addWidget(self.btn_refresh)

        self.btn_export = QPushButton("💾 Экспорт данных (CSV)")
        self.btn_export.clicked.connect(self._export_data)
        btn_layout.addWidget(self.btn_export)

        self.btn_import = QPushButton("📂 Импорт данных (CSV)")
        self.btn_import.clicked.connect(self._import_data)
        btn_layout.addWidget(self.btn_import)

        self.btn_clear = QPushButton("🗑 Очистить историю")
        self.btn_clear.clicked.connect(self._on_clear_clicked)
        self.btn_clear.setStyleSheet("background-color: #e74c3c;")
        btn_layout.addWidget(self.btn_clear)
        layout.addLayout(btn_layout)

        # Обучение модели
        train_group = QGroupBox("Обучение модели")
        train_layout = QVBoxLayout(train_group)
        train_info_layout = QHBoxLayout()
        self.model_status_label = QLabel("Статус модели: ❌ Не обучена")
        self.model_accuracy_label = QLabel("Точность: --")
        train_info_layout.addWidget(self.model_status_label)
        train_info_layout.addWidget(self.model_accuracy_label)
        train_layout.addLayout(train_info_layout)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        train_layout.addWidget(self.progress_bar)

        self.btn_retrain = QPushButton("🔄 Переобучить модель")
        self.btn_retrain.clicked.connect(self._on_retrain_clicked)
        train_layout.addWidget(self.btn_retrain)
        layout.addWidget(train_group)

        # Таблица логов
        layout.addWidget(QLabel("История включений/выключений:"))
        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        layout.addWidget(self.table)

        return tab

    def _create_stats_tab(self) -> QWidget:
        """Создание вкладки со статистикой (без расчёта по часам)."""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Группа: Общая статистика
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

        # Статистика по дням недели (оставляем)
        weekly_group = QGroupBox("📅 Статистика по дням недели")
        weekly_layout = QVBoxLayout(weekly_group)

        self.weekly_text = QLabel("Загрузка...")
        self.weekly_text.setWordWrap(True)
        self.weekly_text.setFont(QFont("Courier", 10))
        weekly_layout.addWidget(self.weekly_text)

        layout.addWidget(weekly_group)

        # Информация о модели
        model_group = QGroupBox("🤖 Информация о модели")
        model_layout = QVBoxLayout(model_group)

        self.model_info_label = QLabel("Статус: --")
        model_layout.addWidget(self.model_info_label)

        layout.addWidget(model_group)

        layout.addStretch()
        return tab

    def _create_users_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.users_table = QTableWidget()
        self.users_table.setColumnCount(3)
        self.users_table.setHorizontalHeaderLabels(["Роль", "Имя", "Пароль"])
        self.users_table.setEditTriggers(QTableWidget.DoubleClicked)
        layout.addWidget(self.users_table)

        btn_layout = QHBoxLayout()
        self.btn_add_user = QPushButton("➕ Добавить пользователя")
        self.btn_add_user.clicked.connect(self._add_user)
        btn_layout.addWidget(self.btn_add_user)

        self.btn_save_users = QPushButton("💾 Сохранить изменения")
        self.btn_save_users.clicked.connect(self._save_users_table)
        btn_layout.addWidget(self.btn_save_users)
        layout.addLayout(btn_layout)

        self._load_users_table()
        return tab

    def _create_logs_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        btn_layout = QHBoxLayout()
        self.btn_refresh_logs = QPushButton("🔄 Обновить логи")
        self.btn_refresh_logs.clicked.connect(self._load_admin_logs)
        btn_layout.addWidget(self.btn_refresh_logs)

        self.btn_clear_logs = QPushButton("🗑 Очистить логи")
        self.btn_clear_logs.clicked.connect(self._clear_admin_logs)
        self.btn_clear_logs.setStyleSheet("background-color: #e74c3c;")
        btn_layout.addWidget(self.btn_clear_logs)
        layout.addLayout(btn_layout)

        self.logs_table = QTableWidget()
        self.logs_table.setColumnCount(3)
        self.logs_table.setHorizontalHeaderLabels(["Дата/Время", "Пользователь", "Действие"])
        self.logs_table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.logs_table)

        self._load_admin_logs()
        return tab

    # ========== ОБРАБОТЧИКИ ==========

    def _on_threshold_changed(self, value: int):
        self.threshold = value / 100.0
        self.threshold_label.setText(f"Текущий порог: {self.threshold:.2f}")
        self._save_settings()
        self._log_action(f"Изменён порог срабатывания: {self.threshold:.2f}")
        self.statusBar().showMessage(f"Порог обновлён: {self.threshold:.2f}", 3000)

    def _on_auto_mode_changed(self, state: int):
        self.auto_mode = state == Qt.Checked
        self._save_settings()
        mode_text = "включён" if self.auto_mode else "выключен"
        self._log_action(f"Автоматический режим: {mode_text}")
        self.statusBar().showMessage(f"Авто-режим {mode_text}", 3000)

    def _save_settings(self):
        settings = {"threshold": self.threshold, "auto_mode": self.auto_mode}
        self.settings_manager.save_settings(settings)

    def _load_logs_to_table(self):
        df = self.data_processor.load_logs()
        if df.empty:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.statusBar().showMessage("История пуста", 3000)
            return

        cols = ["datetime", "hour", "is_home", "is_light_on"]
        available_cols = [c for c in cols if c in df.columns]
        df_display = df[available_cols].tail(500)

        self.table.setColumnCount(len(df_display.columns))
        self.table.setRowCount(len(df_display))
        self.table.setHorizontalHeaderLabels(df_display.columns.tolist())

        for i, row in df_display.iterrows():
            for j, col in enumerate(df_display.columns):
                val = row[col]
                if col == "is_light_on":
                    val = "🟢 ВКЛ" if val else "🔴 ВЫКЛ"
                elif col == "is_home":
                    val = "🏠 Дома" if val else "🚪 Нет"
                elif col == "datetime" and hasattr(val, "strftime"):
                    val = val.strftime("%Y-%m-%d %H:%M:%S")

                item = QTableWidgetItem(str(val))
                if col == "is_light_on" and row[col]:
                    item.setBackground(QColor("#d5f5e3"))
                elif col == "is_light_on" and not row[col]:
                    item.setBackground(QColor("#fadbd8"))
                self.table.setItem(i, j, item)

        self.table.resizeColumnsToContents()
        self.statusBar().showMessage(f"Загружено записей: {len(df)}", 3000)

    def _update_statistics(self):
        """Обновление статистики (без расчёта по часам)."""
        df = self.data_processor.load_logs()

        if df.empty:
            self.total_records_label.setText("Всего записей: 0")
            self.total_on_label.setText("Включений: 0")
            self.total_off_label.setText("Выключений: 0")
            self.on_percentage_label.setText("Процент включений: 0%")
            self.weekly_text.setText("Нет данных")
            self.model_info_label.setText("Статус: ❌ Нет данных")
            return

        total = len(df)
        total_on = df["is_light_on"].sum() if "is_light_on" in df.columns else 0

        self.total_records_label.setText(f"Всего записей: {total}")
        self.total_on_label.setText(f"Включений: {total_on}")
        self.total_off_label.setText(f"Выключений: {total - total_on}")
        self.on_percentage_label.setText(f"Процент включений: {total_on / total * 100:.1f}%")

        # Только статистика по дням недели (почасовую удалили)
        if "day_of_week" in df.columns and "is_light_on" in df.columns:
            days = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
            daily = df.groupby("day_of_week")["is_light_on"].mean().fillna(0)
            lines = []
            for i, day in enumerate(days):
                prob = daily.get(i, 0)
                bar = "█" * int(prob * 50)
                lines.append(f"{day}: {prob:.0%}  {bar}")
            self.weekly_text.setText("\n".join(lines))

        # Информация о модели
        if self.model_trainer.is_trained():
            acc = self.model_trainer.get_accuracy()
            self.model_status_label.setText("Статус модели: ✅ Обучена")
            self.model_accuracy_label.setText(f"Точность: {acc:.2%}")
            self.model_info_label.setText(f"✅ Модель обучена\n📊 Точность: {acc:.2%}")
        else:
            self.model_status_label.setText("Статус модели: ❌ Не обучена")
            self.model_accuracy_label.setText("Точность: --")
            self.model_info_label.setText("❌ Модель не обучена\nНажмите 'Переобучить модель' в вкладке 'Данные и обучение'")

    def _export_data(self):
        df = self.data_processor.load_logs()
        if df.empty:
            QMessageBox.warning(self, "Ошибка", "Нет данных для экспорта")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "Сохранить данные", "", "CSV files (*.csv)")
        if file_path:
            df.to_csv(file_path, index=False, encoding="utf-8")
            self._log_action(f"Экспорт данных в {file_path}")
            QMessageBox.information(self, "Успех", f"Данные сохранены в {file_path}")

    def _import_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Импорт данных", "", "CSV files (*.csv)")
        if file_path:
            try:
                df_new = pd.read_csv(file_path, encoding="utf-8")
                df_old = self.data_processor.load_logs()
                df_combined = pd.concat([df_old, df_new], ignore_index=True)
                self.data_processor.save_logs(df_combined)
                self._load_logs_to_table()
                self._update_statistics()
                self._log_action(f"Импорт данных из {file_path}")
                QMessageBox.information(self, "Успех", f"Импортировано {len(df_new)} записей")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Ошибка импорта: {str(e)}")

    def _on_clear_clicked(self):
        reply = QMessageBox.question(self, "Подтверждение",
            "Вы уверены, что хотите удалить всю историю?\nЭто действие нельзя отменить.",
            QMessageBox.Yes | QMessageBox.No)

        if reply == QMessageBox.Yes:
            empty_df = pd.DataFrame(columns=["datetime", "day_of_week", "hour", "is_weekend", "is_home", "is_light_on"])
            self.data_processor.save_logs(empty_df)
            if self.model_path.exists():
                self.model_path.unlink()
            self._load_logs_to_table()
            self._update_statistics()
            self._log_action("Очистка всей истории данных")
            self.statusBar().showMessage("История очищена", 5000)

    def _on_retrain_clicked(self):
        df = self.data_processor.load_logs()
        if df.empty or "is_light_on" not in df.columns:
            QMessageBox.warning(self, "Ошибка", "Нет данных для обучения")
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.btn_retrain.setEnabled(False)

        try:
            from core.model_trainer import FeatureExtractor
            history = self.data_processor.get_history_for_model()
            extractor = FeatureExtractor()
            training_data = extractor.prepare_training_data(history)
            self.model_trainer.train(training_data)
            self.model_trainer.save_model(str(self.model_path))

            acc = self.model_trainer.get_accuracy()
            self._log_action(f"Переобучение модели. Точность: {acc:.2%}")
            self._update_statistics()
            QMessageBox.information(self, "Обучение завершено", f"Модель переобучена\nТочность: {acc:.2%}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка обучения", str(e))
        finally:
            self.progress_bar.setVisible(False)
            self.btn_retrain.setEnabled(True)

    def _load_users_table(self):
        self.users_table.setRowCount(len(self.users))
        for i, (role, data) in enumerate(self.users.items()):
            role_name = {"user": "👤 Жилец", "admin": "⚙️ Инженер", "analyst": "📊 Аналитик"}.get(role, role)
            self.users_table.setItem(i, 0, QTableWidgetItem(role_name))
            self.users_table.setItem(i, 1, QTableWidgetItem(data.get("name", "")))
            self.users_table.setItem(i, 2, QTableWidgetItem(data.get("password", "")))
        self.users_table.resizeColumnsToContents()

    def _add_user(self):
        row = self.users_table.rowCount()
        self.users_table.insertRow(row)
        self.users_table.setItem(row, 0, QTableWidgetItem("Новая роль"))
        self.users_table.setItem(row, 1, QTableWidgetItem("Имя"))
        self.users_table.setItem(row, 2, QTableWidgetItem("пароль"))

    def _save_users_table(self):
        new_users = {}
        for i in range(self.users_table.rowCount()):
            role_item = self.users_table.item(i, 0)
            name_item = self.users_table.item(i, 1)
            pass_item = self.users_table.item(i, 2)

            if role_item and name_item and pass_item:
                role = role_item.text()
                if role == "👤 Жилец":
                    role_key = "user"
                elif role == "⚙️ Инженер":
                    role_key = "admin"
                elif role == "📊 Аналитик":
                    role_key = "analyst"
                else:
                    role_key = role.lower()

                new_users[role_key] = {"name": name_item.text(), "password": pass_item.text()}

        self.users = new_users
        self._save_users()
        self._log_action("Обновление списка пользователей")
        QMessageBox.information(self, "Успех", "Пользователи сохранены")

    def _load_admin_logs(self):
        if not self.admin_logs_path.exists():
            self.logs_table.setRowCount(0)
            return

        try:
            with open(self.admin_logs_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except:
            logs = []

        self.logs_table.setRowCount(min(len(logs), 100))
        for i, log in enumerate(reversed(logs[-100:])):
            self.logs_table.setItem(i, 0, QTableWidgetItem(log.get("timestamp", "")[:19]))
            self.logs_table.setItem(i, 1, QTableWidgetItem(log.get("username", "")))
            self.logs_table.setItem(i, 2, QTableWidgetItem(log.get("action", "")))
        self.logs_table.resizeColumnsToContents()

    def _clear_admin_logs(self):
        reply = QMessageBox.question(self, "Подтверждение", "Очистить все системные логи?",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            with open(self.admin_logs_path, "w", encoding="utf-8") as f:
                json.dump([], f)
            self._load_admin_logs()
            QMessageBox.information(self, "Успех", "Логи очищены")

    def _load_settings(self):
        settings = self.settings_manager.load_settings()
        self.threshold = float(settings.get("threshold", 0.5))
        self.auto_mode = bool(settings.get("auto_mode", True))
        self.threshold_slider.setValue(int(self.threshold * 100))
        self.auto_checkbox.setChecked(self.auto_mode)
        if hasattr(self, 'refresh_spin'):
            self.refresh_spin.setValue(settings.get("refresh_interval", 5))


if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    project_root = Path(__file__).parent.parent
    window = AdminWindow(project_root, username="Инженер")
    window.show()
    sys.exit(app.exec_())