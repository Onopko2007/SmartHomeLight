"""
Окно для показа прогноза и визуализации графиков.
Отображает:
- текущий прогноз модели (включить/выключить свет)
- вероятность предсказания
- график вероятности по часам
- график частоты включений по дням недели
"""

from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QGridLayout,
    QWidget,
    QTabWidget
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import numpy as np
from typing import Optional, Dict, Any


class PredictWindow(QDialog):
    """
    Окно для показа прогноза освещения и графиков.

    Args:
        parent: родительский виджет
        controller: контроллер света (AbstractLightController)
        data_processor: процессор данных (для статистики)
        model: модель предсказания (LightPredictor)
    """

    def __init__(self, parent=None, controller=None, data_processor=None, model=None):
        super().__init__(parent)

        self.controller = controller
        self.data_processor = data_processor
        self.model = model

        self.setWindowTitle("Прогноз освещения")
        self.resize(800, 700)
        self.setMinimumSize(700, 600)

        self._setup_ui()
        self._update_predictions()

    def _setup_ui(self):
        """Настройка интерфейса."""
        main_layout = QVBoxLayout()

        # ========== Верхняя панель с прогнозом ==========
        self.prediction_frame = QFrame()
        self.prediction_frame.setStyleSheet("""
            QFrame {
                background-color: #2c3e50;
                border-radius: 10px;
                margin: 5px;
            }
        """)
        pred_layout = QVBoxLayout(self.prediction_frame)

        # Заголовок
        title_label = QLabel("ТЕКУЩИЙ ПРОГНОЗ")
        title_label.setStyleSheet("color: white; font-size: 16px; font-weight: bold;")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pred_layout.addWidget(title_label)

        # Результат прогноза
        self.prediction_label = QLabel("Загрузка...")
        self.prediction_label.setStyleSheet("color: white; font-size: 48px; font-weight: bold;")
        self.prediction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pred_layout.addWidget(self.prediction_label)

        # Вероятность
        self.probability_label = QLabel("уверенность: --")
        self.probability_label.setStyleSheet("color: #bdc3c7; font-size: 14px;")
        self.probability_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pred_layout.addWidget(self.probability_label)

        # Кнопка обновления
        self.refresh_btn = QPushButton("🔄 Обновить прогноз")
        self.refresh_btn.clicked.connect(self._update_predictions)
        self.refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                font-size: 14px;
                padding: 8px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        pred_layout.addWidget(self.refresh_btn)

        main_layout.addWidget(self.prediction_frame)

        # ========== Вкладки для графиков ==========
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

        # Вкладка 1: Прогноз по часам
        self.hour_tab = QWidget()
        self._setup_hour_tab()
        self.tab_widget.addTab(self.hour_tab, "📊 Прогноз по часам")

        # Вкладка 2: Статистика по дням
        self.day_tab = QWidget()
        self._setup_day_tab()
        self.tab_widget.addTab(self.day_tab, "📈 Статистика по дням")

        # Вкладка 3: История включений
        self.history_tab = QWidget()
        self._setup_history_tab()
        self.tab_widget.addTab(self.history_tab, "📜 История включений")

        main_layout.addWidget(self.tab_widget)

        # ========== Кнопка закрытия ==========
        close_layout = QHBoxLayout()
        self.btn_close = QPushButton("✖ Закрыть")
        self.btn_close.clicked.connect(self.close)
        self.btn_close.setStyleSheet("""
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
        close_layout.addStretch()
        close_layout.addWidget(self.btn_close)
        close_layout.addStretch()
        main_layout.addLayout(close_layout)

        self.setLayout(main_layout)

    def _setup_hour_tab(self):
        """Настройка вкладки с прогнозом по часам."""
        layout = QVBoxLayout(self.hour_tab)

        # Описание
        desc_label = QLabel("Вероятность включения света в зависимости от часа суток (при присутствии человека)")
        desc_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        layout.addWidget(desc_label)

        # Место для графика
        self.hour_figure = plt.Figure(figsize=(8, 4), dpi=100)
        self.hour_canvas = FigureCanvas(self.hour_figure)
        layout.addWidget(self.hour_canvas)

    def _setup_day_tab(self):
        """Настройка вкладки со статистикой по дням недели."""
        layout = QVBoxLayout(self.day_tab)

        desc_label = QLabel("Частота включений света в зависимости от дня недели")
        desc_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        layout.addWidget(desc_label)

        # Место для графика
        self.day_figure = plt.Figure(figsize=(8, 4), dpi=100)
        self.day_canvas = FigureCanvas(self.day_figure)
        layout.addWidget(self.day_canvas)

    def _setup_history_tab(self):
        """Настройка вкладки с историей включений."""
        layout = QVBoxLayout(self.history_tab)

        desc_label = QLabel("Последние записи истории включений/выключений")
        desc_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        layout.addWidget(desc_label)

        # Место для графика
        self.history_figure = plt.Figure(figsize=(8, 5), dpi=100)
        self.history_canvas = FigureCanvas(self.history_figure)
        layout.addWidget(self.history_canvas)

    def _update_predictions(self):
        """Обновляет прогноз на основе текущих данных."""
        if self.controller is None:
            self.prediction_label.setText("⚠️ Контроллер не подключён")
            return

        # Получаем текущие признаки
        import datetime
        now = datetime.datetime.now()

        features = {
            "hour": now.hour,
            "is_home": True,  # здесь должна быть реальная логика присутствия
            "day_of_week": now.weekday(),
            "person_present": True
        }

        # Получаем предсказание
        try:
            prediction = self.controller.predict_light_state(features)
            confidence = self.controller.get_confidence(features)
        except Exception as e:
            self.prediction_label.setText(f"❌ Ошибка: {str(e)}")
            return

        # Обновляем текстовые поля
        if prediction:
            self.prediction_label.setText("🟢 ВКЛЮЧИТЬ СВЕТ")
            self.prediction_label.setStyleSheet("color: #2ecc71; font-size: 48px; font-weight: bold;")
        else:
            self.prediction_label.setText("🔴 ВЫКЛЮЧИТЬ СВЕТ")
            self.prediction_label.setStyleSheet("color: #e74c3c; font-size: 48px; font-weight: bold;")

        self.probability_label.setText(f"уверенность: {confidence:.1%}")

        # Обновляем графики
        self._update_hour_chart()
        self._update_day_chart()
        self._update_history_chart()

    def _update_hour_chart(self):
        """Обновляет график вероятности по часам."""
        self.hour_figure.clear()
        ax = self.hour_figure.add_subplot(111)

        hours = list(range(24))
        probabilities = []

        for hour in hours:
            features = {
                "hour": hour,
                "is_home": True,
                "day_of_week": 0,  # понедельник
                "person_present": True
            }

            if self.controller:
                try:
                    prob = self.controller.get_confidence(features)
                except:
                    prob = 0.5
            else:
                prob = 0.5

            probabilities.append(prob)

        # Цвета столбцов: зелёные если >0.5, красные если <0.5
        colors = ['#2ecc71' if p > 0.5 else '#e74c3c' for p in probabilities]

        ax.bar(hours, probabilities, color=colors, alpha=0.7, edgecolor='white')
        ax.axhline(y=0.5, color='#3498db', linestyle='--', label='Порог (0.5)')

        ax.set_xlabel('Час суток')
        ax.set_ylabel('Вероятность включения')
        ax.set_title('Вероятность включения света по часам (при присутствии человека)')
        ax.set_xticks(range(0, 24, 2))
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)

        self.hour_canvas.draw()

    def _update_day_chart(self):
        """Обновляет график частоты включений по дням недели."""
        self.day_figure.clear()
        ax = self.day_figure.add_subplot(111)

        days = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']

        # Получаем статистику из DataProcessor
        if self.data_processor:
            stats = self.data_processor.get_statistics()
            probabilities = stats.get("avg_on_by_day", [0] * 7)
        else:
            # Демо-данные
            probabilities = [0.3, 0.3, 0.3, 0.3, 0.35, 0.7, 0.8]

        colors = ['#2ecc71' if p > 0.5 else '#3498db' for p in probabilities]

        ax.bar(days, probabilities, color=colors, alpha=0.7, edgecolor='white')
        ax.axhline(y=0.5, color='#e74c3c', linestyle='--', label='Среднее (0.5)')

        ax.set_xlabel('День недели')
        ax.set_ylabel('Частота включений')
        ax.set_title('Частота включения света по дням недели')
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)

        self.day_canvas.draw()

    def _update_history_chart(self):
        """Обновляет график последних включений."""
        self.history_figure.clear()
        ax = self.history_figure.add_subplot(111)

        # Получаем историю из DataProcessor
        if self.data_processor:
            df = self.data_processor.load_logs()
            if not df.empty and len(df) > 0:
                # Берём последние 48 записей (2 дня)
                recent = df.tail(48).copy()
                recent['datetime'] = pd.to_datetime(recent['datetime'])
                recent['hour'] = recent['datetime'].dt.hour

                # Группируем по часам
                hourly = recent.groupby('hour')['is_light_on'].mean().fillna(0)

                hours = list(hourly.index)
                values = hourly.values
            else:
                hours = list(range(24))
                values = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7, 0.8, 0.3, 0.2, 0.2, 0.2,
                          0.2, 0.2, 0.2, 0.2, 0.2, 0.7, 0.8, 0.9, 0.8, 0.7, 0.3, 0.1]
        else:
            # Демо-данные
            hours = list(range(24))
            values = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7, 0.8, 0.3, 0.2, 0.2, 0.2,
                      0.2, 0.2, 0.2, 0.2, 0.2, 0.7, 0.8, 0.9, 0.8, 0.7, 0.3, 0.1]

        ax.plot(hours, values, marker='o', color='#3498db', linewidth=2, markersize=8)
        ax.fill_between(hours, values, alpha=0.3, color='#3498db')
        ax.axhline(y=0.5, color='#e74c3c', linestyle='--', label='Порог (0.5)')

        ax.set_xlabel('Час суток')
        ax.set_ylabel('Частота включений (история)')
        ax.set_title('Реальная частота включений света за последние дни')
        ax.set_xticks(range(0, 24, 2))
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)

        self.history_canvas.draw()


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    from core.light_controller import LightControllerFactory
    from core.model_trainer import LightPredictor, FeatureExtractor
    from core.data_processor import DataProcessor
    from pathlib import Path
    import datetime

    app = QApplication(sys.argv)

    # Создаём модель и контроллер
    model = LightPredictor()

    # Генерируем тестовые данные для модели
    test_history = []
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

    # Создаём контроллер
    controller = LightControllerFactory.create("model_based", model=model)

    # Создаём DataProcessor
    data_processor = DataProcessor(Path("data/logs.json"))

    # Создаём и показываем окно прогноза
    window = PredictWindow(
        parent=None,
        controller=controller,
        data_processor=data_processor,
        model=model
    )
    window.show()

    sys.exit(app.exec_())