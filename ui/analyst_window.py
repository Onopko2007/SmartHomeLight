"""
Окно аналитика для просмотра статистики и графиков.
"""

from pathlib import Path
import datetime
import json

import pandas as pd
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QTabWidget,
    QGroupBox,
    QGridLayout,
    QMessageBox,
    QFileDialog
)

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from sklearn.metrics import confusion_matrix

from core.data_processor import DataProcessor
from core.model_trainer import LightPredictor
from core.model_trainer import FeatureExtractor


class MplCanvas(FigureCanvas):
    """Canvas для отображения графиков matplotlib."""

    def __init__(self, parent=None, width=6, height=4, dpi=100):
        self.fig = plt.Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)


class AnalystWindow(QMainWindow):
    """Интерфейс Аналитика: графики, метрики, аналитика данных."""

    def __init__(self, project_root: Path, username: str = "Аналитик", parent=None):
        super().__init__(parent)

        self.username = username
        self.project_root = project_root

        self.setWindowTitle(f"Умный дом: Аналитик - {username}")
        self.resize(1100, 750)
        self.setMinimumSize(900, 600)

        self._setup_paths()
        self._setup_components()
        self._setup_ui()
        self._update_all()

        self.statusBar().showMessage("Готов")

    def _setup_paths(self):
        data_dir = self.project_root / "data"
        data_dir.mkdir(exist_ok=True)

        self.logs_path = data_dir / "logs.json"
        self.model_path = data_dir / "model_state.pkl"

    def _setup_components(self):
        self.data_processor = DataProcessor(self.logs_path)
        self.model_trainer = LightPredictor()
        self.feature_extractor = FeatureExtractor()

        if self.model_path.exists():
            try:
                self.model_trainer.load_model(str(self.model_path))
            except:
                pass

        self.current_df = pd.DataFrame()

    def _setup_ui(self):
        central = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Верхняя панель
        top_layout = QHBoxLayout()
        title_label = QLabel("📊 Аналитика системы умного дома")
        title_label.setFont(QFont("Arial", 16, QFont.Bold))
        top_layout.addWidget(title_label)
        top_layout.addStretch()
        self.btn_refresh = QPushButton("🔄 Обновить")
        self.btn_refresh.clicked.connect(self._update_all)
        top_layout.addWidget(self.btn_refresh)
        layout.addLayout(top_layout)

        # Вкладки
        self.tab_widget = QTabWidget()

        # Вкладка 1: Матрица ошибок
        self.confusion_tab = QWidget()
        self._setup_confusion_tab()
        self.tab_widget.addTab(self.confusion_tab, "📊 Матрица ошибок")

        # Вкладка 2: Тепловая карта
        self.heatmap_tab = QWidget()
        self._setup_heatmap_tab()
        self.tab_widget.addTab(self.heatmap_tab, "🔥 Тепловая карта")

        # Вкладка 3: Сравнение реального и предсказанного
        self.comparison_tab = QWidget()
        self._setup_comparison_tab()
        self.tab_widget.addTab(self.comparison_tab, "📈 Сравнение (реал/предск)")

        # Вкладка 4: Статистика
        self.stats_tab = QWidget()
        self._setup_stats_tab()
        self.tab_widget.addTab(self.stats_tab, "📋 Статистика")

        layout.addWidget(self.tab_widget)

        central.setLayout(layout)
        self.setCentralWidget(central)

    def _setup_confusion_tab(self):
        """Вкладка с матрицей ошибок."""
        layout = QVBoxLayout(self.confusion_tab)
        self.confusion_canvas = MplCanvas(self, width=6, height=5, dpi=100)
        layout.addWidget(self.confusion_canvas)
        layout.addStretch()

    def _setup_heatmap_tab(self):
        """Вкладка с тепловой картой."""
        layout = QVBoxLayout(self.heatmap_tab)
        self.heatmap_canvas = MplCanvas(self, width=8, height=6, dpi=100)
        layout.addWidget(self.heatmap_canvas)
        layout.addStretch()

    def _setup_comparison_tab(self):
        """Вкладка со сравнением реального и предсказанного."""
        layout = QVBoxLayout(self.comparison_tab)

        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel("День недели:"))
        self.day_combo = QComboBox()
        self.day_combo.addItems(["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])
        self.day_combo.currentIndexChanged.connect(self._update_comparison_chart)
        control_layout.addWidget(self.day_combo)
        control_layout.addStretch()
        layout.addLayout(control_layout)

        self.comparison_canvas = MplCanvas(self, width=10, height=5, dpi=100)
        layout.addWidget(self.comparison_canvas)
        layout.addStretch()

    def _setup_stats_tab(self):
        """Вкладка со статистикой."""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Общая статистика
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

        # Информация о модели
        model_group = QGroupBox("Информация о модели")
        model_layout = QGridLayout(model_group)

        self.model_status_label = QLabel("Статус: --")
        model_layout.addWidget(self.model_status_label, 0, 0)

        self.model_accuracy_label = QLabel("Точность: --")
        model_layout.addWidget(self.model_accuracy_label, 0, 1)

        self.samples_label = QLabel("Образцов: --")
        model_layout.addWidget(self.samples_label, 1, 0)

        layout.addWidget(model_group)

        layout.addStretch()

        self.stats_tab = tab
        return tab

    def _update_all(self):
        """Обновляет все данные и отображения."""
        self.current_df = self.data_processor.load_logs()

        if self.current_df.empty:
            self.statusBar().showMessage("Нет данных для отображения", 3000)
            self._update_stats_display()
            return

        # Добавляем колонки hour и day_of_week если их нет
        if "datetime" in self.current_df.columns:
            if "hour" not in self.current_df.columns:
                self.current_df["hour"] = pd.to_datetime(self.current_df["datetime"]).dt.hour
            if "day_of_week" not in self.current_df.columns:
                self.current_df["day_of_week"] = pd.to_datetime(self.current_df["datetime"]).dt.weekday

        self._update_stats_display()
        self._update_confusion_matrix()
        self._update_heatmap()
        self._update_comparison_chart()
        self._update_model_status()

        self.statusBar().showMessage(f"Загружено {len(self.current_df)} записей", 3000)
    def _update_stats_display(self):
        """Обновляет отображение статистики."""
        df = self.current_df
        if df.empty:
            self.total_records_label.setText("Всего записей: 0")
            self.total_on_label.setText("Включений: 0")
            self.total_off_label.setText("Выключений: 0")
            self.on_percentage_label.setText("Процент включений: 0%")
            return

        total = len(df)
        total_on = df["is_light_on"].sum() if "is_light_on" in df.columns else 0

        self.total_records_label.setText(f"Всего записей: {total}")
        self.total_on_label.setText(f"Включений: {int(total_on)}")
        self.total_off_label.setText(f"Выключений: {total - int(total_on)}")
        self.on_percentage_label.setText(f"Процент включений: {total_on / total * 100:.1f}%")

    def _update_model_status(self):
        """Обновляет статус модели."""
        if self.model_trainer.is_trained():
            self.model_status_label.setText("Статус: ✅ Обучена")
            self.model_accuracy_label.setText(f"Точность: {self.model_trainer.get_accuracy():.2%}")
            self.samples_label.setText(f"Образцов: {self.model_trainer.get_training_samples_count()}")
        else:
            self.model_status_label.setText("Статус: ❌ Не обучена")
            self.model_accuracy_label.setText("Точность: --")
            self.samples_label.setText("Образцов: --")

    def _update_confusion_matrix(self):
        """Обновляет матрицу ошибок."""
        df = self.current_df
        if df.empty or len(df) < 10:
            self.confusion_canvas.ax.clear()
            self.confusion_canvas.ax.text(0.5, 0.5, "Недостаточно данных\n(нужно минимум 10 записей)",
                                          ha='center', va='center', transform=self.confusion_canvas.ax.transAxes)
            self.confusion_canvas.draw()
            return

        try:
            # Проверяем и добавляем колонки hour и day_of_week
            temp_df = df.copy()
            if "hour" not in temp_df.columns and "datetime" in temp_df.columns:
                temp_df["hour"] = pd.to_datetime(temp_df["datetime"]).dt.hour
            if "day_of_week" not in temp_df.columns and "datetime" in temp_df.columns:
                temp_df["day_of_week"] = pd.to_datetime(temp_df["datetime"]).dt.weekday

            # Если всё равно нет колонок, выходим
            if "hour" not in temp_df.columns or "day_of_week" not in temp_df.columns:
                self.confusion_canvas.ax.clear()
                self.confusion_canvas.ax.text(0.5, 0.5, "Нет данных о часах и днях недели",
                                              ha='center', va='center', transform=self.confusion_canvas.ax.transAxes)
                self.confusion_canvas.draw()
                return

            # Формируем данные для обучения
            y_true = []
            y_pred = []

            for _, row in temp_df.iterrows():
                # Реальное значение
                real = 1 if row["is_light_on"] else 0
                y_true.append(real)

                # Предсказание модели
                features = {
                    "hour": int(row["hour"]),
                    "day_of_week": int(row["day_of_week"]),
                    "person_present": bool(row.get("is_home", True))
                }

                # Используем модель для предсказания
                if self.model_trainer.is_trained():
                    pred = self.model_trainer.predict(features)
                else:
                    # Если модель не обучена, используем эвристику
                    hour = features["hour"]
                    person = features["person_present"]
                    if person and (hour >= 18 or hour <= 7):
                        pred = True
                    else:
                        pred = False
                y_pred.append(1 if pred else 0)

            if not y_true:
                self.confusion_canvas.ax.clear()
                self.confusion_canvas.ax.text(0.5, 0.5, "Нет данных для построения матрицы",
                                              ha='center', va='center', transform=self.confusion_canvas.ax.transAxes)
                self.confusion_canvas.draw()
                return

            # Строим матрицу ошибок
            cm = confusion_matrix(y_true, y_pred)

            self.confusion_canvas.ax.clear()
            im = self.confusion_canvas.ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            self.confusion_canvas.ax.set_title('Матрица ошибок')
            tick_marks = np.arange(2)
            self.confusion_canvas.ax.set_xticks(tick_marks)
            self.confusion_canvas.ax.set_yticks(tick_marks)
            self.confusion_canvas.ax.set_xticklabels(['Выкл', 'Вкл'])
            self.confusion_canvas.ax.set_yticklabels(['Выкл', 'Вкл'])
            self.confusion_canvas.ax.set_xlabel('Предсказанный')
            self.confusion_canvas.ax.set_ylabel('Реальный')

            # Добавляем значения в ячейки
            for i in range(2):
                for j in range(2):
                    self.confusion_canvas.ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                                                  color="white" if cm[i, j] > cm.max() / 2 else "black")

            # Добавляем цветовую шкалу
            self.confusion_canvas.fig.colorbar(im, ax=self.confusion_canvas.ax)

            self.confusion_canvas.draw()
            print(f"Матрица ошибок построена: {cm}")

        except Exception as e:
            self.confusion_canvas.ax.clear()
            self.confusion_canvas.ax.text(0.5, 0.5, f"Ошибка при построении матрицы:\n{str(e)}",
                                          ha='center', va='center', transform=self.confusion_canvas.ax.transAxes)
            self.confusion_canvas.draw()
            print(f"Ошибка в матрице ошибок: {e}")
            import traceback
            traceback.print_exc()
    def _update_heatmap(self):
        """Обновляет тепловую карту (час vs день недели)."""
        df = self.current_df
        if df.empty:
            self.heatmap_canvas.ax.clear()
            self.heatmap_canvas.ax.text(0.5, 0.5, "Нет данных",
                                        ha='center', va='center', transform=self.heatmap_canvas.ax.transAxes)
            self.heatmap_canvas.draw()
            return

        # Проверяем наличие нужных колонок
        if "hour" not in df.columns:
            # Если нет колонки hour, пробуем создать её из datetime
            if "datetime" in df.columns:
                df["hour"] = pd.to_datetime(df["datetime"]).dt.hour
            else:
                self.heatmap_canvas.ax.clear()
                self.heatmap_canvas.ax.text(0.5, 0.5, "Нет данных о часах",
                                            ha='center', va='center', transform=self.heatmap_canvas.ax.transAxes)
                self.heatmap_canvas.draw()
                return

        if "day_of_week" not in df.columns:
            if "datetime" in df.columns:
                df["day_of_week"] = pd.to_datetime(df["datetime"]).dt.weekday
            else:
                self.heatmap_canvas.ax.clear()
                self.heatmap_canvas.ax.text(0.5, 0.5, "Нет данных о днях недели",
                                            ha='center', va='center', transform=self.heatmap_canvas.ax.transAxes)
                self.heatmap_canvas.draw()
                return

        try:
            heatmap_data = np.zeros((24, 7))
            for hour in range(24):
                for day in range(7):
                    mask = (df["hour"] == hour) & (df["day_of_week"] == day)
                    if mask.any():
                        heatmap_data[hour, day] = df[mask]["is_light_on"].mean()

            self.heatmap_canvas.ax.clear()
            im = self.heatmap_canvas.ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', origin='lower')
            self.heatmap_canvas.ax.set_xlabel('День недели')
            self.heatmap_canvas.ax.set_ylabel('Час суток')
            self.heatmap_canvas.ax.set_title('Тепловая карта включений света (час vs день недели)')
            self.heatmap_canvas.ax.set_xticks(range(7))
            self.heatmap_canvas.ax.set_xticklabels(['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'])
            self.heatmap_canvas.ax.set_yticks(range(0, 24, 2))
            self.heatmap_canvas.fig.colorbar(im, ax=self.heatmap_canvas.ax, label='Вероятность включения')
            self.heatmap_canvas.draw()
        except Exception as e:
            self.heatmap_canvas.ax.clear()
            self.heatmap_canvas.ax.text(0.5, 0.5, f"Ошибка тепловой карты: {str(e)}",
                                        ha='center', va='center', transform=self.heatmap_canvas.ax.transAxes)
            self.heatmap_canvas.draw()
            print(f"Ошибка в тепловой карте: {e}")

    def _update_comparison_chart(self):
        """Обновляет график сравнения реального и предсказанного."""
        df = self.current_df
        if df.empty:
            self.comparison_canvas.ax.clear()
            self.comparison_canvas.ax.text(0.5, 0.5, "Нет данных",
                                           ha='center', va='center', transform=self.comparison_canvas.ax.transAxes)
            self.comparison_canvas.draw()
            return

        # Проверяем наличие колонки hour
        if "hour" not in df.columns:
            if "datetime" in df.columns:
                df["hour"] = pd.to_datetime(df["datetime"]).dt.hour
            else:
                self.comparison_canvas.ax.clear()
                self.comparison_canvas.ax.text(0.5, 0.5, "Нет данных о часах",
                                               ha='center', va='center', transform=self.comparison_canvas.ax.transAxes)
                self.comparison_canvas.draw()
                return

        day_index = self.day_combo.currentIndex()
        df_day = df[df["day_of_week"] == day_index].copy()

        if df_day.empty:
            self.comparison_canvas.ax.clear()
            self.comparison_canvas.ax.text(0.5, 0.5, f"Нет данных для {self.day_combo.currentText()}",
                                           ha='center', va='center', transform=self.comparison_canvas.ax.transAxes)
            self.comparison_canvas.ax.set_title(f"Сравнение - {self.day_combo.currentText()}")
            self.comparison_canvas.draw()
            return

        df_day = df_day.sort_values("hour")
        hours = df_day["hour"].astype(int)
        real_on = df_day["is_light_on"].astype(int)

        # Получаем предсказания
        try:
            predictions = []
            for _, row in df_day.iterrows():
                features = {
                    "hour": int(row["hour"]),
                    "day_of_week": int(row["day_of_week"]),
                    "person_present": bool(row.get("is_home", True))
                }
                pred = self.model_trainer.predict(features)
                predictions.append(1 if pred else 0)
            pred_on = np.array(predictions)
        except Exception as e:
            print(f"Ошибка предсказания: {e}")
            pred_on = None

        self.comparison_canvas.ax.clear()
        self.comparison_canvas.ax.plot(hours, real_on, label="Реальный свет", color="#2ecc71", marker="o", linewidth=2)
        if pred_on is not None:
            self.comparison_canvas.ax.plot(hours, pred_on, label="Предсказанный", color="#e74c3c",
                                           linestyle="--", marker="x", linewidth=2)

        self.comparison_canvas.ax.set_xticks(range(0, 24, 2))
        self.comparison_canvas.ax.set_xlim(-0.5, 23.5)
        self.comparison_canvas.ax.set_ylim(-0.05, 1.05)
        self.comparison_canvas.ax.set_xlabel("Час суток")
        self.comparison_canvas.ax.set_ylabel("Состояние света (0=выкл, 1=вкл)")
        self.comparison_canvas.ax.set_title(f"Сравнение реального и предсказанного - {self.day_combo.currentText()}")
        self.comparison_canvas.ax.legend(loc="upper right")
        self.comparison_canvas.ax.grid(True, alpha=0.3)

        self.comparison_canvas.draw()

if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    project_root = Path(__file__).parent.parent
    window = AnalystWindow(project_root, username="Аналитик")
    window.show()
    sys.exit(app.exec_())