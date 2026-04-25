"""
Утилиты для построения графиков с помощью matplotlib.
Содержит переиспользуемые функции для визуализации данных умного дома.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict, Any
from datetime import datetime, timedelta


def setup_plot_style():
    """
    Настройка стиля для всех графиков.
    Вызывается один раз при запуске приложения.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 9
    plt.rcParams['figure.titlesize'] = 14
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = '#f8f9fa'


def draw_hourly_probability(
        df: pd.DataFrame,
        ax: Optional[plt.Axes] = None,
        title: str = "Вероятность включения света по часам",
        threshold: float = 0.5
) -> plt.Axes:
    """
    Построение графика вероятности включения по часам суток.

    Args:
        df: DataFrame с колонками 'hour', 'is_light_on'
        ax: Axes для рисования (создаётся новый, если None)
        title: Заголовок графика
        threshold: Пороговая линия

    Returns:
        Axes с нарисованным графиком
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    if df.empty or 'hour' not in df.columns or 'is_light_on' not in df.columns:
        ax.text(0.5, 0.5, "Нет данных для отображения",
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return ax

    hour_prob = df.groupby('hour')['is_light_on'].mean().fillna(0)
    hours = list(range(24))
    values = [hour_prob.get(h, 0) for h in hours]

    colors = ['#2ecc71' if v >= threshold else '#3498db' for v in values]
    bars = ax.bar(hours, values, color=colors, alpha=0.7, edgecolor='white')
    ax.axhline(y=threshold, color='#e74c3c', linestyle='--', linewidth=2, label=f'Порог ({threshold})')

    # Добавляем значения на столбцы
    for bar, val in zip(bars, values):
        height = bar.get_height()
        if height > 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                    f'{val:.1%}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Час суток')
    ax.set_ylabel('Вероятность включения')
    ax.set_title(title)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    return ax


def draw_weekday_histogram(
        df: pd.DataFrame,
        ax: Optional[plt.Axes] = None,
        title: str = "Активность света по дням недели",
        normalize: bool = False
) -> plt.Axes:
    """
    Построение гистограммы активности по дням недели.

    Args:
        df: DataFrame с колонками 'day_of_week', 'is_light_on'
        ax: Axes для рисования
        title: Заголовок графика
        normalize: Нормировать ли на количество записей в день

    Returns:
        Axes с нарисованным графиком
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    if df.empty or 'day_of_week' not in df.columns:
        ax.text(0.5, 0.5, "Нет данных для отображения",
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return ax

    days = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']

    if normalize:
        # Нормированное значение: доля времени с включённым светом
        by_day = df.groupby('day_of_week')['is_light_on'].mean().fillna(0)
        ylabel = 'Доля времени с включённым светом'
    else:
        # Абсолютное значение: количество часов с включённым светом
        by_day = df.groupby('day_of_week')['is_light_on'].sum().fillna(0)
        ylabel = 'Часы с включённым светом'

    values = [by_day.get(i, 0) for i in range(7)]

    colors = ['#e74c3c' if v == max(values) and not normalize else '#3498db' for v in values]
    bars = ax.bar(days, values, color=colors, alpha=0.7, edgecolor='white')

    # Добавляем значения
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + (max(values) * 0.02),
                f'{val:.1f}' if not normalize else f'{val:.1%}',
                ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('День недели')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')

    return ax


def draw_actual_vs_predicted(
        df: pd.DataFrame,
        predictions: Optional[np.ndarray] = None,
        ax: Optional[plt.Axes] = None,
        title: str = "Сравнение реального и предсказанного света",
        day_name: str = ""
) -> plt.Axes:
    """
    Построение графика сравнения реальных и предсказанных значений.

    Args:
        df: DataFrame с колонками 'hour', 'is_light_on'
        predictions: Массив предсказаний (если None, только реальные)
        ax: Axes для рисования
        title: Заголовок графика
        day_name: Название дня (для подзаголовка)

    Returns:
        Axes с нарисованным графиком
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))

    if df.empty:
        ax.text(0.5, 0.5, "Нет данных для отображения",
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return ax

    df_sorted = df.sort_values('hour')
    hours = df_sorted['hour'].astype(int)
    real = df_sorted['is_light_on'].astype(int)

    ax.plot(hours, real, label='Реальный свет', color='#2ecc71',
            marker='o', linewidth=2, markersize=6)

    if predictions is not None:
        # Группируем предсказания по часам (берём среднее)
        pred_df = pd.DataFrame({'hour': hours, 'pred': predictions})
        pred_by_hour = pred_df.groupby('hour')['pred'].mean()
        pred_hours = list(pred_by_hour.index)
        pred_values = pred_by_hour.values

        ax.plot(pred_hours, pred_values, label='Предсказанный свет',
                color='#e74c3c', linestyle='--', marker='x', linewidth=2, markersize=8)

    suffix = f" - {day_name}" if day_name else ""
    ax.set_title(title + suffix)
    ax.set_xlabel('Час суток')
    ax.set_ylabel('Состояние света (0=выкл, 1=вкл)')
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(-0.1, 1.1)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    return ax


def draw_heatmap(
        df: pd.DataFrame,
        ax: Optional[plt.Axes] = None,
        title: str = "Тепловая карта включений света"
) -> plt.Axes:
    """
    Построение тепловой карты (час vs день недели).

    Args:
        df: DataFrame с колонками 'hour', 'day_of_week', 'is_light_on'
        ax: Axes для рисования
        title: Заголовок графика

    Returns:
        Axes с нарисованной тепловой картой
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    if df.empty:
        ax.text(0.5, 0.5, "Нет данных для отображения",
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return ax

    # Создаём матрицу
    heatmap_data = np.zeros((24, 7))
    for hour in range(24):
        for day in range(7):
            mask = (df['hour'] == hour) & (df['day_of_week'] == day)
            if mask.any():
                heatmap_data[hour, day] = df[mask]['is_light_on'].mean()

    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', origin='lower')

    ax.set_xlabel('День недели')
    ax.set_ylabel('Час суток')
    ax.set_title(title)
    ax.set_xticks(range(7))
    ax.set_xticklabels(['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'])
    ax.set_yticks(range(0, 24, 2))

    # Добавляем цветовую шкалу
    plt.colorbar(im, ax=ax, label='Вероятность включения')

    return ax


def draw_confusion_matrix(
        cm: np.ndarray,
        ax: Optional[plt.Axes] = None,
        title: str = "Матрица ошибок"
) -> plt.Axes:
    """
    Построение матрицы ошибок.

    Args:
        cm: Матрица ошибок 2x2
        ax: Axes для рисования
        title: Заголовок графика

    Returns:
        Axes с нарисованной матрицей
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(title)

    tick_marks = np.arange(2)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(['Выкл', 'Вкл'])
    ax.set_yticklabels(['Выкл', 'Вкл'])
    ax.set_xlabel('Предсказанный')
    ax.set_ylabel('Реальный')

    # Добавляем значения в ячейки
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(im, ax=ax)

    return ax


def draw_period_comparison(
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        label1: str,
        label2: str,
        ax: Optional[plt.Axes] = None,
        title: str = "Сравнение периодов"
) -> plt.Axes:
    """
    Сравнение двух периодов на одном графике.

    Args:
        df1: DataFrame для первого периода
        df2: DataFrame для второго периода
        label1: Название первого периода
        label2: Название второго периода
        ax: Axes для рисования
        title: Заголовок графика

    Returns:
        Axes с нарисованным графиком
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))

    # Почасовые средние
    if not df1.empty and 'hour' in df1.columns:
        hour1 = df1.groupby('hour')['is_light_on'].mean().fillna(0)
        hours = list(range(24))
        values1 = [hour1.get(h, 0) for h in hours]
    else:
        values1 = [0] * 24

    if not df2.empty and 'hour' in df2.columns:
        hour2 = df2.groupby('hour')['is_light_on'].mean().fillna(0)
        values2 = [hour2.get(h, 0) for h in hours]
    else:
        values2 = [0] * 24

    ax.plot(hours, values1, label=label1, color='#3498db', marker='o', linewidth=2)
    ax.plot(hours, values2, label=label2, color='#e74c3c', marker='s', linewidth=2)

    ax.set_xlabel('Час суток')
    ax.set_ylabel('Вероятность включения')
    ax.set_title(title)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def draw_kpi_dashboard(
        total_records: int,
        total_on: int,
        total_off: int,
        accuracy: float,
        threshold: float
) -> plt.Figure:
    """
    Создание дашборда с ключевыми показателями.

    Args:
        total_records: Всего записей
        total_on: Количество включений
        total_off: Количество выключений
        accuracy: Точность модели
        threshold: Порог срабатывания

    Returns:
        Figure с дашбордом
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # 1. Соотношение вкл/выкл (круговая диаграмма)
    ax1 = axes[0, 0]
    labels = ['Включений', 'Выключений']
    sizes = [total_on, total_off]
    colors = ['#2ecc71', '#e74c3c']
    ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax1.set_title(f'Всего записей: {total_records}')

    # 2. Точность модели (линейный спидометр)
    ax2 = axes[0, 1]
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')

    # Простая полоса прогресса
    ax2.barh(0, accuracy, height=0.3, color='#3498db')
    ax2.barh(0, 1, height=0.3, color='#ecf0f1', alpha=0.5)
    ax2.text(accuracy / 2, 0, f'{accuracy:.1%}', ha='center', va='center', fontsize=14, fontweight='bold')
    ax2.set_title(f'Точность модели')

    # 3. Порог срабатывания
    ax3 = axes[1, 0]
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    ax3.barh(0, threshold, height=0.3, color='#e67e22')
    ax3.barh(0, 1, height=0.3, color='#ecf0f1', alpha=0.5)
    ax3.text(threshold / 2, 0, f'{threshold:.2f}', ha='center', va='center', fontsize=14, fontweight='bold')
    ax3.set_title(f'Порог срабатывания')

    # 4. Статус модели
    ax4 = axes[1, 1]
    ax4.axis('off')
    status = "✅ Обучена" if accuracy > 0 else "❌ Не обучена"
    color = '#2ecc71' if accuracy > 0 else '#e74c3c'
    ax4.text(0.5, 0.5, status, ha='center', va='center', fontsize=16, fontweight='bold', color=color)
    ax4.set_title('Статус модели')

    plt.tight_layout()
    return fig


def draw_actions_timeline(
        actions_df: pd.DataFrame,
        ax: Optional[plt.Axes] = None,
        title: str = "Распределение действий по времени"
) -> plt.Axes:
    """
    Построение временной шкалы действий пользователя.

    Args:
        actions_df: DataFrame с колонками 'hour', 'action_type'
        ax: Axes для рисования

    Returns:
        Axes с нарисованным графиком
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))

    if actions_df.empty:
        ax.text(0.5, 0.5, "Нет данных", ha='center', va='center', transform=ax.transAxes)
        return ax

    # Подсчёт действий по часам
    by_hour = actions_df.groupby('hour').size().fillna(0)
    hours = list(range(24))
    counts = [by_hour.get(h, 0) for h in hours]

    ax.bar(hours, counts, color='#9b59b6', alpha=0.7, edgecolor='white')
    ax.set_xlabel('Час суток')
    ax.set_ylabel('Количество действий')
    ax.set_title(title)
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3, axis='y')

    return ax


# ========== ИНИЦИАЛИЗАЦИЯ СТИЛЯ ПРИ ЗАГРУЗКЕ ==========
setup_plot_style()