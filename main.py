"""
Главный модуль приложения "Умный дом".
"""

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Qt5Agg")

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt

from ui.role_dialog import RoleDialog
from ui.main_window import MainWindow
from ui.admin_window import AdminWindow
from ui.analyst_window import AnalystWindow


def main():
    """Точка входа в приложение."""
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    project_root = Path(__file__).resolve().parent

    # Диалог выбора роли
    role_dialog = RoleDialog()
    result = role_dialog.exec_()

    if result != role_dialog.Accepted:
        sys.exit(0)

    role = role_dialog.selected_role

    # Создание окна в зависимости от роли (имя пользователя больше не запрашивается)
    if role == "user":
        window = MainWindow(username="Жилец")
    elif role == "admin":
        window = AdminWindow(project_root, username="Инженер")
    elif role == "analyst":
        window = AnalystWindow(project_root, username="Аналитик")
    else:
        sys.exit(0)

    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()