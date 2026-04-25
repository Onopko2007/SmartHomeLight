"""
Окно выбора роли и входа в систему.
"""

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QMessageBox,
    QSpacerItem,
    QSizePolicy,
    QCheckBox
)
from typing import Optional


class RoleDialog(QDialog):
    """Окно выбора роли и входа в систему."""

    role_selected = pyqtSignal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Умный дом: вход в систему")
        self.resize(850, 600)
        self.setMinimumSize(750, 550)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint)

        self.selected_role = None
        self._passwords = {
            "user": "1111",
            "admin": "2222",
            "analyst": "3333"
        }
        self._setup_ui()

    def _setup_ui(self):
        """Настройка интерфейса."""
        self.setStyleSheet("""
            QDialog {
                background-color: #f0f4f8;
            }
            QLabel {
                color: #2c3e50;
            }
            QLineEdit {
                padding: 12px 16px;
                border-radius: 8px;
                border: 1px solid #bdc3c7;
                background: white;
                font-size: 14px;
                min-height: 30px;
            }
            QLineEdit:focus {
                border: 2px solid #3498db;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                font-size: 14px;
                min-height: 40px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
            }
            QCheckBox {
                color: #2c3e50;
                font-size: 13px;
                spacing: 10px;
            }
        """)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(50, 40, 50, 40)
        main_layout.setSpacing(25)

        # ========== Заголовок ==========
        title = QLabel("🏠 Умный дом")
        title_font = QFont()
        title_font.setPointSize(36)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #2c3e50; margin-bottom: 10px;")
        main_layout.addWidget(title)

        subtitle = QLabel("Система прогнозирования освещения")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #7f8c8d; font-size: 16px; margin-bottom: 20px;")
        main_layout.addWidget(subtitle)

        main_layout.addSpacerItem(QSpacerItem(20, 15, QSizePolicy.Minimum, QSizePolicy.Minimum))

        # ========== Карточки ролей ==========
        roles_label = QLabel("Выберите роль:")
        roles_label.setFont(QFont("Arial", 16, QFont.Bold))
        roles_label.setStyleSheet("color: #2c3e50; margin-bottom: 10px;")
        main_layout.addWidget(roles_label)

        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(25)

        self.btn_user = self._create_role_card("👤", "Жилец", "Просмотр прогноза\nРучное управление светом", "user")
        self.btn_admin = self._create_role_card("⚙️", "Инженер", "Настройка системы\nОбучение модели", "admin")
        self.btn_analyst = self._create_role_card("📊", "Аналитик", "Просмотр графиков\nАнализ данных", "analyst")

        cards_layout.addWidget(self.btn_user)
        cards_layout.addWidget(self.btn_admin)
        cards_layout.addWidget(self.btn_analyst)

        main_layout.addLayout(cards_layout)

        main_layout.addSpacerItem(QSpacerItem(20, 25, QSizePolicy.Minimum, QSizePolicy.Minimum))

        # ========== Поле для пароля ==========
        password_label = QLabel("Пароль:")
        password_label.setStyleSheet("color: #2c3e50; font-weight: bold; font-size: 14px; margin-top: 10px;")
        main_layout.addWidget(password_label)

        self.password_edit = QLineEdit()
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setPlaceholderText("Введите пароль для выбранной роли")
        self.password_edit.setMinimumHeight(45)
        self.password_edit.textChanged.connect(self._update_ok_button_state)
        main_layout.addWidget(self.password_edit)

        # Чекбокс показа пароля
        self.show_password_check = QCheckBox("Показать пароль")
        self.show_password_check.toggled.connect(self._toggle_password_visibility)
        main_layout.addWidget(self.show_password_check)

        main_layout.addSpacerItem(QSpacerItem(20, 20, QSizePolicy.Minimum, QSizePolicy.Minimum))

        # ========== Кнопки ==========
        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)

        self.btn_ok = QPushButton("✅ Войти")
        self.btn_ok.setMinimumHeight(50)
        self.btn_ok.setMinimumWidth(150)
        self.btn_ok.setEnabled(False)
        self.btn_ok.clicked.connect(self._on_ok)
        self.btn_ok.setStyleSheet("background-color: #27ae60; font-size: 16px;")

        self.btn_cancel = QPushButton("❌ Отмена")
        self.btn_cancel.setMinimumHeight(50)
        self.btn_cancel.setMinimumWidth(120)
        self.btn_cancel.setStyleSheet("background-color: #95a5a6; font-size: 16px;")
        self.btn_cancel.clicked.connect(self.reject)

        button_layout.addStretch()
        button_layout.addWidget(self.btn_ok)
        button_layout.addWidget(self.btn_cancel)
        button_layout.addStretch()

        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)

        self._update_ok_button_state()

    def _create_role_card(self, icon: str, title: str, description: str, role: str) -> QPushButton:
        """Создаёт карточку-кнопку для выбора роли."""
        btn = QPushButton()
        btn.setMinimumSize(220, 170)
        btn.setMaximumSize(260, 190)
        btn.setCheckable(True)
        btn.clicked.connect(lambda: self._select_role(role))
        btn.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(btn)
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(12)

        # Иконка
        icon_label = QLabel(icon)
        icon_label.setFont(QFont("Segoe UI Emoji", 40))
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setStyleSheet("color: #2c3e50;")
        layout.addWidget(icon_label)

        # Название (чёрный цвет всегда)
        title_label = QLabel(title)
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50;")
        layout.addWidget(title_label)

        # Описание
        desc_label = QLabel(description)
        desc_label.setFont(QFont("Arial", 11))
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet("color: #7f8c8d;")
        layout.addWidget(desc_label)

        btn.setStyleSheet("""
            QPushButton {
                background-color: white;
                border-radius: 15px;
                border: 2px solid #bdc3c7;
            }
            QPushButton:hover {
                background-color: #e8f4f8;
                border-color: #3498db;
            }
            QPushButton:checked {
                background-color: #3498db;
                border: 3px solid #2c3e50;
            }
        """)

        return btn

    def _select_role(self, role: str):
        """Обработчик выбора роли."""
        self.selected_role = role

        mapping = {
            "user": self.btn_user,
            "admin": self.btn_admin,
            "analyst": self.btn_analyst,
        }

        for r, btn in mapping.items():
            btn.setChecked(r == role)

        self._update_ok_button_state()
        self.password_edit.setFocus()

    def _toggle_password_visibility(self, checked: bool):
        """Переключает видимость пароля."""
        if checked:
            self.password_edit.setEchoMode(QLineEdit.Normal)
        else:
            self.password_edit.setEchoMode(QLineEdit.Password)

    def _update_ok_button_state(self):
        """Обновляет состояние кнопки Войти."""
        has_role = self.selected_role is not None
        has_password = bool(self.password_edit.text().strip())
        self.btn_ok.setEnabled(has_role and has_password)

    def _on_ok(self):
        """Обработчик нажатия кнопки Войти."""
        if not self.selected_role:
            QMessageBox.warning(self, "Ошибка", "Сначала выберите роль.")
            return

        pwd = self.password_edit.text().strip()
        expected_pwd = self._passwords.get(self.selected_role)

        if expected_pwd is None or pwd != expected_pwd:
            QMessageBox.warning(self, "Ошибка", "Неверный пароль.")
            return

        self.role_selected.emit(self.selected_role, "Пользователь")
        self.accept()

    def get_selected_role(self) -> Optional[str]:
        """Возвращает выбранную роль."""
        return self.selected_role


if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    dialog = RoleDialog()
    if dialog.exec_() == QDialog.Accepted:
        print(f"Роль: {dialog.selected_role}")
    sys.exit(app.exec_())