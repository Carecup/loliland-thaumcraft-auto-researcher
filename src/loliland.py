"""Standalone Loliland mode. Run from the project root with src on PYTHONPATH."""
import ctypes
import logging
import sys
import time
from pathlib import Path
from threading import Thread

import keyboard
import mouse
from PIL import ImageGrab
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QGridLayout, QCheckBox

from configs.constants import LOG_FILE_PATH
from logic.Loliland import (Icons, PAPER, SAFE, StopBatch, crop, findAspect,
                            item, loadRecipes, locate, noteCount, queue, runBatch, solution)

ROOT = Path(__file__).resolve().parents[1]


class Table:
    def __init__(self, stopped, fast=True):
        self.fast = fast
        self.stopped = stopped
        self.icons = Icons(ROOT, loadRecipes(ROOT))
        self.x, self.y, self.scale = locate(ImageGrab.grab())
        self.window = None

    def point(self, point):
        x, y = point
        return self.x + round(x*self.scale), self.y + round(y*self.scale)

    def check(self):
        if self.stopped[0]:
            raise StopBatch('Остановлено.')
        if self.window and ctypes.windll.user32.GetForegroundWindow() != self.window:
            raise StopBatch('Игра потеряла фокус.')

    def frame(self):
        self.check()
        frame = ImageGrab.grab((self.x, self.y, *self.point((1352, 985)))).convert('RGB')
        if frame.size != (1352, 985):
            frame = frame.resize((1352, 985))
        for y in (1, 644):
            if sum(1 for r,g,b in (frame.getpixel((x, y)) for x in range(40, 1330, 100))
                   if r > 195 and b > 190 and g < 180) < 11:
                raise StopBatch('Окно стола закрыто или сдвинуто.')
        return frame

    def click(self, point):
        self.check()
        mouse.move(*self.point(point))
        time.sleep(.10)
        self.check()
        mouse.click()
        time.sleep(.15)

    def focus(self):
        self.frame()
        self.click(SAFE)
        self.window = ctypes.windll.user32.GetForegroundWindow()
        self.frame()

    def waitFor(self, condition, error, firstDelay=.16, retries=0):
        for attempt in range(9):
            time.sleep(.16 if attempt else firstDelay)
            if condition(self.frame()):
                return
        # Re-read the screen only. A second drag could spend another aspect.
        for _ in range(retries):
            self.check()
            time.sleep(1)
            if condition(self.frame()):
                return
        raise StopBatch(error)

    def transfer(self, source, dest):
        expected = 'solved' if source == PAPER else 'note'

        def matches(frame, a, b):
            return item(frame, a) == expected and item(frame, b) == 'empty'
        if not matches(self.frame(), source, dest):
            raise StopBatch('Проверь свиток и свободную ячейку. Перенос отменён.')
        self.click(source)
        self.click(dest)
        mouse.move(*self.point(SAFE))
        self.waitFor(lambda f: matches(f, dest, source), 'Не удалось подтвердить перенос свитка.')
        time.sleep(.35)

    def place(self, name, dest, pitch):
        frame = self.frame()
        source = findAspect(frame, self.icons, name)
        # The two extreme scroll positions cover both pages without typing into Minecraft.
        for direction in (-1, 1):
            if source is not None:
                break
            self.check()
            mouse.move(*self.point((390, 370)))
            time.sleep(.10)
            self.check()
            for _ in range(5):
                self.check()
                mouse.wheel(direction)
                time.sleep(.055)
            time.sleep(.15)
            mouse.move(*self.point(SAFE))
            time.sleep(.4)
            source = findAspect(self.frame(), self.icons, name)
        if source is None:
            raise StopBatch(f'Не найден {name}. Очисти поиск и проверь список аспектов.')
        self.check()
        before = self.frame()
        if item(before, PAPER) != 'note':
            raise StopBatch('Состояние свитка изменилось. Проверь стол.')
        tileSize = pitch * .56
        beforeTile = crop(before, dest, tileSize)
        if not self.icons.isFreeCell(beforeTile):
            raise StopBatch('В точке назначения нет свободной клетки. Перетаскивание отменено.')
        mouse.move(*self.point(source))
        time.sleep(.035 if self.fast else .12)
        self.check()
        mouse.press()
        try:
            time.sleep(.045 if self.fast else .1)
            self.check()
            mouse.move(*self.point(dest), duration=0 if self.fast else .18)
            time.sleep(.045 if self.fast else .10)
        finally:
            mouse.release()
        mouse.move(*self.point(SAFE))
        self.waitFor(lambda f: item(f, PAPER) == 'solved' or
                     self.icons.confirmsPlacement(beforeTile, crop(f, dest, tileSize), name, f, dest),
                     f'Не удалось распознать {name} в ячейке. Проверь, появился ли аспект на поле.',
                     firstDelay=.065 if self.fast else .16, retries=2)

    def verify(self):
        self.waitFor(lambda f: item(f, PAPER) == 'solved',
                     'Нет значка готового свитка. Записка оставлена в столе.')


class Panel(QWidget):
    message = pyqtSignal(str)
    finished = pyqtSignal(str)

    def __init__(self):
        super().__init__(flags=Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
        self.setWindowTitle('Loliland · Стол исследований')
        self.setFixedWidth(395)
        self.move(24, 48)
        self.setStyleSheet('QWidget {background:#252833;color:#f4f3ff;font:14px "Segoe UI"}'
                           'QPushButton {background:#49455f;padding:7px;border-radius:4px}'
                           'QPushButton:hover {background:#70549d} QPushButton:disabled {color:#9292a2}')
        layout = QVBoxLayout(self)
        self.status = QLabel('Открой стол и очисти поиск. Свитки из трёх рядов и стола считаются вместе.')
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(62)
        layout.addWidget(self.status)
        self.checkButton = QPushButton('Проверить без кликов в игре')
        self.checkButton.clicked.connect(lambda: self.start(0))
        layout.addWidget(self.checkButton)
        self.fast = QCheckBox('Быстрый перенос аспектов')
        self.fast.setChecked(True)
        layout.addWidget(self.fast)
        self.auto = QPushButton('Автоматический режим')
        layout.addWidget(self.auto)
        self.numbers = QWidget()
        grid = QGridLayout(self.numbers)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        for i in range(27):
            button = QPushButton(str(i + 1))
            button.setMinimumWidth(0)
            button.setFixedWidth(37)
            button.clicked.connect(lambda _, n=i+1: self.start(n))
            grid.addWidget(button, i//9, i%9)
        self.allNotes = QPushButton('Все свитки')
        self.allNotes.clicked.connect(lambda: self.start(None))
        grid.addWidget(self.allNotes, 3, 0, 1, 9)
        layout.addWidget(self.numbers)
        self.numbers.hide()
        self.auto.clicked.connect(lambda: self.numbers.setVisible(not self.numbers.isVisible()))
        self.stop = QPushButton('Остановить · F8')
        self.stop.clicked.connect(self.cancel)
        self.stop.setEnabled(False)
        layout.addWidget(self.stop)
        self.message.connect(self.status.setText)
        self.finished.connect(self.done)
        self.stopped = [False]
        self.running = False
        keyboard.add_hotkey('f8', self.cancel)

    def cancel(self):
        self.stopped[0] = True

    def closeEvent(self, event):
        self.cancel()
        if self.running:
            event.ignore()
        else:
            event.accept()

    def start(self, count):
        if self.running:
            return
        self.running = True
        self.stopped = [False]
        self.status.setText('Ищу стол…')
        self.numbers.hide()
        self.fast.setEnabled(False)
        self.auto.setEnabled(False)
        self.checkButton.setEnabled(False)
        self.stop.setEnabled(True)
        self.adjustSize()
        Thread(target=self.work, args=(count, self.fast.isChecked()), daemon=True).start()

    def work(self, count, fast=True):
        try:
            time.sleep(.35)
            table = Table(self.stopped, fast)
            if count != 0:
                table.focus()
                count = runBatch(table, count, self.message.emit)
                result = f'Готово. Обработано свитков: {count}.'
            else:
                frame = table.frame()
                jobs = queue(frame, 1)
                total = noteCount(frame)
                if jobs[0][1]:
                    _, known, moves = solution(frame, table.icons, self.stopped)
                    result = f'Свитков: {total}. Поле: {", ".join(known.values())}. Ходов: {len(moves)}.'
                else:
                    result = f'Свитков: {total}. Для проверки поля вставь один свиток.'
        except StopBatch as exc:
            result = str(exc)
        except Exception as exc:
            logging.exception('Loliland')
            result = f'Ошибка: {exc}'
        self.finished.emit(result)

    def done(self, result):
        self.status.setText(result)
        self.running = False
        self.fast.setEnabled(True)
        self.auto.setEnabled(True)
        self.checkButton.setEnabled(True)
        self.stop.setEnabled(False)


if __name__ == '__main__':
    Path(LOG_FILE_PATH).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG_FILE_PATH, level=logging.WARNING, encoding='utf8')
    ctypes.windll.user32.SetProcessDPIAware()
    app = QApplication(sys.argv)
    panel = Panel()
    panel.show()
    sys.exit(app.exec_())
