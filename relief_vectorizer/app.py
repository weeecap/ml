import sys
import logging
import cv2
import numpy as np
from pathlib import Path
from skimage.morphology import skeletonize

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QTextEdit, QGroupBox,
    QFormLayout, QMessageBox, QProgressBar, QSplitter,
    QSpinBox, QDoubleSpinBox, QScrollArea
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QPixmap, QImage, QFont

from config import LabelsConfig, BergstrichesConfig, GapsConfig, VectorizerConfig, logger
from garbage_collector import remove_labels, remove_bergstriches
from fill_gaps import fill_gaps
from utils import _read_tfw, cleanup_junctions
from vectorizer import save_to_shp



class QtLogHandler(logging.Handler):
    def __init__(self, signal):
        super().__init__()
        self.signal = signal

    def emit(self, record):
        msg = self.format(record)
        self.signal.emit(msg)

class VectorizerWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    preview_signal = pyqtSignal(str, object)
    finished_signal = pyqtSignal(bool)
    error_signal = pyqtSignal(str)

    def __init__(self, img_path: str, tfw_path: str, out_path: str,
                 labels_cfg: LabelsConfig = None,
                 berg_cfg: BergstrichesConfig = None,
                 gaps_cfg: GapsConfig = None,
                 vec_cfg: VectorizerConfig = None):
        super().__init__()
        self.img_path = img_path
        self.tfw_path = tfw_path
        self.out_path = out_path
        self.labels_cfg = labels_cfg or LabelsConfig()
        self.berg_cfg = berg_cfg or BergstrichesConfig()
        self.gaps_cfg = gaps_cfg or GapsConfig()
        self.vec_cfg = vec_cfg or VectorizerConfig()

    def _cv2_to_qimage(self, arr: np.ndarray) -> QImage:
        h, w = arr.shape[:2]
        if arr.ndim == 2:
            return QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).rgbSwapped()
        return QImage()

    def run(self):
        try:
            root = logging.getLogger()
            root.addHandler(QtLogHandler(self.log_signal))
            root.setLevel(logging.INFO)

            self.progress_signal.emit(5)
            self.log_signal.emit(f"Загрузка: {self.img_path}")

            image = cv2.imread(self.img_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Не удалось прочитать: {self.img_path}")

            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            binary = binary == 0
            self.preview_signal.emit("Бинарный", (binary * 255).astype(np.uint8))
            self.log_signal.emit(f"• Пикселей фона: {np.sum(binary)}")
            self.progress_signal.emit(15)

            self.log_signal.emit("Удаление текстовых меток...")
            cleaned = remove_labels(binary, config=self.labels_cfg)
            self.log_signal.emit(f"• После remove_labels: {np.sum(cleaned)} px")
            self.progress_signal.emit(30)

            self.log_signal.emit("Скелетизация...")
            skelet = skeletonize(cleaned).astype(np.uint8)
            self.preview_signal.emit("Скелет", skelet * 255)
            self.log_signal.emit(f"• После skeletonize: {np.sum(skelet)} px")
            self.progress_signal.emit(45)

            self.log_signal.emit("Удаление бергштрихов...")
            no_berg = remove_bergstriches(
                skeleton=skelet,
                config=self.berg_cfg,
            )
            self.log_signal.emit(f"• После remove_bergstriches: {np.sum(no_berg)} px")
            self.progress_signal.emit(60)

            self.log_signal.emit("Заполнение разрывов...")
            filled = fill_gaps(
                skelet=no_berg if isinstance(no_berg, np.ndarray) else skelet,
                config=self.gaps_cfg
            )
            self.preview_signal.emit("После fill_gaps", (filled * 255).astype(np.uint8))
            self.progress_signal.emit(75)

            self.log_signal.emit("Очистка стыков (cleanup_junctions)...")
            pruned = cleanup_junctions(filled if isinstance(filled, np.ndarray) else no_berg)
            self.preview_signal.emit("Финальный результат", (pruned * 255).astype(np.uint8))
            self.progress_signal.emit(85)

            self.log_signal.emit("Экспорт в Shapefile...")
            gdf = save_to_shp(
                skeleton=pruned if isinstance(pruned, np.ndarray) else filled,
                tfw_path=self.tfw_path,
                output_shp=self.out_path,
                crs=self.vec_cfg.crs
            )
            self.progress_signal.emit(100)
            self.log_signal.emit(f"✅ Готово! {len(gdf)} линий → {self.out_path}")

            self.finished_signal.emit(True)

        except Exception as e:
            self.error_signal.emit(str(e))
            self.log_signal.emit(f"❌ Ошибка: {type(e).__name__}: {e}")
            self.finished_signal.emit(False)

class VectorizerUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🗺️ Векторизатор рельефа")
        self.resize(1150, 700)
        self.worker: VectorizerWorker = None
        self._init_ui()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_panel = QVBoxLayout()
        left_panel.addWidget(self._create_files_group())
        left_panel.addWidget(self._create_info_group())
        left_panel.addStretch()
        left_panel.addWidget(self._create_controls())

        right_panel = QVBoxLayout()

        self.log_console = QTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setStyleSheet("""
            QTextEdit { background: #0d1117; color: #58a6ff;
                       font-family: 'Consolas', 'Monaco', monospace;
                       font-size: 11px; border: 1px solid #30363d; border-radius: 4px; }
        """)
        right_panel.addWidget(QLabel("📋 Журнал операций:"))
        right_panel.addWidget(self.log_console)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar { border: 1px solid #444; border-radius: 4px; text-align: center; }
            QProgressBar::chunk { background: #2ea043; }
        """)
        right_panel.addWidget(self.progress_bar)

        splitter = QSplitter(Qt.Horizontal)
        left_w = QWidget(); left_w.setLayout(left_panel)
        right_w = QWidget(); right_w.setLayout(right_panel)
        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setSizes([350, 800])
        main_layout.addWidget(splitter)

    def _create_files_group(self) -> QGroupBox:
        group = QGroupBox("📁 Файлы")
        form = QFormLayout()

        self.img_edit = QLineEdit()
        self.img_edit.setPlaceholderText("path/to/image.tif / .png")
        self.tfw_edit = QLineEdit()
        self.tfw_edit.setPlaceholderText("Автопоиск .tfw")
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("path/to/output.shp")

        form.addRow("Растр:", self.img_edit)
        form.addRow("TFW (геопривязка):", self.tfw_edit)
        form.addRow("Выходной SHP:", self.out_edit)

        btn = QPushButton("📂 Выбрать растр")
        btn.clicked.connect(self._browse_image)
        form.addRow("", btn)

        group.setLayout(form)
        return group

    def _create_info_group(self) -> QGroupBox:
        group = QGroupBox("⚙️ Параметры")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(0)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 0, 0)

        lbl_box = QGroupBox("Метки (Labels)")
        lbl_form = QFormLayout()

        self.max_aspect_spin = QSpinBox()
        self.max_aspect_spin.setRange(1, 50)
        self.max_aspect_spin.setValue(LabelsConfig.max_aspect)

        self.min_ff_spin = QDoubleSpinBox()
        self.min_ff_spin.setRange(0.0, 1.0)
        self.min_ff_spin.setSingleStep(0.01)
        self.min_ff_spin.setDecimals(3)
        self.min_ff_spin.setValue(LabelsConfig.min_ff)

        self.max_ff_spin = QDoubleSpinBox()
        self.max_ff_spin.setRange(0.0, 1.0)
        self.max_ff_spin.setSingleStep(0.01)
        self.max_ff_spin.setDecimals(3)
        self.max_ff_spin.setValue(LabelsConfig.max_ff)

        lbl_form.addRow("max_aspect:", self.max_aspect_spin)
        lbl_form.addRow("min_ff:", self.min_ff_spin)
        lbl_form.addRow("max_ff:", self.max_ff_spin)
        lbl_box.setLayout(lbl_form)
        layout.addWidget(lbl_box)

        brg_box = QGroupBox("Бергштрихи (Bergstriches)")
        brg_form = QFormLayout()

        self.min_len_spin = QSpinBox()
        self.min_len_spin.setRange(1, 200)
        self.min_len_spin.setValue(BergstrichesConfig.min_len)

        self.max_len_spin = QSpinBox()
        self.max_len_spin.setRange(1, 200)
        self.max_len_spin.setValue(BergstrichesConfig.max_len)

        brg_form.addRow("min_len (px):", self.min_len_spin)
        brg_form.addRow("max_len (px):", self.max_len_spin)
        brg_box.setLayout(brg_form)
        layout.addWidget(brg_box)

        gap_box = QGroupBox("Разрывы (Gaps)")
        gap_form = QFormLayout()

        self.max_gap_spin = QSpinBox()
        self.max_gap_spin.setRange(1, 500)
        self.max_gap_spin.setValue(GapsConfig.max_gap)

        self.angle_tol_spin = QDoubleSpinBox()
        self.angle_tol_spin.setRange(0, 180)
        self.angle_tol_spin.setSingleStep(1)
        self.angle_tol_spin.setDecimals(0)
        self.angle_tol_spin.setValue(GapsConfig.angle_tol_deg)
        self.angle_tol_spin.setSuffix("°")

        gap_form.addRow("max_gap (px):", self.max_gap_spin)
        gap_form.addRow("angle_tol:", self.angle_tol_spin)
        gap_box.setLayout(gap_form)
        layout.addWidget(gap_box)

        smoothness_box = QGroupBox("Упрощение геометрии")
        smoothness_form = QFormLayout()

        self.simplify_tolerance = QDoubleSpinBox()
        self.simplify_tolerance.setRange(0,1)
        self.simplify_tolerance.setValue(VectorizerConfig.simplify_tolerance)
        self.simplify_tolerance.setSingleStep(0.01)

        smoothness_form.addRow("smootness:", self.simplify_tolerance)
        smoothness_box.setLayout(smoothness_form)
        layout.addWidget(smoothness_box)

        vec_box = QGroupBox("Экспорт (Vectorizer)")
        vec_form = QFormLayout()

        self.crs_edit = QLineEdit(VectorizerConfig.crs)
        self.crs_edit.setPlaceholderText("EPSG:3857")

        self.driver_edit = QLineEdit(VectorizerConfig.driver)
        self.driver_edit.setPlaceholderText("ESRI Shapefile")

        vec_form.addRow("CRS:", self.crs_edit)
        vec_form.addRow("Driver:", self.driver_edit)
        vec_box.setLayout(vec_form)
        layout.addWidget(vec_box)

        layout.addStretch()
        scroll.setWidget(inner)
        scroll.viewport().setStyleSheet("background: #24292e;")

        outer_layout = QVBoxLayout(group)
        outer_layout.setContentsMargins(4, 8, 4, 4)
        outer_layout.addWidget(scroll)
        return group

    def _create_controls(self) -> QGroupBox:
        grp = QGroupBox("Запуск")
        layout = QVBoxLayout()

        self.run_btn = QPushButton("▶ Запустить векторизацию")
        self.run_btn.setStyleSheet("""
            QPushButton { background: #238636; color: white;
                         border: none; border-radius: 6px;
                         padding: 10px; font-weight: bold; font-size: 13px; }
            QPushButton:hover { background: #2ea043; }
            QPushButton:disabled { background: #666; color: #aaa; }
        """)
        self.run_btn.clicked.connect(self._start_processing)
        layout.addWidget(self.run_btn)

        self.status_label = QLabel("Ожидание...")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self.status_label)

        grp.setLayout(layout)
        return grp

    def _browse_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите растр", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if path:
            self.img_edit.setText(path)
            base = Path(path).with_suffix('')
            self.out_edit.setText(f"{base}.shp")
            auto_tfw = f"{base}.tfw"
            if Path(auto_tfw).exists():
                self.tfw_edit.setText(auto_tfw)
                self.log_console.append(f"🔍 Найден TFW: {auto_tfw}")

    def _start_processing(self):
        img = self.img_edit.text().strip()
        tfw = self.tfw_edit.text().strip()
        out = self.out_edit.text().strip()

        if not img or not Path(img).exists():
            QMessageBox.warning(self, "Ошибка", "Файл изображения не найден")
            return
        if not tfw:
            QMessageBox.warning(self, "Ошибка", "Укажите файл геопривязки (.tfw)")
            return
        if not Path(tfw).exists():
            QMessageBox.warning(self, "Ошибка", f"TFW-файл не найден: {tfw}")
            return
        if not out:
            QMessageBox.warning(self, "Ошибка", "Укажите путь для выходного SHP")
            return

        self.run_btn.setEnabled(False)
        self.status_label.setText("⏳ Обработка...")
        self.progress_bar.setValue(0)
        self.log_console.clear()

        labels_cfg = LabelsConfig(
            max_aspect=self.max_aspect_spin.value(),
            min_ff=self.min_ff_spin.value(),
            max_ff=self.max_ff_spin.value(),
        )
        berg_cfg = BergstrichesConfig(
            min_len=self.min_len_spin.value(),
            max_len=self.max_len_spin.value(),
        )
        gaps_cfg = GapsConfig(
            max_gap=self.max_gap_spin.value(),
            angle_tol_deg=self.angle_tol_spin.value(),
        )
        vec_cfg = VectorizerConfig(
            crs=self.crs_edit.text().strip() or "EPSG:3857",
            driver=self.driver_edit.text().strip() or "ESRI Shapefile",
        )

        self.worker = VectorizerWorker(
            img_path=img,
            tfw_path=tfw,
            out_path=out,
            labels_cfg=labels_cfg,
            berg_cfg=berg_cfg,
            gaps_cfg=gaps_cfg,
            vec_cfg=vec_cfg,
        )
        self.worker.log_signal.connect(self.log_console.append)
        self.worker.progress_signal.connect(self.progress_bar.setValue)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.error_signal.connect(
            lambda err: QMessageBox.critical(self, "Ошибка", err)
        )
        self.worker.start()

    def _on_finished(self, success: bool):
        self.run_btn.setEnabled(True)
        if success:
            self.status_label.setText("✅ Готово")
            QMessageBox.information(
                self, "Успех",
                f"Векторизация завершена!\nФайл сохранён:\n{self.out_edit.text()}"
            )
        else:
            self.status_label.setText("❌ Завершено с ошибкой")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow { background: #24292e; }
        QGroupBox { font-weight: bold; border: 1px solid #eee;
                   border-radius: 8px; margin-top: 8px; padding-top: 12px; }
        QGroupBox::title { subcontrol-origin: margin; left: 12px;
                          padding: 0 5px; color: #eee; }
        QLineEdit { padding: 6px; border: 1px solid #444;
                   border-radius: 4px; background: #2b2b2b; color: #eee; }
        QCheckBox { color: #eee; }
        QSpinBox {padding: 6px; border: 1px solid #444;
                   border-radius: 4px; background: #2b2b2b; color: #eee;}
        QDoubleSpinBox {padding: 6px; border: 1px solid #444;
                   border-radius: 4px; background: #2b2b2b; color: #eee;}
        QLabel { color: #ccc}
    """)
    window = VectorizerUI()
    window.show()
    sys.exit(app.exec_())
