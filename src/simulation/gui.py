"""Interfejs graficzny (PySide6) symulacji algorytmów głosowania."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

# PySide6 musi być zaimportowane przed backendem Qt Matplotlib - dzięki temu
# Matplotlib wybierze właśnie PySide6.
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from simulation.distortions import (
    ConstantBias,
    Distortion,
    EMISpikes,
    GaussianNoise,
    LongTermDrift,
    PowerLineInterference,
    QuantizationNoise,
    TurbulenceNoise,
)
from simulation.engine import SimulationEngine, SimulationResult
from simulation.exporters import CSVExporter
from simulation.generators import (
    ExponentialResponseGenerator,
    SignalGenerator,
    SineWaveGenerator,
    SquareWaveGenerator,
)
from simulation.plotters import FIGURE_SIZE_DATA, FIGURE_SIZE_VOTERS, ResultPlotter
from simulation.sensors import Sensor
from simulation.voters import (
    PredictorCorrectorVoter,
    SmoothingVoter,
    Voter,
    WeightedVoter,
)


# ---------------------------------------------------------------------------
# Pomocnicze
# ---------------------------------------------------------------------------

def _fmt(value: float) -> str:
  """Liczba -> tekst do pola edycji (bez zbędnego '.0')."""
  return f"{float(value):.10g}"


def _parse_float(edit: QLineEdit, label: str) -> float:
  """Czyta liczbę z pola (akceptuje przecinek dziesiętny). Rzuca ValueError po polsku."""
  raw = edit.text().strip()
  try:
    value = float(raw.replace(",", "."))
  except ValueError:
    raise ValueError(f"Pole „{label}” musi być liczbą (wpisano: „{raw}”).") from None
  if not math.isfinite(value):
    raise ValueError(f"Pole „{label}” musi być liczbą skończoną.")
  return value


# ---------------------------------------------------------------------------
# Pasek narzędzi wykresu (po polsku, z zapisem jak w programie bez GUI)
# ---------------------------------------------------------------------------

class _PasekNarzedzi(NavigationToolbar2QT):
  """Pasek narzędzi Matplotlib po polsku. Ikona dyskietki zapisuje wykres tak samo
  jak program bez GUI (ResultPlotter.save), a nie zrzut tego, co widać w oknie."""

  toolitems = [
      ("Home", "Przywróć pierwotny widok", "home", "home"),
      ("Back", "Poprzedni widok", "back", "back"),
      ("Forward", "Następny widok", "forward", "forward"),
      (None, None, None, None),
      ("Pan", "Przesuwanie (lewy przycisk) i skalowanie (prawy przycisk)", "move", "pan"),
      ("Zoom", "Powiększanie zaznaczonego prostokąta", "zoom_to_rect", "zoom"),
      ("Subplots", "Ustawienia marginesów wykresu", "subplots", "configure_subplots"),
      (None, None, None, None),
      ("Save", "Zapisz oba wykresy w pełnej rozdzielczości…", "filesave", "save_figure"),
  ]

  def __init__(self, canvas, parent, zapisz: Callable[[], None]):
    super().__init__(canvas, parent)
    self._zapisz = zapisz

  def save_figure(self, *args) -> None:
    self._zapisz()


# ---------------------------------------------------------------------------
# Konfiguracja sensora
# ---------------------------------------------------------------------------

@dataclass
class SensorConfig:
  """Konfiguracja pojedynczego sensora i jego zakłóceń dla GUI."""

  sensor_id: str
  manual_weight: float = 1.0
  gaussian_enabled: bool = True
  gaussian_std: float = 0.1
  gaussian_seed: str = ""
  bias_enabled: bool = False
  bias_value: float = 0.5
  emi_enabled: bool = False
  emi_prob: float = 0.05
  emi_amp: float = 0.5
  turbulence_enabled: bool = False
  turbulence_scale: float = 0.02
  drift_enabled: bool = False
  drift_intensity: float = 0.001
  powerline_enabled: bool = False
  powerline_amp: float = 0.05
  powerline_freq: float = 50.0
  quantization_enabled: bool = False
  quantization_res: float = 0.1

  def build_sensor(self) -> Sensor:
    """Tworzy obiekt Sensor na podstawie bieżącej konfiguracji."""
    distortions: List[Distortion] = []
    if self.gaussian_enabled:
      if self.gaussian_std < 0:
        raise ValueError(f"{self.sensor_id}: σ szumu Gaussa musi być ≥ 0.")
      seed = int(self.gaussian_seed) if self.gaussian_seed.strip() else None
      distortions.append(GaussianNoise(std_dev=self.gaussian_std, seed=seed))
    if self.bias_enabled:
      distortions.append(ConstantBias(bias_value=self.bias_value))
    if self.emi_enabled:
      if not 0.0 <= self.emi_prob <= 1.0:
        raise ValueError(f"{self.sensor_id}: prawdopodobieństwo EMI musi należeć do [0, 1].")
      distortions.append(
          EMISpikes(probability=self.emi_prob, amplitude=self.emi_amp)
      )
    if self.turbulence_enabled:
      if self.turbulence_scale < 0:
        raise ValueError(f"{self.sensor_id}: skala turbulencji musi być ≥ 0.")
      distortions.append(TurbulenceNoise(scale=self.turbulence_scale))
    if self.drift_enabled:
      distortions.append(LongTermDrift(drift_intensity=self.drift_intensity))
    if self.powerline_enabled:
      distortions.append(
          PowerLineInterference(
              amplitude=self.powerline_amp, frequency=self.powerline_freq
          )
      )
    if self.quantization_enabled:
      if self.quantization_res <= 0:
        raise ValueError(f"{self.sensor_id}: rozdzielczość kwantyzacji musi być > 0.")
      distortions.append(QuantizationNoise(resolution=self.quantization_res))

    return Sensor(self.sensor_id, distortions)

  def distortions_summary(self) -> str:
    """Zwięzły opis aktywnych zakłóceń do wyświetlenia w tabeli."""
    parts: List[str] = []
    if self.gaussian_enabled:
      parts.append(f"Gauss(σ={self.gaussian_std:g})")
    if self.bias_enabled:
      parts.append(f"Bias({self.bias_value:g})")
    if self.emi_enabled:
      parts.append(f"EMI({self.emi_prob:g})")
    if self.turbulence_enabled:
      parts.append(f"Turb({self.turbulence_scale:g})")
    if self.drift_enabled:
      parts.append(f"Dryf({self.drift_intensity:g})")
    if self.powerline_enabled:
      parts.append(f"Sieć({self.powerline_amp:g})")
    if self.quantization_enabled:
      parts.append(f"ADC({self.quantization_res:g})")
    return ", ".join(parts) if parts else "brak"


# Powiązanie wierszy edytora zakłóceń z polami SensorConfig:
# klucz -> (pole "włączone", [pola wartości], etykieta wiersza, podpowiedzi pól)
DISTORTION_ROWS: List[Tuple[str, str, List[str], str, List[str]]] = [
    ("gauss", "gaussian_enabled", ["gaussian_std", "gaussian_seed"],
     "Szum Gaussa (σ / ziarno)", ["σ", "ziarno"]),
    ("bias", "bias_enabled", ["bias_value"],
     "Stałe przesunięcie (bias)", ["wart."]),
    ("emi", "emi_enabled", ["emi_prob", "emi_amp"],
     "Impulsy EMI (prawdop. / amplituda)", ["p", "ampl."]),
    ("turb", "turbulence_enabled", ["turbulence_scale"],
     "Szum turbulentny (skala)", ["skala"]),
    ("drift", "drift_enabled", ["drift_intensity"],
     "Dryf długoterminowy (intensywność)", ["intens."]),
    ("pwr", "powerline_enabled", ["powerline_amp", "powerline_freq"],
     "Zakłócenia sieciowe (ampl. / Hz)", ["ampl.", "Hz"]),
    ("quant", "quantization_enabled", ["quantization_res"],
     "Kwantyzacja ADC (rozdzielczość)", ["krok"]),
]

FIELD_LABELS: Dict[str, str] = {
    "gaussian_std": "σ szumu Gaussa",
    "gaussian_seed": "ziarno szumu Gaussa",
    "bias_value": "wartość bias",
    "emi_prob": "prawdopodobieństwo EMI",
    "emi_amp": "amplituda EMI",
    "turbulence_scale": "skala turbulencji",
    "drift_intensity": "intensywność dryfu",
    "powerline_amp": "amplituda zakłóceń sieciowych",
    "powerline_freq": "częstotliwość zakłóceń sieciowych",
    "quantization_res": "rozdzielczość kwantyzacji",
}

# ---------------------------------------------------------------------------
# Sygnały i presety
# ---------------------------------------------------------------------------

SIGNAL_SINE = "Sinusoida"
SIGNAL_SQUARE = "Fala prostokątna"
SIGNAL_EXP = "Odpowiedź wykładnicza"

# typ sygnału -> [(argument generatora, etykieta, wartość domyślna)]
SIGNAL_SPECS: Dict[str, List[Tuple[str, str, float]]] = {
    SIGNAL_SINE: [
        ("amplitude", "Amplituda", 1.0),
        ("periods", "Liczba okresów", 1.0),
        ("phase", "Faza [rad]", 0.0),
        ("offset", "Przesunięcie (offset)", 0.0),
    ],
    SIGNAL_SQUARE: [
        ("amplitude", "Amplituda", 1.0),
        ("periods", "Liczba okresów", 1.0),
        ("offset", "Przesunięcie (offset)", 0.0),
        ("t_max", "Czas końcowy t_max", 50.0),
    ],
    SIGNAL_EXP: [
        ("T_initial", "Wartość początkowa T_pocz", 0.0),
        ("T_target", "Wartość docelowa T_doc", 100.0),
        ("tau", "Stała czasowa τ", 5.0),
        ("delay", "Opóźnienie", 10.0),
        ("t_max", "Czas końcowy t_max", 50.0),
    ],
}

PRESET_SINUS = "Sinus (preset)"
PRESET_TEMP = "Temperatura (preset)"
PRESET_CUSTOM = "Własna"

PREDICTION_METHODS: List[Tuple[str, str]] = [
    ("Kwadratowa", "quadratic"),
    ("Liniowa", "linear"),
    ("Średnia", "mean"),
]


def _make_preset_configs() -> Dict[str, Dict[str, Any]]:
  """Zwraca predefiniowane konfiguracje odpowiadające presets.py."""
  return {
      PRESET_SINUS: {
          "num_samples": 100,
          "signal_type": SIGNAL_SINE,
          "signal_params": {"amplitude": 1.0, "periods": 1.0, "phase": 0.0, "offset": 0.0},
          "sensors": [
              SensorConfig("Czujnik A", manual_weight=400.0, gaussian_std=0.05, gaussian_seed="1"),
              SensorConfig("Czujnik B", manual_weight=25.0, gaussian_std=0.2, gaussian_seed="2"),
              SensorConfig("Czujnik C", manual_weight=100.0, gaussian_std=0.1, gaussian_seed="3"),
          ],
          "auto_weights": True,
          "pc_agreement": 0.15,
          "pc_prediction": 0.25,
          "pc_method": "quadratic",
          "sm_agreement": 0.15,
          "sm_threshold": 0.25,
          "sm_mod_agreement": 0.15,
          "sm_mod_threshold": 0.25,
      },
      PRESET_TEMP: {
          "num_samples": 100,
          "signal_type": SIGNAL_EXP,
          "signal_params": {
              "T_initial": 0.0,
              "T_target": 100.0,
              "tau": 5.0,
              "delay": 10.0,
              "t_max": 50.0,
          },
          "sensors": [
              SensorConfig("Czujnik A", manual_weight=1.0, gaussian_std=1.0, gaussian_seed="1"),
              SensorConfig("Czujnik B", manual_weight=0.16, gaussian_std=2.5, gaussian_seed="2"),
              SensorConfig("Czujnik C", manual_weight=0.04, gaussian_std=5.0, gaussian_seed="3"),
          ],
          "auto_weights": True,
          "pc_agreement": 1.0,
          "pc_prediction": 5.0,
          "pc_method": "quadratic",
          "sm_agreement": 1.0,
          "sm_threshold": 5.0,
          "sm_mod_agreement": 1.0,
          "sm_mod_threshold": 5.0,
      },
  }


# ---------------------------------------------------------------------------
# Okno główne
# ---------------------------------------------------------------------------

class VotingSimulationApp(QMainWindow):
  """Okno symulacji algorytmów głosowania."""

  def __init__(self) -> None:
    super().__init__()
    self.setWindowTitle("Symulacja algorytmów głosowania")
    self.resize(1360, 880)
    self.setMinimumSize(1060, 640)

    self.presets = _make_preset_configs()
    self.sensors: List[SensorConfig] = []
    self.selected_sensor_idx: Optional[int] = None
    self._loading_sensor = False
    self.last_result: Optional[SimulationResult] = None

    self.signal_param_edits: Dict[str, QLineEdit] = {}
    self.d_checks: Dict[str, QCheckBox] = {}
    self.d_edits: Dict[str, List[QLineEdit]] = {}

    self._build_ui()
    self._apply_preset(PRESET_SINUS)
    self.run_simulation()

    QShortcut(QKeySequence("Ctrl+R"), self, activated=self.run_simulation)  # na macOS: Cmd+R
    QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_plot)

  # ----- budowa interfejsu ------------------------------------------------

  def _build_ui(self) -> None:
    splitter = QSplitter(Qt.Horizontal)
    splitter.setChildrenCollapsible(False)
    splitter.addWidget(self._build_sidebar())
    splitter.addWidget(self._build_results_pane())
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)
    splitter.setSizes([500, 860])
    self.setCentralWidget(splitter)
    self.statusBar().showMessage("Gotowe.")

  def _build_sidebar(self) -> QWidget:
    side = QWidget()
    side.setMinimumWidth(480)
    side.setMaximumWidth(620)
    layout = QVBoxLayout(side)
    layout.setContentsMargins(10, 10, 6, 10)
    layout.setSpacing(8)

    layout.addWidget(self._build_preset_group())

    tabs = QTabWidget()
    tabs.addTab(self._scrollable(self._build_signal_tab()), "Sygnał")
    tabs.addTab(self._scrollable(self._build_sensors_tab()), "Sensory")
    tabs.addTab(self._scrollable(self._build_voters_tab()), "Algorytmy")
    layout.addWidget(tabs, 1)

    run_btn = QPushButton("Uruchom symulację  (Ctrl+R)")
    run_btn.setDefault(True)
    run_btn.setMinimumHeight(34)
    run_btn.clicked.connect(self.run_simulation)
    layout.addWidget(run_btn)

    row = QHBoxLayout()
    row.setSpacing(6)
    for text, slot in (
        ("Zapisz wykresy…", self.save_plot),
        ("Eksportuj CSV…", self.export_csv),
        ("Wykres natywny", self.open_native_plot),
    ):
      btn = QPushButton(text)
      btn.clicked.connect(slot)
      row.addWidget(btn, 1)
    layout.addLayout(row)
    return side

  @staticmethod
  def _scrollable(inner: QWidget) -> QScrollArea:
    """Zawija zakładkę w przewijany obszar, żeby nic się nie ucinało w małym oknie."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setWidget(inner)
    return area

  @staticmethod
  def _new_form(group: QGroupBox) -> QFormLayout:
    """Formularz o jednolitym wyrównaniu: etykiety do lewej, pola rozciągnięte."""
    form = QFormLayout(group)
    form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)
    return form

  def _build_preset_group(self) -> QGroupBox:
    group = QGroupBox("Konfiguracja wstępna")
    form = self._new_form(group)
    self.preset_combo = QComboBox()
    self.preset_combo.addItems(list(self.presets.keys()) + [PRESET_CUSTOM])
    self.preset_combo.activated.connect(self._on_preset_selected)
    form.addRow("Preset:", self.preset_combo)
    return group

  # --- zakładka: Sygnał ---

  def _build_signal_tab(self) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(6, 8, 6, 6)
    layout.setSpacing(10)

    general = QGroupBox("Symulacja")
    form = self._new_form(general)
    self.samples_spin = QSpinBox()
    self.samples_spin.setRange(1, 1_000_000)
    self.samples_spin.setValue(100)
    form.addRow("Liczba próbek:", self.samples_spin)

    self.signal_combo = QComboBox()
    self.signal_combo.addItems(list(SIGNAL_SPECS.keys()))
    self.signal_combo.activated.connect(lambda _i: self._rebuild_signal_params())
    form.addRow("Typ sygnału:", self.signal_combo)
    layout.addWidget(general)

    params = QGroupBox("Parametry sygnału")
    self.params_form = self._new_form(params)
    layout.addWidget(params)
    layout.addStretch(1)

    self._rebuild_signal_params()
    return page

  def _rebuild_signal_params(self, overrides: Optional[Dict[str, float]] = None) -> None:
    existing = {k: e.text() for k, e in self.signal_param_edits.items()}
    while self.params_form.rowCount():
      self.params_form.removeRow(0)
    self.signal_param_edits.clear()

    for key, label, default in SIGNAL_SPECS[self.signal_combo.currentText()]:
      if overrides and key in overrides:
        text = _fmt(overrides[key])
      else:
        text = existing.get(key, _fmt(default))
      edit = QLineEdit(text)
      self.signal_param_edits[key] = edit
      self.params_form.addRow(f"{label}:", edit)

  # --- zakładka: Sensory ---

  def _build_sensors_tab(self) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(6, 8, 6, 6)
    layout.setSpacing(10)

    # Lista sensorów
    list_group = QGroupBox("Sensory")
    list_layout = QVBoxLayout(list_group)
    list_layout.setSpacing(8)

    self.sensor_table = QTableWidget(0, 2)
    self.sensor_table.setHorizontalHeaderLabels(["Sensor", "Zakłócenia"])
    self.sensor_table.verticalHeader().setVisible(False)
    self.sensor_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    self.sensor_table.setSelectionBehavior(QAbstractItemView.SelectRows)
    self.sensor_table.setSelectionMode(QAbstractItemView.SingleSelection)
    self.sensor_table.setFixedHeight(132)
    header = self.sensor_table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.Stretch)
    self.sensor_table.itemSelectionChanged.connect(self._on_sensor_selected)
    list_layout.addWidget(self.sensor_table)

    btn_row = QHBoxLayout()
    btn_row.setSpacing(6)
    add_btn = QPushButton("+ Dodaj sensor")
    add_btn.clicked.connect(self._add_sensor)
    del_btn = QPushButton("− Usuń")
    del_btn.clicked.connect(self._remove_sensor)
    apply_btn = QPushButton("Zastosuj zmiany")
    apply_btn.clicked.connect(self._apply_sensor_edit)
    for b in (add_btn, del_btn, apply_btn):
      btn_row.addWidget(b, 1)
    list_layout.addLayout(btn_row)
    layout.addWidget(list_group)

    # Edytor wybranego sensora: kolumny [opis | pole 1 | pole 2] wyrównane w siatce
    editor = QGroupBox("Edycja wybranego sensora")
    grid = QGridLayout(editor)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(8)
    grid.setColumnStretch(0, 1)
    field_w = 76

    grid.addWidget(QLabel("Nazwa (ID):"), 0, 0)
    self.s_id_edit = QLineEdit()
    grid.addWidget(self.s_id_edit, 0, 1, 1, 2)

    grid.addWidget(QLabel("Waga ręczna:"), 1, 0)
    self.s_weight_edit = QLineEdit()
    self.s_weight_edit.setToolTip(
        "Używana tylko, gdy wyłączono „Wagi automatyczne” w zakładce Algorytmy."
    )
    grid.addWidget(self.s_weight_edit, 1, 1, 1, 2)

    sep = QFrame()
    sep.setFrameShape(QFrame.HLine)
    sep.setFrameShadow(QFrame.Sunken)
    grid.addWidget(sep, 2, 0, 1, 3)

    for r, (key, _flag, fields, label, hints) in enumerate(DISTORTION_ROWS, start=3):
      chk = QCheckBox(label)
      self.d_checks[key] = chk
      grid.addWidget(chk, r, 0)
      edits: List[QLineEdit] = []
      for c, hint in enumerate(hints):
        edit = QLineEdit()
        edit.setPlaceholderText(hint)
        edit.setFixedWidth(field_w)
        edit.setEnabled(False)
        chk.toggled.connect(edit.setEnabled)
        grid.addWidget(edit, r, 1 + c)
        edits.append(edit)
      self.d_edits[key] = edits

    layout.addWidget(editor)
    layout.addStretch(1)
    return page

  # --- zakładka: Algorytmy ---

  def _build_voters_tab(self) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(6, 8, 6, 6)
    layout.setSpacing(10)

    def voter_group(title: str) -> Tuple[QGroupBox, QFormLayout]:
      group = QGroupBox(title)
      group.setCheckable(True)
      group.setChecked(True)
      return group, self._new_form(group)

    # 1. Średnia ważona
    g_w, f_w = voter_group("Średnia ważona")
    self.v_weighted_group = g_w
    self.v_auto_weights = QCheckBox("Wagi automatyczne (1/σ²)")
    self.v_auto_weights.setChecked(True)
    self.v_auto_weights.toggled.connect(lambda on: self.s_weight_edit.setEnabled(not on))
    f_w.addRow(self.v_auto_weights)
    layout.addWidget(g_w)

    # 2. Predyktor-korektor
    g_pc, f_pc = voter_group("Algorytm predyktor–korektor")
    self.v_pc_group = g_pc
    self.v_pc_method = QComboBox()
    for text, value in PREDICTION_METHODS:
      self.v_pc_method.addItem(text, value)
    self.v_pc_agree = QLineEdit("0.15")
    self.v_pc_pred = QLineEdit("0.25")
    f_pc.addRow("Metoda predykcji:", self.v_pc_method)
    f_pc.addRow("Próg zgody:", self.v_pc_agree)
    f_pc.addRow("Próg predykcji:", self.v_pc_pred)
    layout.addWidget(g_pc)

    # 3. Algorytm wygładzający
    g_sm, f_sm = voter_group("Algorytm wygładzający")
    self.v_sm_group = g_sm
    self.v_sm_agree = QLineEdit("0.15")
    self.v_sm_thresh = QLineEdit("0.25")
    f_sm.addRow("Próg zgody:", self.v_sm_agree)
    f_sm.addRow("Próg wygładzania (β):", self.v_sm_thresh)
    layout.addWidget(g_sm)

    # 4. Algorytm wygładzający zmodyfikowany
    g_mod, f_mod = voter_group("Algorytm wygładzający zmodyfikowany")
    self.v_sm_mod_group = g_mod
    self.v_sm_mod_agree = QLineEdit("0.15")
    self.v_sm_mod_thresh = QLineEdit("0.25")
    f_mod.addRow("Próg zgody:", self.v_sm_mod_agree)
    f_mod.addRow("Próg wygładzania (β):", self.v_sm_mod_thresh)
    layout.addWidget(g_mod)

    layout.addStretch(1)
    # Ręczna waga sensora ma sens tylko przy wyłączonych wagach automatycznych
    self.s_weight_edit.setEnabled(not self.v_auto_weights.isChecked())
    return page

  # --- prawy panel: wykres + tabela RMSE ---

  def _build_results_pane(self) -> QWidget:
    pane = QWidget()
    layout = QVBoxLayout(pane)
    layout.setContentsMargins(6, 10, 10, 10)
    layout.setSpacing(8)

    # Wykresy w oknie to tylko podgląd; zapis idzie przez ResultPlotter.save.
    # Dwa wykresy jak w programie bez GUI: odczyty czujników (_data) i wyniki voterów (_voters).
    self.plot_tabs = QTabWidget()
    self.fig_data, self.canvas_data, self.toolbar_data = self._add_plot_page(
        "Odczyty czujników", FIGURE_SIZE_DATA
    )
    self.fig_voters, self.canvas_voters, self.toolbar_voters = self._add_plot_page(
        "Wyniki głosowania i błędy", FIGURE_SIZE_VOTERS
    )
    layout.addWidget(self.plot_tabs, 1)

    metrics = QGroupBox("Podsumowanie błędów RMSE")
    m_layout = QVBoxLayout(metrics)
    self.rmse_table = QTableWidget(0, 3)
    self.rmse_table.setHorizontalHeaderLabels(["Algorytm", "RMSE", "Poprawne wyniki"])
    self.rmse_table.verticalHeader().setVisible(False)
    self.rmse_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    self.rmse_table.setSelectionMode(QAbstractItemView.NoSelection)
    self.rmse_table.setFixedHeight(150)
    h = self.rmse_table.horizontalHeader()
    h.setSectionResizeMode(0, QHeaderView.Stretch)
    h.setSectionResizeMode(1, QHeaderView.ResizeToContents)
    h.setSectionResizeMode(2, QHeaderView.ResizeToContents)
    m_layout.addWidget(self.rmse_table)
    layout.addWidget(metrics)
    return pane

  def _add_plot_page(self, title: str, figsize: Tuple[float, float]):
    """Dodaje zakładkę z wykresem i jego paskiem narzędzi."""
    page = QWidget()
    page_layout = QVBoxLayout(page)
    page_layout.setContentsMargins(0, 4, 0, 0)
    page_layout.setSpacing(4)
    fig = Figure(figsize=figsize, dpi=100)
    canvas = FigureCanvasQTAgg(fig)
    toolbar = _PasekNarzedzi(canvas, self, self.save_plot)
    page_layout.addWidget(toolbar)
    page_layout.addWidget(canvas, 1)
    self.plot_tabs.addTab(page, title)
    return fig, canvas, toolbar

  # ----- presety ----------------------------------------------------------

  def _on_preset_selected(self, _index: int) -> None:
    name = self.preset_combo.currentText()
    if name in self.presets:
      self._apply_preset(name)
      self.run_simulation()

  def _apply_preset(self, name: str) -> None:
    cfg = self.presets[name]
    self.preset_combo.setCurrentText(name)
    self.samples_spin.setValue(int(cfg["num_samples"]))
    self.signal_combo.setCurrentText(cfg["signal_type"])
    self._rebuild_signal_params(cfg["signal_params"])

    self.sensors = [SensorConfig(**vars(s)) for s in cfg["sensors"]]
    self.selected_sensor_idx = None
    self._refresh_sensor_table(select_idx=0)

    self.v_weighted_group.setChecked(True)
    self.v_auto_weights.setChecked(cfg["auto_weights"])
    self.v_pc_group.setChecked(True)
    self.v_pc_agree.setText(_fmt(cfg["pc_agreement"]))
    self.v_pc_pred.setText(_fmt(cfg["pc_prediction"]))
    self.v_pc_method.setCurrentIndex(max(0, self.v_pc_method.findData(cfg["pc_method"])))
    self.v_sm_group.setChecked(True)
    self.v_sm_agree.setText(_fmt(cfg["sm_agreement"]))
    self.v_sm_thresh.setText(_fmt(cfg["sm_threshold"]))
    self.v_sm_mod_group.setChecked(True)
    self.v_sm_mod_agree.setText(_fmt(cfg["sm_mod_agreement"]))
    self.v_sm_mod_thresh.setText(_fmt(cfg["sm_mod_threshold"]))

  # ----- tabela sensorów i edytor ----------------------------------------

  def _refresh_sensor_table(self, select_idx: Optional[int] = None) -> None:
    self._loading_sensor = True
    try:
      self.sensor_table.clearSelection()
      self.sensor_table.setRowCount(len(self.sensors))
      for idx, s in enumerate(self.sensors):
        self.sensor_table.setItem(idx, 0, QTableWidgetItem(s.sensor_id))
        self.sensor_table.setItem(idx, 1, QTableWidgetItem(s.distortions_summary()))
      if select_idx is not None and 0 <= select_idx < len(self.sensors):
        self.sensor_table.selectRow(select_idx)
        self.selected_sensor_idx = select_idx
        self._load_sensor_into_editor(self.sensors[select_idx])
    finally:
      self._loading_sensor = False

  def _on_sensor_selected(self) -> None:
    if self._loading_sensor:
      return
    rows = self.sensor_table.selectionModel().selectedRows()
    if not rows:
      return
    new_idx = rows[0].row()
    if self.selected_sensor_idx is not None and self.selected_sensor_idx != new_idx:
      self._commit_editor_to_sensor(self.selected_sensor_idx, silent=True)
      self._update_table_row(self.selected_sensor_idx)
    self.selected_sensor_idx = new_idx
    self._load_sensor_into_editor(self.sensors[new_idx])

  def _update_table_row(self, idx: int) -> None:
    if 0 <= idx < len(self.sensors):
      s = self.sensors[idx]
      self.sensor_table.item(idx, 0).setText(s.sensor_id)
      self.sensor_table.item(idx, 1).setText(s.distortions_summary())

  def _load_sensor_into_editor(self, s: SensorConfig) -> None:
    self.s_id_edit.setText(s.sensor_id)
    self.s_weight_edit.setText(_fmt(s.manual_weight))
    for key, flag, fields, _label, _hints in DISTORTION_ROWS:
      self.d_checks[key].setChecked(getattr(s, flag))
      for edit, field in zip(self.d_edits[key], fields):
        value = getattr(s, field)
        edit.setText(value if isinstance(value, str) else _fmt(value))

  def _commit_editor_to_sensor(self, idx: int, silent: bool = False) -> bool:
    """Zapisuje zawartość edytora do sensora o indeksie idx. Zwraca False przy błędzie."""
    if not 0 <= idx < len(self.sensors):
      return True
    try:
      sensor_id = self.s_id_edit.text().strip()
      if not sensor_id:
        raise ValueError("Nazwa (ID) sensora nie może być pusta.")
      if any(i != idx and o.sensor_id == sensor_id for i, o in enumerate(self.sensors)):
        raise ValueError(f"Nazwa „{sensor_id}” jest już używana przez inny sensor.")

      values: Dict[str, Any] = {
          "sensor_id": sensor_id,
          "manual_weight": _parse_float(self.s_weight_edit, "Waga ręczna"),
      }
      for key, flag, fields, _label, _hints in DISTORTION_ROWS:
        values[flag] = self.d_checks[key].isChecked()
        for edit, field in zip(self.d_edits[key], fields):
          if field == "gaussian_seed":
            seed = edit.text().strip()
            if seed:
              try:
                int(seed)
              except ValueError:
                raise ValueError(
                    f"Pole „{FIELD_LABELS[field]}” musi być liczbą całkowitą lub puste."
                ) from None
            values[field] = seed
          else:
            values[field] = _parse_float(edit, FIELD_LABELS[field])

      self.sensors[idx] = SensorConfig(**values)
      self._update_table_row(idx)
      return True
    except ValueError as exc:
      if not silent:
        QMessageBox.critical(self, "Nieprawidłowa konfiguracja sensora", str(exc))
      return False

  def _apply_sensor_edit(self) -> None:
    if self.selected_sensor_idx is not None:
      if self._commit_editor_to_sensor(self.selected_sensor_idx):
        self.statusBar().showMessage(
            f"Zaktualizowano sensor „{self.sensors[self.selected_sensor_idx].sensor_id}”."
        )

  def _add_sensor(self) -> None:
    if self.selected_sensor_idx is not None:
      self._commit_editor_to_sensor(self.selected_sensor_idx, silent=True)
    self.sensors.append(
        SensorConfig(
            sensor_id=self._next_sensor_id(),
            gaussian_std=0.1,
            gaussian_seed=str(self._next_free_seed()),
        )
    )
    self._refresh_sensor_table(select_idx=len(self.sensors) - 1)

  def _next_sensor_id(self) -> str:
    """Pierwsza wolna nazwa 'Czujnik A', 'Czujnik B'... (po Z: numery)."""
    taken = {s.sensor_id for s in self.sensors}
    n = 0
    while True:
      suffix = chr(ord("A") + n) if n < 26 else str(n + 1)
      candidate = f"Czujnik {suffix}"
      if candidate not in taken:
        return candidate
      n += 1

  def _next_free_seed(self) -> int:
    """Najmniejsze dodatnie ziarno nieużywane przez inny sensor (równe ziarna dają identyczny szum)."""
    taken = set()
    for s in self.sensors:
      if s.gaussian_seed.strip().lstrip("-").isdigit():
        taken.add(int(s.gaussian_seed))
    seed = 1
    while seed in taken:
      seed += 1
    return seed

  def _remove_sensor(self) -> None:
    if len(self.sensors) <= 1:
      QMessageBox.warning(self, "Sensory", "Wymagany jest co najmniej jeden sensor.")
      return
    idx = self.selected_sensor_idx if self.selected_sensor_idx is not None else len(self.sensors) - 1
    self.sensors.pop(idx)
    self.selected_sensor_idx = None
    self._refresh_sensor_table(select_idx=min(idx, len(self.sensors) - 1))

  # ----- budowa symulacji -------------------------------------------------

  def _build_generator(self) -> SignalGenerator:
    sig_type = self.signal_combo.currentText()
    labels = {key: label for key, label, _ in SIGNAL_SPECS[sig_type]}
    params = {
        key: _parse_float(edit, labels[key])
        for key, edit in self.signal_param_edits.items()
    }
    if sig_type == SIGNAL_SINE:
      return SineWaveGenerator(**params)
    if sig_type == SIGNAL_SQUARE:
      if params["t_max"] <= 0:
        raise ValueError("Czas końcowy t_max musi być > 0.")
      return SquareWaveGenerator(**params)
    if sig_type == SIGNAL_EXP:
      if params["tau"] <= 0 or params["t_max"] <= 0:
        raise ValueError("Stała czasowa τ oraz t_max muszą być > 0.")
      return ExponentialResponseGenerator(**params)
    raise ValueError(f"Nieznany typ sygnału: {sig_type}")

  def _build_voters(self) -> List[Voter]:
    voters: List[Voter] = []
    if self.v_weighted_group.isChecked():
      if self.v_auto_weights.isChecked():
        weights = []
        for s in self.sensors:
          if not s.gaussian_enabled or s.gaussian_std <= 0:
            raise ValueError(
                f"{s.sensor_id}: wagi automatyczne (1/σ²) wymagają szumu Gaussa o σ > 0."
            )
          weights.append(1.0 / (s.gaussian_std ** 2))
      else:
        weights = [s.manual_weight for s in self.sensors]
      voters.append(WeightedVoter(weights))

    if self.v_pc_group.isChecked():
      voters.append(
          PredictorCorrectorVoter(
              agreement_threshold=_parse_float(self.v_pc_agree, "Próg zgody (predyktor–korektor)"),
              prediction_threshold=_parse_float(self.v_pc_pred, "Próg predykcji"),
              prediction_method=self.v_pc_method.currentData(),
          )
      )

    if self.v_sm_group.isChecked():
      voters.append(
          SmoothingVoter(
              agreement_threshold=_parse_float(self.v_sm_agree, "Próg zgody (wygładzający)"),
              smoothing_threshold=_parse_float(self.v_sm_thresh, "Próg wygładzania (wygładzający)"),
              accumulate_threshold=False,
          )
      )

    if self.v_sm_mod_group.isChecked():
      voters.append(
          SmoothingVoter(
              agreement_threshold=_parse_float(self.v_sm_mod_agree, "Próg zgody (zmodyfikowany)"),
              smoothing_threshold=_parse_float(self.v_sm_mod_thresh, "Próg wygładzania (zmodyfikowany)"),
              accumulate_threshold=True,
          )
      )

    return voters

  # ----- akcje ------------------------------------------------------------

  def run_simulation(self) -> None:
    if self.selected_sensor_idx is not None:
      if not self._commit_editor_to_sensor(self.selected_sensor_idx):
        return

    try:
      num_samples = self.samples_spin.value()
      ids = [s.sensor_id for s in self.sensors]
      if len(set(ids)) != len(ids):
        raise ValueError("Nazwy sensorów muszą być unikalne.")
      generator = self._build_generator()
      built_sensors = [s.build_sensor() for s in self.sensors]
      voters = self._build_voters()
      if not voters:
        raise ValueError("Włącz co najmniej jeden algorytm głosowania (zakładka Algorytmy).")

      engine = SimulationEngine(generator, built_sensors, voters)
      result = engine.run(num_samples)
    except ValueError as exc:
      QMessageBox.critical(self, "Błąd symulacji", str(exc))
      self.statusBar().showMessage(f"Błąd: {exc}")
      return

    self.last_result = result
    ResultPlotter.plot_data_to_figure(result, self.fig_data)
    ResultPlotter.plot_voters_to_figure(result, self.fig_voters)
    for fig, canvas, toolbar in (
        (self.fig_data, self.canvas_data, self.toolbar_data),
        (self.fig_voters, self.canvas_voters, self.toolbar_voters),
    ):
      fig.set_layout_engine("tight")  # podgląd dopasowuje się do rozmiaru okna
      canvas.draw_idle()
      toolbar.update()  # wyczyść historię widoków (dotyczyła poprzedniego wykresu)

    self.rmse_table.setRowCount(0)
    for name, err in result.rmse().items():
      valid_count = int(np.sum(~np.isnan(result.consensus[name])))
      rmse_str = f"{err:.4f}" if not np.isnan(err) else "brak"
      row = self.rmse_table.rowCount()
      self.rmse_table.insertRow(row)
      cells = (
          (name, Qt.AlignLeft | Qt.AlignVCenter),
          (rmse_str, Qt.AlignRight | Qt.AlignVCenter),
          (f"{valid_count} / {num_samples}", Qt.AlignCenter),
      )
      for col, (text, align) in enumerate(cells):
        item = QTableWidgetItem(text)
        item.setTextAlignment(int(align))
        self.rmse_table.setItem(row, col, item)

    self.statusBar().showMessage(
        f"Symulacja zakończona: próbek {num_samples}, sensorów {len(built_sensors)}, "
        f"algorytmów {len(voters)}."
    )

  def _ask_save_path(
      self, title: str, default_name: str, filters: List[Tuple[str, str]]
  ) -> Optional[Path]:
    """Okno zapisu; dopisuje rozszerzenie z wybranego filtra, jeśli użytkownik je pominął."""
    filter_str = ";;".join(f"{label} ({pattern})" for label, pattern in filters)
    path, selected = QFileDialog.getSaveFileName(self, title, default_name, filter_str)
    if not path:
      return None
    result = Path(path)
    if not result.suffix:
      for label, pattern in filters:
        if selected.startswith(label) and pattern.startswith("*."):
          result = result.with_suffix(pattern.split()[0][1:])
          break
      else:
        result = result.with_suffix(Path(default_name).suffix)
    return result

  def save_plot(self) -> None:
    """Zapisuje oba wykresy tak, jak robi to program bez GUI (te same rozmiary i 150 DPI)."""
    if self.last_result is None:
      QMessageBox.information(self, "Zapisz wykresy", "Najpierw uruchom symulację.")
      return
    path = self._ask_save_path(
        "Zapisz wykresy (powstaną dwa pliki: …_data i …_voters)",
        "wykres.png",
        [
            ("Obraz PNG", "*.png"),
            ("PDF (wektorowy)", "*.pdf"),
            ("SVG (wektorowy)", "*.svg"),
            ("Obraz JPEG", "*.jpg *.jpeg"),
            ("Wszystkie pliki", "*"),
        ],
    )
    if path is None:
      return
    try:
      data_path, voters_path = ResultPlotter.save(self.last_result, path)
    except Exception as exc:  # np. nieobsługiwane rozszerzenie, brak uprawnień
      QMessageBox.critical(self, "Zapisz wykresy", f"Nie udało się zapisać wykresów:\n{exc}")
      return
    self.statusBar().showMessage(f"Zapisano wykresy: {data_path.name}, {voters_path.name}")

  def export_csv(self) -> None:
    if self.last_result is None:
      QMessageBox.information(self, "Eksport CSV", "Najpierw uruchom symulację.")
      return
    path = self._ask_save_path(
        "Eksportuj wyniki symulacji do CSV",
        "wyniki.csv",
        [("Pliki CSV", "*.csv"), ("Wszystkie pliki", "*")],
    )
    if path is None:
      return
    try:
      CSVExporter.export(path, self.last_result.to_columns())
    except Exception as exc:
      QMessageBox.critical(self, "Eksport CSV", f"Nie udało się zapisać pliku:\n{exc}")
      return
    self.statusBar().showMessage(f"Wyeksportowano CSV: {path}")

  def open_native_plot(self) -> None:
    """Otwiera wykres w natywnym oknie Matplotlib (pełna rozdzielczość ekranu)."""
    if self.last_result is None:
      QMessageBox.information(self, "Wykres natywny", "Najpierw uruchom symulację.")
      return

    res = self.last_result
    tmp_dir = Path(tempfile.mkdtemp(prefix="voting_plot_"))
    npz_path = tmp_dir / "result.npz"
    meta_path = tmp_dir / "meta.json"

    consensus_keys = list(res.consensus.keys())
    arrays = {
        "time": res.time,
        "reference": res.reference,
        "readings": res.readings,
        **{f"c_{i}": res.consensus[k] for i, k in enumerate(consensus_keys)},
    }
    np.savez(npz_path, **arrays)
    meta_path.write_text(
        json.dumps({
            "sensor_ids": res.sensor_ids,
            "consensus_keys": consensus_keys,
            "reference_name": res.reference_name,
        }),
        encoding="utf-8",
    )

    src_dir = str(Path(__file__).resolve().parent.parent)
    helper = (
        "import json, shutil, sys; from pathlib import Path; import numpy as np; "
        f"sys.path.insert(0, {src_dir!r}); "
        "from simulation.engine import SimulationResult; "
        "from simulation.plotters import ResultPlotter; "
        f"d = Path({str(tmp_dir)!r}); "
        "meta = json.loads((d / 'meta.json').read_text(encoding='utf-8')); "
        "data = np.load(d / 'result.npz'); "
        "consensus = {k: data[f'c_{i}'] for i, k in enumerate(meta['consensus_keys'])}; "
        "res = SimulationResult(time=data['time'], reference=data['reference'], "
        "sensor_ids=meta['sensor_ids'], readings=data['readings'], "
        "consensus=consensus, reference_name=meta['reference_name']); "
        "data.close(); shutil.rmtree(d, ignore_errors=True); "
        "ResultPlotter.plot(res, show=True)"
    )
    subprocess.Popen([sys.executable, "-c", helper])
    self.statusBar().showMessage("Otwarto wykres w natywnym oknie Matplotlib.")


def main() -> None:
  app = QApplication.instance() or QApplication(sys.argv)
  app.setStyle("Fusion")  # jednolity wygląd na każdym systemie
  window = VotingSimulationApp()
  window.show()
  sys.exit(app.exec())


if __name__ == "__main__":
  main()
