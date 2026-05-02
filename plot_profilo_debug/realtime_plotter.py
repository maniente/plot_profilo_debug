import sys
import threading
import numpy as np
import signal

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2

import pyqtgraph as pg
from PyQt5 import QtWidgets, QtCore

class RealTimePlotterNode(Node):
    def __init__(self, curve_signal, density_signal, feature_signal, secondary_signal):
        super().__init__('realtime_plotter_node')
        self.curve_signal = curve_signal
        self.density_signal = density_signal
        self.feature_signal = feature_signal
        self.secondary_signal = secondary_signal
        
        # Sottoscrizione 1: Profilo Ricostruito (Per Z e Derivata)
        self.sub_curve = self.create_subscription(
            PointCloud2, '/debug/fitted_curve', self.curve_callback, 10)
            
        # Sottoscrizione 2: Punti Grezzi (Per calcolare la vera Densità)
        self.sub_roi = self.create_subscription(
            PointCloud2, '/misura/flattened_roi', self.roi_callback, 10)
            
        # Sottoscrizione 3: Feature Points
        self.sub_feature = self.create_subscription(
            PointCloud2, '/debug/feature_points', self.feature_callback, 10)
            
        # Sottoscrizione 4: Secondary Peaks
        self.sub_secondary = self.create_subscription(
            PointCloud2, '/debug/secondary_peaks', self.secondary_callback, 10)
            
        self.get_logger().info("Analizzatore Feature Avviato. Grafici Sincronizzati attivi.")

    def curve_callback(self, msg):
        points = pc2.read_points(msg, field_names=("y", "z"), skip_nans=True)
        if points.size > 0:
            y_data = points['y'] * 1000.0  # Convertiamo asse Y in mm
            z_data = points['z'] * 1000.0  # Convertiamo asse Z in mm
            
            # Filtriamo i valori segnaposto (-1000.0) usati in C++ per le zone vuote
            # Impostiamo una maschera sicura: prendiamo solo i punti sopra i -500 mm
            mask = z_data > -500.0
            y_filtered = y_data[mask]
            z_filtered = z_data[mask]
            
            if len(y_filtered) > 1:
                # np.gradient con due argomenti calcola la VERA derivata: dZ / dY
                # Un valore di -2 significa "scende di 2mm per ogni 1mm di larghezza"
                dz_filtered = np.gradient(z_filtered, y_filtered)
                
                # Inviamo i dati alla GUI
                self.curve_signal.emit(y_filtered, z_filtered, dz_filtered)

    def feature_callback(self, msg):
        points = list(pc2.read_points(msg, field_names=("y",), skip_nans=True))
        if len(points) >= 2:
            y_left = points[0][0] * 1000.0
            y_right = points[1][0] * 1000.0
            self.feature_signal.emit(y_left, y_right)

    def secondary_callback(self, msg):
        points = list(pc2.read_points(msg, field_names=("y",), skip_nans=True))
        y_left_sec = None
        y_right_sec = None
        
        # Le Y sono in coordinate assolute. Sapendo che lo zero è al centro, 
        # i negativi sono a sx e i positivi a dx
        for p in points:
            y_mm = p[0] * 1000.0
            if y_mm < 0:
                y_left_sec = y_mm
            else:
                y_right_sec = y_mm
                
        self.secondary_signal.emit(y_left_sec if y_left_sec is not None else -10000.0,
                                   y_right_sec if y_right_sec is not None else -10000.0)

    def roi_callback(self, msg):
        points = pc2.read_points(msg, field_names=("y",), skip_nans=True)
        if points.size > 0:
            y_raw = points['y'] * 1000.0 # Convertiamo asse Y in mm
            
            min_y = np.floor(np.min(y_raw))
            max_y = np.ceil(np.max(y_raw))
            num_bins = int(max_y - min_y)
            
            if num_bins > 0:
                # Creiamo l'istogramma (bin da 1mm) per calcolare la densità
                counts, edges = np.histogram(y_raw, bins=num_bins, range=(min_y, max_y))
                y_bins = edges[:-1] # Usiamo il limite sinistro di ogni bin per l'asse X
                self.density_signal.emit(y_bins, counts)

class PlotWindow(QtWidgets.QMainWindow):
    new_curve_signal = QtCore.pyqtSignal(object, object, object)
    new_density_signal = QtCore.pyqtSignal(object, object)
    new_feature_signal = QtCore.pyqtSignal(float, float)
    new_secondary_signal = QtCore.pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Laboratorio Analisi Feature Points")
        self.resize(1000, 900)

        # Creiamo un Layout a Griglia per impilare i grafici
        self.win = pg.GraphicsLayoutWidget()
        self.setCentralWidget(self.win)
        self.win.setBackground('w')

        # === GRAFICO 1: PROFILO Z ===
        self.p1 = self.win.addPlot(title="Profilo Superficie (Z)")
        self.p1.showGrid(x=True, y=True, alpha=0.4)
        self.p1.setLabel('left', 'Altezza Z [mm]')
        self.curve_z = self.p1.plot(pen=pg.mkPen((31, 119, 180), width=3))

        self.win.nextRow() # Andiamo a capo nella griglia

        # === GRAFICO 2: DERIVATA (dZ/dY) ===
        self.p2 = self.win.addPlot(title="Derivata Z' (Cambio di Pendenza)")
        self.p2.showGrid(x=True, y=True, alpha=0.4)
        self.p2.setLabel('left', 'Pendenza [mm/mm]')
        self.curve_dz = self.p2.plot(pen=pg.mkPen((160, 30, 40), width=2))
        self.p2.setXLink(self.p1) # MAGIA: Sincronizza asse X col primo grafico

        # Linee verticali per i feature points
        self.feature_lines_p1 = [pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('y', width=2, style=QtCore.Qt.DashLine)),
                                 pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('y', width=2, style=QtCore.Qt.DashLine))]
        self.p1.addItem(self.feature_lines_p1[0])
        self.p1.addItem(self.feature_lines_p1[1])
        
        self.feature_lines_p2 = [pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('y', width=2, style=QtCore.Qt.DashLine)),
                                 pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('y', width=2, style=QtCore.Qt.DashLine))]
        self.p2.addItem(self.feature_lines_p2[0])
        self.p2.addItem(self.feature_lines_p2[1])

        # Linee verticali per i secondary peaks (arancioni puntinate)
        # Inizialmente nascoste impostando un valore fuori scala
        orange_pen = pg.mkPen(color=(255, 128, 0), width=2, style=QtCore.Qt.DotLine)
        self.secondary_lines_p1 = [pg.InfiniteLine(angle=90, movable=False, pen=orange_pen),
                                   pg.InfiniteLine(angle=90, movable=False, pen=orange_pen)]
        self.p1.addItem(self.secondary_lines_p1[0])
        self.p1.addItem(self.secondary_lines_p1[1])
        
        self.secondary_lines_p2 = [pg.InfiniteLine(angle=90, movable=False, pen=orange_pen),
                                   pg.InfiniteLine(angle=90, movable=False, pen=orange_pen)]
        self.p2.addItem(self.secondary_lines_p2[0])
        self.p2.addItem(self.secondary_lines_p2[1])

        self.win.nextRow()

        # === GRAFICO 3: DENSITA' ===
        self.p3 = self.win.addPlot(title="Densità Point Cloud")
        self.p3.showGrid(x=True, y=True, alpha=0.4)
        self.p3.setLabel('left', 'Punti per mm')
        self.p3.setLabel('bottom', 'Asse Y (Larghezza Fisica) [mm]')
        # Usiamo un riempimento colorato per evidenziare i "vuoti"
        self.curve_dens = self.p3.plot(pen=pg.mkPen((44, 160, 44), width=2), fillLevel=0, brush=(44, 160, 44, 100))
        self.p3.setXLink(self.p1) # MAGIA: Sincronizza asse X col primo grafico

        # Connessioni Segnali
        self.new_curve_signal.connect(self.update_curve)
        self.new_density_signal.connect(self.update_density)
        self.new_feature_signal.connect(self.update_features)
        self.new_secondary_signal.connect(self.update_secondary)

    @QtCore.pyqtSlot(object, object, object)
    def update_curve(self, y, z, dz):
        self.curve_z.setData(y, z)
        self.curve_dz.setData(y, dz)

    @QtCore.pyqtSlot(object, object)
    def update_density(self, y_bins, counts):
        self.curve_dens.setData(y_bins, counts)

    @QtCore.pyqtSlot(float, float)
    def update_features(self, y_left, y_right):
        self.feature_lines_p1[0].setPos(y_left)
        self.feature_lines_p1[1].setPos(y_right)
        self.feature_lines_p2[0].setPos(y_left)
        self.feature_lines_p2[1].setPos(y_right)

    @QtCore.pyqtSlot(float, float)
    def update_secondary(self, y_left_sec, y_right_sec):
        self.secondary_lines_p1[0].setPos(y_left_sec)
        self.secondary_lines_p1[1].setPos(y_right_sec)
        self.secondary_lines_p2[0].setPos(y_left_sec)
        self.secondary_lines_p2[1].setPos(y_right_sec)


def ros_spin_thread(node):
    try:
        rclpy.spin(node)
    except Exception:
        pass

def main(args=None):
    rclpy.init(args=args)
    app = QtWidgets.QApplication(sys.argv)

    window = PlotWindow()
    ros_node = RealTimePlotterNode(
        window.new_curve_signal, 
        window.new_density_signal, 
        window.new_feature_signal,
        window.new_secondary_signal
    )

    spin_thread = threading.Thread(target=ros_spin_thread, args=(ros_node,), daemon=True)
    spin_thread.start()

    def sigint_handler(signum, frame):
        print("\n[INFO] Chiusura in corso...")
        app.quit()

    signal.signal(signal.SIGINT, sigint_handler)

    timer = QtCore.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)

    window.show()
    exit_code = app.exec_()

    print("[INFO] Distruzione nodo ROS...")
    ros_node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
        
    sys.exit(exit_code)

if __name__ == '__main__':
    main()