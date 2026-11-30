from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *

class EKF_3DOFDifferentialDriveCtVelocity(GFLocalization, DR_3DOFDifferentialDrive, EKF):

    def __init__(self, kSteps, robot, *args):

        self.x0 = np.zeros((6, 1))  # initial state x0=[x y z psi u v w r]^T
        self.P0 = np.zeros((6, 6))  # initial covariance

        # this is required for plotting
        self.index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1),
                 IndexStruct("u", 3, 2), IndexStruct("v", 4, 3), IndexStruct("yaw_dot", 5, None)]

        # TODO: To be completed by the student
        super().__init__(self.index, kSteps, robot, self.x0, self.P0, *args)

    def f(self, xk_1, uk):
        # TODO: To be completed by the student
        dt = self.robot.dt
        x, y, psi = xk_1[0, 0], xk_1[1, 0], xk_1[2, 0]
        u, v, r = xk_1[3, 0], xk_1[4, 0], xk_1[5, 0]

        ud = uk[0, 0]
        rd = uk[1, 0]

        # Desplazamiento en marco B y actualización de pose (con ruido w_k = 0 en la media)
        dx_b = u * dt
        dy_b = v * dt
        dpsi = r * dt

        x_k = x + dx_b * np.cos(psi) - dy_b * np.sin(psi)
        y_k = y + dx_b * np.sin(psi) + dy_b * np.cos(psi)
        psi_k = psi + dpsi

        # Actualización de velocidades hacia la consigna [ud, 0, rd]^T (K = I)
        u_k = ud
        v_k = 0.0
        r_k = rd

        xk_bar = np.array([[x_k], [y_k], [psi_k], [u_k], [v_k], [r_k]])
        return xk_bar

    def Jfx(self, xk_1):
        # TODO: To be completed by the student
        dt = self.robot.dt
        psi = xk_1[2, 0]
        u, v = xk_1[3, 0], xk_1[4, 0]

        dx_b = u * dt
        dy_b = v * dt

        c = np.cos(psi)
        s = np.sin(psi)

        # Derivadas respecto a [x, y, psi, u, v, r]
        # Nota: con actualización directa de velocidad a consigna, las filas 3..5 respecto a [u,v,r] son 0;
        # si prefieres mantener inercia de velocidad sin consigna forzada, usa np.eye(3) en el bloque inferior derecho.
        J = np.array([
            [1.0, 0.0, -dx_b * s - dy_b * c, dt * c, -dt * s, 0.0],
            [0.0, 1.0,  dx_b * c - dy_b * s, dt * s,  dt * c, 0.0],
            [0.0, 0.0,  1.0,                 0.0,     0.0,    dt],
            [0.0, 0.0,  0.0,                 0.0,     0.0,    0.0],
            [0.0, 0.0,  0.0,                 0.0,     0.0,    0.0],
            [0.0, 0.0,  0.0,                 0.0,     0.0,    0.0]
        ])

        return J

    def Jfw(self, xk_1):
        # TODO: To be completed by the student
        dt = self.robot.dt
        psi = xk_1[2, 0]
        c = np.cos(psi)
        s = np.sin(psi)

        # w_k = [w_udot, w_vdot, w_rdot]^T con efectos 0.5*dt^2 en posición, 0.5*dt^2 en yaw y dt en velocidad
        J = np.array([
            [0.5 * (dt ** 2) * c, -0.5 * (dt ** 2) * s, 0.0],
            [0.5 * (dt ** 2) * s,  0.5 * (dt ** 2) * c, 0.0],
            [0.0,                  0.0,                 0.5 * (dt ** 2)],
            [dt,                   0.0,                 0.0],
            [0.0,                  dt,                  0.0],
            [0.0,                  0.0,                 dt]
        ])

        return J

    def h(self, xk):  #:hm(self, xk):
        # TODO: To be completed by the student
        h = np.array([[xk[2, 0]]])
        return h  # return the expected observations

    def GetInput(self):
        """

        :return: uk,Qk:
        """
        # TODO: To be completed by the student
        # la entrada de control es u_d, r_d y su covarianza de  es Qsk * dt^2
        dt = self.robot.dt
        dt = self.robot.dt
        uk = self.robot.usk[0:2, 0:1] if hasattr(self, "robot") and self.robot.usk.size >= 2 else np.array([[0.5], [0.03]])
        Qk = self.robot.Qsk * (dt ** 2)
        return uk, Qk

    def GetMeasurements(self):  # override the observation model
        """

        :return: zk, Rk, Hk, Vk
        """
        # TODO: To be completed by the student
        if self.robot.k % self.robot.yaw_reading_frequency == 0:
            yaw, R_yaw = self.robot.ReadCompass()
            zk = np.array([[yaw]])
            Rk = np.array([[R_yaw]])
            Hk = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
            Vk = np.array([[1.0]])
        else:
            zk = np.zeros((0, 1))
            Rk = np.zeros((0, 0))
            Hk = np.zeros((0, 6))
            Vk = np.zeros((0, 0))

        return zk, Rk, Hk, Vk


if __name__ == '__main__':

    M = [CartesianFeature(np.array([[-40, 5]]).T),
           CartesianFeature(np.array([[-5, 40]]).T),
           CartesianFeature(np.array([[-5, 25]]).T),
           CartesianFeature(np.array([[-3, 50]]).T),
           CartesianFeature(np.array([[-20, 3]]).T),
           CartesianFeature(np.array([[40,-40]]).T)]  # feature map. Position of 2 point features in the world frame.

    xs0 = np.zeros((6,1))  # initial simulated robot pose

    robot = DifferentialDriveSimulatedRobot(xs0, M)  # instantiate the simulated robot object
    kSteps = 5000

    xs0 = np.zeros((6, 1))  # initial simulated robot pose
    index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1)]

    x0 = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).T
    P0 = np.diag(np.array([0.0, 0.0, 0.0, 0.5 ** 2, 0 ** 2, 0.05 ** 2]))

    dd_robot = EKF_3DOFDifferentialDriveCtVelocity(kSteps, robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)  # run localization loop

    exit(0)