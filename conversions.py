import Feature as f
import numpy as np
from math import cos, sin, atan2, sqrt

def v2v(v):
    """
    Identity transformation. Returns the same vector.

    :param v: input vector
    :return: output vector
    """

    return np.asarray(v, dtype=float).copy()

def J_v2v(v):
    """
    Jacobian of the identity transformation. Returns the identity matrix of the same dimensionality as the input vector.

    :param v: input vector
    :return: Identity matrix of the same dimensionality as the input vector.
    """
    return np.eye(np.asarray(v).shape[0], dtype=float)

def p2c(p):  # polar to cartesian conversion
    """
    Converts from a 2D Polar coordinate to its corresponding 2D Cartesian coordinate:

    .. math::
        p & = \\begin{bmatrix} \\rho \\\\ \\theta \\end{bmatrix} \\\\
        c &= p2c \\left(\\begin{bmatrix} x \\\\ y \\end{bmatrix} =  \\begin{bmatrix} \\rho \\cos(\\theta) \\\\ \\rho \\sin(\\theta) \\end{bmatrix}\\right)
        :label: eq-p2c

    :param p: point in polar coordinates
    :return: point in cartesian coordinates
    """

    rho = float(p[0, 0])
    theta = float(p[1, 0])

    return np.array([[rho * cos(theta)], [rho * sin(theta)]], dtype=float)


def J_p2c(p):  # polar to cartesian conversion
    """
    Jacobian of the 2D Polar to cartesian conversion:

    .. math::
        J_{p2c} = \\begin{bmatrix} \\frac{\\partial x}{\\partial \\rho} & \\frac{\\partial x}{\\partial \\theta} \\\\ \\frac{\\partial y}{\\partial \\rho} & \\frac{\\partial y}{\\partial \\theta} \\end{bmatrix} = \\begin{bmatrix} \\cos(\\theta) & -\\rho \\sin(\\theta) \\\\ \\sin(\\theta) & \\rho \\cos(\\theta) \\end{bmatrix}
        :label: eq-Jp2c

    :param p: linearization point in polar coordinates
    :return: Jacobian matrix :math:`J_{p2c}` (eq. :eq:`eq-Jp2c`)
    """

    rho = float(p[0, 0])
    theta = float(p[1, 0])
    c = cos(theta)
    s = sin(theta)
    
    return np.array([[c, -rho * s],[s,  rho * c]], dtype=float)


def c2p(c):  # cartesian to spherical conversion
    """
    2D Cartesian to polar conversion:

    .. math::
        c &= \\begin{bmatrix} x \\\\ y \\end{bmatrix} \\\\
        p & = c2p\\left(\\begin{bmatrix} \\rho \\\\ \\theta \\end{bmatrix} = \\begin{bmatrix} \\sqrt{x^2+y^2} \\\\ atan2(y,x) \\end{bmatrix}\\right)
        :label: eq-c2p

    :param c: point in cartesian coordinates
    :return: point in polar coordinates
    """

    x = float(c[0, 0])
    y = float(c[1, 0])
    rho = sqrt(x * x + y * y)
    theta = atan2(y, x)
    
    return np.array([[rho],[theta]], dtype=float)


def J_c2p(c):  # cartesian to spherical conversion
    """
    Jacobian of the 2D Cartesian to polar conversion:

    .. math::
        J_{c2p} = \\begin{bmatrix} \\frac{\\partial \\rho}{\\partial x} & \\frac{\\partial \\rho}{\\partial y} \\\\ \\frac{\\partial \\theta}{\\partial x} & \\frac{\\partial \\theta}{\\partial y} \\end{bmatrix} = \\begin{bmatrix} \\frac{x}{\\sqrt{x^2+y^2}} & \\frac{y}{\\sqrt{x^2+y^2}} \\\\ -\\frac{y}{x^2+y^2} & \\frac{x}{x^2+y^2} \\end{bmatrix}
        :label: eq-Jc2p

    :param c: point in cartesian coordinates
    :return: Jacobian matrix :math:`J_{c2p}` (eq. :eq:`eq-Jc2p`)
    """

    x = float(c[0, 0])
    y = float(c[1, 0])
    r2 = max(x * x + y * y, 1e-12)
    r = sqrt(r2)

    return np.array([[x / r,   y / r],[-y / r2, x / r2]], dtype=float)


def s2c(s):  # spherical to cartesian conversion
    """
    .. image:: img/3D_Spherical.png
        :width: 300px
        :align: center
        :alt: Spherical to Cartesian conversion image

    3D Spherical to cartesian conversion:

    .. math::
        s & = \\begin{bmatrix} \\rho \\\\ \\theta \\\\ \\varphi \\end{bmatrix} \\\\
        c &= s2c \\left(\\begin{bmatrix} x \\\\ y \\\\ z \\end{bmatrix} =  \\begin{bmatrix} \\rho \\sin(\\theta) \\cos(\\varphi) \\\\ \\rho \\sin(\\theta) \\sin(\\varphi) \\\\ \\rho \\cos(\\theta) \\end{bmatrix}\\right)
        :label: eq-s2c

    :param s: point in spherical coordinates
    :return: point in cartesian coordinates
    """

    rho = float(s[0, 0])
    theta = float(s[1, 0])
    phi = float(s[2, 0])
    st, ct = sin(theta), cos(theta)
    sp, cp = sin(phi), cos(phi)

    return np.array([[rho * st * cp],[rho * st * sp],[rho * ct]], dtype=float)


def J_s2c( s):  # spherical to cartesian conversion
    """
    Jacobian of the 3D Spherical to cartesian conversion:

    .. math::
        J_{s2c} = \\begin{bmatrix} \\frac{\\partial x}{\\partial \\rho} & \\frac{\\partial x}{\\partial \\theta} & \\frac{\\partial x}{\\partial \\varphi} \\\\ \\frac{\\partial y}{\\partial \\rho} & \\frac{\\partial y}{\\partial \\theta} & \\frac{\\partial y}{\\partial \\varphi} \\\\ \\frac{\\partial z}{\\partial \\rho} & \\frac{\\partial z}{\\partial \\theta} & \\frac{\\partial z}{\\partial \\varphi} \\end{bmatrix} = \\begin{bmatrix} \\sin(\\theta)\\cos(\\varphi) & \\rho\\cos(\\theta)\\cos(\\varphi) & -\\rho\\sin(\\theta)\\sin(\\varphi) \\\\ \\sin(\\theta)\\sin(\\varphi) & \\rho\\cos(\\theta)\\sin(\\varphi) & \\rho\\sin(\\theta)\\cos(\\varphi) \\\\ \\cos(\\theta) & -\\rho\\sin(\\theta) & 0 \\end{bmatrix}
        :label: eq-Js2c

    :param s: linearization point in spherical coordinates
    :return: Jacobian matrix :math:`J_{s2c}` (eq. :eq:`eq-Js2c`)
    """

    rho = float(s[0, 0])
    theta = float(s[1, 0])
    phi = float(s[2, 0])
    st, ct = sin(theta), cos(theta)
    sp, cp = sin(phi), cos(phi)

    return np.array([[st * cp, rho * ct * cp, -rho * st * sp],[st * sp, rho * ct * sp,  rho * st * cp],[ct,     -rho * st,       0.0]], dtype=float)



def c2s(c):  # cartesian to spherical conversion
    """
    3D Cartesian to spherical conversion:

    .. math::
        c &= \\begin{bmatrix} x \\\\ y \\\\ z \\end{bmatrix} \\\\
        s & = c2s \\left(\\begin{bmatrix} \\rho \\\\ \\theta \\\\ \\varphi \\end{bmatrix} = \\begin{bmatrix} \\sqrt{x^2+y^2+z^2} \\\\ atan2(\\sqrt{x^2+y^2},{z}) \\\\ atan2({y},{x}) \\end{bmatrix}\\right)
        :label: eq-c2s

    :param c: point in cartesian coordinates
    :return: point in spherical coordinates
    """

    x = float(c[0, 0])
    y = float(c[1, 0])
    z = float(c[2, 0])
    r_xy = sqrt(x * x + y * y)
    rho = sqrt(x * x + y * y + z * z)
    theta = atan2(r_xy, z)
    phi = atan2(y, x)
    
    return np.array([[rho],[theta],[phi]], dtype=float)


def J_c2s(c):  # cartesian to spherical conversion
    """
    Jacobian of the 3D Cartesian to spherical conversion:

    .. math::
        J_{c2s} = \\begin{bmatrix} \\frac{\\partial \\rho}{\\partial x} & \\frac{\\partial \\rho}{\\partial y} & \\frac{\\partial \\rho}{\\partial z} \\\\ \\frac{\\partial \\theta}{\\partial x} & \\frac{\\partial \\theta}{\\partial y} & \\frac{\\partial \\theta}{\\partial z} \\\\ \\frac{\\partial \\varphi}{\\partial x} & \\frac{\\partial \\varphi}{\\partial y} & \\frac{\\partial \\varphi}{\\partial z} \\end{bmatrix} = \\begin{bmatrix} \\frac{x}{\\sqrt{x^2+y^2+z^2}} & \\frac{y}{\\sqrt{x^2+y^2+z^2}} & \\frac{z}{\\sqrt{x^2+y^2+z^2}} \\\\ \\frac{y}{x^2+y^2} & \\frac{x}{x^2+y^2} & 0 \\\\ \\frac{-x z}{(x^2+y^2)\\sqrt{x^2+y^2}} & \\frac{-y z}{(x^2+y^2)\\sqrt{x^2+y^2}} & \\frac{\\sqrt{x^2+y^2}}{x^2+y^2} \\end{bmatrix}
        :label: eq-Jc2s

    :param c: linearization point in cartesian coordinates
    :return: Jacobian matrix :math:`J_{c2s}` (eq. :eq:`eq-Jc2s`)
    """

    x = float(c[0, 0])
    y = float(c[1, 0])
    z = float(c[2, 0])
    r_xy2 = max(x * x + y * y, 1e-12)
    r_xy = sqrt(r_xy2)
    rho2 = max(x * x + y * y + z * z, 1e-12)
    rho = sqrt(rho2)
    
    return np.array([[x / rho, y / rho, z / rho], [(x * z) / (rho2 * r_xy),   (y * z) / (rho2 * r_xy),  -r_xy / rho2], [-y / r_xy2, x / r_xy2, 0.0]], dtype=float)



