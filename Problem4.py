import sympy as sp
import numpy as np
import math


def dh_transform(theta, d, a, alpha):
    """Standard DH transformation (same convention as Problem 1)."""
    ct, st = sp.cos(theta), sp.sin(theta)
    ca, sa = sp.cos(alpha), sp.sin(alpha)
    return sp.Matrix([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,      sa,     ca,    d],
        [0,       0,      0,    1]
    ])


q1, q2, q3, q4 = sp.symbols('theta1 theta2 theta3 theta4', real=True)
q = sp.Matrix([q1, q2, q3, q4])

T01 = dh_transform(q1, 50, 0, sp.pi/2)
T12 = dh_transform(q2, 0, 93, 0)
T23 = dh_transform(q3, 0, 93, 0)
T34 = dh_transform(q4, 0, 50, 0)
T45 = sp.Matrix([[1, 0, 0, -15],
                 [0, 1, 0,  45],
                 [0, 0, 1,   0],
                 [0, 0, 0,   1]])

T00 = sp.eye(4)
T02 = T01 * T12
T03 = T02 * T23
T04 = T03 * T34
T05 = T04 * T45

Ts = [T00, T01, T02, T03]    

z = [sp.simplify(T[:3, 2]) for T in Ts]   
o = [sp.simplify(T[:3, 3]) for T in Ts]   
o4 = sp.simplify(T04[:3, 3])
o5 = sp.simplify(T05[:3, 3])


def jacobian(o_end):
    """All joints revolute: J_i = [ z_{i-1} x (o_end - o_{i-1}) ; z_{i-1} ]"""
    cols = []
    for i in range(4):
        Jv = z[i].cross(o_end - o[i])
        Jw = z[i]
        cols.append(sp.Matrix.vstack(Jv, Jw))
    return sp.simplify(sp.Matrix.hstack(*cols))


J4 = jacobian(o4)   
J5 = jacobian(o5)   


def problem_3(n):
    angle = n * 2 * math.pi / 36
    p0c = np.array([150, 0, 120])
    p = p0c + 32 * np.array([0, math.cos(angle), math.sin(angle)])   # FIX: 32 mm, not 0.032
    ox, oy, oz = p
    theta = 0                                

    r = math.sqrt(ox**2 + oy**2)             
    r_w = r - 50 * math.cos(theta)
    s_w = (oz - 50) - 50 * math.sin(theta)

    theta_1 = math.atan2(oy, ox)
    theta_3 = math.acos((r_w**2 + s_w**2 - 2 * 93**2) / (2 * 93**2))   
    theta_2 = math.atan2(s_w, r_w) - math.atan2(93 * math.sin(theta_3), 93 + 93 * math.cos(theta_3))
    theta_4 = theta - theta_2 - theta_3
    return np.array([theta_1, theta_2, theta_3, theta_4])


if __name__ == "__main__":
    for i in range(4):
        print(f"z{i} =", z[i].T, f"   o{i} =", o[i].T)
    print("\no4 =", o4.T)
    print("o5 =", o5.T)
    print("\nJ4 ="); sp.pprint(J4)
    print("\nJ5 ="); sp.pprint(J5)

    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    f4 = sp.lambdify(q, J4, 'numpy')
    f5 = sp.lambdify(q, J5, 'numpy')
    for name, n in [("0", 0), ("pi/2", 9), ("pi", 18), ("3pi/2", 27)]:
        qq = problem_3(n)
        print(f"\nphi = {name} (n={n}), q (deg) = {np.degrees(qq)}")
        print("o4 =", np.array(sp.lambdify(q, o4)(*qq), dtype=float))
        print("J4 =\n", np.array(f4(*qq), dtype=float))
        print("J5 =\n", np.array(f5(*qq), dtype=float))